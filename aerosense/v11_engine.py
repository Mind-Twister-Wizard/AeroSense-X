import json,os,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,TensorDataset
from .engine import seed_all,gen,loader,move,atomic_save,Metrics
from .model import Forecaster,UtilityNet
from .policy import outage,costs
from .v11_policy import *

def atomic_json(obj,path):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def csv(df,path):
    path=Path(path);tmp=path.with_suffix('.tmp');df.to_csv(tmp,index=False,compression='gzip' if path.suffix=='.gz' else None);os.replace(tmp,path)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def restore(path,model,device):
    # Trusted supplied v1 checkpoint, weights-only deserialization.
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if not ck.get('done') or not ck.get('best_state'):raise ValueError(f'Incomplete checkpoint: {path}')
    model.load_state_dict(ck['best_state'],strict=True);return model.to(device).eval()

def make_model(adj,cfg,device,kind='dynamic',use_mask=True):
    return Forecaster(13,cfg['horizons'],adj,cfg['hidden'],kind,use_mask).to(device)

@torch.no_grad()
def collect(model,ds,cfg,device,meta,seed,path):
    if path.exists():return torch.load(path,weights_only=True)
    out=[];model.eval();mu,sd=meta['mean'][0],meta['std'][0]
    for j,b in enumerate(loader(ds,cfg,True,seed)):
        x,o,cal,y,v,e=move(b,device);g=gen(device,seed+9001+j);s=SCENARIOS[j%4];rng=np.random.default_rng(seed+j*971);rate=float(rng.choice([.15,.3,.5,.7] if s=='station' else [.15,.3,.5]));cost=costs(x.shape[2],device,'heterogeneous' if rng.integers(2) else 'unit');budget=int(rng.integers(1,5));rem=x.new_full((len(x),),budget);m,r,c=outage(o,s,rate,g)
        for step in range(min(3,budget)):
            eligible=c&(cost<=rem[:,None]+1e-6)
            if not eligible.any():break
            z,q=features(model,x,m,cal,c,r,cost,rem,step,s,rate);gain,wgain=candidate_gains(model,x,o,cal,m,r,eligible,y,v,mu,sd,q,True)
            out.append((z.cpu(),(gain/10).cpu(),eligible.cpu(),torch.full((len(x),),step),(wgain/10).cpu()))
            # Mixed random and teacher trajectories; teacher uses training labels only.
            score=torch.rand(c.shape,device=device,generator=g) if (j+step)%2==0 else gain/cost
            idx=score.masked_fill(~eligible,-torch.inf).argmax(-1);m,c,rem,_=choose(m,o,r,c,rem,cost,idx,eligible.any(-1))
        if j%10==0:print(f'  utility targets {j+1}/{len(loader(ds,cfg))}',flush=True)
    if not out:raise ValueError('No counterfactual training states')
    result=tuple(torch.cat(parts) for parts in zip(*out));atomic_save(result,path);return result

def fit_seq(tr,va,cfg,device,seed,variant,path):
    seed_all(seed+511);net=SequentialUtility(cfg['hidden'],variant!='no_context').to(device);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4);start=0;best=float('inf');hist=[];best_state=None
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True);net.load_state_dict(ck['state']);opt.load_state_dict(ck['opt']);start=ck['epoch']+1;best=ck['best'];best_state=ck['best_state'];hist=ck['history']
        if ck['done']:net.load_state_dict(best_state);return net.eval(),hist
    for ep in range(start,cfg['seq_epochs']):
        vals=[]
        for train,parts in [(True,tr),(False,va)]:
            net.train(train);total=0.;rg=0.;rk=0.;count=0
            chosen=parts[3]==0 if train and variant=="no_sequential" else torch.ones_like(parts[3],dtype=torch.bool)
            target=parts[4] if variant=="peak_long" else parts[1]
            ds=TensorDataset(parts[0][chosen],target[chosen],parts[2][chosen]);dl=DataLoader(ds,batch_size=128,shuffle=train,generator=torch.Generator().manual_seed(seed+ep))
            for z,target,eligible in dl:
                z,target,eligible=z.to(device),target.to(device),eligible.to(device)
                if not eligible.any():continue
                with torch.set_grad_enabled(train):
                    loss,reg,rank=loss_terms(net(z),target,eligible,variant!='no_rank')
                    if train:opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
                n=int(eligible.sum());total+=float(loss.detach())*n;rg+=float(reg.detach())*n;rk+=float(rank.detach())*n;count+=n
            vals.append((total/max(count,1),rg/max(count,1),rk/max(count,1)))
        score=vals[1][1]+.25*vals[1][2] # common validation selection rule
        if score<best:best=score;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        hist.append(dict(seed=seed,variant=variant,epoch=ep+1,train_loss=vals[0][0],val_loss=vals[1][0],val_huber=vals[1][1],val_rank=vals[1][2],selection_score=score));atomic_save(dict(state=net.state_dict(),opt=opt.state_dict(),epoch=ep,best=best,best_state=best_state,history=hist,done=ep+1==cfg['seq_epochs']),path);print(f'  {variant} seed {seed}: epoch {ep+1}/{cfg["seq_epochs"]}, val {score:.5f}',flush=True)
    net.load_state_dict(best_state);return net.eval(),hist

@torch.no_grad()
def calibration(model,new,old,ds,cfg,device,meta):
    vals=[[] for _ in cfg['horizons']];mu,sd=meta['mean'][0],meta['std'][0]
    for j,b in enumerate(loader(ds,cfg)):
        x,o,cal,y,v,e=move(b,device);m,r,c=outage(o,'station',.3,gen(device,66123+j));m,_,_,_=rollout(model,new,old,x,o,cal,m,r,c,costs(x.shape[2],device),2,'station',.3,'sequential_stop',gen(device,8123+j));q=(model(x,m,cal)*sd+mu).clamp_min(0);y=y*sd+mu;err=torch.maximum(q[...,0]-y,y-q[...,2]).clamp_min(0)
        for i in range(len(vals)):vals[i].extend(err[:,i][v[:,i]].cpu().tolist())
    return [float(np.sort(s)[min(len(s),int(np.ceil((len(s)+1)*.8)))-1]) for s in vals]

@torch.no_grad()
def evaluate_case(model,nets,old,ds,cfg,device,meta,seed,dataset,case,policies,dest,calibration_offsets=None,oracle=False,prefix=""):
    """Case cache commits only after all outputs succeed; masks paired across methods."""
    done=dest/'done.json'
    if done.exists():return
    dest.mkdir(parents=True,exist_ok=True);s,rate,budget,mode=case;n=len(meta['stations']);H=len(cfg['horizons']);mu,sd=meta['mean'][0],meta['std'][0];cost=costs(n,device,mode);acc={p:Metrics(H,n,75) for p in policies};traces=[];ranks=[];lat={p:0. for p in policies}
    print(f'  {dataset} seed={seed}: {case} ({len(ds)} windows; {len(policies)} policies)',flush=True)
    for j,b in enumerate(loader(ds,cfg)):
        x,o,cal,y,v,e=move(b,device);m,r,c=outage(o,s,rate,gen(device,44123+j));num=v.sum((1,2));base_q=model(x,m,cal);base=error(base_q,y,v,mu,sd);matched=None
        if oracle:
            if device.type=='cuda':torch.cuda.synchronize()
            oracle_start=time.perf_counter();oe,oc,op,feasible=exact_oracle(model,x,o,cal,m,r,c,cost,budget,y,v,mu,sd)
            if device.type=='cuda':torch.cuda.synchronize()
            lat['exact_oracle']+=time.perf_counter()-oracle_start
            # Ranking diagnostics on initial states (all feasible candidates).
            eligible=c&(cost<=budget+1e-6);target=candidate_gains(model,x,o,cal,m,r,eligible,y,v,mu,sd,base_q);zz,_=features(model,x,m,cal,c,r,cost,x.new_full((len(x),),budget),0,s,rate)
            for name,net in nets.items():
                if name=="peak_long":continue # different target objective
                pred=net(zz)*10
                for i in range(len(x)):
                    ids=eligible[i].nonzero().flatten();t=target[i,ids].cpu().numpy();p=pred[i,ids].cpu().numpy()
                    if len(ids)<2:continue
                    dt=t[:,None]-t;dp=p[:,None]-p;pair=np.triu(np.abs(dt)>1e-6,1);agree=float(((dt*dp>0)*pair).sum()+.5*((dp==0)*pair).sum());pairs=int(pair.sum())
                    from scipy.stats import rankdata
                    a,b=rankdata(t),rankdata(p);rho=float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else np.nan
                    ranks.append(dict(dataset=dataset,seed=seed,hour=int(e[i]),variant=name,eligible=len(ids),spearman=rho,pair_correct=agree,pairs=pairs,top1=float(t[p.argmax()]>=t.max()-1e-6),top1_regret=float(t.max()-t[p.argmax()]),utility_mae=float(np.abs(t-p).mean())))
        for label in policies:
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();policy=label.split(':')[0];rep=int(label.split(':')[1]) if ':' in label else 0
            score_trace=x.new_full((len(x),int(budget)),float("nan"))
            if policy=='none':mm=m;spent=x.new_zeros(len(x));picked=torch.zeros_like(c);order=torch.full((len(x),int(budget)),-1,device=device,dtype=torch.long)
            elif policy=='exact_oracle':
                picked=op;spent=oc;mm=m|(o&r[...,None]&op[:,None,:,None]);order=torch.full((len(x),int(budget)),-1,device=device,dtype=torch.long)
            else:
                net=nets.get(policy,nets['full']);route='sequential' if policy in nets else policy
                mm,spent,picked,order,score_trace=rollout(model,net,old,x,o,cal,m,r,c,cost,budget,s,rate,route,gen(device,9123+j+rep*100003),matched,True)
                if policy=='sequential_stop':matched=picked.sum(-1)
                if policy=='random_matched' and not torch.equal(picked.sum(-1),matched):raise AssertionError('Matched random count mismatch')
            q=model(x,mm,cal);er=error(q,y,v,mu,sd)
            if oracle and (er<oe-1e-3).any():raise AssertionError('Policy beats exhaustive oracle: check enumeration')
            if device.type=='cuda':torch.cuda.synchronize()
            lat[label]+=time.perf_counter()-start
            qp=(q*sd+mu).clamp_min(0).cpu().numpy();yn=(y*sd+mu).cpu().numpy();vn=v.cpu().numpy()
            if label=='sequential_stop' and calibration_offsets is not None:
                # Retain raw metrics; calibrated version computed as separate accumulator.
                if 'sequential_stop_calibrated' not in acc:acc['sequential_stop_calibrated']=Metrics(H,n,75)
                qc=qp.copy();off=np.asarray(calibration_offsets)[None,:,None];qc[...,0]=np.maximum(0,qc[...,0]-off);qc[...,2]+=off;acc['sequential_stop_calibrated'].add(qc,yn,vn,True)
            acc[label].add(qp,yn,vn,True)
            er,spent,picked,order,counts,ends,bb,st=[t.cpu().numpy() for t in (er,spent,picked,order,num,e,base,score_trace)]
            reg=(er-oe.cpu().numpy()) if oracle else np.full(len(x),np.nan);nc=c.sum(-1).cpu().numpy();nf=feasible.cpu().numpy() if oracle else None
            for i in range(len(x)):
                traces.append(dict(policy=label,hour=int(ends[i]),n=int(counts[i]),mae=float(er[i]),abs_sum=float(er[i]*counts[i]),cost=float(spent[i]),acquired=int(picked[i].sum()),picked=';'.join(str(k) for k in np.flatnonzero(picked[i])),order=';'.join(str(k) for k in order[i] if k>=0),score_per_step=';'.join(f'{q:.7g}' for q in st[i] if np.isfinite(q)),initial_candidates=int(nc[i]),gain=float(bb[i]-er[i]),regret=float(reg[i]),feasible_subsets=int(nf[i]) if oracle else None))
    tr=pd.DataFrame(traces);common=dict(dataset=dataset,seed=seed,scenario=s,rate=rate,budget=budget,cost_mode=mode,oracle_sample=oracle);rows=[]
    for label,metric in acc.items():
        raw_label='sequential_stop' if label.endswith('_calibrated') else label;a=tr[tr.policy==raw_label];cdata=dict(**common,policy=label,mean_cost=a.cost.mean(),mean_acquired=a.acquired.mean(),mean_gain=a.gain.mean(),mean_regret=a.regret.mean(),ms_per_window=lat[raw_label]*1000/len(ds),windows=len(ds),forecast_parameters=sum(p.numel() for p in model.parameters()),utility_parameters=sum(p.numel() for p in nets.get(raw_label,nets['full']).parameters()) if raw_label in nets or raw_label=='sequential_stop' else (sum(p.numel() for p in old.parameters()) if raw_label.startswith('v1_') else 0))
        rows.append(dict(**cdata,horizon='all',station='all',**metric.row(np.s_[:,:],True)))
        rows.extend(dict(**cdata,horizon=h,station='all',**metric.row(np.s_[i,:],True)) for i,h in enumerate(cfg['horizons']))
        rows.extend(dict(**cdata,horizon='all',station=st,**metric.row(np.s_[:,i],True)) for i,st in enumerate(meta['stations']))
    for k,val in common.items():tr[k]=val
    if prefix:
        tr["policy"]=prefix+tr.policy
        for row in rows:row["policy"]=prefix+row["policy"]
    csv(pd.DataFrame(rows),dest/'metrics.csv');csv(tr,dest/'traces.csv.gz');csv(pd.DataFrame(ranks,columns=['dataset','seed','hour','variant','eligible','spearman','pair_correct','pairs','top1','top1_regret','utility_mae']),dest/'ranking.csv');atomic_json({'windows':len(ds),'policies':policies,'audit':'passed'},done)
