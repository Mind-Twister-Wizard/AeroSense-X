import os, json, time, random, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .model import Forecaster, UtilityNet, losses, sample_mae
from .policy import outage, reveal, acquire, costs, persistence

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def gen(device,s): return torch.Generator(device=device).manual_seed(s)
def atomic_save(obj,path):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def atomic_csv(df,path):
    path=Path(path);tmp=path.with_suffix('.tmp');df.to_csv(tmp,index=False);os.replace(tmp,path)
def loader(ds,cfg,shuffle=False,seed=0):
    return DataLoader(ds,batch_size=cfg['batch'],shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(seed))
def move(batch,device): return [x.to(device) for x in batch]
def train_mask(obs,g):
    scenario=['natural','random','station','block','mixed'][int(torch.randint(0,5,(),generator=g,device=obs.device))]; rate=[.15,.3,.5][int(torch.randint(0,3,(),generator=g,device=obs.device))]
    m,r,c=outage(obs,scenario,rate,g)
    # Randomly restore a subset to expose forecaster/utility to partially acquired inputs.
    restored=(torch.rand(c.shape,device=obs.device,generator=g)<.35)&c
    m=m|(obs&r[...,None]&restored[:,None,:,None]);return m,r,c&~restored

@torch.no_grad()
def validation(model,ds,cfg,device,seed):
    model.eval();total=0;count=0
    for j,b in enumerate(loader(ds,cfg)):
        x,o,cal,y,v,e=move(b,device);g=gen(device,seed+j);m,_,_=outage(o,'station',.3,g);q=model(x,m,cal);total+=float(((q[...,1]-y).abs()*v).sum());count+=int(v.sum())
    return total/max(1,count)

def fit_model(name,kind,mask,peak,seed,train,val,adj,meta,cfg,device,out):
    seed_all(seed);model=Forecaster(len(meta['features']),cfg['horizons'],adj,cfg['hidden'],kind,mask).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=1e-4)
    path=out/f'{name}_{seed}.pt';hist=[];best=float('inf');best_state=None;start=0;stale=0
    if path.exists():
        ck=torch.load(path,map_location=device,weights_only=False);model.load_state_dict(ck['state']);opt.load_state_dict(ck['opt']);best=ck['best'];best_state=ck['best_state'];hist=ck['history'];start=ck['epoch']+1;stale=ck['stale']
        if ck.get('done'):model.load_state_dict(best_state);return model,hist
    peak_z=(cfg['peak']-meta['mean'][0])/meta['std'][0]
    for ep in range(start,cfg['epochs']):
        seed_all(seed+ep*1009);model.train();s=0;n=0;t0=time.perf_counter()
        for j,b in enumerate(loader(train,cfg,True,seed+ep)):
            x,o,cal,y,v,e=move(b,device);g=gen(device,seed+ep*100003+j);m,_,_=train_mask(o,g);q=model(x,m,cal);loss=losses(q,y,v,peak_z,peak);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();s+=float(loss.detach());n+=1
        va=validation(model,val,cfg,device,98231); improved=va<best-1e-5
        if improved: best=va;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
        else: stale+=1
        hist.append(dict(model=name,seed=seed,epoch=ep+1,train_loss=s/max(n,1),val_mae=va*meta['std'][0],seconds=time.perf_counter()-t0));done=stale>=cfg['patience'] or ep+1==cfg['epochs']
        atomic_save(dict(state=model.state_dict(),opt=opt.state_dict(),best=best,best_state=best_state,history=hist,epoch=ep,stale=stale,done=done),path)
        print(f'  {name} seed {seed} epoch {ep+1}/{cfg["epochs"]}: validation MAE {va*meta["std"][0]:.3f}',flush=True)
        if done: break
    model.load_state_dict(best_state);return model,hist

def utility_batches(model,util,ds,cfg,device,seed,ep,optimizer=None):
    total=0;count=0;model.eval();util.train(optimizer is not None)
    for j,b in enumerate(loader(ds,cfg,optimizer is not None,seed+ep)):
        x,o,cal,y,v,e=move(b,device);g=gen(device,seed+ep*100003+j+7321)
        with torch.no_grad():
            m,r,c=train_mask(o,g);eligible=c.any(-1);idx=torch.rand(c.shape,device=device,generator=g).masked_fill(~c,-1).argmax(-1)
            q,state=model(x,m,cal,True);m2=reveal(m,o,r,idx,eligible);q2=model(x,m2,cal);delta=sample_mae(q,y,v)-sample_mae(q2,y,v)
        if not eligible.any(): continue
        with torch.set_grad_enabled(optimizer is not None):
            pred=util(state,q,m,c).gather(1,idx[:,None]).squeeze(1);loss=torch.nn.functional.smooth_l1_loss(pred[eligible],delta[eligible]);
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        total+=float(loss.detach())*int(eligible.sum());count+=int(eligible.sum())
    return total/max(count,1)

def fit_utility(model,seed,train,val,cfg,device,out):
    seed_all(seed+99);util=UtilityNet(cfg['hidden']).to(device);opt=torch.optim.AdamW(util.parameters(),lr=cfg['lr']);p=out/f'utility_{seed}.pt';hist=[];best=float('inf');start=0;best_state=None
    if p.exists():
        ck=torch.load(p,map_location=device,weights_only=False);util.load_state_dict(ck['state']);opt.load_state_dict(ck['opt']);start=ck['epoch']+1;hist=ck['history'];best=ck['best'];best_state=ck['best_state']
        if ck['done']:util.load_state_dict(best_state);return util,hist
    for ep in range(start,cfg['utility_epochs']):
        tr=utility_batches(model,util,train,cfg,device,seed,ep,opt);va=utility_batches(model,util,val,cfg,device,90013,0)
        if va<best:best=va;best_state={k:v.detach().cpu().clone() for k,v in util.state_dict().items()}
        hist.append(dict(seed=seed,epoch=ep+1,train_loss=tr,val_loss=va));atomic_save(dict(state=util.state_dict(),opt=opt.state_dict(),epoch=ep,history=hist,best=best,best_state=best_state,done=ep+1==cfg['utility_epochs']),p);print(f'  Utility seed {seed} epoch {ep+1}: validation Huber {va:.5f}',flush=True)
    util.load_state_dict(best_state);return util,hist

class Metrics:
    def __init__(self,h,n,peak):
        self.h=h;self.n=n;self.peak=peak; self.sum={k:np.zeros((h,n),np.float64) for k in ['count','abs','sq','y','y2','pin','cover','width','tp','fp','fn','peak_abs','peak_n']}
    def add(self,q,y,v,prob):
        mid=q[...,1];e=mid-y;v=v.astype(bool);true=y>=self.peak;pred=mid>=self.peak
        vals={'count':v,'abs':abs(e)*v,'sq':e**2*v,'y':y*v,'y2':y**2*v,'tp':(true&pred&v),'fp':(~true&pred&v),'fn':(true&~pred&v),'peak_abs':abs(e)*true*v,'peak_n':true&v}
        if prob:
            d=y[...,None]-q;tau=np.array([.1,.5,.9]);vals.update(pin=np.maximum(d*tau,d*(tau-1)).mean(-1)*v,cover=(y>=q[...,0])&(y<=q[...,2])&v,width=(q[...,2]-q[...,0])*v)
        for k,a in vals.items():self.sum[k]+=a.sum(0)
    def row(self,sel,prob):
        d={k:float(v[sel].sum()) for k,v in self.sum.items()};n=max(1,d['count']);den=d['y2']-d['y']**2/n
        return dict(n=int(d['count']),mae=d['abs']/n,rmse=(d['sq']/n)**.5,r2=1-d['sq']/den if den>0 else np.nan,pinball=d['pin']/n if prob else np.nan,coverage=d['cover']/n if prob else np.nan,interval_width=d['width']/n if prob else np.nan,peak_precision=d['tp']/max(1,d['tp']+d['fp']),peak_recall=d['tp']/max(1,d['tp']+d['fn']),peak_f1=2*d['tp']/max(1,2*d['tp']+d['fp']+d['fn']),peak_mae=d['peak_abs']/d['peak_n'] if d['peak_n'] else np.nan,peak_count=int(d['peak_n']))

@torch.no_grad()
def evaluate(name,model,utility,seed,ds,cfg,device,adj,meta,scenario,rate,budget,policy,costmode,calibration=None):
    if model is not None:model.eval()
    if utility is not None:utility.eval()
    n=len(meta['stations']);h=len(cfg['horizons']);metrics=Metrics(h,n,cfg['peak']);ma=meta['mean'][0];sd=meta['std'][0];cost=costs(n,device,costmode);a=torch.as_tensor(adj,device=device);spent=0;count=0;samples=0;missing0=0;missing1=0;totalmask=0;daily={};traces=[];residuals=[];latency=0.;prob=model is not None
    key=dict(model=name,seed=seed,scenario=scenario,rate=rate,budget=budget,policy=policy,cost_mode=costmode,calibration='split' if calibration is not None else 'raw')
    for j,b in enumerate(loader(ds,cfg)):
        x,o,cal,y,v,e=move(b,device);g=gen(device,44123+j);m,r,c=outage(o,scenario,rate,g);missing0+=int((~m).sum());totalmask+=m.numel()
        if device.type=='cuda':torch.cuda.synchronize()
        t0=time.perf_counter()
        if budget and policy!='none':m,p,k=acquire(model,utility,x,o,cal,m,r,c,budget,policy,gen(device,9123+j),cost,a,y,v);spent+=float(p.sum());count+=float(k.sum())
        if model is None:
            mid=persistence(x,m,ma,sd,h);q=mid[...,None].expand(-1,-1,-1,3)
        else:q=model(x,m,cal)
        if device.type=='cuda':torch.cuda.synchronize()
        latency+=time.perf_counter()-t0;missing1+=int((~m).sum());samples+=len(x)
        q=np.maximum(0,q.cpu().numpy()*sd+ma);yn=y.cpu().numpy()*sd+ma;vn=v.cpu().numpy();ends=e.cpu().numpy()
        if calibration is not None:q[...,0]=np.maximum(0,q[...,0]-calibration[None,:,None]);q[...,2]+=calibration[None,:,None]
        metrics.add(q,yn,vn,prob);abs_err=np.abs(q[...,1]-yn)*vn
        for day in np.unique(ends//24):
            sel=ends//24==day; old=daily.get(int(day),[0.,0]);old[0]+=float(abs_err[sel].sum());old[1]+=int(vn[sel].sum());daily[int(day)]=old
        if name=='AeroSense-X' and scenario=='station' and rate==.3 and budget==2 and policy=='utility' and costmode=='unit':
            for i in range(len(ends)):
                if vn[i,0,0]:traces.append(dict(hour=int(ends[i]+cfg['horizons'][0]),actual=float(yn[i,0,0]),prediction=float(q[i,0,0,1]),lower=float(q[i,0,0,0]),upper=float(q[i,0,0,2])))
        if scenario=='calibration': raise AssertionError('unused')
    common=dict(**key,mean_cost=spent/max(1,samples),mean_acquired=count/max(1,samples),missing_before=missing0/max(1,totalmask),missing_after=missing1/max(1,totalmask),ms_per_window=latency*1000/max(1,samples),windows=samples,parameters=sum(p.numel() for p in model.parameters() if p.requires_grad) if model is not None else 0,utility_parameters=sum(p.numel() for p in utility.parameters()) if utility is not None and policy.startswith('utility') else 0)
    rows=[dict(**common,horizon='all',station='all',**metrics.row(np.s_[:,:],prob))]
    rows += [dict(**common,horizon=hh,station='all',**metrics.row(np.s_[i,:],prob)) for i,hh in enumerate(cfg['horizons'])]
    rows += [dict(**common,horizon='all',station=station,**metrics.row(np.s_[:,i],prob)) for i,station in enumerate(meta['stations'])]
    return rows,[dict(**key,day=d,abs_sum=s[0],n=s[1]) for d,s in daily.items()],[dict(**key,**t) for t in traces]

@torch.no_grad()
def calibrate(model,util,ds,cfg,device,adj,meta):
    # Validation-only split conformal residuals; dependence/shift precludes a coverage guarantee.
    model.eval(); scores=[[] for _ in cfg['horizons']];a=torch.as_tensor(adj,device=device);sd=meta['std'][0];ma=meta['mean'][0]
    for j,b in enumerate(loader(ds,cfg)):
        x,o,cal,y,v,e=move(b,device);m,r,c=outage(o,'station',.3,gen(device,66123+j));m,_,_=acquire(model,util,x,o,cal,m,r,c,2,'utility',gen(device,8123+j),costs(x.shape[2],device),a);q=(model(x,m,cal)*sd+ma).clamp_min(0);y=y*sd+ma;score=torch.maximum(q[...,0]-y,y-q[...,2]).clamp_min(0)
        for i in range(len(scores)):scores[i].extend(score[:,i,:][v[:,i,:]].cpu().tolist())
    result=[]
    for s in scores:
        if not s:raise ValueError('Calibration partition lacks observations')
        rank=min(len(s),int(np.ceil((len(s)+1)*.8)));result.append(float(np.sort(s)[rank-1]))
    return np.array(result,dtype='float32')
