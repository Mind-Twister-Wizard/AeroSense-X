"""Resumable, checkpoint-reusing research runner. No evaluation-driven model selection."""
import argparse,copy,hashlib,json,os,sys,traceback
from pathlib import Path
import numpy as np,pandas as pd,torch
from aerosense.data import load,Windows,COLS
from aerosense.engine import fit_model,fit_utility
from aerosense.model import UtilityNet
from aerosense.v11_engine import *
from aerosense.v11_external import download,from_frame,CITIES
from aerosense.v11_report import summarize
ROOT=Path(__file__).resolve().parent
class Tee:
    def __init__(self,stream,file):self.stream=stream;self.file=file
    def write(self,s):self.stream.write(s);self.file.write(s);self.file.flush();return len(s)
    def flush(self):self.stream.flush();self.file.flush()


def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=['final','smoke'],default='final');p.add_argument('--output',type=Path);p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--local-data');p.add_argument('--external-data');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--report-only',action='store_true');args=p.parse_args();smoke=args.profile=='smoke';out=(args.output or ROOT/'outputs'/('v11_smoke' if smoke else 'v11_final')).resolve();out.mkdir(parents=True,exist_ok=True)
    log=(out/'execution.log').open('a',encoding='utf-8');sys.stdout=Tee(sys.stdout,log);sys.stderr=Tee(sys.stderr,log)
    if args.report_only:summarize(out,smoke,(out/'COMPLETE.json').exists());return
    torch.set_num_threads(min(4,os.cpu_count() or 1));torch.backends.cudnn.benchmark=False
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    device=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu');ref=json.loads((ROOT/'reference/manifest.json').read_text());cfg=dict(ref['config']);cfg.update(seq_epochs=15,utility_train_limit=4096,utility_val_limit=1024,secondary_limit=1800,oracle_limit=256,external_limit=1500,random_repeats=5,matched_repeats=3)
    if smoke:cfg.update(hidden=12,batch=8,epochs=1,utility_epochs=1,patience=1,seeds=[17],seq_epochs=2,utility_train_limit=48,utility_val_limit=24,secondary_limit=12,oracle_limit=8,external_limit=12,random_repeats=2,matched_repeats=2)
    print('AeroSense-X v1.1 |',args.profile,device,'|',torch.__version__,flush=True)
    local=args.local_data; sibling=ROOT.parent/'AeroSense-X'/'data'/'raw'
    if not smoke and not local and not list((args.data_root/'raw').glob('*.csv')) and list(sibling.glob('*.csv')):
        local=str(sibling);print('Reusing original local data:',local,flush=True)
    z,o,cal,dates,(a,b),adj,meta=load(args.data_root,smoke,local);mid=(a+b)//2
    if not smoke:
        for key in ['raw_sha256','stations','features','hours','train_end_exclusive','val_end_exclusive']:
            if meta[key]!=ref[key]:raise RuntimeError(f'Checkpoint compatibility failed: {key} differs from reference. Restore exact original dataset.')
        for key in ['mean','std']:
            if not np.allclose(meta[key],ref[key],rtol=2e-5,atol=2e-5):raise RuntimeError('Checkpoint normalization mismatch: '+key)
        oldadj=pd.read_csv(ROOT/'reference/train_correlation_graph.csv',index_col=0).to_numpy()
        if not np.allclose(adj,oldadj,atol=2e-6):raise RuntimeError('Graph mismatch')
        raw=z*np.asarray(meta['std'],np.float32)+np.asarray(meta['mean'],np.float32);z=np.where(o,(raw-np.asarray(ref['mean'],np.float32))/np.asarray(ref['std'],np.float32),0).astype('float32');meta['mean']=ref['mean'];meta['std']=ref['std'];adj=oldadj.astype('float32')
    ckhash={f.name:sha(f) for f in sorted((ROOT/'reference/checkpoints').glob('*.pt'))} if not smoke else {}
    codehash={f.name:sha(f) for f in sorted((ROOT/'aerosense').glob('*.py'))};codehash['run_v11.py']=sha(ROOT/'run_v11.py')
    signature=hashlib.sha256(json.dumps(dict(cfg=cfg,source_hash=meta['raw_sha256'],checkpoints=ckhash,code=codehash,device=str(device),torch=torch.__version__),sort_keys=True).encode()).hexdigest();mf=out/'manifest.json'
    if mf.exists() and json.loads(mf.read_text())['signature']!=signature:raise RuntimeError('Cached run signature mismatch; choose a new --output directory (original outputs preserved).')
    def windows(lo,hi,stride=1,limit=0):return Windows(z,o,cal,lo,hi,24,cfg['horizons'],stride,limit)
    train=windows(0,a,2,96 if smoke else 0);val=windows(a,mid,1,32 if smoke else 0);calib=windows(mid,b,1,24 if smoke else 0);utrain=windows(0,a,2,cfg['utility_train_limit']);uval=windows(a,mid,1,cfg['utility_val_limit']);test=windows(b,len(z),1,16 if smoke else 0);secondary=windows(b,len(z),1,cfg['secondary_limit']);audit=windows(b,len(z),1,cfg['oracle_limit']);meta['partitions']={k:len(v) for k,v in [('train',train),('validation',val),('calibration',calib),('utility_train',utrain),('utility_validation',uval),('beijing_diagnostic',test),('secondary',secondary),('oracle_audit',audit)]}
    atomic_json(dict(signature=signature,config=cfg,device=str(device),torch=torch.__version__,gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,source=meta,checkpoint_sha256=ckhash,code_sha256=codehash,protocol='Beijing v1 test previously inspected; external cities are untouched geographically independent zero-shot confirmation; no external adaptation; fixed policy, no automatic winner selection.'),mf)
    ck=out/'checkpoints';ck.mkdir(exist_ok=True);hist=[];saved={};caloffs={};baseline_hist=[]
    for seed in cfg['seeds']:
        print(f'STAGE 1/3: seed {seed}, frozen forecasting model and offline policy training',flush=True)
        if smoke:
            model,h=fit_model('AeroSense-X','dynamic',True,1,seed,train,val,adj,meta,cfg,device,ck);old,_=fit_utility(model,seed,train,val,cfg,device,ck)
        else:
            model=restore(ROOT/f'reference/checkpoints/AeroSense-X_{seed}.pt',make_model(adj,cfg,device),device);old=restore(ROOT/f'reference/checkpoints/utility_{seed}.pt',UtilityNet(cfg['hidden']),device)
            if not np.allclose(model.adj.cpu().numpy(),adj,atol=2e-6):raise RuntimeError('Stored graph incompatible')
        model.eval();model.requires_grad_(False);old.eval();old.requires_grad_(False)
        tr=collect(model,utrain,cfg,device,meta,seed+300,ck/f'targets_train_{seed}.pt');va=collect(model,uval,cfg,device,meta,seed+9000,ck/f'targets_val_{seed}.pt')
        nets={}
        for variant in ['full','no_rank','no_context','no_sequential','peak_long']:
            nets[variant],h=fit_seq(tr,va,cfg,device,seed,variant,ck/f'{variant}_{seed}.pt');hist.extend(h)
        del tr,va
        cp=ck/f'calibration_{seed}.json'
        if not cp.exists():atomic_json(calibration(model,nets['full'],old,calib,cfg,device,meta),cp)
        caloffs[seed]=json.loads(cp.read_text());diff,h=fit_model('DiffusionGRU-custom','diffusion',True,0,seed,train,val,adj,meta,cfg,device,ck);baseline_hist.extend(h);diff.eval()
        st,h=fit_model('STGCN-adapted','stgcn',True,0,seed,train,val,adj,meta,cfg,device,ck);baseline_hist.extend(h);st.eval()
        saved[seed]=(model.cpu(),old.cpu(),{k:v.cpu() for k,v in nets.items()},diff.cpu(),st.cpu());csv(pd.DataFrame(hist),out/'utility_training.csv');csv(pd.DataFrame(baseline_hist),out/'new_baseline_training.csv')
    atomic_json({'frozen':True,'seed_checkpoints':{str(seed):{name:sha(ck/f'{name}_{seed}.pt') for name in ['full','no_rank','no_context','no_sequential','peak_long','DiffusionGRU-custom','STGCN-adapted']} for seed in cfg['seeds']},'calibration':caloffs,'selection':'Fixed full model with ranking and context; stopping at predicted gain > 0; epoch chosen by original validation objective only; no test tuning.'},out/'policy_lock.json')
    randoms=[f'random:{k}' for k in range(cfg['random_repeats'])];matches=[f'random_matched:{k}' for k in range(cfg['matched_repeats'])];allpol=['none','centrality','uncertainty','v1_utility','v1_stop','full','no_rank','no_context','no_sequential','peak_long','sequential_stop']+randoms
    def do(seed,model,old,nets,dataset,ds,case,pol,metadata,exact=False,offset=None,prefix=''):
        key=hashlib.sha256(repr((dataset,seed,case,pol,exact,prefix)).encode()).hexdigest()[:20];evaluate_case(model,nets,old,ds,cfg,device,metadata,seed,dataset,case,pol,out/'cases'/key,offset,exact,prefix)
    for seed,(model,old,nets,diff,st) in saved.items():
        print(f'STAGE 2/3: seed {seed}, Beijing retrospective diagnostic',flush=True);model.to(device);old.to(device);diff.to(device);st.to(device);[v.to(device) for v in nets.values()]
        for s,r in [('station',.3),('random',.3),('block',.3),('mixed',.5)]:
            ds=test if s=='station' else secondary;do(seed,model,old,nets,'Beijing_diagnostic',ds,(s,r,2,'unit'),allpol+matches,meta,offset=caloffs[seed] if s=='station' else None)
            do(seed,diff,old,nets,'Beijing_diagnostic',ds,(s,r,2,'unit'),['none','centrality'],meta,prefix='diffusion_')
            do(seed,st,old,nets,'Beijing_diagnostic',ds,(s,r,2,'unit'),['none','centrality'],meta,prefix='stgcn_')
        for rate in [.15,.3,.5,.7]:
            ds=test if rate==.3 else secondary
            for budget in [0,1,2,4]:
                if rate==.3 and budget==2:continue
                do(seed,model,old,nets,'Beijing_diagnostic',ds,('station',rate,budget,'unit'),['none'] if budget==0 else ['full','sequential_stop']+randoms,meta)
        do(seed,model,old,nets,'Beijing_diagnostic',secondary,('station',.5,3,'heterogeneous'),allpol,meta)
        do(seed,model,old,nets,'Beijing_diagnostic',audit,('station',.3,2,'unit'),allpol+matches+['exact_oracle'],meta,True)
        model.cpu();old.cpu();diff.cpu();st.cpu();[v.cpu() for v in nets.values()]
    summarize(out,smoke,False)
    print('STAGE 3/3: external geographically independent zero-shot validation',flush=True)
    if smoke:
        cities=['SyntheticExternal'];extdata={};rng=np.random.default_rng(101);ts=pd.date_range('2014-01-01',periods=160,freq='h');df=pd.DataFrame(dict(year=ts.year,month=ts.month,day=ts.day,hour=ts.hour,PM_A=rng.uniform(10,150,len(ts)),PM_B=rng.uniform(10,150,len(ts)),PM_C=rng.uniform(10,150,len(ts)),TEMP=13,PRES=1010,DEWP=4,precipitation=0,cbwd='NW'));extdata[cities[0]]=df
    else:
        raw=download(args.data_root/'external394',args.external_data);cities=CITIES;extdata={c:pd.read_csv(raw/(c+'.csv')) for c in cities}
        ext_hash={c:sha(raw/(c+'.csv')) for c in cities};ep=out/'external_hashes.json'
        if ep.exists() and json.loads(ep.read_text())!=ext_hash:raise RuntimeError('External data changed; use fresh output directory')
        atomic_json(ext_hash,ep)
    info=[]
    for city in cities:
        ez,eo,ec,ed,ea,em=from_frame(extdata[city],city,meta);em.update(mean=meta['mean'],std=meta['std']);ds=Windows(ez,eo,ec,0,len(ez),24,cfg['horizons'],1,cfg['external_limit']);em['test_windows']=len(ds);info.append(em)
        for seed,(m,old,nets,diff,st) in saved.items():
            model=copy.deepcopy(m).to(device);model.adj=torch.tensor(ea,device=device);old.to(device);[v.to(device) for v in nets.values()]
            for s,r,bud in [('station',.67,1),('random',.3,1),('block',.3,1)]:
                do(seed,model,old,nets,'external_'+city,ds,(s,r,bud,'unit'),['none','centrality','uncertainty','v1_utility','full','peak_long','sequential_stop']+randoms+matches,em)
            del model;old.cpu();[v.cpu() for v in nets.values()]
    atomic_json(info,out/'external_manifest.json');summarize(out,smoke,True);atomic_json({'complete':True,'profile':args.profile,'signature':signature},out/'COMPLETE.json');print('COMPLETE:',out/'report.html',flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();sys.exit(1)
