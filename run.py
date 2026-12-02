"""AeroSense-X reproducible experiment entry point."""
import argparse, json, os, sys, platform, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from aerosense.data import load,Windows
from aerosense.engine import fit_model,fit_utility,evaluate,calibrate,atomic_csv
from aerosense.report import build_report, diagrams
ROOT=Path(__file__).resolve().parent
PROFILES={
 'smoke':dict(epochs=1,utility_epochs=1,patience=1,hidden=12,batch=32,train_stride=3,eval_stride=3,train_limit=96,eval_limit=32,seeds=[17],bootstrap=50),
 'quick':dict(epochs=4,utility_epochs=3,patience=2,hidden=32,batch=96,train_stride=3,eval_stride=3,train_limit=5500,eval_limit=1000,seeds=[17],bootstrap=500),
 'journal':dict(epochs=18,utility_epochs=10,patience=5,hidden=48,batch=96,train_stride=2,eval_stride=1,train_limit=0,eval_limit=0,seeds=[17,42,73],bootstrap=2000)}
MODELS=[('GRU','gru',True,0),('TCN','tcn',True,0),('Transformer','transformer',True,0),('StaticGraph','static',True,0),('StaticGraph-Peak','static',True,1),('DynamicGraph-NoPeak','dynamic',True,0),('DynamicGraph-NoMask','dynamic',False,1),('AeroSense-X','dynamic',True,1)]
def cases(name,profile):
    settings=[]
    def add(s,r,b,p='none',c='unit',cal=False):
        k=(s,r,b,p,c,cal)
        if k not in settings:settings.append(k)
    for s,r in [('natural',0),('random',.3),('block',.3),('station',.3),('mixed',.5)]:
        add(s,r,0)
        if s!='natural':add(s,r,2,'centrality')
    if name=='AeroSense-X':
        for s,r in [('station',.3),('block',.3),('random',.3),('mixed',.5)]:
            for p in ['random','centrality','uncertainty','utility','utility_stop']:add(s,r,2,p)
        for r in [.15,.3,.5,.7]:
            for b in [0,1,2,4]:add('station',r,b,'utility' if b else 'none')
        for p in ['random','centrality','uncertainty','utility','utility_stop']:add('station',.5,3,p,'heterogeneous')
        add('station',.3,2,'utility','unit',True)
        if profile=='journal':add('station',.3,2,'oracle')
    if profile=='smoke':
        settings=[x for x in settings if (x[0]=='station' and x[1]==.3 and x[2] in [0,2]) or x[0]=='natural' or (x[0]=='mixed' and x[2]==2) or (x[0] in ['random','block'] and x[2]==0) or (name=='AeroSense-X' and x[4]=='heterogeneous')]
    return settings

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=PROFILES,default='quick');p.add_argument('--local-data');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--output',type=Path);p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--batch',type=int);p.add_argument('--report-only',action='store_true');args=p.parse_args();out=(args.output or ROOT/'outputs'/args.profile).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.report_only:build_report(out);return
    cfg={**PROFILES[args.profile], 'profile':args.profile,'lookback':24,'horizons':[1,3,6,12],'peak':75.,'lr':.001}
    if args.batch:cfg['batch']=args.batch
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable. Check NVIDIA driver/PyTorch installation.')
    device=torch.device('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu');torch.set_num_threads(min(4,os.cpu_count() or 1));torch.backends.cudnn.benchmark=False
    print(f'AeroSense-X | {args.profile} | {device} | torch {torch.__version__}',flush=True)
    z,obs,cal,dates,(a,b),adj,meta=load(args.data_root,args.profile=='smoke',args.local_data);mid=(a+b)//2;meta['calibration_start']=str(dates[mid]);meta['device']=str(device);meta['gpu']=torch.cuda.get_device_name(0) if device.type=='cuda' else None;meta['torch']=torch.__version__;meta['python']=sys.version;meta['platform']=platform.platform();meta['config']=cfg
    # Reject incompatible checkpoints rather than silently mixing runs.
    signature=hashlib.sha256(json.dumps({'config':cfg,'raw':meta['raw_sha256'],'source':meta['source'],'version':'1.0.0','device':str(device)},sort_keys=True).encode()).hexdigest();manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:raise RuntimeError('Run configuration/data/device changed. Use a fresh --output directory or restore the original configuration.')
    manifest.write_text(json.dumps({'signature':signature,**meta},indent=2));pd.DataFrame(adj,index=meta['stations'],columns=meta['stations']).to_csv(out/'train_correlation_graph.csv');pd.DataFrame({'station':meta['stations'],'pm25_missing_fraction':1-obs[:,:,0].mean(0)}).to_csv(out/'dataset_summary.csv',index=False)
    def ds(s,e,stride,limit):return Windows(z,obs,cal,s,e,cfg['lookback'],cfg['horizons'],stride,limit)
    tr=ds(0,a,cfg['train_stride'],cfg['train_limit']);va=ds(a,mid,cfg['eval_stride'],cfg['eval_limit']);ca=ds(mid,b,cfg['eval_stride'],cfg['eval_limit']);te=ds(b,len(z),cfg['eval_stride'],cfg['eval_limit']);meta['partition_windows']={'train':len(tr),'validation':len(va),'calibration':len(ca),'test':len(te)};manifest.write_text(json.dumps({'signature':signature,**meta},indent=2))
    ck=out/'checkpoints';ck.mkdir(exist_ok=True);cache=out/'evaluation_cache';cache.mkdir(exist_ok=True);all_hist=[];all_uh=[];all_rows=[];all_daily=[];all_traces=[];all_cal=[]
    def run_eval(name,model,util,seed,setting,calibration):
        s,r,budget,policy,costmode,is_cal=setting;key=hashlib.sha256(repr((name,seed,setting)).encode()).hexdigest()[:20];dest=cache/f'{key}.json'
        if dest.exists():rows,days,traces=json.loads(dest.read_text())
        else:
            print(f'  Test: {name}/{seed} {s} {r} budget={budget} {policy} {costmode} {"calibrated" if is_cal else ""}',flush=True);rows,days,traces=evaluate(name,model,util,seed,te,cfg,device,adj,meta,s,r,budget,policy,costmode,calibration if is_cal else None);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps([rows,days,traces]));os.replace(tmp,dest)
        all_rows.extend(rows);all_daily.extend(days);all_traces.extend(traces)
    for seed in cfg['seeds']:
        for setting in cases('Persistence',args.profile):run_eval('Persistence',None,None,seed,setting,None)
        for name,kind,mask,peak in MODELS:
            print(f'Training/resuming {name} seed={seed}',flush=True);model,hist=fit_model(name,kind,mask,peak,seed,tr,va,adj,meta,cfg,device,ck);all_hist.extend(hist);util=None;calibration=None
            if name=='AeroSense-X':
                util,uh=fit_utility(model,seed,tr,va,cfg,device,ck);all_uh.extend(uh);calibration=calibrate(model,util,ca,cfg,device,adj,meta);all_cal.extend(dict(seed=seed,horizon=h,expansion=float(c)) for h,c in zip(cfg['horizons'],calibration))
            for setting in cases(name,args.profile):run_eval(name,model,util,seed,setting,calibration)
            del model,util
            if device.type=='cuda':torch.cuda.empty_cache()
            atomic_csv(pd.DataFrame(all_rows),out/'metrics.csv');atomic_csv(pd.DataFrame(all_hist),out/'training_history.csv')
    for rows,file in [(all_rows,'metrics.csv'),(all_daily,'daily_errors.csv'),(all_traces,'example_predictions.csv'),(all_hist,'training_history.csv'),(all_uh,'utility_history.csv'),(all_cal,'calibration.csv')]:atomic_csv(pd.DataFrame(rows),out/file)
    diagrams(out/'figures');build_report(out);print('COMPLETE:',out/'report.html',flush=True)
if __name__=='__main__': main()
