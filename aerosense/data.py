from pathlib import Path
import io, zipfile, hashlib, json, shutil
import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import Dataset
URLS=[
'https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip',
'https://archive.ics.uci.edu/ml/machine-learning-databases/00501/PRSA2017_Data_20130301-20170228.zip',
'https://www.kaggle.com/api/v1/datasets/download/sid321axn/beijing-multisite-airquality-data-set']
COLS=['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM','wind_sin','wind_cos']
DIRS='N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split()
def csv_members(blob, depth=0):
    if depth>3: return []
    result=[]
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for n in z.namelist():
            if n.lower().endswith('.zip'): result+=csv_members(z.read(n),depth+1)
            elif n.lower().endswith('.csv'):
                b=z.read(n)
                if b'PM2.5' in b[:2000] and b'station' in b[:2000]: result.append((Path(n).name,b))
    return result

def acquire(root, local=None):
    root=Path(root); raw=root/'raw'; raw.mkdir(parents=True,exist_ok=True)
    if local:
        p=Path(local)
        files=list(p.rglob('*.csv')) if p.is_dir() else [p]
        if p.is_file() and p.suffix.lower()=='.zip': files=[]; members=csv_members(p.read_bytes())
        else:
            members=[]
            for f in files:
                blob=f.read_bytes()
                if b'PM2.5' in blob[:2000] and b'station' in blob[:2000]: members.append((f.name,blob))
        if not members: raise ValueError('Local input does not contain compatible station CSVs')
        for n,b in members: (raw/n).write_bytes(b)
        source=str(p.resolve())
    elif list(raw.glob('*.csv')): return raw
    else:
        errors=[]
        for url in dict.fromkeys(URLS):
            try:
                r=requests.get(url,timeout=(15,100)); r.raise_for_status(); members=csv_members(r.content)
                if not members: raise ValueError('No station CSVs in archive')
                for n,b in members: (raw/n).write_bytes(b)
                source=url; break
            except Exception as e: errors.append(f'{url}: {e}')
        else: raise RuntimeError('Download failed. Download Kaggle/UCI ZIP manually and use --local-data PATH.\n'+'\n'.join(errors))
    (root/'source.json').write_text(json.dumps({'source':source},indent=2))
    return raw

def load(root, smoke=False, local=None):
    if smoke:
        rng=np.random.default_rng(71); t=900;n=5;f=len(COLS); time=pd.date_range('2015-01-01',periods=t,freq='h'); stations=[f'Synthetic-{i}' for i in range(n)]
        common=75+40*np.sin(np.arange(t)/21)+15*np.cos(np.arange(t)/7)
        a=rng.normal(size=(t,n,f)).astype('float32')
        a[:,:,0]=np.maximum(0,common[:,None]+np.arange(n)*5+rng.normal(0,9,(t,n)))
        a[:,:,1]=a[:,:,0]*1.3+rng.normal(0,8,(t,n)); a[rng.random(a.shape)<.025]=np.nan
        provenance={'source':'SYNTHETIC ONLY','raw_sha256':{}}
    else:
        raw=acquire(root,local); frames=[]; hashes={}
        for p in sorted(raw.glob('*.csv')):
            df=pd.read_csv(p); required={'station','year','month','day','hour','wd',*COLS[:-2]}
            if not required.issubset(df.columns): continue
            hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
            df['time']=pd.to_datetime(df[['year','month','day','hour']]); angle=df.wd.map({x:i*np.pi/8 for i,x in enumerate(DIRS)})
            df['wind_sin']=np.sin(angle);df['wind_cos']=np.cos(angle)
            frames.append(df[['time','station']+COLS])
        if not frames: raise ValueError('No compatible station CSVs')
        df=pd.concat(frames,ignore_index=True); df[COLS]=df[COLS].apply(pd.to_numeric,errors='coerce');df=df.replace([np.inf,-np.inf],np.nan)
        if df.duplicated(['time','station']).any(): raise ValueError('Duplicate station/time rows. Clean data/raw or supply one dataset version.')
        stations=sorted(df.station.unique()); time=pd.date_range(df.time.min(),df.time.max(),freq='h')
        if len(stations)!=12 or len(time)!=35064: raise ValueError(f'Expected 12 stations and 35064 hours; got {len(stations)}, {len(time)}. Check source.')
        idx=pd.MultiIndex.from_product([time,stations],names=['time','station']);a=df.set_index(['time','station']).reindex(idx)[COLS].to_numpy(dtype='float32').reshape(len(time),len(stations),len(COLS))
        a[:,:,0]=np.where(a[:,:,0]>=0,a[:,:,0],np.nan)
        provenance=json.loads((Path(root)/'source.json').read_text()) if (Path(root)/'source.json').exists() else {'source':'local cache'};provenance['raw_sha256']=hashes
    t=len(a); cut1=int(.65*t);cut2=int(.8*t); train=a[:cut1]
    mu=np.nanmean(train,axis=(0,1)); sd=np.nanstd(train,axis=(0,1));sd=np.where(sd>1e-6,sd,1)
    if not np.isfinite(mu).all() or not np.isfinite(sd).all(): raise ValueError('Training feature entirely missing')
    corr=pd.DataFrame(train[:,:,0]).corr(min_periods=10).fillna(0).to_numpy(); adj=np.maximum(corr,0).astype('float32'); np.fill_diagonal(adj,1)
    obs=np.isfinite(a); z=np.where(obs,(a-mu)/sd,0).astype('float32');
    cal=np.stack([np.sin(2*np.pi*time.hour/24),np.cos(2*np.pi*time.hour/24),np.sin(2*np.pi*time.dayofyear/365.25),np.cos(2*np.pi*time.dayofyear/365.25)],-1).astype('float32')
    meta={'stations':stations,'features':COLS,'hours':t,'start':str(time[0]),'end':str(time[-1]),'train_end_exclusive':str(time[cut1]),'val_end_exclusive':str(time[cut2]),'mean':mu.tolist(),'std':sd.tolist(),'missing_fraction':float(1-obs.mean()),'pm25_missing_fraction':float(1-obs[:,:,0].mean()),**provenance}
    return z,obs,cal,time,(cut1,cut2),adj,meta

class Windows(Dataset):
    def __init__(self,z,obs,cal,start,end,lookback,horizons,stride=1,limit=0):
        self.z=z;self.obs=obs;self.cal=cal;self.lookback=lookback;self.h=np.array(horizons)
        self.ends=np.arange(start+lookback-1,end-max(horizons),stride)
        self.ends=self.ends[np.array([obs[e+self.h,:,0].any() for e in self.ends])]
        if limit and len(self.ends)>limit: self.ends=self.ends[np.linspace(0,len(self.ends)-1,limit,dtype=int)]
        if len(self.ends)==0: raise ValueError('Empty partition')
    def __len__(self): return len(self.ends)
    def __getitem__(self,i):
        e=self.ends[i];s=e-self.lookback+1; future=e+self.h
        return (torch.from_numpy(self.z[s:e+1]),torch.from_numpy(self.obs[s:e+1]),torch.from_numpy(self.cal[s:e+1]),torch.from_numpy(self.z[future,:,0]),torch.from_numpy(self.obs[future,:,0]),int(e))
