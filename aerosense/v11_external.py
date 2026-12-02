"""UCI 394, non-Beijing cities. Fixed, label-free uniform graph; Beijing scaling.
Do not equate accumulated wind speed (Iws) with instantaneous WSPM.
"""
from pathlib import Path
import io,zipfile,hashlib,json,tempfile,subprocess,shutil
import numpy as np,pandas as pd,requests
from .data import COLS,DIRS,Windows
URLS=['https://www.kaggle.com/api/v1/datasets/download/uciml/pm25-data-for-five-chinese-cities','https://archive.ics.uci.edu/static/public/394/pm2+5+data+of+five+chinese+cities.zip','https://archive.ics.uci.edu/ml/machine-learning-databases/00394/FiveCitiePMData.rar']
CITIES=['Chengdu','Guangzhou','Shanghai','Shenyang']
def rar_members(blob):
    # Windows 11 tar is libarchive-based. Read members to stdout only; no path extraction.
    out={}
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'source.rar';path.write_bytes(blob)
        tar=shutil.which('bsdtar') or shutil.which('tar')
        if not tar:raise RuntimeError('RAR archive needs libarchive-based tar; use Kaggle ZIP or extracted CSV directory')
        listing=subprocess.check_output([tar,'-tf',str(path)],timeout=60).decode('utf-8',errors='replace').splitlines()
        for n in listing:
            for c in CITIES:
                if Path(n.replace('\\','/')).name.lower().startswith(c.lower()) and n.lower().endswith('.csv'):
                    out[c]=subprocess.check_output([tar,'-xOf',str(path),'--',n],timeout=60)
    return out

def members(blob):
    if blob.startswith(b'Rar!'):return rar_members(blob)
    out={}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for n in z.namelist():
            if n.lower().endswith(('.zip','.rar')):out.update(members(z.read(n)))
            elif n.lower().endswith('.csv'):
                for city in CITIES:
                    if Path(n).name.lower().startswith(city.lower()):out[city]=z.read(n)
    return out

def download(root,local=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if local:
        p=Path(local)
        if p.is_dir(): data={c:next(p.rglob(c+'*.csv')).read_bytes() for c in CITIES}
        else:data=members(p.read_bytes())
        src=str(p)
    elif all((root/(c+'.csv')).exists() for c in CITIES):return root
    else:
        errs=[]
        for url in URLS:
            try:
                resp=requests.get(url,timeout=(15,120));resp.raise_for_status();data=members(resp.content)
                if not all(c in data for c in CITIES):raise ValueError('missing cities')
                src=url;break
            except Exception as e:errs.append(str(e))
        else:raise RuntimeError('External dataset download failed; supply --external-data ZIP or directory. '+str(errs))
    if not all(c in data for c in CITIES):raise ValueError('External dataset requires all four non-Beijing cities')
    for c in CITIES:(root/(c+'.csv')).write_bytes(data[c])
    (root/'source.json').write_text(json.dumps({'source':src,'hashes':{c:hashlib.sha256(data[c]).hexdigest() for c in CITIES}},indent=2))
    return root

def from_frame(df,city,meta):
    df=df.copy();df.columns=df.columns.str.strip();df['time']=pd.to_datetime(df[['year','month','day','hour']]);df=df.set_index('time').sort_index()
    if df.index.has_duplicates:raise ValueError('duplicate external hours')
    # Fixed period, defined before looking at performance. Excludes sparse early years.
    dates=pd.date_range('2014-01-01','2015-12-31 23:00',freq='h');df=df.reindex(dates)
    stations=sorted(c for c in df.columns if c.startswith('PM_'))
    if len(stations)<2:raise ValueError(f'{city}: fewer than two PM channels')
    a=np.full((len(dates),len(stations),len(COLS)),np.nan,np.float32)
    for j,s in enumerate(stations):
        pm=pd.to_numeric(df[s],errors='coerce').to_numpy();a[:,j,0]=np.where(pm>=0,pm,np.nan)
    for orig,feature in [('TEMP','TEMP'),('PRES','PRES'),('DEWP','DEWP'),('precipitation','RAIN')]:
        if orig in df:a[:,:,COLS.index(feature)]=pd.to_numeric(df[orig],errors='coerce').to_numpy()[:,None]
    if 'cbwd' in df:
        angle=df.cbwd.map({d:i*np.pi/8 for i,d in enumerate(DIRS)}).to_numpy();a[:,:,11]=np.sin(angle)[:,None];a[:,:,12]=np.cos(angle)[:,None]
    o=np.isfinite(a);z=np.where(o,(a-np.array(meta['mean']))/np.array(meta['std']),0).astype('float32');cal=np.stack([np.sin(2*np.pi*dates.hour/24),np.cos(2*np.pi*dates.hour/24),np.sin(2*np.pi*dates.dayofyear/365.25),np.cos(2*np.pi*dates.dayofyear/365.25)],-1).astype('float32')
    adj=np.ones((len(stations),len(stations)),np.float32) # not fit to external labels
    info=dict(city=city,stations=stations,start=str(dates[0]),end=str(dates[-1]),missing_fraction=float(1-o.mean()),pm_missing=float(1-o[:,:,0].mean()),available_features=[f for i,f in enumerate(COLS) if o[:,:,i].any()],pm_counts=o[:,:,0].sum(0).tolist(),graph='fixed complete uniform',scale='frozen Beijing training')
    return z,o,cal,dates,adj,info
