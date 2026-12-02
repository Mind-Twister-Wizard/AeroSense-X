from pathlib import Path
import numpy as np,pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,html
from .v11_engine import csv,atomic_json

def bootstrap(tr,rep=2000):
    result=[];rng=np.random.default_rng(719)
    # Average random streams within seed/day, then pool sums/counts across seeds.
    tr=tr.copy();tr['family']=tr.policy.str.split(':').str[0];tr['day']=tr.hour//24
    keys=['dataset','scenario','rate','budget','cost_mode','oracle_sample']
    for group,g in tr.groupby(keys):
        if group[-1]:continue # exact-oracle audit subset is sparse; report descriptive regret only
        day=g.groupby(['seed','family','policy','day'])[['abs_sum','n']].sum().groupby(level=[0,1,3]).mean().groupby(level=[1,2]).sum()
        if 'full' not in day.index.get_level_values(0):continue
        for src,cmp in [('full',c) for c in ['random','centrality','uncertainty','v1_utility','sequential_stop','no_rank','no_context','no_sequential','peak_long']]+[('sequential_stop','random_matched'),('sequential_stop','v1_stop')]:
            if src not in day.index.get_level_values(0) or cmp not in day.index.get_level_values(0):continue
            ref=day.loc[src];other=day.loc[cmp];a=ref.join(other,lsuffix='_a',rsuffix='_b',how='inner').sort_index();L=len(a)
            if L<7:continue
            # Daily block bootstrap, 7 successive observed days; only contiguous blocks.
            dates=a.index.to_numpy();starts=np.array([i for i in range(L-6) if dates[i+6]-dates[i]==6])
            if not len(starts):continue
            arr=a[['abs_sum_a','n_a','abs_sum_b','n_b']].to_numpy();draw=starts[rng.integers(len(starts),size=(rep,int(np.ceil(L/7))))];ix=(draw[...,None]+np.arange(7)).reshape(rep,-1)[:,:L];sums=arr[ix].sum(1);d=sums[:,0]/sums[:,1]-sums[:,2]/sums[:,3];total=arr.sum(0)
            result.append(dict(zip(keys,group),comparison=src+' - '+cmp,delta_mae=total[0]/total[1]-total[2]/total[3],ci_low=np.quantile(d,.025),ci_high=np.quantile(d,.975),days=L,blocks=7,repetitions=rep))
    return pd.DataFrame(result,columns=keys+['comparison','delta_mae','ci_low','ci_high','days','blocks','repetitions'])

def summarize(out,smoke=False,complete=False):
    out=Path(out); tables=out/'tables';figures=out/'figures';tables.mkdir(exist_ok=True);figures.mkdir(exist_ok=True)
    cases=[p.parent for p in (out/'cases').rglob('done.json')];cases.sort()
    if not cases:return
    metrics=pd.concat([pd.read_csv(p/'metrics.csv') for p in cases],ignore_index=True)
    daily=[];violations=0;negative=0;records=0
    for p in cases:
        t=pd.read_csv(p/'traces.csv.gz',usecols=['policy','hour','n','abs_sum','cost','regret','dataset','seed','scenario','rate','budget','cost_mode','oracle_sample']);records+=len(t);violations+=int((t.cost>t.budget+1e-5).sum());negative+=int((t.regret<-.001).sum());t['hour']=(t.hour//24)*24
        daily.append(t.groupby(['policy','hour','dataset','seed','scenario','rate','budget','cost_mode','oracle_sample'],as_index=False)[['abs_sum','n']].sum())
    tr=pd.concat(daily,ignore_index=True);rankframes=[pd.read_csv(p/'ranking.csv') for p in cases];rankframes=[r for r in rankframes if not r.empty];ranking=pd.concat(rankframes,ignore_index=True) if rankframes else pd.DataFrame(columns=['dataset','seed','variant']);csv(metrics,out/'metrics.csv');csv(ranking,out/'ranking.csv')
    a=metrics[(metrics.horizon.astype(str)=='all')&(metrics.station=='all')].copy();a['family']=a.policy.str.split(':').str[0];keys=['dataset','scenario','rate','budget','cost_mode','oracle_sample','family'];nums=['mae','rmse','r2','mean_cost','mean_acquired','peak_f1','peak_recall','peak_mae','coverage','interval_width','pinball','mean_gain','mean_regret','ms_per_window','forecast_parameters','utility_parameters'];seed=a.groupby(keys+['seed'])[nums].mean().reset_index();agg=seed.groupby(keys)[nums].agg(['mean','std']).reset_index();agg.columns=['_'.join(str(v) for v in c if v!='') for c in agg.columns];csv(seed,tables/'01_seed_level.csv');csv(agg,tables/'02_aggregate.csv')
    pri=agg[(agg.dataset=='Beijing_diagnostic')&(agg.scenario=='station')&(agg.rate==.3)&(agg.budget==2)&(agg.cost_mode=='unit')&(~agg.oracle_sample)].sort_values('mae_mean');csv(pri,tables/'03_primary.csv');csv(agg[agg.dataset.str.startswith('external_')],tables/'04_external.csv');csv(agg[agg.oracle_sample],tables/'05_exact_regret.csv');boot=bootstrap(tr,50 if smoke else 2000);csv(boot,tables/'06_paired_bootstrap.csv')
    if not ranking.empty:
        rs=ranking.groupby(['dataset','seed','variant']).agg(spearman=('spearman','mean'),top1=('top1','mean'),pair_correct=('pair_correct','sum'),pairs=('pairs','sum'),top1_regret=('top1_regret','mean'),utility_mae=('utility_mae','mean')).reset_index();rs['pairwise_accuracy']=rs.pair_correct/rs.pairs.replace(0,np.nan);csv(rs,tables/'07_ranking.csv')
    else:rs=pd.DataFrame()
    # Pareto comparison on matched dataset/scenario/severity/cost and budget; pool budgets only for station sweep.
    pareto=[]
    for k,g in agg[~agg.oracle_sample & ~agg.family.str.endswith('calibrated')].groupby(['dataset','scenario','rate','cost_mode']):
        c=g.mean_cost_mean.to_numpy();m=g.mae_mean.to_numpy();keep=[not np.any((c<=c[i]+1e-9)&(m<=m[i]+1e-9)&((c<c[i]-1e-9)|(m<m[i]-1e-9))) for i in range(len(g))];gg=g.copy();gg['pareto_nondominated']=keep;pareto.append(gg)
    pp=pd.concat(pareto,ignore_index=True);csv(pp,tables/'08_pareto.csv');csv(metrics[(metrics.station=='all')&(metrics.horizon.astype(str)!='all')],tables/'09_horizons.csv')
    # Audited per-decision evidence; each case retains detailed compressed traces.
    audit={'completed_cases':len(cases),'policy_window_records':records,'budget_violations':violations,'negative_regret_beyond_tolerance':negative,'profile':'synthetic only' if smoke else 'real','complete':complete};atomic_json(audit,out/'audit.json')
    # Seasonal analysis of Beijing diagnostic (dates from original manifest).
    tr['family']=tr.policy.str.split(':').str[0];t=tr[(tr.dataset=='Beijing_diagnostic')&(tr.scenario=='station')&(tr.rate==.3)&(tr.budget==2)&(tr.cost_mode=='unit')&(~tr.oracle_sample)].copy();t['month']=(pd.Timestamp('2013-03-01')+pd.to_timedelta(t.hour,unit='h')).dt.strftime('%Y-%m');monthly=t.groupby(['seed','policy','family','month'])[['abs_sum','n']].sum();monthly['mae']=monthly.abs_sum/monthly.n;csv(monthly.reset_index(),tables/'10_seasonal.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    def save(name):
        plt.tight_layout();
        for ext in ['png','pdf','svg']:plt.savefig(figures/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close()
    if not pri.empty:
        p=pri[~pri.family.str.endswith('calibrated')];plt.figure(figsize=(8,5));plt.barh(p.family,p.mae_mean,xerr=p.mae_std.fillna(0));plt.gca().invert_yaxis();plt.xlabel('MAE (µg/m³)');plt.title('Beijing diagnostic: paired policies');save('01_policy_comparison')
        plt.figure(figsize=(7,5));s=pp[(pp.dataset=='Beijing_diagnostic')&(pp.scenario=='station')&(pp.rate==.3)&(pp.cost_mode=='unit')];plt.scatter(s.mean_cost_mean,s.mae_mean,alpha=.6);front=s[s.pareto_nondominated].sort_values('mean_cost_mean');plt.plot(front.mean_cost_mean,front.mae_mean,'o-');plt.xlabel('Mean simulated cost');plt.ylabel('MAE (µg/m³)');plt.title('Empirical Pareto front');save('02_pareto')
    rg=agg[(agg.oracle_sample)&(agg.dataset=='Beijing_diagnostic')];
    if not rg.empty:
        plt.figure(figsize=(8,5));rg=rg.sort_values('mean_regret_mean');plt.barh(rg.family,rg.mean_regret_mean);plt.xlabel('Mean per-window regret (µg/m³)');plt.title('Exhaustive hindsight audit');save('03_exact_regret')
    if not rs.empty:
        plt.figure(figsize=(7,4));rs.groupby('variant').pairwise_accuracy.mean().plot.bar();plt.ylabel('Pairwise ranking accuracy');plt.ylim(0,1);save('04_ranking')
    ext=agg[agg.dataset.str.startswith('external_') & ~agg.oracle_sample & agg.family.isin(['full','random','sequential_stop','none'])];
    if not ext.empty:
        plt.figure(figsize=(9,5));ext.groupby(['dataset','family']).mae_mean.mean().unstack().plot.bar(ax=plt.gca());plt.ylabel('MAE (µg/m³)');plt.title('External zero-shot: descriptive average across scenarios');save('05_external')
    if not monthly.empty:
        plt.figure(figsize=(8,4));monthly.reset_index().query("family in ['full','random','sequential_stop']").groupby(['month','family']).mae.mean().unstack().plot(ax=plt.gca(),marker='o');plt.ylabel('MAE (µg/m³)');save('06_seasonal')
    h=metrics[(metrics.dataset=='Beijing_diagnostic')&(metrics.scenario=='station')&(metrics.rate==.3)&(metrics.budget==2)&(metrics.cost_mode=='unit')&(~metrics.oracle_sample)&(metrics.station=='all')&metrics.horizon.astype(str).isin(['1','3','6','12'])&metrics.policy.isin(['full','sequential_stop','sequential_stop_calibrated'])].copy()
    if not h.empty:
        h['horizon']=h.horizon.astype(int);plt.figure(figsize=(7,4));h.groupby(['horizon','policy']).coverage.mean().unstack().plot(ax=plt.gca(),marker='o');plt.axhline(.8,ls='--');plt.ylabel('Coverage');plt.ylim(0,1);save('07_coverage')
    bp=boot[(boot.dataset=='Beijing_diagnostic')&(boot.scenario=='station')&(boot.rate==.3)&(boot.budget==2)&(boot.cost_mode=='unit')&(~boot.oracle_sample)]
    if not bp.empty:
        plt.figure(figsize=(9,5));vv=bp.delta_mae.to_numpy();plt.errorbar(vv,range(len(bp)),xerr=np.vstack([np.maximum(0,vv-bp.ci_low),np.maximum(0,bp.ci_high-vv)]),fmt='o');plt.yticks(range(len(bp)),bp.comparison);plt.axvline(0,ls='--');plt.xlabel('Paired MAE difference (µg/m³)');save('09_bootstrap')
    h2=metrics[(metrics.dataset=='Beijing_diagnostic')&(metrics.scenario=='station')&(metrics.rate==.3)&(metrics.budget==2)&(metrics.cost_mode=='unit')&(~metrics.oracle_sample)&(metrics.station=='all')&metrics.horizon.astype(str).isin(['1','3','6','12'])&metrics.policy.isin(['full','peak_long','sequential_stop','v1_utility'])].copy()
    if not h2.empty:
        h2['horizon']=h2.horizon.astype(int);plt.figure(figsize=(7,4));h2.groupby(['horizon','policy']).mae.mean().unstack().plot(ax=plt.gca(),marker='o');plt.ylabel('MAE (µg/m³)');save('10_horizon_error')
    # Preserve v1 evidence as separate, explicitly historical outputs.
    import shutil
    refdir=Path(__file__).resolve().parents[1]/'reference'/'tables';legacy=tables/'v10_reference';legacy.mkdir(exist_ok=True)
    if not smoke:
        for p in refdir.glob('*.csv'):shutil.copy2(p,legacy/p.name)
    history=out/'utility_training.csv' 
    if history.exists():
        h=pd.read_csv(history);plt.figure(figsize=(7,4));h.groupby(['epoch','variant']).selection_score.mean().unstack().plot(ax=plt.gca());plt.ylabel('Validation objective');save('08_training')
    body=f'<h1>AeroSense-X v1.1 — evidence report</h1><p><b>{"SYNTHETIC ONLY — NOT RESEARCH EVIDENCE" if smoke else "REAL DATA"} | {"COMPLETE" if complete else "PARTIAL — NOT FINAL"}</b></p><p>Beijing test results are retrospective diagnostics, not independent confirmation. External cities are zero-shot with reduced feature schema and a fixed uniform graph; no tuning on external targets. Oracle is nondeployable. Acquisition costs are simulated. No universal superiority is assumed. The peak_long variant optimizes peak/long-horizon weighted utility; it does not retrain the forecast model. Random-matched uses each stopping policy&#39;s realized count and is a conditional diagnostic, not an independent deployment policy. Charts are programmatic experimental outputs; check the underlying data and protocol before reuse.</p><pre>{html.escape(json.dumps(audit,indent=2))}</pre>'
    for title,df in [('Primary diagnostic',pri),('External validation (selected policies)',ext),('Exact regret',rg),('Ranking',rs)]:
        columns=[c for c in ['dataset','scenario','rate','budget','cost_mode','family','seed','variant','mae_mean','mae_std','rmse_mean','r2_mean','mean_cost_mean','peak_f1_mean','peak_recall_mean','coverage_mean','mean_regret_mean','pairwise_accuracy','spearman','top1','top1_regret','utility_mae'] if c in df.columns];body+=f'<h2>{title}</h2>'+df[columns].round(4).to_html(index=False,escape=True,na_rep='—')
    body+='<h2>Figures</h2>'+''.join(f'<img src="figures/{p.name}" alt="{p.stem}" style="max-width:850px;width:100%">' for p in sorted(figures.glob('*.png')));body+='<h2>Tables</h2>'+''.join(f'<p><a href="tables/{p.name}">{p.name}</a></p>' for p in sorted(tables.glob('*.csv')))
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:40px;max-width:1500px}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border:1px solid #ddd}h2{margin-top:2em}img{display:block;margin:1em 0}</style>'+body,encoding='utf-8')
