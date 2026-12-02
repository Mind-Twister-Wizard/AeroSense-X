"""Generate only data-derived results, publication figures, and transparent summaries."""
from pathlib import Path
import json, html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':300,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,root,name):
    for ext in ['png','pdf','svg']:fig.savefig(root/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)
def diagrams(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def draw(name,title,steps,notes):
        fig,ax=plt.subplots(figsize=(10,2+len(steps)*.68));ax.set_xlim(0,10);ax.set_ylim(0,len(steps)+1.4);ax.axis('off');ax.set_title(title,fontsize=15,fontweight='bold',pad=12)
        for i,(s,sub) in enumerate(steps):
            y=len(steps)-i;ax.add_patch(FancyBboxPatch((.5,y-.30),4.2,.62,boxstyle='round,pad=.04',facecolor='#e8f1f6',edgecolor='#31546a'));ax.text(2.6,y,s,ha='center',va='center',fontweight='bold');ax.text(5,y,sub,va='center',fontsize=9,wrap=True)
            if i<len(steps)-1:ax.annotate('',xy=(2.6,y-.68),xytext=(2.6,y-.34),arrowprops=dict(arrowstyle='->',color='#31546a'))
        ax.text(.5,.18,notes,fontsize=8,color='#444',wrap=True);save(fig,root,name)
    draw('01_architecture','AeroSense-X | Model architecture',[('Historical station packets','24 h × stations × 13 features; observation mask'),('Temporal encoder','Shared GRU; calendar and masked features'),('Dynamic graph attention','Train-only correlation prior + wind-conditioned keys'),('Quantile prediction','Noncrossing 0.1 / 0.5 / 0.9 quantiles at 1, 3, 6, 12 h'),('Utility network','Frozen forecast model; candidate-specific expected MAE gain'),('Greedy budgeted recovery','Reveal selected historical packet, recompute marginal utility'),('Final forecast','Nonnegative concentration estimates and uncertainty intervals')],'No future target values enter the deployed policy.')
    draw('02_pipeline','Research and reproducibility pipeline',[('Source acquisition','UCI public archive or Kaggle/local copy; SHA-256 raw files'),('Chronological partition','65% train / 7.5% validation / 7.5% calibration / 20% test'),('Preprocessing','Train-only scaling and correlation graph; natural missing masks'),('Forecast training','Early stopping on validation MAE; fixed seeds'),('Utility supervision','Counterfactual gain from revealing one recoverable packet'),('Calibration','Held-apart pre-test split; horizon-wise interval expansion'),('Independent test','Matched outage masks; budget sweeps, baselines and ablations'),('Evidence export','Metrics, checkpoints, bootstrap CIs and vector figures')],'Synthetic smoke data are never represented as scientific results.')
    draw('03_flowchart','Budget-constrained inference flowchart',[('Read observed history','Distinguish recoverable requests from permanent failures'),('Forecast and encode','Compute quantiles and hidden node representations'),('Score candidates','Expected MAE reduction per acquisition cost'),('Feasibility check','No eligible candidate / no remaining budget → stop'),('Acquire one packet','Otherwise select maximum score; deduct cost and update mask'),('Repeat / terminate','Recompute score until budget exhausted; optional positive-gain stop'),('Return forecast','Report quantiles, actual acquisition cost and missingness')],'Candidate availability is simulated metadata; no recovery of permanently missing readings.')
    draw('04_counterfactual_training','Counterfactual utility training',[('Training window with known targets','Targets used for supervision only'),('Simulate missing station packets','Sample recoverable / permanent outages'),('Forecast before recovery','Frozen predictor; calculate network mean absolute error'),('Reveal one candidate packet','Use only its historical measurements'),('Forecast after recovery','Compute signed improvement in MAE'),('Fit utility network','Huber regression from pre-acquisition state to signed gain')],'This is a model-based reveal intervention, not a claim of physical causal identification.')

def build_report(out):
    out=Path(out);f=out/'figures';f.mkdir(exist_ok=True);t=out/'tables';t.mkdir(exist_ok=True);diagrams(f);meta=json.loads((out/'manifest.json').read_text());m=pd.read_csv(out/'metrics.csv');d=pd.read_csv(out/'daily_errors.csv');hist=pd.read_csv(out/'training_history.csv');u=pd.read_csv(out/'utility_history.csv');main=m[(m.horizon.astype(str)=='all')&(m.station=='all')];raw=main[main.calibration=='raw'];cols=['model','scenario','rate','budget','policy','cost_mode','calibration'];vals=['mae','rmse','r2','pinball','coverage','interval_width','peak_f1','peak_recall','peak_mae','mean_cost','mean_acquired','missing_before','missing_after','ms_per_window'];agg=main.groupby(cols,dropna=False)[vals].agg(['mean','std']);agg.columns=['_'.join(x) for x in agg.columns];agg.reset_index().to_csv(t/'all_experiments_mean_std.csv',index=False)
    def table(df,name):df.to_csv(t/f'{name}.csv',index=False);return df
    def summary(df,group):return df.groupby(group,dropna=False)[vals].mean().reset_index()
    base=table(summary(raw[(raw.scenario=='station')&(raw.rate==.3)&(raw.budget==0)],['model']).sort_values('mae'),'01_baselines_no_acquisition')
    fair=table(summary(raw[(raw.scenario=='station')&(raw.rate==.3)&(raw.budget==2)&(raw.policy=='centrality')],['model']).sort_values('mae'),'02_baselines_matched_policy')
    policy=table(summary(raw[(raw.model=='AeroSense-X')&(raw.scenario=='station')&(raw.rate==.3)&(raw.budget==2)&(raw.cost_mode=='unit')],['policy']).sort_values('mae'),'03_acquisition_policies')
    ablation=table(base[base.model.isin(['StaticGraph','StaticGraph-Peak','DynamicGraph-NoPeak','DynamicGraph-NoMask','AeroSense-X'])],'04_ablations')
    sweep=table(summary(raw[(raw.model=='AeroSense-X')&(raw.scenario=='station')&(raw.cost_mode=='unit')&raw.policy.isin(['none','utility'])],['rate','budget','policy']),'05_budget_sensitivity')
    robust=table(summary(raw[(raw.model=='AeroSense-X')&(raw.budget==0)],['scenario','rate']),'06_outage_robustness')
    cal=table(summary(main[(main.model=='AeroSense-X')&(main.scenario=='station')&(main.rate==.3)&(main.budget==2)&(main.policy=='utility')&(main.cost_mode=='unit')],['calibration']),'07_calibration')
    heterogeneous=table(summary(raw[(raw.model=='AeroSense-X')&(raw.cost_mode=='heterogeneous')],['policy','budget']),'08_heterogeneous_costs')
    per=m[(m.model=='AeroSense-X')&(m.scenario=='station')&(m.rate==.3)&(m.budget==2)&(m.policy=='utility')&(m.cost_mode=='unit')&(m.calibration=='raw')];horizon=table(summary(per[(per.station=='all')&(per.horizon.astype(str)!='all')],['horizon']),'09_horizons');station=table(summary(per[(per.station!='all')&(per.horizon.astype(str)=='all')],['station']),'10_stations')
    # Paired circular moving-block bootstrap of daily sums, seed-averaged; 7-day blocks.
    z=d[(d.model=='AeroSense-X')&(d.scenario=='station')&(d.rate==.3)&(d.budget==2)&(d.cost_mode=='unit')&(d.calibration=='raw')];r=[];rng=np.random.default_rng(503);a=z[z.policy=='utility'].groupby('day')[['abs_sum','n']].sum()
    for comparator in ['random','centrality','uncertainty','utility_stop']:
        b=z[z.policy==comparator].groupby('day')[['abs_sum','n']].sum();j=a.join(b,lsuffix='_a',rsuffix='_b',how='inner');n=len(j)
        if n<2:continue
        v=j.to_numpy();block=min(7,n);rep=[]
        for _ in range(meta['config']['bootstrap']):
            idx=(rng.integers(n,size=int(np.ceil(n/block)))[:,None]+np.arange(block)[None,:]).ravel()[:n]%n;ss=v[idx].sum(0);rep.append(ss[0]/max(ss[1],1)-ss[2]/max(ss[3],1))
        s=v.sum(0);r.append(dict(comparison='utility minus '+comparator,mae_difference=s[0]/max(s[1],1)-s[2]/max(s[3],1),ci_low=np.quantile(rep,.025),ci_high=np.quantile(rep,.975),days=n,block_days=block))
    boot=table(pd.DataFrame(r,columns=['comparison','mae_difference','ci_low','ci_high','days','block_days']),'11_paired_block_bootstrap')
    # Monthly error analysis from actual timestamps, no claims of external generalization.
    if len(z):
        q=z[z.policy=='utility'].copy();q['month']=(pd.Timestamp(meta['start'])+pd.to_timedelta(q.day*24,unit='h')).dt.strftime('%Y-%m');mo=q.groupby('month')[['abs_sum','n']].sum().reset_index();mo['mae']=mo.abs_sum/mo.n;table(mo,'12_monthly_error')
    def bar(df,x,y,name,title):
        if df.empty:return
        fig,ax=plt.subplots(figsize=(8,4.5));ax.barh(df[x].astype(str),df[y]);ax.invert_yaxis();ax.set_xlabel(y.replace('_',' ').upper());ax.set_title(title);ax.grid(axis='x',alpha=.2);save(fig,f,name)
    bar(base,'model','mae','05_baseline_mae','Station outage: no acquisition');bar(fair,'model','mae','06_matched_budget_mae','Matched centrality recovery policy');bar(policy,'policy','mae','07_policy_comparison','Acquisition policy comparison');bar(ablation,'model','mae','08_ablation','Architecture ablations');bar(robust,'scenario','mae','09_outage_robustness','Outage robustness without acquisition');bar(station,'station','mae','10_station_errors','Station-wise forecast errors');bar(horizon,'horizon','mae','11_horizon_errors','Horizon-wise forecast errors')
    if not sweep.empty:
        fig,ax=plt.subplots(figsize=(7,4.5));
        for rate,sub in sweep.groupby('rate'):
            sub=sub.sort_values('mean_cost');ax.plot(sub.mean_cost,sub.mae,'o-',label=f'outage {rate:.0%}')
        ax.set(xlabel='Actual simulated cost per window',ylabel='MAE (µg/m³)',title='Cost–accuracy trade-off');ax.legend();ax.grid(alpha=.2);save(fig,f,'12_budget_tradeoff')
    if not cal.empty:
        fig,ax=plt.subplots(figsize=(6,4));ax.bar(cal.calibration,cal.coverage);ax.axhline(.8,ls='--',label='nominal 80%');ax.set(ylim=(0,1),ylabel='Empirical coverage',title='Prediction interval coverage');ax.legend();save(fig,f,'13_calibration')
    if len(hist):
        fig,ax=plt.subplots(figsize=(8,4.5));
        for name,sub in hist.groupby('model'):v=sub.groupby('epoch').val_mae.mean();ax.plot(v.index,v.values,label=name)
        ax.set(xlabel='Epoch',ylabel='Validation MAE (µg/m³)',title='Validation learning curves');ax.legend(fontsize=8);save(fig,f,'14_learning_curves')
    if len(u):
        fig,ax=plt.subplots(figsize=(7,4));v=u.groupby('epoch')[['train_loss','val_loss']].mean();ax.plot(v.index,v.train_loss,label='Training');ax.plot(v.index,v.val_loss,label='Validation');ax.set(xlabel='Epoch',ylabel='Huber loss',title='Counterfactual utility learning');ax.legend();save(fig,f,'15_utility_learning')
    tr=pd.read_csv(out/'example_predictions.csv');tr=tr[(tr.seed==meta['config']['seeds'][0])&(tr.calibration=='raw')].sort_values('hour').head(160)
    if len(tr):
        fig,ax=plt.subplots(figsize=(10,4));x=tr.hour.to_numpy()-tr.hour.min();ax.plot(x,tr.actual,label='Observed');ax.plot(x,tr.prediction,label='Predicted');ax.fill_between(x,tr.lower.to_numpy(),tr.upper.to_numpy(),alpha=.2,label='80% nominal interval');ax.set(xlabel='Hours from trace start',ylabel='PM2.5 (µg/m³)',title='Example first-station forecast (test partition)');ax.legend();save(fig,f,'16_forecast_trace')
    g=pd.read_csv(out/'train_correlation_graph.csv',index_col=0);fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(g,vmin=0,vmax=1,cmap='viridis');ax.set_xticks(range(len(g)),g.columns,rotation=90,fontsize=8);ax.set_yticks(range(len(g)),g.index,fontsize=8);fig.colorbar(im,ax=ax,label='Positive correlation');ax.set_title('Training-only graph prior');save(fig,f,'17_graph_prior')
    bar(pd.read_csv(out/'dataset_summary.csv'),'station','pm25_missing_fraction','18_dataset_missingness','Natural PM2.5 missingness')
    bar(heterogeneous,'policy','mae','19_heterogeneous_costs','Unequal simulated acquisition costs')
    if len(boot):
        fig,ax=plt.subplots(figsize=(8,4));v=boot.mae_difference.to_numpy();ax.errorbar(v,range(len(boot)),xerr=np.vstack([np.maximum(0,v-boot.ci_low),np.maximum(0,boot.ci_high-v)]),fmt='o');ax.set_yticks(range(len(boot)),boot.comparison);ax.axvline(0,ls='--');ax.set(xlabel='MAE difference (negative favors utility)',title='Paired 95% moving-block bootstrap intervals');save(fig,f,'20_paired_intervals')
    def htmltable(df):return df.round(4).to_html(index=False,escape=True,border=0,na_rep='—')
    flag='SYNTHETIC SMOKE TEST — NOT PUBLICATION EVIDENCE' if meta['config']['profile']=='smoke' else ('QUICK EXPLORATORY RUN — NOT FINAL EXPERIMENT EVIDENCE' if meta['config']['profile']=='quick' else 'FULL PROFILE — REVIEW RESULTS BEFORE MAKING CLAIMS')
    parts=[f'<h1>AeroSense-X | Research report</h1><p class="flag">{flag}</p>',f'<p>Data source: {html.escape(meta["source"])} | {meta["hours"]:,} hours | {len(meta["stations"])} stations | {html.escape(str(meta["device"]))}</p>',f'<p>Train end: {meta["train_end_exclusive"]}; calibration starts: {meta["calibration_start"]}; test starts: {meta["val_end_exclusive"]}. Seeds: {meta["config"]["seeds"]}.</p>','<p>Forecasts are evaluated only on originally observed targets. Outages and communication costs are simulated. No result, novelty or acceptance is guaranteed. Interval coverage is empirical; temporal dependence and shift can invalidate conformal guarantees.</p>']
    for label,df in [('No-acquisition baselines',base),('Matched-policy baselines',fair),('Policy comparison',policy),('Ablations',ablation),('Budget trade-off',sweep),('Outage robustness',robust),('Calibration',cal),('Heterogeneous costs',heterogeneous),('Paired block bootstrap',boot)]:parts.append(f'<h2>{label}</h2>'+htmltable(df[[c for c in df.columns if c not in vals or c in ['mae','rmse','coverage','peak_f1','mean_cost','ms_per_window']]]))
    if len(policy):
        best=policy.iloc[0];parts.append(f'<p>Lowest observed MAE in the nominal budget-2 station-outage comparison: <strong>{html.escape(str(best.policy))}</strong> ({best.mae:.3f} µg/m³). This is a descriptive result, not proof of superiority; inspect actual cost and confidence intervals.</p>')
    parts.append('<h2>Figures and architecture</h2><div class="gallery">'+''.join(f'<figure><a href="figures/{p.name}"><img src="figures/{p.name}" loading="lazy"></a><figcaption>{p.stem.replace("_"," ")} · <a href="figures/{p.stem}.pdf">PDF</a> · <a href="figures/{p.stem}.svg">SVG</a></figcaption></figure>' for p in sorted(f.glob('*.png')))+'</div>');parts.append('<h2>Evidence files</h2><ul>'+''.join(f'<li><a href="{p.relative_to(out).as_posix()}">{p.name}</a></li>' for p in sorted(list(out.glob('*.csv'))+list(t.glob('*.csv'))))+'</ul><p><a href="manifest.json">Provenance and run configuration</a></p>')
    (out/'report.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>AeroSense-X report</title><style>body{max-width:1200px;margin:40px auto;padding:0 20px;font:15px system-ui;color:#172c39;background:#f7fafc}h1,h2{color:#173e55}.flag{background:#e5eef5;padding:12px;font-weight:bold}table{border-collapse:collapse;background:white;display:block;overflow:auto}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}th{background:#e1edf2}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}figure{margin:0;background:white;padding:12px;border:1px solid #d8e0e5}img{width:100%}a{color:#176489}</style></head><body>'+''.join(parts)+'</body></html>',encoding='utf-8')
