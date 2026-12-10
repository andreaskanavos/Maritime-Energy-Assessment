"""Reproducible, offline chronological validation on the six TUM e-Boat CSVs.
Data: Tepe et al. (2023), doi:10.14459/2023mp1709192. Raw files not redistributed.
All times UTC. PowerBalance is kW (charging positive), SOC is a fraction.
"""
from pathlib import Path
import argparse, hashlib, json, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=['AHOI 1','BigWave 2','Darling 3','Galeere 4','HappyOurs 5','Speedy 6']
CAPACITY=[160,120,80,30,40,40]
COLS=['time','soc','batteries','voltage','power','temp_min','temp_max']
FIELDS=['soc','batteries','voltage','power','temp_min','temp_max']
WINDOW=900; STEP=5; SLOTS=WINDOW//STEP
STALE_LIMITS=[15,30,60]; PRIMARY=30; DROPOUTS=[0,1,3,5]
FEATURES=['energy','lag1','lag2','lag3','charge','soc','batteries','voltage','power','temp_min','temp_max','sin_time','cos_time']
MODEL_NAMES=['Persistence','Historical Median','Ridge','Histogram Gradient Boosting']
SEED=42

def load_raw(path):
    data=pd.read_csv(path,header=None,names=COLS,low_memory=False)
    raw=len(data)
    data['time']=pd.to_datetime(data.time,utc=True,errors='coerce')
    # The source analysis explicitly removes 1970-era timestamps from Boats 2 and 5.
    data=data.loc[data.time.notna() & (data.time.dt.year==2021)].copy()
    bad_time=raw-len(data)
    data=data.sort_values('time',kind='stable')
    # Remove identical repeats; conflicting timestamp groups remain unavailable (rather than selecting an arbitrary value).
    data=data.drop_duplicates()
    exact_dupes=raw-bad_time-len(data)
    conflict=data.time.duplicated(keep=False)
    conflicts=int(conflict.sum()); conflicted_timestamps=int(data.loc[conflict,'time'].nunique())
    data.loc[conflict,FIELDS]=np.nan
    data=data.drop_duplicates('time')
    for c in FIELDS: data[c]=pd.to_numeric(data[c],errors='coerce')
    invalid=(~np.isfinite(data[FIELDS]).all(axis=1)) | ~data.soc.between(0,1) | (data.batteries<=0) | (data.voltage<=0) | (data.temp_min>data.temp_max)
    bad_rows=int(invalid.sum()); data.loc[invalid,FIELDS]=np.nan
    data=data.set_index('time')
    return data,dict(raw_rows=raw,invalid_timestamp_rows=bad_time,identical_duplicate_rows=exact_dupes,conflicting_duplicate_rows=conflicts,conflicting_timestamps=conflicted_timestamps,unique_timestamps=len(data),invalid_unique_sensor_rows=bad_rows,start=str(data.index.min()),end=str(data.index.max()))

def causal_grid(data):
    # Grid ticks are exact UTC time points. Use only latest measurement at/before each tick.
    start=int(data.index.min().floor('15min').timestamp()); end=int(data.index.max().ceil('15min').timestamp())
    if end==start: raise ValueError('Insufficient time span')
    ticks=np.arange(start,end,STEP,dtype=np.int64)
    time_ns=data.index.asi8; tick_ns=ticks*10**9
    idx=np.searchsorted(time_ns,tick_ns,side='right')-1
    safe=np.maximum(idx,0)
    age=(tick_ns-time_ns[safe])/1e9
    arr=data[FIELDS].to_numpy(dtype=float)[safe]
    valid=(idx>=0)&np.isfinite(arr).all(axis=1)&(tick_ns<=time_ns[-1])
    arr[~valid]=np.nan; age[~valid]=np.inf
    return ticks,age,arr

def aggregate(ticks,age,arr,stale,prefix_minutes=15):
    n=len(ticks)//SLOTS; k=int(prefix_minutes*60/STEP)
    vals=arr.reshape(n,SLOTS,len(FIELDS))[:,:k,:]
    ages=age.reshape(n,SLOTS)[:,:k]
    ok=(ages<=stale)&np.isfinite(vals).all(axis=2)
    count=ok.sum(axis=1); good=count==k
    # Nonnegative discharge (DC battery output), not propulsion or grid energy.
    # For prefix dropout stress only (k<180), extrapolate prefix mean to 15 min.
    discharge=np.maximum(-vals[:,:,FIELDS.index("power")],0); charge=np.maximum(vals[:,:,FIELDS.index("power")],0)
    E=np.where(ok,discharge,0).sum(axis=1)*0.25/k
    C=np.where(ok,charge,0).sum(axis=1)*0.25/k
    last=vals[:,k-1,:]
    index=pd.to_datetime(ticks[::SLOTS],unit='s',utc=True)
    out=pd.DataFrame({'energy':E,'charge':C,**{f:last[:,i] for i,f in enumerate(FIELDS)}},index=index)
    out.loc[~good,:]=np.nan
    out['covered_ticks']=count
    return out

def make_samples(w):
    w=w.copy()
    for i in [1,2,3]: w[f'lag{i}']=w.energy.shift(i)
    w['target']=w.energy.shift(-1)
    hour=(w.index.hour+w.index.minute/60+0.25)%24 # at forecast issuance
    w['sin_time']=np.sin(2*np.pi*hour/24); w['cos_time']=np.cos(2*np.pi*hour/24)
    return w.dropna(subset=FEATURES+['target'])

def split_samples(samples,cutoff):
    # Last input window starts at t; last target ends at t+30m. First test history starts cutoff-45m.
    train=samples.loc[samples.index<=cutoff-pd.Timedelta(minutes=75)]
    test=samples.loc[samples.index>=cutoff]
    assert len(train)>0 and len(test)>0
    assert train.index.max()+pd.Timedelta(minutes=30)<=test.index.min()-pd.Timedelta(minutes=45)
    return train,test

def fit_models(train):
    slots=train.index.hour*4+train.index.minute//15
    medians=train.target.groupby(slots).median(); global_median=train.target.median()
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=1.0)); ridge.fit(train[FEATURES],train.target)
    hgb=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,random_state=SEED,early_stopping=False)
    hgb.fit(train[FEATURES],train.target)
    return medians,global_median,ridge,hgb

def predict(models,test):
    medians,global_median,ridge,hgb=models
    slots=test.index.hour*4+test.index.minute//15
    return {'Persistence':test.energy.to_numpy(),'Historical Median':medians.reindex(slots).fillna(global_median).to_numpy(), 'Ridge':np.maximum(0,ridge.predict(test[FEATURES])), 'Histogram Gradient Boosting':np.maximum(0,hgb.predict(test[FEATURES]))}

def metrics(y,p):
    err=np.asarray(p)-np.asarray(y)
    return dict(n=len(err),mae_kwh=float(np.abs(err).mean()),rmse_kwh=float(np.sqrt((err**2).mean())),bias_kwh=float(err.mean()),mae_kw=float(np.abs(err).mean()/0.25),p90_abs_error_kwh=float(np.quantile(np.abs(err),0.9)))

def boot_day_ci(y,p,base,index):
    diff=np.abs(np.asarray(p)-y)-np.abs(np.asarray(base)-y)
    z=pd.DataFrame({'diff':diff,'day':index.floor('D')}).groupby('day').agg(total=('diff','sum'),n=('diff','size'))
    if len(z)<2: return (np.nan,np.nan,len(z))
    rng=np.random.default_rng(SEED); draw=rng.integers(0,len(z),size=(2000,len(z)))
    vals=z.total.to_numpy()[draw].sum(axis=1)/z.n.to_numpy()[draw].sum(axis=1)
    return (*np.quantile(vals,[.025,.975]),len(z))

def main(root):
    results=root/'results'; figs=root/'figures'; results.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    quality=[]; perf=[]; stress=[]; sensitivity=[]; pred_rows=[]; sens_common=[]; manifests=[]
    for bid,(name,capacity) in enumerate(zip(NAMES,CAPACITY),1):
        path=root/'data'/'raw'/f'{name}.csv'; print('Processing',name,flush=True)
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        manifests.append(dict(vessel=bid,filename=path.name,bytes=path.stat().st_size,sha256=digest))
        data,q=load_raw(path); ticks,age,arr=causal_grid(data)
        del data
        primary_window=aggregate(ticks,age,arr,PRIMARY); samples=make_samples(primary_window)
        cutoff=samples.index[int(.7*len(samples))]; train,test=split_samples(samples,cutoff)
        q.update(vessel=bid,name=name,capacity_kwh=capacity,calendar_windows=len(primary_window),complete_windows=int(primary_window.energy.notna().sum()),complete_fraction=float(primary_window.energy.notna().mean()),mean_tick_coverage=float(primary_window.covered_ticks.sum()/(len(primary_window)*SLOTS)),eligible_samples=len(samples),training_samples=len(train),test_samples=len(test),purged_samples=len(samples)-len(train)-len(test),test_days=int(test.index.floor('D').nunique()),cutoff=str(cutoff),training_end=str(train.index.max()),test_end=str(test.index.max()),test_target_mean_kwh=test.target.mean(),test_target_median_kwh=test.target.median(),test_target_max_kwh=test.target.max())
        quality.append(q)
        models=fit_models(train); predictions=predict(models,test); y=test.target.to_numpy()
        # Active demand is defined relative to a strictly training-derived quantile; not a contractual threshold.
        hi=train.target.quantile(.75); high=y>hi
        for m,p in predictions.items():
            lo,up,days=boot_day_ci(y,p,predictions['Persistence'],test.index)
            row=dict(vessel=bid,model=m,**metrics(y,p),high_threshold_kwh=hi,high_n=int(high.sum()),high_mae_kwh=float(np.abs(p[high]-y[high]).mean()) if high.any() else np.nan,delta_mae_vs_persistence=float(np.abs(p-y).mean()-np.abs(predictions['Persistence']-y).mean()),delta_mae_ci_low=lo,delta_mae_ci_high=up,bootstrap_days=days)
            perf.append(row)
            pred_rows.append(pd.DataFrame({'vessel':bid,'forecast_time':test.index+pd.Timedelta(minutes=15),'model':m,'observed_kwh':y,'predicted_kwh':p}))
        # Controlled loss of the latest 1/3/5 minutes of INPUT telemetry only. Keep the very same held-out targets.
        # Reconstruct the full-window discharge estimate from the observed prefix; no target or post-issue data used.
        for lost in DROPOUTS:
            degraded=test.copy()
            if lost:
                prefix=aggregate(ticks,age,arr,PRIMARY,prefix_minutes=15-lost).reindex(test.index)
                update=['energy','charge']+FIELDS
                degraded[update]=prefix[update]
                assert degraded[FEATURES].notna().all().all()
            for m,p in predict(models,degraded).items():
                stress.append(dict(vessel=bid,missing_minutes=lost,input_window_fraction=(15-lost)/15,model=m,**metrics(y,p)))
        # Preprocessing sensitivity: each age rule is evaluated on its own valid windows using the SAME time cutoff.
        # Also compare on exact common target timestamps using PRIMARY target reconstruction, to separate sample selection.
        strict_test_index=make_samples(aggregate(ticks,age,arr,min(STALE_LIMITS))).index
        common_fixed=test.index.intersection(strict_test_index)
        for stale in STALE_LIMITS:
            sw=aggregate(ticks,age,arr,stale); sa=make_samples(sw); tr,te=split_samples(sa,cutoff)
            mod=fit_models(tr); preds=predict(mod,te)
            for m,p in preds.items(): sensitivity.append(dict(vessel=bid,max_age_seconds=stale,complete_windows=int(sw.energy.notna().sum()),complete_fraction=float(sw.energy.notna().mean()),eligible_samples=len(sa),training_samples=len(tr),test_samples=len(te),model=m,**metrics(te.target,p)))
            common=te.index.intersection(common_fixed)
            assert len(common)==len(common_fixed)
            if len(common):
                for m,p in predict(mod,te.loc[common]).items():
                    # For common-target comparison the 30-s primary reconstruction remains the reference.
                    sens_common.append(dict(vessel=bid,max_age_seconds=stale,model=m,**metrics(test.loc[common,'target'],p)))
        del arr,age,ticks,primary_window
        print(f'  n_raw={q["raw_rows"]:,}; train={len(train):,}; test={len(test):,}; complete={q["complete_fraction"]:.1%}',flush=True)
    quality=pd.DataFrame(quality).sort_values('vessel'); perf=pd.DataFrame(perf); stress=pd.DataFrame(stress); sensitivity=pd.DataFrame(sensitivity); sc=pd.DataFrame(sens_common); pred=pd.concat(pred_rows,ignore_index=True)
    quality.to_csv(results/'dataset_quality.csv',index=False); perf.to_csv(results/'per_vessel_metrics.csv',index=False); stress.to_csv(results/'missing_input_stress.csv',index=False); sensitivity.to_csv(results/'gap_sensitivity.csv',index=False); sc.to_csv(results/'gap_sensitivity_common_targets.csv',index=False); pd.DataFrame(manifests).to_csv(results/'raw_file_manifest.csv',index=False); pred.to_csv(results/'holdout_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    macro=perf.groupby('model',sort=False).agg(vessels=('vessel','nunique'),test_samples=('n','sum'),macro_mae_kwh=('mae_kwh','mean'),macro_rmse_kwh=('rmse_kwh','mean'),macro_high_mae_kwh=('high_mae_kwh','mean'),macro_mae_kw=('mae_kw','mean')).reset_index()
    pooled=[]
    for m,g in pred.groupby('model',sort=False): pooled.append(dict(model=m,**metrics(g.observed_kwh,g.predicted_kwh)))
    macro=macro.merge(pd.DataFrame(pooled)[['model','mae_kwh','rmse_kwh']].rename(columns={'mae_kwh':'pooled_mae_kwh','rmse_kwh':'pooled_rmse_kwh'}),on='model')
    macro.to_csv(results/'aggregate_metrics.csv',index=False)
    stress_summary=stress.groupby(['missing_minutes','model'],sort=False).agg(vessels=('vessel','nunique'),test_samples=('n','sum'),macro_mae_kwh=('mae_kwh','mean'),macro_rmse_kwh=('rmse_kwh','mean')).reset_index(); stress_summary.to_csv(results/'missing_input_summary.csv',index=False)
    make_figs(quality,perf,stress_summary,pred,figs)
    (results/'run_metadata.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__,'seed':SEED,'window_seconds':WINDOW,'step_seconds':STEP,'max_age_seconds':PRIMARY,'validation_gap_minutes':75,'input_windows':4,'forecast_horizon_minutes':15,'stale_sensitivity':STALE_LIMITS,'input_terminal_dropout_minutes':DROPOUTS},indent=2))
    print('\nAggregate results\n',macro.to_string(index=False),flush=True)
    print('\nStress results\n',stress_summary.to_string(index=False),flush=True)

def make_figs(q,perf,stress,pred,path):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#636363','#879ab5','#e08a31','#246b85']; x=np.arange(6)
    fig,ax=plt.subplots(figsize=(8,4.1)); width=.19
    for i,m in enumerate(MODEL_NAMES):
        g=perf[perf.model==m].sort_values('vessel'); ax.bar(x+(i-1.5)*width,g.mae_kwh,width,label=m,color=colors[i])
    ax.set_xticks(x,[f'Boat {i}' for i in range(1,7)]); ax.set_ylabel('MAE (kWh per 15 min)'); ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.02)); ax.grid(axis='y',alpha=.25); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(path/'per_vessel_mae.pdf',bbox_inches='tight'); fig.savefig(path/'per_vessel_mae.png',dpi=250); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.1));
    for m,c in zip(MODEL_NAMES,colors):
        g=stress[stress.model==m]; ax.plot(g.missing_minutes,g.macro_mae_kwh,marker='o',label=m,color=c,linewidth=1.8)
    ax.set_xticks(DROPOUTS); ax.set_xlabel('Missing Minutes at End of Latest Input Window'); ax.set_ylabel('Mean Vessel MAE (kWh per 15 min)'); ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(0.5,1.02)); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(path/'input_dropout_mae.pdf',bbox_inches='tight'); fig.savefig(path/'input_dropout_mae.png',dpi=250); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.8)); ax.bar(x-.17,q.complete_fraction*100,.34,color='#246b85',label='Complete 15-Minute Windows'); ax.bar(x+.17,q.mean_tick_coverage*100,.34,color='#9cacb6',label='Covered 5-Second Ticks'); ax.set_xticks(x,[f'Boat {i}' for i in range(1,7)]); ax.set_ylabel('Coverage (%)'); ax.set_ylim(0,100); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.02)); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(path/'data_coverage.pdf',bbox_inches='tight'); fig.savefig(path/'data_coverage.png',dpi=250); plt.close(fig)
    # Each panel uses every held-out observation; no hand-picked favourable sequence.
    fig,axs=plt.subplots(2,3,figsize=(10,6.1));
    for bid,ax in enumerate(axs.flat,1):
        g=pred[(pred.vessel==bid)&(pred.model=='Histogram Gradient Boosting')]; lim=max(g.observed_kwh.max(),g.predicted_kwh.max()); ax.scatter(g.observed_kwh,g.predicted_kwh,s=8,alpha=.25,color='#246b85',edgecolors='none'); ax.plot([0,lim],[0,lim],ls='--',color='#777',lw=1); ax.set_title(f'Boat {bid}'); ax.set_xlabel('Observed Proxy (kWh)'); ax.set_ylabel('Predicted (kWh)'); ax.set_xlim(0,lim*1.03); ax.set_ylim(0,lim*1.03)
    fig.tight_layout(); fig.savefig(path/'predicted_vs_observed.pdf',bbox_inches='tight'); fig.savefig(path/'predicted_vs_observed.png',dpi=250); plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); main(parser.parse_args().root)
