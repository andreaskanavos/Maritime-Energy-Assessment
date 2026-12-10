"""Verify reportable outputs against independent calculations from holdout predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]; p=root/'results'
q=pd.read_csv(p/'dataset_quality.csv'); pr=pd.read_csv(p/'holdout_predictions.csv.gz'); met=pd.read_csv(p/'per_vessel_metrics.csv'); ag=pd.read_csv(p/'aggregate_metrics.csv'); stress=pd.read_csv(p/'missing_input_stress.csv'); c=pd.read_csv(p/'gap_sensitivity_common_targets.csv');
assert len(q)==6 and q.vessel.nunique()==6
assert (q.eligible_samples==q.training_samples+q.test_samples+q.purged_samples).all()
assert q.raw_rows.sum()==8423634
assert q.test_samples.sum()==12770
assert len(pr)==4*q.test_samples.sum() and len(met)==24
assert not pr.duplicated(['vessel','model','forecast_time']).any()
assert np.isfinite(pr[['observed_kwh','predicted_kwh']]).all().all() and (pr[['observed_kwh','predicted_kwh']]>=0).all().all()
assert pr.groupby(['vessel','forecast_time']).observed_kwh.nunique().eq(1).all()
for row in met.itertuples():
    z=pr[(pr.vessel==row.vessel)&(pr.model==row.model)]; e=z.predicted_kwh-z.observed_kwh
    assert len(z)==row.n
    assert np.isclose(e.abs().mean(),row.mae_kwh)
    assert np.isclose(np.sqrt((e**2).mean()),row.rmse_kwh)
    assert np.isclose(e.mean(),row.bias_kwh)
    assert np.isclose(row.mae_kw,row.mae_kwh/0.25)
for row in ag.itertuples():
    z=met[met.model==row.model]; a=pr[pr.model==row.model]; e=a.predicted_kwh-a.observed_kwh
    assert np.isclose(z.mae_kwh.mean(),row.macro_mae_kwh)
    assert np.isclose(z.rmse_kwh.mean(),row.macro_rmse_kwh)
    assert np.isclose(e.abs().mean(),row.pooled_mae_kwh)
    assert np.isclose(np.sqrt((e**2).mean()),row.pooled_rmse_kwh)
assert stress.groupby(['vessel','model']).n.nunique().eq(1).all()
assert c.groupby(['vessel','model']).n.nunique().eq(1).all()
for row in stress[stress.missing_minutes==0].itertuples():
    z=met[(met.vessel==row.vessel)&(met.model==row.model)].iloc[0]; assert np.isclose(row.mae_kwh,z.mae_kwh) and np.isclose(row.rmse_kwh,z.rmse_kwh)
print('PASS: 6 vessels, sample reconciliation, nonnegative predictions, unique time/model keys, matched target observations, per-vessel and aggregate metrics, fixed stress and age-sensitivity cohorts.')
