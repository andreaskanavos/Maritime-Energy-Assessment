import sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_experiments import causal_grid, aggregate, make_samples, split_samples, FIELDS

class TestAggregation(unittest.TestCase):
    def dataset(self):
        idx=pd.date_range('2021-06-01',periods=361,freq='5s',tz='UTC')
        vals=np.tile([0.75,1,380,-4,20,22],(len(idx),1)).astype(float)
        vals[180:,3]=3
        return pd.DataFrame(vals,index=idx,columns=FIELDS)
    def test_discharge_and_charge(self):
        d=self.dataset(); w=aggregate(*causal_grid(d),30)
        self.assertAlmostEqual(w.energy.iloc[0],1.0)
        self.assertAlmostEqual(w.energy.iloc[1],0.0)
        self.assertAlmostEqual(w.charge.iloc[1],0.75)
    def test_long_gap_is_unavailable_not_zero(self):
        d=self.dataset().drop(index=self.dataset().index[40:70]); w=aggregate(*causal_grid(d),30)
        self.assertTrue(np.isnan(w.energy.iloc[0]))
        self.assertAlmostEqual(w.energy.iloc[1],0.0)
    def test_future_observation_cannot_change_input(self):
        d=self.dataset(); a=aggregate(*causal_grid(d),30); d.loc[d.index>=d.index[180],'power']=-99
        b=aggregate(*causal_grid(d),30)
        self.assertAlmostEqual(a.energy.iloc[0],b.energy.iloc[0])
    def test_dropout_prefix_extrapolates(self):
        d=self.dataset(); a=aggregate(*causal_grid(d),30,prefix_minutes=10)
        self.assertAlmostEqual(a.energy.iloc[0],1.0)
    def test_purge(self):
        idx=pd.date_range('2021-06-01',periods=50,freq='15min',tz='UTC'); d=pd.DataFrame(index=idx)
        tr,te=split_samples(d,idx[30]); self.assertLessEqual(tr.index[-1]+pd.Timedelta(minutes=30),te.index[0]-pd.Timedelta(minutes=45))

if __name__=='__main__': unittest.main()
