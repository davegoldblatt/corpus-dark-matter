"""Cross-check completed outputs. The driver runs this after both grid fits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def checked(folder):
    folds=pd.read_csv(folder/'folds.csv')
    paired=pd.read_csv(folder/'paired.csv')
    reps=pd.read_csv(folder/'starts.csv')
    bands=pd.read_csv(folder/'case_bands.csv')
    summary=json.loads((folder/'summary.json').read_text())
    assert len(folds)==30 and len(paired)==15 and len(bands)==4 and len(reps)==204
    assert set(folds.arm)=={'A','B'} and set(folds.df)=={529}
    assert (reps.groupby(['fold','arm']).size()==6).all()
    assert (reps.groupby(['fold','arm'])['start'].nunique()==6).all()
    np.testing.assert_allclose(bands[['west','central','east']].sum(1),1.,atol=1e-8)
    assert all(col not in bands for col in ['x','y','lon','lat','cell','longitude','latitude'])
    selection=reps.groupby(['fold','arm'],as_index=False).loss.min().merge(folds,on=['fold','arm'])
    assert len(selection)==30
    np.testing.assert_allclose(selection.loss,selection.sse,atol=1e-8)
    bench=ROOT.parent/'baseline/results/joint.csv'
    if bench.exists() and 'strict_zeta' in pd.read_csv(bench):
        verified=folds.merge(pd.read_csv(bench)[['name','strict_zeta']],left_on='fold',right_on='name')
        assert len(verified)==30
        np.testing.assert_allclose(verified.zeta,verified.strict_zeta,atol=1e-8)
    a,b=(folds[folds.arm==arm].set_index('fold') for arm in 'AB')
    d=a.error_km-b.error_km
    assert (d>0).sum()==summary['B_wins'] and (d==0).sum()==summary['ties']
    np.testing.assert_allclose(d,paired.A_minus_B_km,atol=1e-6)
    np.testing.assert_allclose(d.median(),summary['median_paired_gain_km'],atol=1e-6)
    for arm,rows in [('A',a),('B',b)]:
        assert rows.covered.sum()==summary[arm]['covered']
        np.testing.assert_allclose(rows.error_km.median(),summary[arm]['median_km'],atol=1e-6)
    return folds

if __name__=='__main__':
    a,b=checked(ROOT),checked(ROOT/'stability')
    print('Checks passed. Changed distance errors after lifting iteration caps:',
          list(a.loc[abs(a.error_km-b.error_km)>1e-6,'fold']))
