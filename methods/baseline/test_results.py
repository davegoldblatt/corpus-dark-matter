"""Regression checks on the derived 2019 deposit sample and diagnostic outputs."""
from pathlib import Path
from decimal import Decimal
import json
import numpy as np
import pandas as pd
try:
    from .replicate import fetch
    from .gravity import profile_ppml
except ImportError:
    from replicate import fetch
    from gravity import profile_ppml

RESULTS=Path(__file__).resolve().parent/'results'

def test_sample_ppml():
    C,xy,names=fetch()
    assert C.sum()==380 and C.max()==23 and np.count_nonzero(C)==114
    assert np.all(C.sum(0)>0)
    known=np.isfinite(xy[:,0])
    assert known.sum()==15
    assert known[names.index('Mamma')]
    assert not set(names)&{'Qattara','Ursu','Amkuwa'}
    z,inf=profile_ppml(C,xy,known)
    np.testing.assert_allclose(z,1.911621,atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(inf),.4627031,atol=1e-6)
    assert (inf[~known]==0).all() and (inf[:,~known]==0).all()

def test_legacy_replay():
    a=json.loads((RESULTS/'archive.json').read_text())
    assert abs(a['step2']['loss']-a['step2']['archived_loss'])<1e-8
    assert abs(a['step1']['archive_rebuilt_se']-a['step1']['archive_se'])<1e-7
    assert a['step2']['max_size_delta']<1e-6
    old=pd.read_csv(RESULTS/'uncertainty.csv')
    assert len(old)==10
    for suffix in ['se_lon','se_lat','corr','area_km2']:
        np.testing.assert_allclose(old['archived_'+suffix],old['reconstructed_'+suffix],
                                   rtol=1e-6,atol=1e-7)
    audit=pd.read_csv(RESULTS/'conditioning.csv')
    for mode,median,hits,invalid in [('single',62,6,{'Unipsum'}),
                                     ('joint',136,2,{'Tapaggas','Unipsum'})]:
        f=pd.read_csv(RESULTS/(mode+'.csv'))
        assert round(f.error_km.median())==median
        assert f.central.sum()==9 and len(f)==15
        assert f.covered.sum()==hits
        assert set(f.name[f.covered.isna()])==invalid
        assert f.covered.isna().equals(f.area_km2.isna())
        assert (f.negative_alpha>0).sum()==(7 if mode=='single' else 0)
        exact=audit.loc[audit.fold==mode]
        assert set(exact.name[exact.determinant_exact_deg4.map(Decimal)<=0])==invalid

def test_replay_vs_refit():
    replay=pd.read_csv(RESULTS/'joint.csv').set_index('name')
    refit=pd.read_csv(RESULTS/'refit.csv').set_index('name')
    fixed=pd.read_csv(RESULTS/'single.csv').set_index('name')
    assert fixed.zeta.nunique()==1 and max(fixed.max_lost_shift_km)<1e-6
    assert replay.zeta.nunique()>1 and min(replay.max_lost_shift_km)>1
    np.testing.assert_allclose(replay.strict_zeta,refit.loc[replay.index].zeta,rtol=1e-6)
    assert max(abs(replay.strict_zeta-replay.zeta))>1
    paired=pd.read_csv(RESULTS/'paired.csv').set_index('name')
    assert len(paired)==15 and paired.index.is_unique
    for label,df in [('refit',refit),('single',fixed),('joint',replay)]:
        np.testing.assert_allclose(paired['weighted_minus_'+label],
                                   paired.weighted_km-df.loc[paired.index].error_km,atol=1e-6)

def test_double_ppml_and_conditional_compatibility():
    h=pd.read_csv(RESULTS/'historical.csv').set_index('name')
    sweep=pd.read_csv(RESULTS/'historical_sweep.csv')
    assert len(h)==15 and h.index.is_unique
    assert (h.zeta_abs_gap<1e-6).all() and (h.runner_up_zeta_abs_gap>.003).all()
    assert not sweep[['name','omitted']].duplicated().any()
    for name,f in sweep.groupby('name'):
        assert name not in f.omitted.to_list()
        best=abs(f.zeta-h.loc[name,'archived_zeta']).idxmin()
        assert f.loc[best,'omitted']==h.loc[name,'omitted']
    # At least one omitted-base sweep is recomputed from the raw matrix.
    try:
        from .historical import omitted_base_sweep
    except ImportError:
        from historical import omitted_base_sweep
    C,xy,names=fetch()
    xy[names.index('Hattus')]=np.nan
    r=pd.DataFrame(omitted_base_sweep(C,xy,names)).set_index('omitted')
    assert abs(r.loc['Salatuwar','zeta']-1.8149462)<1e-6
    assert r.loc['Salatuwar','pooled_with']=='Karahna|Tapaggas'
    s=pd.read_csv(RESULTS/'singlefit.csv').set_index('name')
    b=pd.read_csv(RESULTS/'restarts.csv').set_index('name')
    assert len(s)==len(b)==15
    assert (s.positive_negative_alpha==0).all()
    assert (b.extra_starts>0).equals(h.loss_gap>1e-4)
    assert (b.loss<=b.initial_loss+1e-9).all()
    for frame,column in [(s,'signed_error_km'),(b,'error_km')]:
        assert np.isfinite(frame[column]).all()
        # Check the score summaries against each run, allowing different
        # numerical libraries to choose different local minima.
        k='singlefit' if frame is s else 'restarts'
        report=json.loads((RESULTS/(k+'.json')).read_text())
        if frame is s: report=report['signed']
        assert abs(frame[column].median()-report['median_km'])<1e-6
