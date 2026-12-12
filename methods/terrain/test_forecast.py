"""Portable checks of the public aggregate forecasts. No private site data."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from .forecast import (RESULT, VARIANTS, directed_hours, envelopes, observed, decision,
                       controls, examples)


def test_direction_and_units():
    # Entries are flat-equivalent km. The third cell is the possible destination.
    s = SimpleNamespace(snap=[0, 1], inc=np.array([[0,10,15],[20,0,25]]),
                        out=np.array([[0,20,35],[10,0,45]]))
    actual = [(a,b,x[-1],d) for a,b,x,d in directed_hours(s)]
    assert actual == [('Kanes-P','Kanes-Hattus',3,2), ('P-Kanes','Hattus-Kanes',7,4),
                      ('Hattus-P','Hattus-Kanes',5,4), ('P-Hattus','Kanes-Hattus',9,2)]


def test_boundary_and_rounding():
    assert observed(7,8) == (6/9,8/7)
    with pytest.raises(ValueError):
        observed(7,1)
    r = [dict(zone='central', min_ratio=1., max_ratio=1.5),
         dict(zone='west', min_ratio=2., max_ratio=3.)]
    assert decision((1.5,2.),r)=='central+west'
    assert decision((1.6,1.9),r)=='neither'


def test_forward_ranges():
    rows = pd.read_csv(RESULT/'future_effort.csv')
    assert len(rows)==len(VARIANTS)*2*3*4
    assert set(rows.terrain)==set(VARIANTS)
    for stat in ('min','max'):
        np.testing.assert_allclose(rows[stat+'_h']/rows.control_h,rows[stat+'_ratio'])
    for _,g in rows.groupby(['leg','terrain','zone']):
        g = g.sort_values('radius_km')
        assert list(g.radius_km)==[30,50,75]
        assert g.min_h.is_monotonic_decreasing and g.max_h.is_monotonic_increasing
    data = rows.to_dict('records')
    ranges = list(envelopes(data))
    cases = list(examples(ranges))
    assert [r['compatible'] for r in cases]==[
        v for v in ('central','central+west','west','neither') for _ in range(2)]
    for suffix,expected in [('ratios',ranges),('examples',cases),('controls',list(controls(data)))]:
        saved = pd.read_csv(RESULT/('future_'+suffix+'.csv'))
        pd.testing.assert_frame_equal(saved,pd.DataFrame(expected),check_dtype=False,rtol=1.e-7)
    for f in RESULT.glob('future*.csv'):
        assert not any(col.startswith(('lat','lon','x_','y_')) for col in pd.read_csv(f).columns)
