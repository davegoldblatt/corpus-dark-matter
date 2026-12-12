"""Compare each gravity run with the frozen known-partner baselines."""
import json
import pandas as pd
try:
    from .replicate import OUT
except ImportError:
    from replicate import OUT

def run():
    neighbors=pd.read_csv(OUT.parents[1]/'analysis/neighbors.csv').set_index('name')
    assert len(neighbors)==15 and neighbors.index.is_unique
    methods=['single','joint','refit']
    summary={}
    frame=neighbors[['centroid_km','weighted_km','inverse_km']].copy()
    for method in methods:
        r=pd.read_csv(OUT/(method+'.csv')).set_index('name')
        assert r.index.is_unique and set(r.index)==set(frame.index)
        frame[method+'_km']=r.error_km
        d=frame.weighted_km-frame[method+'_km']
        frame['weighted_minus_'+method]=d
        summary[method]=dict(
            mean_gain_km=float(d.mean()),median_gain_km=float(d.median()),
            count_better=int((d>0).sum()),count_worse=int((d<0).sum()),
            count_tied=int((d==0).sum()),
            gains_over_ten_km=int((d>10).sum()),
            losses_over_ten_km=int((d< -10).sum()),
            ties_within_one_km=int((abs(d)<=1).sum()),
            hits=int(r.covered.sum()),evaluable=int(r.covered.notna().sum()),
            median_area_km2=float(r.area_km2.median()))
    for key in ['centroid','weighted','inverse']+methods:
        summary.setdefault(key,{}).update(median_km=float(frame[key+'_km'].median()),
                                          mean_km=float(frame[key+'_km'].mean()))
    summary['note']='Gain = weighted centroid error minus method error, per city. Positive favors gravity. Shared folds preclude an independent-trials interpretation.'
    frame.to_csv(OUT/'paired.csv',float_format='%.10g')
    (OUT/'paired.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': run()
