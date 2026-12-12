"""Post hoc paired relocation, using a coarse stress grid rather than any new site."""
from terrain.run import Surface, TARGET
from terrain.model import SCALE
from pathlib import Path
import sys, numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parent
def main(archive):
    a=pd.read_csv(ROOT.parent/'baseline/inputs/anchors.csv').set_index('name')
    m=pd.read_csv(ROOT.parent/'baseline/inputs/flows.csv').pivot(index='origin',columns='destination',values='count').fillna(0.)
    W,S='Wahsusana','Salatuwar'
    probes=[(e,n) for e in (30,60,90) for n in (-30,0,30)]
    records=[]
    for e,n in [(None,None)]+probes:
        b=a.copy()
        if e is not None:
            b.loc[S]=a.loc[W]
            b.loc[W]=a.loc[W]+np.array([e,n])/SCALE
        s=Surface(archive/'roadknots/Input','primary',list(b.index),b.values)
        assert len(set(s.snap))==len(b)
        for drop in [[],['Ulama'],[W],[W,'Ulama']]:
            if W in drop and e not in [None,30]:continue
            if W in drop and n not in [None,0]:continue
            folds=[q for q in b.index if q not in (S,W,'Ulama')]
            for q in [TARGET]+folds:
                anchors=[k for k in b.index if k!=q and k not in drop]
                r,lp,meta=s.fit_fold(m,q,anchors,'B')
                out=s.score(q,r@lp,meta,'shift' if e else 'archive','B')
                out.update(east_km=e if W not in drop else None,north_km=n if W not in drop else None,
                           omit='+'.join(drop) or 'none')
                records.append(out)
    frame=pd.DataFrame(records)
    assert not frame.failed.any()
    frame.to_csv(ROOT/'anchor_change_folds.csv',index=False,float_format='%.8g')
    key=['experiment','east_km','north_km','omit']
    agg=frame[frame.name!=TARGET].groupby(key,dropna=False).agg(median_km=('error_km','median'),covered=('covered','sum'),n=('name','size'))
    scores=frame[frame.name==TARGET][key+['west','central','east','query_trips']].merge(agg.reset_index(),on=key)
    assert (scores.n==12).all() and len(scores)==24
    assert abs(scores.iloc[0].west-.981518)<1e-5
    scores.to_csv(ROOT/'anchor_change.csv',index=False,float_format='%.8g')
    print(scores.round(4))
if __name__=='__main__':main(Path(sys.argv[1]))
