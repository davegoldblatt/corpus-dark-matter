"""Extra deterministic starts when the historical objective is missed.

This is a numerical compatibility test. The decision to continue is based
only on the objective gap to the archived fit, never on location error.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import pandas as pd
import numpy as np
try:
    from .historical import fetch, fit, OUT
except ImportError:
    from historical import fetch, fit, OUT

def run(starts,seed,workers):
    scores=pd.read_csv(OUT/'historical.csv').set_index('name')
    _,_,names=fetch()
    tasks=[(names.index(label),starts,seed) for label in scores.index[scores.loss_gap>1e-4]]
    best=scores.copy()
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=[s[0] for s in pool.map(fit,tasks)]
        other=pd.DataFrame(rows).set_index('name')
        use=other.index[other.loss < scores.loc[other.index].loss]
        best.loc[use,:]=other.loc[use,best.columns]
    best['initial_loss']=scores.loss
    best['initial_error_km']=scores.error_km
    best['extra_starts']=np.where(scores.loss_gap>1e-4,starts,0)
    best.to_csv(OUT/'restarts.csv',float_format='%.12g')
    stats=dict(extra_starts=starts,seed=seed,number_researched=len(tasks),
               n_improved=int((best.loss<best.initial_loss).sum()),median_km=float(best.error_km.median()),
               within_1e_4_loss=int((best.loss_gap.abs()<1e-4).sum()),
               median_absolute_loss_gap=float(best.loss_gap.abs().median()),
               within_1km_error=int(((best.error_km-best.archived_error_km).abs()<1).sum()))
    (OUT/'restarts.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--starts',type=int,default=240)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=20190924)
    args=p.parse_args()
    run(args.starts,args.seed,args.workers)
