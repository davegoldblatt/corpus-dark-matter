"""Run Eq. (6) and (8) from the count matrix, then score against the deposit."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
try:
    from .replicate import OUT,fetch
    from .prepare import SUB
    from .gravity import fit_fold,SCALE,city_size
except ImportError:
    from replicate import OUT,fetch
    from prepare import SUB
    from gravity import fit_fold,SCALE,city_size

def run(source,starts,seed):
    C,xy,names=fetch()
    ref=names.index('Kanes')
    info,a,est,cov=fit_fold(C,xy,None,ref,[27,36],[45,42],starts,seed)
    size=city_size(a,est,info['zeta'])
    size=size*100/size[ref]
    output=pd.DataFrame(dict(name=names,alpha_fit=a,size_fit=size)).set_index('name')
    main=source/SUB/'main'
    old=pd.read_csv(main/'cities.csv').set_index('city_name').reindex(names)
    coords=pd.read_csv(main/'coordinates.csv').set_index('city_name').reindex(names)
    output['alpha_archive']=old.alpha
    output['size_archive']=100*old['size']/old['size'].loc['Kanes']
    output['distance_from_archived_fit_km']=np.linalg.norm((est-coords[['longitude','latitude']].values)*SCALE,axis=1)
    output.to_csv(OUT/'full_comparison.csv',float_format='%.12g')
    info['archived_loss']=float(np.loadtxt(main/'obj_val.csv'))
    info['seed']=seed
    info['median_difference_km']=output['distance_from_archived_fit_km'].median()
    info['max_difference_km']=output['distance_from_archived_fit_km'].max()
    print(info)
    (OUT/'full_fit.json').write_text(json.dumps(info,default=lambda v:v.item(),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--starts',type=int,default=120)
    p.add_argument('--seed',type=int,default=20190313)
    args=p.parse_args()
    run(args.source,args.starts,args.seed)
