"""Extract canonical gravity inputs from the Harvard deposit, version 1.0."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
INP=ROOT/'inputs'
OUT=ROOT/'results'
SUB='estimate/results/ancient/v20170924/twostep/noc/qa01Dropma02Known'

def prepare(source):
    raw=source/'raw/ancient'
    coords=pd.read_csv(raw/'coordinates.csv')
    ids=pd.read_csv(source/'process/ancient/id.csv')
    raw_matrix=pd.read_csv(raw/'anccities_trade_iticount_for_inverse_gravity.csv')
    net_import=raw_matrix.groupby('anccityid2').iticount.sum()
    assert len(raw_matrix)==756 and raw_matrix.iticount.sum()==405
    isolated=ids[ids.id_old.isin(net_import[net_import==0].index)]
    assert set(isolated.id)=={'am01','ur01'}
    complement=raw_matrix.loc[~raw_matrix.anccityid1.isin(isolated.id_old)]
    assert complement.iticount.sum()==391
    keep=ids.loc[ids.id_old.isin(net_import[net_import>0].index)&(ids.id!='qa01')]
    sample=coords.merge(keep, left_on='name',right_on='city_name')
    sample.loc[sample.name=='Mamma','cert']=2
    names=sample.name.to_list()
    anchor=sample.loc[sample.cert<3,['name','long_x','lat_y']].copy()
    anchor.columns=['name','lon','lat']
    anchor[['lon','lat']]=np.rad2deg(anchor[['lon','lat']])
    by_id=sample.set_index('id_old').name.to_dict()
    flows=pd.DataFrame(dict(origin=raw_matrix.anccityid1.map(by_id),
                            destination=raw_matrix.anccityid2.map(by_id),count=raw_matrix.iticount))
    flows=flows.dropna(subset=['origin','destination']).query('origin != destination').copy()
    assert len(names)==25 and len(anchor)==15 and len(flows)==600
    assert not flows.duplicated(subset=['origin','destination']).any()
    assert (flows['count']>=0).all()
    assert np.equal(flows['count']%1,0).all()
    flows['count']=flows['count'].astype(int)
    assert flows['count'].sum()==380 and (flows['count']>0).sum()==114
    assert flows['count'].max()==23
    assert anchor.lat.between(35,43).all()
    INP.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    anchor.sort_values('name').to_csv(INP/'anchors.csv',index=False,float_format='%.14g')
    flows.sort_values(['origin','destination']).to_csv(INP/'flows.csv',index=False)
    print('flows',flows['count'].sum(),(flows['count']>0).sum(),flows['count'].max())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    prepare(p.parse_args().source)
