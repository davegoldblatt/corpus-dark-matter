"""Exploratory geography sensitivity. Only broad summaries leave this module.

This does not alter the frozen primary comparisons in run.py.
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from .run import Surface,ROOT,RESULT,TARGET,route_groups,save
from .model import SCALE,summarize


def settings(names,truth,archive):
    inv=pd.read_csv(archive/'admissible_regions/Input/anccity_inventoryV2.csv').set_index('anccity')
    routes=pd.read_csv(archive/'admissible_regions/Input/merged_itinerary.csv')
    ref=routes[['city','long_x','lat_y']].drop_duplicates().set_index('city')
    assert ref.index.is_unique
    rows=[]
    for label,p in zip(names,truth):
        r=ref.loc[label,['long_x','lat_y']].to_numpy()
        rows.append({'anchor':label,'itinerary_position_recorded':np.isfinite(r).all(),
                     'separation_km':np.linalg.norm((p-r)*SCALE)})
    save(rows,'anchor_audit.csv')
    yield 'structural',truth
    for label,keys in [('itinerary',['Salatuwar']),('F_Sal',['Salatuwar']),
                       ('F_Ula',['Ulama']),('F_Wah',['Wahsusana']),
                       ('F_trio',['Salatuwar','Ulama','Wahsusana']),
                       ('B_trio',['Salatuwar','Ulama','Wahsusana'])]:
        xy=truth.copy()
        for k in keys:
            if label=='itinerary':
                point=ref.loc[k,['long_x','lat_y']].to_numpy()
            else:
                suffix=label[:1].lower()
                point=inv.loc[k,['long_x_'+suffix,'lat_y_'+suffix]].to_numpy()
            xy[names.index(k)]=point
        yield label,xy


def main(archive):
    RESULT.mkdir(exist_ok=True)
    source=ROOT.parent/'baseline'/'inputs'
    anchor=pd.read_csv(source/'anchors.csv')
    names=list(anchor.name)
    truth=anchor[['lon','lat']].to_numpy()
    F=pd.read_csv(source/'flows.csv').pivot(index='origin',columns='destination',values='count').fillna(0.)
    inputs=archive/'roadknots/Input'
    frame=pd.read_csv(archive/'admissible_regions/Input/merged_itinerary.csv',
                      usecols=['itinerary','tablet','city'])
    # Use the comparison source, not the older inventory, for historical proposals.
    loc=pd.read_csv(archive/'raw/ancient/coordinates_forlanini_vs_barjamovic.csv').set_index('anccity').loc[TARGET]
    regions={a:loc[['long_x_'+a,'lat_y_'+a]].to_numpy() for a in ['bar','for']}
    orders=[]; summaries=[]; proposals=[]; mixtures=[]
    mass={}
    for kind,xy in settings(names,truth,archive):
        s=Surface(inputs,'primary',names,xy)
        supports={(proposal,r): np.linalg.norm((s.cells-x)*SCALE,axis=1)<=r
                  for proposal,x in regions.items() for r in (30,50,75)}
        for drop in ([],['Ulama'],['Salatuwar'],['Wahsusana']):
            anchors=[k for k in names if k not in drop]
            scenario='drop_'+drop[0] if drop else 'retain'
            recs,ps,meta=s.fit_fold(F,TARGET,anchors,'B')
            ll=recs@ps
            pred=summarize(ll,s.cells,s.area,False)
            mass[kind,scenario]=pred.mass
            row=s.score(TARGET,ll,meta,scenario,kind)
            summaries.append(row)
            for (proposal,r),good in supports.items():
                proposals.append({'anchors':kind,'scenario':scenario,
                        'proposal':proposal,'radius_km':r,'raw_mass':pred.mass[good].sum(),
                        'nominal_90pct_intersects':bool(pred.selected[good].any()),
                        'available_land_km2':s.area[good].sum()})
            selected,groups=route_groups(frame,TARGET,anchors)
            triples=sorted({a[2] for a in selected})
            filters=[('all',triples)]+[(' > '.join(x),[x]) for x in triples]
            for label,seq in filters:
                for tol in (2.6,3.6):
                    ok=s.compatible(TARGET,seq,tol)
                    for (proposal,r),good in supports.items():
                        orders.append({'anchors':kind,'scenario':scenario,
                            'proposal':proposal,'radius_km':r,'factor':tol,
                            'condition':label,'land_fraction_meeting_order':
                            s.area[good & ok].sum()/s.area[good].sum()})
    # Externally chosen scenario weights, not learned probabilities. Two separate
    # latent states, never an invented point halfway between the alternatives.
    for left,right in [('structural','itinerary'),('structural','F_Sal'),('B_trio','F_trio')]:
        for scenario in ('retain','drop_Ulama'):
            for w in (0.,.25,.5,.75,1.):
                p=(1-w)*mass[left,scenario]+w*mass[right,scenario]
                west=p[s.cells[:,0]<32.5].sum()
                east=p[s.cells[:,0]>=34.5].sum()
                mixtures.append({'first':left,'second':right,'scenario':scenario,'second_weight':w,
                                 'west':west,'central':1-west-east,'east':east})
    save(summaries,'geography.csv')
    save(proposals,'proposal_bands.csv')
    save(orders,'order_checks.csv')
    save(mixtures,'geography_mixtures.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    main(p.parse_args().archive.resolve())
