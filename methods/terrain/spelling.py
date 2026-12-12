"""Post-hoc B/P sensitivity on a different network built from archival itineraries.

Use separate normalized document groups instead of reverse-engineering which
edition contributed which count in the historical gravity matrix.
"""
import argparse
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from .run import Surface,ROOT,RESULT,TARGET,save
from .model import summarize

IDENTITY=ROOT.parent/'corpus'/'identity'/'results'


def document_edges(itin,normal):
    edges=defaultdict(set)
    for _,g in itin.groupby('itinerary',sort=False):
        assert g.tablet.nunique()==1
        name=normal[g.tablet.iloc[0]]
        edges[name].update((x,y) for x,y in zip(g.city,g.city.iloc[1:]) if x!=y)
    return edges


def evidence(archive,names):
    frame=pd.read_csv(archive/'admissible_regions/Input/merged_itinerary.csv',
                      usecols=['itinerary','tablet','city'])
    labels=pd.read_csv(IDENTITY/'itineraries.csv')
    keys=dict(zip(labels.tablet,labels.normalized))
    link=pd.read_csv(IDENTITY/'spelling_paths.csv',keep_default_na=False)
    assert set(link.itinerary)==set(frame.loc[frame.city==TARGET,'itinerary'])
    groups=document_edges(frame,keys)
    known=link[link.method=='full_label'].drop_duplicates('normalized')
    forms=dict(zip(known.normalized,known.initial))
    # No target-containing document contributes an anchor-to-anchor likelihood.
    trips=defaultdict(Counter)
    ids=defaultdict(set)
    alist=[]
    for k,pairs in sorted(groups.items()):
        belongs=any(TARGET in pair for pair in pairs)
        form=forms.get(k,'unresolved') if belongs else 'training'
        if belongs:
            ids[form].add(k)
        for i,j in sorted(pairs):
            if (i in names or i==TARGET) and (j in names or j==TARGET):
                if belongs and TARGET not in (i,j):
                    continue
                trips[form][(i,j)]+=1/len(pairs)
                if belongs:
                    alist.append(dict(normalized=k,form=form,origin=i,destination=j,
                                      weight=1/len(pairs)))
    save(alist,'spelling_edges.csv')
    return trips,ids,groups


def main(archive):
    seed=pd.read_csv(ROOT.parent/'baseline'/'inputs'/'anchors.csv')
    xy=seed[['lon','lat']].to_numpy()
    names=list(seed.name)
    docs,ids,groups=evidence(archive,names)
    surface=Surface(archive/'roadknots'/'Input','primary',names,xy)
    # Negative control for the alternative document-weighted construction. All
    # query-bearing documents are removed from training separately in each fold.
    folds=[]
    for q in [*names,TARGET]:
        domain=names if q!=TARGET else [*names,TARGET]
        anchors=[k for k in domain if k!=q]
        M=pd.DataFrame(0.,index=domain,columns=domain)
        for _,pairs in sorted(groups.items()):
            relevant=any(q in pair for pair in pairs)
            for i,j in sorted(pairs):
                if i in domain and j in domain and (not relevant or q in (i,j)):
                    M.loc[i,j]+=1/len(pairs)
        for arm in ['A','B']:
            recs,ps,meta=surface.fit_fold(M,q,anchors,arm)
            folds.append(surface.score(q,recs@ps,meta,'alternative_network',arm))
    save(folds,'spelling_network_folds.csv')
    summaries=[];mixtures=[]
    for omit in [None,'Ulama','Salatuwar']:
        anchors=[n for n in names if n!=omit]
        scenario='drop_'+omit if omit else 'retain'
        arrays={}
        for label,forms in [('P',['P']),('B',['B']),('pooled',['B','P']),
                           ('pooled_mixed',['B','P','mixed']),
                           ('all_labels',['B','P','mixed','none','unresolved'])]:
            v=docs['training'].copy()
            for form in forms:
                v.update(docs[form])
            F=pd.DataFrame(0.,index=names+[TARGET],columns=names+[TARGET])
            for (i,j),count in v.items():
                F.loc[i,j]=count
            recs,ps,meta=surface.fit_fold(F,TARGET,anchors,'B')
            ll=recs@ps
            arrays[label]=summarize(ll,surface.cells,surface.area,False).mass
            meta['labels_before_anchor_filter']=sum(len(ids[k]) for k in forms)
            summaries.append(surface.score(TARGET,ll,meta,scenario,label))
        # Retain both geography surfaces. Do not average their point estimates.
        for merge in [0.,.25,.5,.75,1.]:
            p=(1-merge)*arrays['P']+merge*arrays['pooled']
            w=p[surface.cells[:,0]<32.5].sum()
            e=p[surface.cells[:,0]>=34.5].sum()
            mixtures.append(dict(scenario=scenario,merge_weight=merge,west=w,central=1-w-e,east=e))
    full=next(r for r in summaries if r['model']=='all_labels' and r['experiment']=='retain')
    assert abs(full['west']-folds[-1]['west'])<1.e-6
    save(summaries,'spelling.csv')
    save(mixtures,'spelling_mixtures.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    main(p.parse_args().archive.resolve())
