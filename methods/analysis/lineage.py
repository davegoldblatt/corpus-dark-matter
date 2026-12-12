"""Reconstruct trip candidates from the separate 2019 itinerary file.
This reconciles multisets, not individual records or undisclosed author choices.
Use reproduce.py audit for the count audit or reproduce.py models for terrain sensitivity.
"""
import csv, itertools as it, json, re, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from terrain.run import Surface, TARGET
HERE=Path(__file__).resolve().parent
B=HERE.parent/'baseline/inputs'
def norm(label):
    return re.sub('[^a-z0-9]','',label.casefold())
def read(archive):
    f=pd.read_csv(archive/'admissible_regions/Input/merged_itinerary.csv')
    tabs=defaultdict(list)
    for k,g in f.groupby('itinerary',sort=False):
        assert g.tablet.nunique()==1
        key=(norm(g.tablet.iloc[0]),tuple(g.city))
        tabs[key].append(int(k))
    return f,tabs
def events(tabs,only_adjacent=False,exclude=(),unit=False,restore=False):
    # One record per label (all letters with same normalized string are pooled).
    legs=defaultdict(Counter)
    for (label,seq),ids in tabs.items():
        if set(ids).intersection(exclude):continue
        a=list(dict.fromkeys(seq))
        if restore and ids[0] in [119,120]:a.append(TARGET)
        pairs=iter(zip(a,a[1:])) if only_adjacent else it.combinations(a,2)
        legs[label].update(pairs)
    if unit:
        for k in legs:
            s=sum(legs[k].values())
            legs[k]=Counter({pair:v/s for pair,v in legs[k].items()})
    return legs
def undir(z):
    c=Counter()
    for (a,b),v in z.items():c[tuple(sorted([a,b]))]+=v
    return c
def frame(z,names):
    out=pd.DataFrame(0.,index=names,columns=names)
    for (a,b),v in z.items():
        if a in names and b in names:out.at[a,b]=v
    return out
def audit(archive):
    f,tabs=read(archive)
    names=pd.read_csv(archive/'process/ancient/id.csv').set_index('id_old').city_name.to_dict()
    raw=pd.read_csv(archive/'raw/ancient/anccities_trade_iticount_for_inverse_gravity.csv')
    z=Counter({(names[a],names[b]):int(v) for a,b,c,d,v in raw.values if v})
    groups=events(tabs)
    g=sum(groups.values(), Counter())
    keys=sorted(set(z)|set(g))
    def detail(a,b):
        return dict(origin=a,destination=b,official=z[a,b],rebuilt=g[a,b],
            delta=g[a,b]-z[a,b],pair_delta=g[a,b]+g[b,a]-z[a,b]-z[b,a])
    pd.DataFrame([detail(a,b) for a,b in keys]).to_csv(HERE/'direction_audit.csv',index=False)
    data=[]
    for (l,seq),ids in tabs.items():
        stops=list(dict.fromkeys(seq))
        data.append(dict(tablet=f[f.itinerary==ids[0]].tablet.iloc[0],key=l,ids=' '.join(map(str,ids)),
            cities=' > '.join(seq),links=len(stops)*(len(stops)-1)//2,
            target=int(TARGET in seq),loop=int(len(stops)!=len(seq))))
    pd.DataFrame(data).to_csv(HERE/'route_ledger.csv',index=False)
    support=Counter(tuple(sorted(edge)) for t,v in events(tabs,only_adjacent=True).items() for edge in set(map(lambda e:tuple(sorted(e)),v)))
    cases=[]
    for pair in sorted(undir(z)):
        if TARGET in pair:
            p=next(x for x in pair if x!=TARGET)
            cases.append(dict(partner=p,official=undir(z)[pair],rebuilt=undir(g)[pair],adjacent_labels=support[pair],
                 links_to_target=z[p,TARGET],links_from_target=z[TARGET,p],recovered_to=g[p,TARGET],recovered_from=g[TARGET,p]))
    pd.DataFrame(cases).to_csv(HERE/'target_links.csv',index=False)
    result=dict(stops=len(f),itineraries=f.itinerary.nunique(),raw_labels=f.tablet.nunique(),label_keys=len(groups),
        route_keys=len(tabs),repeated_signatures=sum(len(v)-1 for v in tabs.values()),loops=sum(row['loop'] for row in data),
        raw_total=sum(z.values()),rebuilt_total=sum(g.values()),directed_overlap=sum((z&g).values()),
        unordered_overlap=sum((undir(z)&undir(g)).values()),excess_rebuilt=[[a,b,v] for (a,b),v in (undir(g)-undir(z)).items()],
        missing_rebuilt=[[a,b,v] for (a,b),v in (undir(z)-undir(g)).items()])
    assert result['unordered_overlap']==404 and result['directed_overlap']==359
    (HERE/'lineage.json').write_text(json.dumps(result,indent=2)+'\n')
    return tabs,groups
def measure(archive,tabs,groups):
    base=pd.read_csv(B/'flows.csv').pivot(index='origin',columns='destination',values='count').fillna(0.)
    A=pd.read_csv(B/'anchors.csv')
    anchors=list(A.name)
    s=Surface(archive/'roadknots/Input','primary',anchors,A[['lon','lat']].values)
    def make(g):return frame(sum(g.values(),Counter()),base.index)
    def sy(M):return (M+M.T)/2
    variants={'official':base,'rebuilt':make(groups),'undirected':sy(base),
              'one_vote_per_label':make(events(tabs,unit=True)),
              'adjacent_only':make(events(tabs,only_adjacent=True)),
              'adjacent_per_label':make(events(tabs,only_adjacent=True,unit=True)),
              'no_194':make(events(tabs,exclude=[194])),
              'fork_and_no_194_pooled':sy(make(events(tabs,unit=True,restore=True,exclude=[194]))),
              'caution_pooled':sy(make(events(tabs,unit=True,restore=True,exclude=[33,40,41,184,194,247,263,287])))}
    if (HERE/'december_input.csv').exists():
        variants['december']=pd.read_csv(HERE/'december_input.csv').set_index('origin').loc[base.index,base.index]
    results=[]
    for key,M in variants.items():
        for q in [TARGET]+anchors:
            names=[n for n in anchors if n!=q]
            r,lp,meta=s.fit_fold(M,q,names,'B')
            row=s.score(q,r@lp,meta,key,'B')
            results.append(row)
    out=pd.DataFrame(results)
    out.to_csv(HERE/'lineage_folds.csv',index=False,float_format='%.9g')
    bench=out[out.name!=TARGET].pivot(index='name',columns='experiment',values='error_km')
    res=out[out.name==TARGET].set_index('experiment')[['query_trips','linked_anchors','west','central','east']]
    res['median_error']=bench.median()
    res['paired_median_vs_official']=(-bench.sub(bench.official,axis=0)).median()
    res['wins_vs_official']=bench.lt(bench.official-1e-6,axis=0).sum()
    res['hits']=out[out.name!=TARGET].groupby('experiment').covered.sum()
    res.to_csv(HERE/'lineage_sensitivity.csv',float_format='%.8g')
    print(res.round(3).to_string())
    # Refit after removing each document cluster, retaining all other links.
    # Mask the answer for the target. No unseen coordinates enter this test.
    M=variants['rebuilt']
    diag=[]
    for t,edges in groups.items():
        mat=frame(edges,M.index)
        if mat.loc[TARGET,anchors].sum()+mat.loc[anchors,TARGET].sum()==0: continue
        r,lp,meta=s.fit_fold(M-mat,TARGET,anchors,'B')
        diag.append(s.score(TARGET,r@lp,meta,t,'B'))
    pd.DataFrame(diag).sort_values('west').to_csv(HERE/'target_leave_label_out.csv',index=False,float_format='%.8g')
    print('Range after removing a target-linked label:',min(x['west'] for x in diag),max(x['west'] for x in diag))
if __name__=='__main__':
    archive=Path(sys.argv[1])
    measure(archive,*audit(archive))
