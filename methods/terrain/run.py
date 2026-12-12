"""Fixed-anchor recovery invoked by reproduce.py in models and all modes."""
from pathlib import Path
import argparse, json, hashlib, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from .model import SCALE,fit,log_probabilities,summarize,thinning,SEED

ROOT=Path(__file__).resolve().parent
RESULT=ROOT/'results'


def evaluate(pred,truth,truth_i):
    return {'error_km':float(np.linalg.norm(pred.point-truth*SCALE)),
            'area_km2':float(pred.area),
            'covered':int(truth_i>=0 and pred.selected[truth_i])}


def summarize_region(pred,cells):
    # Export broad bands only, never the modal point for an unresolved town.
    bins=np.digitize(cells[:,0],[32.5,34.5])
    mass=np.bincount(bins,weights=pred.mass,minlength=3)
    return {'west':mass[0], 'central':mass[1], 'east':mass[2],
            'area_km2':pred.area}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


TARGET='Purushaddum'


class Surface:
    """Travel matrix to and from each anchor. Richer physical grid than candidate set."""
    def __init__(self,inputs,variant,names,truth,refmask=None):
        from .gis import graph
        from scipy.sparse.csgraph import dijkstra
        start=time.perf_counter()
        G,xy,areas,mask,stats=graph(inputs,variant)
        stats['build_seconds']=time.perf_counter()-start
        if refmask is not None:
            assert np.all(mask[refmask])
            mask=refmask
        self.mask=mask
        self.cells=xy[mask]
        self.area=areas[mask]
        self.names=names
        self.lookup={n:i for i,n in enumerate(names)}
        self.truth=truth
        self.variant=variant
        nearest=cKDTree(xy*SCALE).query(truth*SCALE)[1]
        idx=np.full(len(xy),-1)
        idx[mask]=np.arange(mask.sum())
        self.truth_i=idx[nearest]
        snap_delta,self.snap=cKDTree(self.cells*SCALE).query(truth*SCALE)
        start=time.perf_counter()
        nodes=np.flatnonzero(mask)[self.snap]
        self.inc=dijkstra(G,indices=nodes,directed=True)[:,mask]/720
        self.out=dijkstra(G.T.tocsr(),indices=nodes,directed=True)[:,mask]/720
        stats['dijkstra_seconds']=time.perf_counter()-start
        assert np.isfinite(self.inc).all() and np.isfinite(self.out).all()
        np.testing.assert_allclose(self.inc[:,self.snap],self.out[:,self.snap].T,
                                   atol=1.e-7)
        self.flat=cdist(self.cells[self.snap]*SCALE,self.cells*SCALE)
        stats['query_rows']=int(2*len(nodes))
        stats['cache_bytes']=self.inc.nbytes+self.out.nbytes
        stats['paired_grid_cells']=len(self.cells)
        stats['graph_bytes']=G.data.nbytes+G.indptr.nbytes+G.indices.nbytes
        stats['snap_km']=dict(zip(names,snap_delta.tolist()))
        stats['masked_truth']=[n for n,j in zip(names,self.truth_i) if j<0]
        stats['max_direction_difference_equiv_km']=np.max(
             abs(self.inc[:,self.snap]-self.out[:,self.snap]))
        self.stats=stats

    def fit_fold(self,counts,query,anchors,metric,omit=()):
        # All held-out rows of the cost matrices are discarded BEFORE fitting.
        rows=np.array([self.lookup[k] for k in anchors],int)
        if metric=='A':
            inc=out=self.flat[rows]
        elif metric=='B':
            inc=self.inc[rows]
            out=self.out[rows]
        else:
            raise ValueError(metric)
        c=counts.loc[anchors,anchors].to_numpy()
        usable=~np.eye(len(anchors),dtype=bool)
        allowed=np.ones(len(anchors),bool)
        for group in omit:
            within=np.array([a in group for a in anchors])
            usable[np.ix_(within,within)]=False
            if query in group:
                allowed[within]=False
        fitted=fit(c,inc[:,self.snap[rows]],usable)
        logps=log_probabilities(fitted,inc,out,allowed)
        recs=np.r_[counts.loc[anchors,query].to_numpy()[allowed],
                   counts.loc[query,anchors].to_numpy()[allowed]]
        meta={'name':query,'training_trips':c[usable].sum(),
              'training_dyads':int(usable.sum()),'eligible_anchors':int(allowed.sum()),
              'linked_anchors':int(((recs[:len(recs)//2]+recs[len(recs)//2:])>0).sum()),
              'query_trips':recs.sum(),'exponent':fitted.exponent,
              'max_abs_score':fitted.score_max}
        return recs,logps,meta

    def score(self,query,ll,meta,scenario,model):
        base={**meta,'experiment':scenario,'model':model}
        if not np.isfinite(ll).any():
            return dict(base,failed=True,covered=0,snapped_covered=0)
        pred=summarize(ll,self.cells,self.area,query!=TARGET)
        base.update(failed=False,mass90=float(pred.mass[pred.selected].sum()))
        if query==TARGET:
            return dict(base,**summarize_region(pred,self.cells))
        i=self.lookup[query]
        return dict(base,snapped_covered=int(pred.selected[self.snap[i]]),
                    **evaluate(pred,self.truth[i],self.truth_i[i]))

    def leg(self,i,j,query):
        if i==query:
            return self.out[self.lookup[j]]
        elif j==query:
            return self.inc[self.lookup[i]]
        return self.inc[self.lookup[i],self.snap[self.lookup[j]]]

    def compatible(self,query,triples,multiplier):
        good=np.ones(len(self.cells),bool)
        for a,b,c in triples:
            good &= ((self.leg(a,b,query)+self.leg(b,c,query)) <=
                     multiplier*self.leg(a,c,query))
        return good


def route_groups(frame,query,anchors):
    universe=set(anchors)|{query}
    selected=[]
    for i,group in frame.groupby('itinerary',sort=False):
        route=list(group.city)
        for triple in zip(route,route[1:],route[2:]):
            if query in triple and len(set(triple))==3 and set(triple)<=universe:
                selected.append((int(i),group.tablet.iloc[0],triple))
    groups=[set(frame.loc[frame.tablet==t,'city']) for t in sorted({a[1] for a in selected})]
    return selected,groups


def recycled(surface,F,q,anchors,frame,rows,trail,scenario,branch=False):
    if branch:
        # Explicitly hypothetical branch reconstruction, never extra counts.
        bundle=frame.loc[frame.itinerary==119,'tablet'].iloc[0]
        groups=[set(frame.loc[frame.tablet==bundle,'city'])|{q}]
        assert groups[0]=={'Wahsusana','Kanes','Salatuwar','Ulama',TARGET}
        cases={'E0':[], 'E_sal':[('Wahsusana','Salatuwar',q)]}
        if 'Ulama' in anchors:
            cases['E_ul']=[('Wahsusana','Ulama',q)]
            cases['E_both']=cases['E_sal']+cases['E_ul']
        filters=[(model,triples,2.6) for model,triples in cases.items()]
    else:
        selected,groups=route_groups(frame,q,anchors)
        for i,tablet,triple in selected:
            trail.append({'scenario':scenario,'query':q,'itinerary':i,'tablet':tablet,
                          'origin':triple[0],'via':triple[1],'destination':triple[2]})
        triples=[a[-1] for a in selected]
        filters=[('D0',[],2.6),('D',triples,2.6),('D3.6',triples,3.6)]
    recs,logps,meta=surface.fit_fold(F,q,anchors,'B',groups)
    baseline=recs@logps
    for model,triples,multiplier in filters:
        good=surface.compatible(q,triples,multiplier)
        m=dict(meta,withheld_tablets=len(groups),triples=len(triples),
               compatible_fraction=surface.area[good].sum()/surface.area.sum())
        rows.append(surface.score(q,np.where(good,baseline,-np.inf),m,scenario,model))


def scenarios(surface,F,frame,folds,target,trail,draws):
    names=surface.names
    cap=int(F.loc[names,TARGET].sum()+F.loc[TARGET,names].sum())
    for q in [*names,TARGET]:
        is_target=q==TARGET
        rows=target if is_target else folds
        original=[a for a in names if a!=q]
        if surface.variant=='primary':
            specs=[('primary',1.,None),('kanes_half',.5,None),('kanes_zero',0.,None)]
            if is_target:
                specs.extend(('drop_'+n,1.,n) for n in names if
                             F.loc[q,n]+F.loc[n,q]>0 or n=='Ulama')
        else:
            specs=[(surface.variant,1.,None)]
        for spec,weight,drop in specs:
            anchors=[a for a in original if a!=drop]
            c=F.copy()
            if weight!=1.:
                c.loc['Kanes',:]*=weight
                c.loc[:,'Kanes']*=weight
            for arm in (['B'] if spec=='no_rivers' else ['A','B']):
                recs,logps,meta=surface.fit_fold(c,q,anchors,arm)
                ll=recs@logps
                result=surface.score(q,ll,meta,spec,arm)
                rows.append(result)
                if spec=='primary':
                    rows.append(surface.score(q,ll/2,meta,'half_likelihood',arm))
                    if arm=='B':
                        # No independently dated, provenance-disjoint additions.
                        rows.append(dict(result,model='C'))
                    if not is_target:
                        reps=thinning(recs,cap,SEED+names.index(q))
                        if len(reps)==1:
                            draws.append(dict(result,experiment='capped',draw=0))
                        else:
                            for j,d in enumerate(reps):
                                row=surface.score(q,d@logps,dict(meta,query_trips=cap),'capped',arm)
                                draws.append(dict(row,draw=j))
            if spec in ('primary','drop_Ulama'):
                recycled(surface,F,q,anchors,frame,rows,trail,spec)
                if is_target:
                    recycled(surface,F,q,anchors,frame,rows,trail,spec,True)


def save(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(RESULT/name,index=False,float_format='%.10g')
    return df


def paired(df,x,y,experiment='primary'):
    part=df[df.experiment==experiment]
    if not (len(part[part.model==x]) and len(part[part.model==y])):
        return None
    left=part[part.model==x].set_index('name')
    right=part[part.model==y].set_index('name').loc[left.index]
    assert len(left)==len(right)==15
    diff=left.error_km-right.error_km
    info={'experiment':experiment,'before':x,'after':y,'paired':diff.notna().sum(),
          'wins':int((diff>1.e-6).sum()),'ties':int((diff.abs()<=1.e-6).sum()),
          'median_paired_gain_km':diff.median(),'median_before_km':left.error_km.median(),
          'median_after_km':right.error_km.median(),'coverage_before':int(left.covered.sum()),
          'coverage_after':int(right.covered.sum()),'area_before':left.area_km2.median(),
          'area_after':right.area_km2.median()}
    info['passes_numeric_guards']=bool(info['paired']==15 and info['wins']>=12 and
            info['median_paired_gain_km']>=10 and info['coverage_after']>=
            max(12,info['coverage_before']) and info['area_after']<=info['area_before'])
    return info


def main(archive):
    from .gis import graph
    start=time.perf_counter()
    RESULT.mkdir(exist_ok=True)
    source=ROOT.parent/'baseline'/'inputs'
    files=[source/'anchors.csv',source/'flows.csv',archive/'admissible_regions/Input/merged_itinerary.csv']
    inputs=archive/'roadknots'/'Input'
    records=pd.read_csv(files[0])
    names=list(records.name)
    assert len(names)==len(set(names))==15 and TARGET not in names
    truth=records[['lon','lat']].to_numpy()
    F=pd.read_csv(files[1]).pivot(index='origin',columns='destination',values='count')
    assert F.shape==(25,25) and F.isna().sum().sum()==25
    F=F.fillna(0.).astype(float)
    assert F.to_numpy().sum()==380 and F.to_numpy().trace()==0
    frame=pd.read_csv(files[2],usecols=['itinerary','tablet','city'])
    files+=sorted(x for x in inputs.rglob('*') if x.suffix in {'.dbf','.shp','.asc','.xlsx'})
    inventory={p.name:digest(p) for p in files}
    folds=[];target=[];trail=[];draws=[];bench={}
    for k in ('primary','archive','no_rivers'):
        surface=Surface(inputs,k,names,truth,mask if k=='no_rivers' else None)
        if k=='primary':
            mask=surface.mask
        bench[k]=surface.stats
        scenarios(surface,F,frame,folds,target,trail,draws)
    df=save(folds,'folds.csv')
    save(target,'regions.csv')
    save(trail,'reused_orderings.csv')
    d=save(draws,'thinning.csv')
    thin=d.groupby(['name','model','experiment'],as_index=False).mean(numeric_only=True)
    # Thinning summaries are within-city means. No independent replicate claim.
    frames=[paired(df,'A','B',key) for key in
            ['primary','kanes_half','kanes_zero','half_likelihood','archive']]
    frames+=[paired(df,'B','C'),paired(df,'D0','D'),paired(df,'D0','D3.6')]
    alt=df[df.experiment.isin(['primary','no_rivers']) & (df.model=='B')].copy()
    alt['model']=alt['experiment']
    alt['experiment']='barrier_sensitivity'
    frames.append(paired(alt,'primary','no_rivers','barrier_sensitivity'))
    save(frames,'comparisons.csv')
    save(thin.to_dict('records'),'thinning_by_city.csv')
    profile={'graph':bench,'hashes':inventory,'total_seconds':time.perf_counter()-start,
             'source_trip_total':int(F.to_numpy().sum()),
             'anchor_training_trips_all15':int(F.loc[names,names].to_numpy().sum()),
             'target_anchor_trip_total':int(F.loc[names,TARGET].sum()+F.loc[TARGET,names].sum())}
    (RESULT/'runtime.json').write_text(json.dumps(profile,indent=2)+'\n')
    print(pd.DataFrame(frames).to_string(index=False))
    print('Runtime %.2f s'%profile['total_seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    main(p.parse_args().archive.resolve())
