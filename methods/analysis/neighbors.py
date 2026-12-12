"""Three deterministic neighborhood baselines. Always train on the other anchors."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares

D=Path(__file__).resolve().parent
SCALE=np.array([np.cos(np.deg2rad(37.9)),1.])*10000/90
def predict(X,edges,tr):
    w=tr>0
    if not w.any():
        return X.mean(0), X.mean(0), X.mean(0), np.nan, "isolated"
    mu=X[w].mean(0)
    wt=np.average(X[w],axis=0,weights=tr[w])
    i,j=np.where(np.triu(edges,1)>0)
    x=1/edges[i,j]
    c=(x@np.linalg.norm(X[i]-X[j],axis=1))/(x@x)
    if w.sum()<3:
        return mu,wt,wt,c,"fewer than three"
    bounds=np.array([[27.,35.],[42.,42.5]])*SCALE
    candidates=np.concatenate(([mu,wt,X.mean(0)],np.array([[i,j] for i in [29,34,39] for j in [36,39,41]])*SCALE))
    def residual(pos):
        return np.linalg.norm(X[w]-pos,axis=1)-c/tr[w]
    results=[least_squares(residual,z,bounds=bounds,ftol=1e-12,xtol=1e-12,max_nfev=800) for z in candidates]
    best=min(results,key=lambda a:a.cost)
    assert best.success
    return mu,wt,best.x,c,"none"

def run():
    coords=pd.read_csv(D.parent/'baseline/inputs/anchors.csv').set_index('name')[['lon','lat']]
    df=pd.read_csv(D.parent/'baseline/inputs/flows.csv')
    F=df.pivot(index='origin',columns='destination',values='count').fillna(0)
    assert len(coords)==15 and F.values.sum()==380 and (F.values>0).sum()==114
    M=F+F.T
    rows=[]
    for town in coords.index:
        others=coords.drop(town)
        y=M.loc[town,others.index].to_numpy()
        U,V,W,c,why=predict(others.values*SCALE,M.loc[others.index,others.index].values,y)
        # Open the answer only after all predictors are available
        truth=coords.loc[town].values*SCALE
        errors=[float(np.linalg.norm(pt-truth)) for pt in [U,V,W]]
        rows.append([town,int((y>0).sum()),int(y.sum()),*errors,c,why])
    scores=pd.DataFrame(rows,columns=['name','partners','linked_count','centroid_km','weighted_km','inverse_km','coefficient','inverse_fallback'])
    scores.to_csv(D/'neighbors.csv',index=False,float_format='%.6f')
    print(scores.iloc[:,3:6].agg(['mean','median']))
    inventory=[]
    for name in M.index.difference(coords.index):
        y=M.loc[name,coords.index]; z=y[y>0].sort_values(ascending=False)
        inventory.append([name,len(z),int(z.sum()),int(M.loc[name].sum()),', '.join(f'{i} ({v:g})' for i,v in z.items())])
    pd.DataFrame(inventory,columns=['town','distinct_known','known_flow_count','total_flow_count','pooled_links']).to_csv(D/'candidate_screen.csv',index=False)
if __name__=='__main__': run()
