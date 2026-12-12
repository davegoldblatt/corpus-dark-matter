import numpy as np
from scipy.optimize import check_grad
from .model import fit,objective,log_probabilities,logcost,geomedian,summarize,thinning


def test_loss_derivative():
    rng=np.random.default_rng(92)
    D=logcost(rng.uniform(10,500,(5,5)))
    c=rng.integers(0,30,(5,5))
    np.fill_diagonal(c,0)
    assert check_grad(lambda t:objective(t,c,D)[0],lambda t:objective(t,c,D)[1],
                      rng.normal(size=12))<1.e-3


def test_reversal_and_normalization():
    rng=np.random.default_rng(13)
    d=rng.uniform(10,500,(10,10))
    c=rng.poisson(2000/d**1.15)
    np.fill_diagonal(c,0)
    fit1=fit(c,d)
    fit2=fit(c.T,d.T)
    assert abs(fit1.exponent-fit2.exponent)<1.e-5
    assert np.max(abs(fit1.origin-fit2.destination))<1.e-5
    p=log_probabilities(fit1,d,d.T)
    q=log_probabilities(fit2,d.T,d)
    np.testing.assert_allclose(q,np.roll(p,10,axis=0),atol=1.e-5)
    np.testing.assert_allclose(np.exp(p[:10]).sum(0),1.)
    np.testing.assert_allclose(np.exp(p[10:]).sum(0),1.)


def test_area_ties():
    coord=np.array([[0.,0.],[1.,1.],[2.,0.]])
    p=summarize(np.zeros(3),coord,np.arange(1.,4.))
    assert p.area==6 and p.selected.all()
    np.testing.assert_allclose(p.mass,np.arange(1.,4.)/6)
    np.testing.assert_allclose(geomedian(coord,np.array([.1,.8,.1])),[1,1],atol=1.e-5)


def test_draws():
    r=np.array([3,4,12,5])
    a=thinning(r,4,128)
    assert a.shape==(50,4)
    assert np.array_equal(a,thinning(r,4,128))
    assert (a.sum(1)==4).all()
    assert (a<=r).all()


def test_queries_do_not_use_held_out_geometry():
    import pandas as pd
    from .run import Surface
    rng=np.random.default_rng(321)
    names=list('abcdefgh')
    s=Surface.__new__(Surface)
    s.names=names
    s.lookup={label:i for i,label in enumerate(names)}
    s.snap=np.arange(8)
    s.inc=rng.uniform(25,200,(8,40))
    s.out=rng.uniform(25,200,(8,40))
    s.out[:,:8]=s.inc[:,:8].T
    s.flat=(s.out+s.inc)*.5
    counts=rng.integers(0,5,(8,8)).astype(float)
    np.fill_diagonal(counts,0.)
    F=pd.DataFrame(counts,index=names,columns=names)
    anchors=names[1:]
    base=[s.fit_fold(F,names[0],anchors,k) for k in ('A','B')]
    # The hidden cell is a legitimate candidate. Only the row identifying it as
    # the query's location and its true anchor index must never be consulted.
    s.snap[0]=999999
    for cost in (s.inc,s.out,s.flat):
        cost[0]=np.nan
    for k,(r,p,m) in zip(('A','B'),base):
        r1,p1,m1=s.fit_fold(F,names[0],anchors,k)
        np.testing.assert_array_equal(r,r1)
        np.testing.assert_array_equal(p,p1)
        assert m==m1
    # A reused tablet censors both directions, including anchor-to-anchor links.
    omit=[{'a','c','d'}]
    recs,lp,_=s.fit_fold(F,'a',anchors,'B',omit)
    for i in omit[0]:
        for j in omit[0]:
            if i!=j:
                F.loc[i,j]=1.e5
    newrecs,newlp,_=s.fit_fold(F,'a',anchors,'B',omit)
    np.testing.assert_array_equal(newrecs,recs)
    np.testing.assert_array_equal(newlp,lp)


def test_vertical_units_and_water():
    from .gis import travel_seconds
    h=np.array([1000.]*7)
    z=np.array([20.,200.,500.,-9.,-5.,2.,212.5])
    w=np.array([120.,0.,200.,-7.,10.,-3.,0.])
    np.testing.assert_allclose(travel_seconds(h,z,w),
                               [1320.,320.,1320.,648.,4320.,4320.,295.])
    assert travel_seconds(h,z,w,archive=True)[1]==1120


def test_river_boundaries():
    from .gis import crossed_cells
    a,b=np.array([.5,.5]),np.array([3.1,1.4])
    hits=crossed_cells(a,b)
    np.testing.assert_array_equal(hits,[[0,0],[1,0],[1,1],[2,1],[3,1]])
    np.testing.assert_array_equal(hits,crossed_cells(b,a)[::-1])


def test_route_dedup():
    import pandas as pd
    from .run import route_groups
    frame=pd.DataFrame({'city':list('abcdabcaxcabd'),
                        'itinerary':[1]*4+[2]*3+[3]*3+[4]*3,
                        'tablet':['A']*7+['B']*3+['C']*3})
    selected,group=route_groups(frame,'a',['b','c'])
    assert selected==[(1,'A',('a','b','c')),(2,'A',('a','b','c'))]
    assert group==[set('abcd')]


def test_result_invariants():
    import pandas as pd
    from .run import RESULT
    f=pd.read_csv(RESULT/'folds.csv')
    main=f[f.experiment=='primary']
    assert set(main.groupby('model').size())=={15}
    assert not main.failed.any()
    assert not main.duplicated(['model','name']).any()
    assert main.mass90.min()>=.8999999
    cols=['query_trips','training_trips','exponent','error_km','area_km2','covered']
    a=main[main.model=='A'].set_index('name')[cols]
    b=main[main.model=='B'].set_index('name')[cols]
    c=main[main.model=='C'].set_index('name')[cols]
    pd.testing.assert_frame_equal(b,c)
    np.testing.assert_array_equal(a[['training_trips','query_trips']],
                                  b[['training_trips','query_trips']])
    assert (b.training_trips+b.query_trips==136).all()
    results=pd.read_csv(RESULT/'regions.csv')
    np.testing.assert_allclose(results[['west','central','east']].sum(axis=1),1.)
    assert 'point' not in results.columns


def test_grouped_alias_edges():
    import pandas as pd
    from .spelling import document_edges
    frame=pd.DataFrame({'city':list('abcdabccbc'),
                        'itinerary':[1]*4+[2]*3+[3]*3,
                        'tablet':['Siglum1']*4+['Siglum2']*3+['Other']*3})
    groups=document_edges(frame,{'Siglum1':'one','Siglum2':'one','Other':'two'})
    assert groups['one']=={('a','b'),('b','c'),('c','d')}
    assert groups['two']=={('c','b'),('b','c')}


def test_controls_and_regional_mixture():
    import pandas as pd
    from .run import RESULT
    f=pd.read_csv(RESULT/'regions.csv')
    pairs=f[f.experiment=='primary'].set_index('model')
    assert pairs.loc['D','compatible_fraction']<=pairs.loc['D3.6','compatible_fraction']
    assert pairs.loc['E_both','compatible_fraction']<=pairs.loc['E_sal','compatible_fraction']
    assert pairs.loc['E_both','compatible_fraction']<=pairs.loc['E_ul','compatible_fraction']
    edges=pd.read_csv(RESULT/'spelling_edges.csv')
    assert (edges.groupby('normalized').weight.sum()<=1+1.e-8).all()
    assert not edges.duplicated(['normalized','origin','destination']).any()
    mix=pd.read_csv(RESULT/'spelling_mixtures.csv')
    for _,g in mix.groupby('scenario'):
        w=g.merge_weight.to_numpy()
        values=g.west.to_numpy()
        np.testing.assert_allclose((1-w)*values[0]+w*values[-1],values)
