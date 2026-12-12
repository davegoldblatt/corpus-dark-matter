"""Compare published input networks without fitting or scoring any locator.

Run through the public reproduction driver after source validation.
Full source checks: append --official /path/to/unpacked/archive --source /path/to/src/data.py
Source is read as inert text. Never executes third-party Python.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from fractions import Fraction

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
B = HERE.parent / 'baseline' / 'inputs'
GIT_FILE = 'https://github.com/alpersen-bilkent/LostCities_Replication_Package/blob/9a57c5289edd20d4b70a7f6991b68ac2d64be308/src/data.py'
SHA256 = 'e9047628bd98c8cbd3679a1ddcdf00d58a05dd14fdef21da85ffa39b322c4172'


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def primary(official):
    # Offline snapshot retains 600 directed dyads plus the 11 nonzero exclusions.
    flows = {(r['origin'],r['destination']):int(r['count']) for r in read(B/'flows.csv')}
    assert len(flows) == 600
    exclusions = {(r['origin'],r['destination']):int(r['count']) for r in read(HERE/'december_exclusions.csv')}
    full = flows | exclusions
    if official:
        root = official/'raw'/'ancient'
        labels = {j+1:r[0] for j,r in enumerate(csv.reader((root/'city_name.csv').read_text().splitlines()))}
        rows = read(root/'anccities_trade_iticount_for_inverse_gravity.csv')
        dyads = {(labels[int(r['anccityid1'])], labels[int(r['anccityid2'])]):int(r['iticount']) for r in rows}
        assert len(dyads) == len(rows) == 756
        assert {k:v for k,v in dyads.items() if v} == {k:v for k,v in full.items() if v}
        assert all(dyads[k] == v for k,v in flows.items())
        coords = {r['name']:r for r in read(root/'coordinates.csv')}
        anchors = read(B/'anchors.csv')
        for item in anchors:
            coord = coords[item['name']]
            assert abs(np.rad2deg(float(coord['long_x']))-float(item['lon']))<1e-9
            assert abs(np.rad2deg(float(coord['lat_y']))-float(item['lat']))<1e-9
        full = dyads
    imports = {j for (i,j),n in full.items() if n>0}
    active = {(i,j):n for (i,j),n in full.items() if i in imports and j in imports}
    kept = {k:v for k,v in active.items() if 'Qattara' not in k}
    assert len(imports) == 26 and kept == flows
    stages = [sum(frame.values()) for frame in [full,active,kept]]
    assert stages == [405,391,380]
    return flows, stages


def secondary(source):
    rows = read(HERE/'december_input.csv')
    names = [r['origin'] for r in rows]
    matrix = np.array([[int(r[k]) for k in names] for r in rows])
    coord_order = [r['origin'] for r in sorted(rows,key=lambda r:int(r['coord_index']))]
    if source:
        assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA256
        tree = ast.parse(source.read_text(encoding='utf-8').replace('np.nan','None'))
        constants = {}
        for node in tree.body:
            if not isinstance(node,ast.Assign) or not isinstance(node.targets[0],ast.Name):
                continue
            key = node.targets[0].id
            if key in ('ANCIENT_MATRIX_DATA','ANCIENT_CITY_NAMES','ANCIENT_CITIES'):
                value = node.value.args[0] if key=='ANCIENT_MATRIX_DATA' else node.value
                constants[key] = ast.literal_eval(value)
        assert names == constants['ANCIENT_CITY_NAMES']
        assert np.array_equal(matrix,constants['ANCIENT_MATRIX_DATA'])
        coords = constants['ANCIENT_CITIES']
        assert coord_order == coords['name']
        for r in rows:
            for key,col in [('lon','long_x'),('lat','lat_y')]:
                val = float(r[key]) if r[key] else None
                assert val == coords[col][int(r['coord_index'])]
    truth = {r['name']:r for r in read(B/'anchors.csv')}
    assert set(truth) == {r['origin'] for r in rows if r['lon'] and r['lat']}
    delta = max(abs(float(r[k])-float(truth[r['origin']][k])) for r in rows if r['lon'] for k in ('lon','lat'))
    return names,matrix,coord_order,delta


def details(q,g):
    # When testing independent axis permutations, self-cells must stay in the score.
    return {'cells_changed':int(np.count_nonzero(q-g)), 'L1':int(np.abs(q-g).sum())}


def match_cost(c):
    i,j = linear_sum_assignment(c)
    assert np.array_equal(i,np.arange(len(j)))
    return int(c[i,j].sum()), j


def relabel_checks(q,g,names,coord_order):
    n = len(names)
    # Each matched row is allowed its OWN arbitrary reordering of the columns.
    # That relaxation can only improve a global fit. Repeat for columns.
    out = {}
    for direction,x,y in [('row',q,g),('column',q.T,g.T)]:
        # Metric 1 is Hamming. Best agreement between two multisets is their intersection.
        h = np.array([[n - sum((Counter(a)&Counter(b)).values()) for b in y] for a in x])
        # Metric 2 is count L1. Sorting within each row gives the optimal inner match.
        d = np.abs(np.sort(x)[:,None,:]-np.sort(y)[None,:,:]).sum(axis=-1)
        hmin,_ = match_cost(h)
        dmin,_ = match_cost(d)
        direct,j = match_cost((x[:,None,:]!=y[None,:,:]).sum(axis=-1))
        out[direction] = {'relaxed_hamming_lower_bound':hmin,'relaxed_L1_lower_bound':dmin,
                          'best_axis_alone_hamming':direct,
                          'example_axis_assignment_changes':{names[i]:names[k] for i,k in enumerate(j) if i!=k},
                          'sorted_marginal_L1':int(abs(np.sort(x.sum(axis=1))-np.sort(y.sum(axis=1))).sum())}
    out['any_permutation_lower_bound'] = {k:max(out[axis]['relaxed_'+k+'_lower_bound'] for axis in ('row','column')) for k in ('hamming','L1')}
    order = np.array([coord_order.index(city) for city in names])
    variants = {'declared':np.arange(n), 'coord_order':order, 'inverse_order':np.argsort(order)}
    out['order_tests'] = {rr+'_'+cc:details(q,g[np.ix_(ri,ci)]) for (rr,ri),(cc,ci) in itertools.product(variants.items(),repeat=2)}
    return out


def bilateral_comparison(q,g,names):
    """Apply the deterministic dyadic-share formula, before perturbations."""
    def share(a,i,j):
        flow = int(a[i,j]+a[j,i])
        total_i = int(a[i].sum()+a[:,i].sum())
        total_j = int(a[j].sum()+a[:,j].sum())
        return (Fraction(flow,total_i)+Fraction(flow,total_j))/2
    pairs = list(itertools.combinations(range(len(names)),2))
    positive = [(i,j) for i,j in pairs if q[i,j]+q[j,i]+g[i,j]+g[j,i]>0]
    changes = [(i,j) for i,j in positive if share(q,i,j)!=share(g,i,j)]
    target = names.index('Purushaddum')
    return {'positive_in_either':len(positive),'different_dyadic_weights':len(changes),
            'target_positive_in_either':sum(target in ij for ij in positive),
            'target_different_dyadic_weights':sum(target in ij for ij in changes)}


def rotation_check():
    """Synthetic row-vector check of the alignment equation, no city data used."""
    x=np.array([[1.,0],[0,1],[-1,0],[0,-1]])
    y=np.stack((-x[:,1],x[:,0]),axis=1)
    u,_,vt=np.linalg.svd(y.T@x)
    r=vt.T@u.T
    point=np.array([2.,0.])
    assert np.allclose(x@r,y) and np.allclose(point@r.T,[0,-2])
    return {'expected': [0,2], 'transposed':(point@r.T).tolist(), 'direct':(point@r).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path)
    p.add_argument('--source',type=Path)
    args=p.parse_args()
    flows,stages=primary(args.official)
    names,g,order,delta=secondary(args.source)
    assert set(names)==set(order)=={a for a,b in flows} and len(names)==25
    q=np.array([[flows[o,d] if o!=d else 0 for d in names] for o in names])
    assert np.all(g.diagonal()==0) and np.all(g>=0)
    stats={
        'source_2019':'https://doi.org/10.7910/DVN/P81WBZ', 'source_2026':GIT_FILE,
        'source_2026_sha256':SHA256, 'raw_then_positive_import_then_exclude_qattara':stages,
        'max_coordinate_difference_degrees':round(delta,8),
        'different_array_positions':sum(a!=b for a,b in zip(names,order)),
        'QJE':dict(total=int(q.sum()),positive=int((q>0).sum()),maximum=int(q.max())),
        'Bumen_Sen':dict(total=int(g.sum()),positive=int((g>0).sum()),maximum=int(g.max())),
        'directed':details(q,g),'transpose':details(q,g.T),
        'positive_QJE_only':int(((q>0)&(g==0)).sum()),
        'positive_2026_only':int(((q==0)&(g>0)).sum()),
        'bilateral_totals_changed':int(np.count_nonzero(np.triu(q+q.T-g-g.T,1))),
        'purushaddum_changed_incoming':int((q[:,names.index('Purushaddum')]!=g[:,names.index('Purushaddum')]).sum()),
        'purushaddum_changed_outgoing':int((q[names.index('Purushaddum')]!=g[names.index('Purushaddum')]).sum()),
        'unperturbed_dyadic_weights':bilateral_comparison(q,g,names),
        'synthetic_rotation_check':rotation_check(),
        'relabel':relabel_checks(q,g,names,order),
        'transpose_relabel':relabel_checks(q,g.T,names,order),
    }
    with (HERE/'december_differences.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['origin','destination','QJE_2019','Bumen_Sen_2026','later_minus_earlier'])
        for i,j in zip(*np.nonzero(q!=g)):
            w.writerow([names[i],names[j],q[i,j],g[i,j],g[i,j]-q[i,j]])
    (HERE/'december_checks.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(stats,ensure_ascii=False))


if __name__=='__main__':
    main()
