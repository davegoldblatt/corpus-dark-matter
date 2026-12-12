"""Physical directed grid. No settlement coordinates are read during this stage."""
from pathlib import Path
import argparse
import json
import hashlib
from time import perf_counter
import numpy as np
from scipy.sparse.csgraph import dijkstra
from terrain.gis import graph

HERE = Path(__file__).resolve().parent
CACHE = HERE/'private'


def topology(archive):
    return graph(archive/'roadknots'/'Input','primary')


def signature(g,xy,mask):
    h=hashlib.sha256()
    for a in (g.data,g.indptr,g.indices,xy,mask):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def cache(archive):
    started=perf_counter()
    g,xy,area,mask,meta=topology(archive)
    ids=np.flatnonzero(mask)
    n=len(ids)
    path=CACHE/'equivalent_km.npy'
    flags=CACHE/'graph.sha256'
    CACHE.mkdir(exist_ok=True)
    key=signature(g,xy,mask)
    if flags.exists() and path.exists() and flags.read_text().strip()==key:
        return path
    tmp=CACHE/'equivalent_km.part.npy'
    distances=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(n,n))
    for first in range(0,n,64):
        rows=ids[first:first+64]
        d=dijkstra(g,indices=rows,directed=True)[:,ids]/720.
        assert np.isfinite(d).all()
        distances[first:first+len(rows)] = d
        if first%1280==0:
            print('physical graph',first,n,round(perf_counter()-started,1),'seconds',flush=True)
    distances.flush()
    assert not distances.diagonal().any()
    meta.update(cache_bytes=int(distances.nbytes),graph_digest=key,build_seconds=perf_counter()-started,
                units='equivalent flat km, divide directed seconds by 720')
    del distances
    tmp.replace(path)
    flags.write_text(key+'\n')
    (HERE/'physical_graph.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('physical graph cached',meta,flush=True)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    cache(p.parse_args().archive)
