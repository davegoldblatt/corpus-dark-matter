"""Small parsers supporting only the numeric shapefile types in this deposit."""
import struct
import numpy as np


class Multipart(str):
    pass


def names(path):
    data = path.with_suffix('.dbf').read_bytes()
    n,h,r = struct.unpack_from('<IHH',data,4)
    s=1
    for k in range(32,h-1,32):
        width=data[k+16]
        if data[k:k+11].strip(b'\x00').lower()==b'name':
            return [data[j+s:j+s+width].strip().decode() for j in range(h,h+r*n,r)]
        s += width
    raise ValueError('No name field')


def features(path):
    """Read each part of each polyline/polygon without inventing multipart links."""
    data=path.read_bytes()
    i=100
    for label in names(path):
        _,size=struct.unpack_from('>ii',data,i)
        record=i+8
        typ=struct.unpack_from('<i',data,record)[0]
        if typ not in [3,5]:
            raise ValueError(f'Unsupported shape {typ}')
        parts,n=struct.unpack_from('<ii',data,record+36)
        starts=np.frombuffer(data,'<i4',parts,record+44)
        pts=np.frombuffer(data,'<f8',2*n,record+44+4*parts).reshape(-1,2)
        for a,b in zip(starts,[*starts[1:],n]):
            yield (Multipart(label) if parts>1 else label),pts[a:b]
        i=record+2*size
    assert i==len(data)


def crossed_cells(a,b):
    """Partition a segment at every grid boundary, then take cell midpoints."""
    ts=[0.,1.]
    for lo,hi in zip(a,b):
        if lo!=hi:
            low,high=sorted((lo,hi))
            ts.extend((i-lo)/(hi-lo) for i in range(int(np.floor(low))+1,int(np.ceil(high))))
    t=np.unique(ts)
    return np.floor(a+(b-a)*((t[1:]+t[:-1])*.5)[:,None]).astype(int)


def rivers_mask(inputs, xs,ys,step):
    mask=np.zeros((len(ys),len(xs)),bool)
    origin=np.array([xs[0]-step/2,ys[0]+step/2])
    for file in ('ne_10m_rivers_lake_centerlines','ne_10m_rivers_europe'):
        path=inputs/'rivers'/(file+'.shp')
        for label,points in features(path):
            x,y=points.T
            # River masks use public hydrographic clipping thresholds only.
            if label=='Seyhan':
                points=points[y>=round(36+59/60,8)]
            elif label in ('Firat','Murat'):
                points=points[y<=39.]
            elif label in ('Yesilirmak','Kelkit'):
                points=points[x<=36.9]
            elif label=='Sakarya':
                points=points[y>=39.15]
            elif label=='Porsuk':
                # Retain the distinction between a multipart and a simple shape.
                points=points[(x>=round(30+32/60,8))&(y>=(39.5 if isinstance(label,Multipart) else 39.9))]
            elif label!='Kizilirmak':
                raise ValueError(label)
            verts=(points-origin)/np.array([step,-step])
            for a,b in zip(verts,verts[1:]):
                c,r=crossed_cells(a,b).T
                mask[r,c]=True
    return mask


def lake_mask(inputs,xs,ys):
    # Odd/even crossings on each row of cell centers. Preserve polygon holes.
    lakes=np.zeros((len(ys),len(xs)),bool)
    for _,points in features(inputs/'rivers'/'lakes_turkey.shp'):
        for (a,b),(c,d) in zip(points,np.roll(points,-1,axis=0)):
            if d==b:
                continue
            i=(ys<b)!=(ys<d)
            lakes[i] ^= xs[None,:] < a+(c-a)*(ys[i,None]-b)/(d-b)
    return lakes


def ford_mask(inputs,xs,ys):
    from openpyxl import load_workbook
    sheet=load_workbook(inputs/'crossing_coord.xlsx',read_only=True,data_only=True)
    mask=np.zeros((len(ys),len(xs)),bool)
    for label,col in [('Sheet1',3),('Sheet2',1)]:
        rows=sheet[label].values
        next(rows)
        for row in rows:
            x,y=row[col:col+2]
            if x is not None and y is not None:
                i,j=np.argmin(abs(ys-y)),np.argmin(abs(xs-x))
                mask[i-1:i+1,j-1:j+1]=True
    sheet.close()
    mask[np.argmin(abs(ys-37.6)),np.argmin(abs(xs-38.5))]=True
    return mask


def elevation(inputs,archive=False):
    path=inputs/'etopo1_coarse.asc'
    with path.open() as f:
        meta=dict(next(f).split() for _ in range(5))
        data=np.loadtxt(f)
    nr,nc=int(meta['nrows']),int(meta['ncols'])
    assert data.shape==(nr,nc)
    step=float(meta['cellsize'])
    xs=float(meta['xllcorner'])+(np.arange(nc)+.5)*step
    ys=float(meta['yllcorner'])+(nr-np.arange(nr)-.5)*step
    I=np.flatnonzero((ys>=33)&(ys<=45))
    J=np.flatnonzero((xs>=25)&(xs<=46))
    return xs[J],ys[I],step,data[np.ix_(I+int(archive),J)]


def haversine(a,b):
    """Surface distance in meters for rows of longitude, latitude in degrees."""
    x,y=np.radians(a).T
    u,v=np.radians(b).T
    return 2*6371000*np.arcsin(np.sqrt(np.sin((v-y)/2)**2+
            np.cos(y)*np.cos(v)*np.sin((u-x)/2)**2))


def travel_seconds(distance,src,dst,archive=False):
    dh=dst-src
    threshold=.2125*(1. if archive else distance)
    grade=np.where(dh>0,6*dh,np.where(dh>=-threshold,2*dh,-2*dh))
    horizontal=.72*distance
    return np.where((src<0)&(dst<0),.90*horizontal,
            np.where((src<0)!=(dst<0),horizontal+3600,horizontal+grade))


def graph(inputs,variant):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    archive=variant=='archive'
    xs,ys,step,z=elevation(inputs,archive)
    river=rivers_mask(inputs,xs,ys,step)
    lake=lake_mask(inputs,xs,ys)
    ford=ford_mask(inputs,xs,ys)
    barred=(lake|(river & (variant!='no_rivers')))&~ford
    good=(z>(-500 if archive else -100))&~barred
    ids=np.arange(z.size).reshape(z.shape)
    x,y=np.meshgrid(xs,ys)
    xy=np.column_stack((x.ravel(),y.ravel()))
    a0=[]; b0=[]
    for dr,dc in [(0,1),(1,0),(1,1),(1,-1)]:
        src=ids[:len(ys)-dr,max(0,-dc):len(xs)-max(dc,0)].ravel()
        dst=src+dr*len(xs)+dc
        ok=good.ravel()[src]&good.ravel()[dst]
        a0.extend([src[ok],dst[ok]])
        b0.extend([dst[ok],src[ok]])
    a,b=np.concatenate(a0),np.concatenate(b0)
    d=haversine(xy[a],xy[b])
    sec=travel_seconds(d,z.ravel()[a],z.ravel()[b],archive=archive)
    assert (sec>0).all()
    G=csr_matrix((sec,(a,b)),shape=(z.size,z.size))
    _,components=connected_components(G,directed=False)
    component=components==np.bincount(components).argmax()
    candidate=(x>=27)&(x<=42)&(y>=35)&(y<=42.5)&(z>0)
    support=component&candidate.ravel()
    area=(6371**2*np.radians(step)*(np.sin(np.radians(xy[:,1]+step/2))-
                                  np.sin(np.radians(xy[:,1]-step/2))))
    stats=dict(river_cells=int(river.sum()),lake_cells=int(lake.sum()),
               reopened_river_cells=int((river&ford).sum()),blocked_cells=int(barred.sum()),
               candidate_cells=int(support.sum()),largest_component=int(component.sum()),
               graph_cells=int(z.size),graph_edges=int(G.nnz),
               height_m_min=float(z.min()),height_m_max=float(z.max()),
               median_cell_area_km2=float(np.median(area[support])),
               support_km2=float(area[support].sum()),step_degrees=step,
               raster_rows=len(ys),raster_columns=len(xs))
    return G,xy,area,support,stats
