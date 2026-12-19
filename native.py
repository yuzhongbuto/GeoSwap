"""Original-coordinate geometry, area-descending initialization and verification."""
from pathlib import Path
import json,hashlib,math
import numpy as np
import shapely as sh
from shapely.geometry import Polygon
S=Path("data")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def rot(p,a):
    for _ in range(a): p=np.column_stack((-p[:,1],p[:,0]))
    return p
def triangles(p):
    poly=Polygon(p)
    if poly.convex_hull.area==poly.area: return [np.array(poly.exterior.coords[:-1])]
    return [np.asarray(t.exterior.coords[:-1]) for t in sh.constrained_delaunay_triangles(poly).geoms]
def obstacle(poly1,poly2):
    diff=[(a[:,None,:]-b).reshape(-1,2) for a in poly1 for b in poly2]
    if len(diff)==1: return sh.MultiPoint(diff[0]).convex_hull
    hulls=sh.convex_hull(sh.multipoints(np.asarray(diff)))
    return sh.union_all(hulls).simplify(1e-9)
def parse(c):
    a=load(S/(c+'.json'))
    assert c==a['name']
    h=float(a['strip_height']); scale=2.**round(math.log2(1000./h))
    shapes=[];points=[];strides=[];ids=[];area=0;tokens={};ori=[]
    source=[]
    for item in a['items']:
        angles=tuple(sorted(item['allowed_orientations']))
        step={(0,):4,(0,180):2,(0,90,180,270):1}[angles]
        assert item['shape']['type']=='simple_polygon'
        orig=np.asarray(item['shape']['data'],float)
        assert np.all(orig*scale/scale==orig)
        p=sh.Polygon(orig);assert p.is_valid and p.area>0
        center=(orig.max(0)+orig.min(0))/2
        v=(orig-center)*scale
        key=v.tobytes()
        if key not in tokens:
            tokens[key]=len(shapes);shapes.append(v)
        for copy in range(item['demand']):
            source.append((item['id'],copy));ids.append(tokens[key]);strides.append(step)
            area+=p.area;points.append(orig)
            ori.append({k:rot(orig,k)-rot(orig,k).min(0) for k in range(0,4,step)})
    assert 12<=len(points)<=100
    integer=all(np.all(u==np.round(u)) for u in points) and h.is_integer()
    gcd=math.gcd(int(h),*(int(z) for v in points for z in v.ravel())) if integer else 0
    # Unit value is a no-grid sentinel for non-integer data / subunit grids.
    grid=max(1,int(scale*gcd)) if (scale*gcd).is_integer() else 1
    return dict(case=c,n=len(points),m=len(shapes),orig=points,shapes=shapes,H=h,scale=scale,area=area,ids=ids,strides=strides,grid=grid,ori=ori,source=source)
def compile_geometry(d,ip):
    ps=d['shapes'];scale=d['scale']
    with open(ip,'w') as o:
        print(d['n'],d['m'],d['H']*scale,d['area']*scale**2,d['grid'],file=o)
        print(*d['ids'],file=o);print(*d['strides'],file=o)
        for p in ps:print(*np.ptp(p,axis=0),sh.Polygon(p).area,file=o)
        tri=[[triangles(rot(p,a)) for a in range(4)] for p in ps]
        for i in range(len(ps)):
            for j in range(i,len(ps)):
                for a in range(4):
                    poly=obstacle(tri[i][0],tri[j][a])
                    assert poly.geom_type=='Polygon' and poly.is_valid,(d['case'],i,j,a)
                    expanded=poly.buffer(.00002,join_style='mitre',mitre_limit=100)
                    assert expanded.geom_type=='Polygon' and expanded.is_valid
                    rings=[expanded.exterior,*expanded.interiors]
                    print(len(rings),file=o)
                    for ring in rings:
                        coords=np.asarray(ring.coords[:-1])
                        print(len(coords),*coords.flatten(),file=o)
def initial(d,ini):
    boxes=[];poses=[None]*d['n'];H=d['H']*d['scale']
    for i in sorted(range(d['n']),key=lambda j:-sh.Polygon(d['orig'][j]).area):
        choices=[]
        for a in ([0,1] if d['strides'][i]==1 else [0]):
            w,h=np.ptp(d['ori'][i][a],axis=0)*d['scale']
            for x in {0.}|{b[2] for b in boxes}:
                y=0.
                for l,v,r,top in sorted(boxes,key=lambda b:b[1]):
                    if x>=r or x+w<=l:continue
                    if y+h<=v:break
                    if y<top:y=top
                if y+h<=H:choices.append((x+w,x,y,a,y+h))
        right,x,y,a,top=min(choices)
        boxes.append((x,y,right,top));poses[i]=(i,a,x,y)
    with open(ini,'w') as f:
        for p in poses:print(*p,file=f)
    return tuple(x for p in poses for x in p[1:])
def measures(d,polys):
    p=np.asarray(polys)
    assert len(p)==d['n'] and sh.is_valid(p).all()
    assert abs(sh.area(p).sum()-d['area'])<max(1.e-7,1.e-12*d['area'])
    box=sh.bounds(p);w=float(max(box[:,2]))
    outside=float(max(0,-box[:,:2].min(),box[:,3].max()-d['H']))
    i,j=sh.STRtree(p).query(p);m=(i<j)
    overlap=float(sh.area(sh.intersection(p[i[m]],p[j[m]])).max(initial=0.))
    return w,float(100*d['area']/(w*d['H'])),outside,overlap
def verify(d,t):
    coords=np.asarray(t,dtype=float).reshape(-1,3)
    assert np.isfinite(coords).all() and len(coords)==d['n']
    p=[]
    for i,(code,x,y) in enumerate(coords):
        assert code==int(code) and int(code) in d['ori'][i],(i,code)
        p.append(sh.Polygon(d['ori'][i][int(code)]+np.array([x,y])/d['scale']))
    return measures(d,p)
