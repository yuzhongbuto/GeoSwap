"""Optional regeneration of paired rollouts. All scratch files are private to a worker."""
from pathlib import Path
import tempfile, argparse, json, os, subprocess, time, math, hashlib, random
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import shapely as sh
from shapely.geometry import Polygon
R=Path(__file__).resolve().parent
data=R/'training/inputs'
def parts(case):
    lines=(data/(case+'.txt')).read_text().strip().splitlines()
    shapes=[]
    for line in lines[2:]:
        if not line.strip(): continue
        k,*v=map(float,line.split())
        assert len(v)==2*k
        p=np.array(v).reshape(-1,2)
        assert Polygon(p).is_valid and Polygon(p).area>0
        shapes.append(p)
    assert int(lines[0])==len(shapes)
    return shapes,float(lines[1].split()[1])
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
def prep(case):
    t=time.perf_counter()
    raw,H=parts(case)
    unique={}; ps=[]; ids=[]
    for p in raw:
        p=p-(p.max(0)+p.min(0))/2
        if p.tobytes() not in unique:
            unique[p.tobytes()]=len(ps)
            ps.append(p)
        ids.append(unique[p.tobytes()])
    g=math.gcd(*(int(u) for p in raw for u in p.flatten()),int(H))
    path=Path('inputs')/(case+'.txt')
    with path.open('w') as f:
        print(len(raw),len(ps),H,sum(Polygon(p).area for p in raw),g,file=f)
        print(*ids,file=f)
        print(*([1]*len(raw)),file=f)
        for p in ps: print(*np.ptp(p,axis=0),Polygon(p).area,file=f)
        tris=[[triangles(rot(p,a)) for a in range(4)] for p in ps]
        for i in range(len(ps)):
            for j in range(i,len(ps)):
                for a in range(4):
                    shape=obstacle(tris[i][0],tris[j][a])
                    assert shape.geom_type=='Polygon' and shape.is_valid
                    # Tiny offset protects against roundoff.
                    shape=shape.buffer(0.00002,join_style='mitre',mitre_limit=100)
                    rings=[shape.exterior]+list(shape.interiors)
                    print(len(rings),file=f)
                    for ring in rings:
                        pts=np.asarray(ring.coords[:-1])
                        print(len(pts),*pts.flatten(),file=f)
    print(case,'unique',len(ps),'grid',g,'sec',round(time.perf_counter()-t,3),flush=True)


def init(c):
    polys,H=parts(c);boxes=[]
    poses=[None]*len(polys)
    for idx in sorted(range(len(polys)),key=lambda i:-Polygon(polys[i]).area):
        w,h=np.ptp(polys[idx],axis=0);cand=[]
        for a,(u,v) in enumerate([(w,h),(h,w)]):
            for x in {0.}|{p[2] for p in boxes}:
                y=0
                for l,b,r,t in sorted(boxes,key=lambda p:p[1]):
                    if x>=r or x+u<=l:continue
                    if y+v<=b:break
                    if y<t:y=t
                if y+v<=H:cand.append((x+u,x,y,a,y+v))
        r,x,y,a,t=min(cand)
        boxes.append((x,y,r,t));poses[idx]=(idx,a,x,y)
    with Path('abl/initial',f'AB_{c}_0.init').open('w') as f:
        for row in poses:print(*row,file=f)
@lru_cache(None)
def raw(c):
    lines=[l.split() for l in (data/f'{c}.txt').read_text().splitlines() if l.strip()]
    n=int(lines[0][0]);H=float(lines[1][1])
    ps=[];area=0
    for a in lines[2:]:
        pts=np.array(a[1:],float).reshape(-1,2)
        assert len(pts)==int(a[0])
        area+=sh.Polygon(pts).area
        rot=[]
        for _ in range(4):
            rot.append(pts-pts.min(0))
            pts=np.stack([-pts[:,1],pts[:,0]],1)
        ps.append(rot)
    assert len(ps)==n
    return ps,area/H,H
@lru_cache(20000)
def verify(c,t):
    ps,K,H=raw(c); assert len(t)==3*len(ps)
    b=np.array(t,float).reshape(-1,3)
    assert np.isfinite(b).all() and np.isin(b[:,0],range(4)).all()
    p=np.array([sh.Polygon(ps[i][int(a)]+[x,y]) for i,(a,x,y) in enumerate(b)])
    assert sh.is_valid(p).all() and abs(sh.area(p).sum()-K*H)<1e-6
    bounds=sh.bounds(p);L=max(bounds[:,2]);outside=max(0,-np.min(bounds[:,:2]),np.max(bounds[:,3])-H)
    i,j=sh.STRtree(p).query(p);m=(i<j)
    ov=sh.area(sh.intersection(p[i[m]],p[j[m]])).max(initial=0.)
    return L,K/L,outside,ov

def guard(c,t,w):
    ww,u,b,v=verify(c,tuple(t))
    assert abs(ww-w)<1e-7 and max(b,v)<=1e-8
    return max(b,v)

def single(args):
    j,dest=args
    c=j['case']
    assert hashlib.sha256((data/(c+'.txt')).read_bytes()).hexdigest()==j['raw']
    dst=dest/(c+'.npz')
    if dst.exists():
        with np.load(dst) as d: assert len(d['h'])==len(d['mask'])
        return
    old=Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            Path('inputs').mkdir();Path('abl/initial').mkdir(parents=True)
            prep(c);init(c)
            ip=Path('inputs',c+'.txt');ini=Path('abl/initial',f'AB_{c}_0.init')
            n=len(parts(c)[0]);p=Path('trace');q=Path('branches')
            cmd=[R/'build/collect.exe',ip,ini,120,j['seed'],p,'A','none','none',101,750000,q,64]
            out=subprocess.check_output(list(map(str,cmd)),text=True,timeout=360).splitlines()
            read_branches(out,p,q,c,n,dst)
        finally:
            os.chdir(old)
            raw.cache_clear();verify.cache_clear()

def read_branches(out,p,q,c,n,dst):
    flags=out[0].split()
    assert flags[0]=='REPLAY' and flags[1]==flags[2] and int(flags[1])>=0,(c,out)
    size=int(flags[1])
    buf=q.read_bytes();offset=0
    def fetch(k,dtype='<f8'):
        nonlocal offset
        a=np.frombuffer(buf,dtype,count=k,offset=offset)
        offset+=a.nbytes
        return a
    x=np.zeros((size,18,36),'f4');mask=np.zeros((size,18),bool)
    y=np.zeros((size,2,18,8),'f8');h=np.zeros((size,6),'f8')
    max_error=0.
    for i in range(size):
        h[i]=fetch(6)
        seq,step,w,count,act,tw=h[i];m=int(count)
        assert seq==i and 2<=m<=18 and 0<=act<m and tw<w
        x[i,:m]=fetch(m*36,'<f4').reshape(m,36);mask[i,:m]=True
        for r in range(2):
            for k in range(m):
                v=y[i,r,k]=fetch(8)
                idx,hit,end,ev,probe,tries,ok,duration=v
                assert idx==k and ev>0 and tries>0 and bool(hit)==(ok==1. and ev<=1600) and (ev>=1600 or ok)
                if hit:
                    assert end<w
                    max_error=max(max_error,guard(c,fetch(n*3).tolist(),end))
                else:assert end==w
    assert offset==len(buf) and np.isfinite(x).all() and np.isfinite(y).all()
    for line in p.read_text().splitlines():
        row=line.split();max_error=max(max_error,guard(c,row[5:],float(row[4])))
    with dst.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,h=h,x=x,y=y,mask=mask)
    dst.with_suffix('.tmp').replace(dst)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case')
    parser.add_argument('--workers',type=int,default=6)
    a=parser.parse_args()
    if not __debug__: raise RuntimeError('Assertions required')
    jobs=[j for j in json.loads((R/'training/split.json').read_bytes()) if j['split']!='dev' and (not a.case or j['case']==a.case)]
    if not jobs: parser.error('Unknown train or offline case')
    dest=R/'runs/samples';dest.mkdir(parents=True,exist_ok=True)
    random.Random(11861).shuffle(jobs)
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(single,[(j,dest) for j in jobs]))
