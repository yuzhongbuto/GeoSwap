"""Reconstruct the main comparisons from seed-level records, without running any solver."""
from pathlib import Path
import csv, json, os, itertools
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
R=Path(__file__).resolve().parent/'results'
def load(name):return json.loads((R/name).read_bytes())
def rows(name):
    with (R/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def matrix(data,cols,methods):
    keys=sorted({(r['case'],int(r['seed'])) for r in data})
    m={(r['case'],int(r['seed']),r['arm']):r for r in data}
    names=sorted({k[0] for k in keys})
    assert len(m)==len(data)==len(keys)*len(methods)
    assert len({sum(c==a for c,s in keys) for a in names})==1
    vals=[[[float(m[c,s,a][col]) for col in cols] for a in methods] for c,s in keys]
    return names,np.array(vals).reshape(len(names),-1,len(methods),len(cols))
def ci(x):return np.percentile(x,[2.5,97.5]).tolist()
def wtl(x):
    a=np.asarray(x)
    return [int((a>1e-7).sum()),int((abs(a)<=1e-7).sum()),int((a< -1e-7).sum())]
def sign_p(x,seed=54171):
    v=np.asarray(x,dtype=float);v=v[abs(v)>1.e-10]
    if not len(v):return 1.
    cutoff=abs(v.sum())-1.e-9
    if len(v)<=16:
        signs=np.asarray(list(itertools.product([-1.,1.],repeat=len(v))))
        return float(np.mean(abs(signs@v)>=cutoff))
    rng=np.random.default_rng(seed);obs=0
    for _ in range(100):
        signs=2*rng.integers(2,size=(1000,len(v)),dtype='int8')-1
        obs+=int((np.abs(signs@v)>=cutoff).sum())
    return (obs+1)/100001.
def adjust(vals):
    order=np.argsort(vals);v=np.maximum.accumulate(np.asarray(vals)[order]*np.arange(len(order),0,-1))
    return np.minimum(1.,v[np.argsort(order)]).tolist()
def bootstrap(matrix,strata,seed=171841,weights=None):
    # Resample independent clusters within each pre-existing stratum.
    n=len(matrix);mat=matrix.reshape(n,-1);classes=np.asarray(strata)
    assert len(classes)==n
    if weights is None:weights=np.ones(n)
    series=[];rng=np.random.default_rng(seed)
    blocks=[np.flatnonzero(classes==k) for k in sorted(set(classes))]
    for r in range(0,30000,500):
        w=np.zeros((500,n))
        for sel in blocks:
            w[:,sel]=rng.multinomial(len(sel),np.full(len(sel),1/len(sel)),size=len(w))
        w*=weights[None,:]
        series.append((w@mat)/w.sum(1,keepdims=True))
    return np.concatenate(series,axis=0).reshape((-1,*matrix.shape[1:]))
arms='FTS'
pairs={'TF':(1,0),'TS':(1,2),'FS':(0,2)}
def write(p,rows):
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def signs(d):
    return [int((d>1e-7).sum()),int((abs(d)<=1e-7).sum()),int((d< -1e-7).sum())]
def perm(x):
    x=x[np.abs(x)>1.e-10]
    if not len(x):return 1.
    # Exact two-sided sign flips by meet in the middle, including 30 seeds.
    def sums(a):
        v=np.zeros(1)
        for t in a:v=np.concatenate((v+t,v-t))
        return v
    j=len(x)//2
    left=sums(x[:j]);right=np.sort(sums(x[j:]))
    limit=abs(x.sum())-1e-9
    if limit<=0:return 1.
    k=np.searchsorted(right,limit-left,'left')
    return float(2*(len(right)-k).sum()/(len(left)*len(right)))
def holm(rows):
    high=0.
    for j,row in enumerate(sorted(rows,key=lambda v:v['p'])):
        high=max(high,(len(rows)-j)*row['p'])
        row['holm']=min(1.,high)
def quality(x):
    out={};rng=np.random.default_rng(188612)
    assert x.shape in [(30,3),(10,3)]
    # Joint draws keep each triple paired.
    bs=x[rng.integers(len(x),size=(30000,len(x)))].mean(1)
    for tag,(i,j) in pairs.items():
        d=x[:,i]-x[:,j]
        ci=np.percentile(bs[:,i]-bs[:,j],[2.5,97.5])
        out[tag]=dict(delta=float(d.mean()),lo=float(ci[0]),hi=float(ci[1]),wtl=signs(d),p=perm(d))
    return out
A='FTS'
def stats(times,hit):
    r={}
    for i,a in enumerate(A):
        r[a]=float(times[...,i].mean());r[a+'_n']=int(hit[...,i].sum())
        r[a+'_median']=float(np.median(times[...,i]))
    for ref,i in [('F',0),('S',2)]:
        x,y=times[...,i],times[...,1];u,v=hit[...,i],hit[...,1]
        d=x-y;both=u&v
        rng=np.random.default_rng(190512)
        pairs=np.stack([x,y],axis=-1).reshape(len(x),-1,2).mean(1)
        a,b=pairs[rng.integers(len(x),size=(30000,len(x)))].mean(1).T
        p,q=pairs.T
        per=p-q
        r[ref+'T']=dict(delta=float(d.mean()),pct=float(100*d.mean()/x.mean()),ci=np.percentile(a-b,[2.5,97.5]).tolist(),
         relci=np.percentile(100*(a-b)/a,[2.5,97.5]).tolist(),p=perm(per),wtl=signs(per),both=int(both.sum()),
         only_T=int((~u&v).sum()),only_ref=int((u&~v).sum()),neither=int((~u&~v).sum()),
         both_ref=float(x[both].mean()) if both.any() else None,both_T=float(y[both].mean()) if both.any() else None,
         both_contribution=float(d[both].sum()/d.size),unmatched_contribution=float(d[~both].sum()/d.size))
    return r

def main():
    if not __debug__:raise RuntimeError('Assertions required')
    base=load('restart/primary.json')
    pv=[]
    for ph in ['classic_goal','jp_goal','classic_fixed','jp_fixed']:
        goal=ph.endswith('goal')
        data=rows('restart/'+ph+'_trials.csv')
        names,y=matrix(data,['e2e' if goal else 'u','hit'],'FHT')
        v=y[:,:,:,0].mean(1)
        mean=v.mean(0)
        print(ph,'F H FT',mean.round(6))
        ref=load('restart/'+ph+'.json')['all']['arms']
        np.testing.assert_allclose(mean,[ref[a]['e2e' if goal else 'u'] for a in 'FHT'])
        if goal:
            print('hits',y[:,:,:,1].sum((0,1)).astype(int))
            group={r['case']:r['family'] for r in data}
            bs=bootstrap(v,[group[k] for k in names])
            interval=ci(100*(1-bs[:,2]/bs[:,1]))
            pct=100*(1-mean[2]/mean[1])
            pv.append(sign_p(v[:,1]-v[:,2]))
            np.testing.assert_allclose([pct,*interval],[base[ph]['pct'],*base[ph]['pct_ci']])
            cost=load('training/cost.json')['from_raw']
            print('FT vs H saving (%)',pct,'95% CI',interval,'break-even',int(np.ceil(cost/(mean[1]-mean[2]))))
    np.testing.assert_allclose(adjust(pv),[base[p]['holm'] for p in ['classic_goal','jp_goal']])
    print('Restart Holm',adjust(pv))
    tests=[];refs=[]
    for entry in load('quality/all.json')['results']:
        b=entry['budget']
        _,y=matrix(rows(f'quality/trials_{b}.csv'),['raw_u'],'FTS')
        x=y[:,:,:,0].mean(1)
        q=quality(x)
        print('Seconds',b,'F FT S',x.mean(0).round(6))
        np.testing.assert_allclose(x.mean(0),[entry['total']['raw'][a] for a in 'FTS'])
        for k in ('TF','TS'):
            tests.append(q[k]);refs.append(entry['total']['diff'][k])
    holm(tests)
    for x,y in zip(tests,refs):
        for k in ('delta','lo','hi','holm'):np.testing.assert_allclose(x[k],y[k],atol=1e-8)
    print('Quality Holm (FT-F, FT-S per budget)',[t['holm'] for t in tests])
    tests=[];refs=[]
    for level in ('0','1'):
        _,y=matrix([r for r in rows('targets/times.csv') if r['level']==level],['wall','wall_hit'],'FTS')
        obs=stats(y[:,:,:,0],y[:,:,:,1].astype(bool))
        ref=load('targets/results.json')[level]['overall']
        for a in 'FTS':
            np.testing.assert_allclose(obs[a],ref[a])
            assert obs[a+'_n']==ref[a+'_n']
        print('Target',level,'F FT S (seconds, hits)',[(round(obs[a],6),obs[a+'_n']) for a in 'FTS'])
        for k in ('FT','ST'):tests.append(obs[k]);refs.append(ref[k])
    holm(tests)
    for x,y in zip(tests,refs):
        for k in ('delta','ci','holm'):np.testing.assert_allclose(x[k],y[k])
    print('Target Holm (F-FT, S-FT per level)',[t['holm'] for t in tests])
    print('All main comparisons agree with the archived summaries.')
if __name__=='__main__': main()
