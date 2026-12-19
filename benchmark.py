"""Windows replay of a named protocol, using the published case, seed and order records."""
import os,ctypes,csv,subprocess,hashlib,math,json,tempfile,argparse
from pathlib import Path
from collections import Counter,defaultdict
for key in ('RAYON_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import native as nt
import numpy as np
import shapely as sh
sha,load=nt.sha,nt.load
R=Path(__file__).resolve().parent
OLD=R/'sparrow/driver/target/release'
FROZEN=R
LIMIT=3
def qread(f):
    n=ctypes.c_int64()
    assert f(ctypes.byref(n))==1
    return n.value
FREQ=qread(ctypes.windll.kernel32.QueryPerformanceFrequency)
def now():return qread(ctypes.windll.kernel32.QueryPerformanceCounter)/FREQ
def command(args,cwd=R):
    proc=subprocess.run([str(i) for i in args],cwd=cwd,timeout=100,creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True)
    if proc.returncode:raise RuntimeError((args,proc.returncode,proc.stderr[-800:],proc.stdout[-700:]))
    return proc.stdout.decode().strip().splitlines()
def trial(j,m,arm):
    ph=j['phase'];c=j['case'];target=m['goal'];goal=ph.endswith('_goal');lim=12. if goal else 3.
    raw=Path(m['src']);assert sha(raw)==m['hash']
    nt.S=raw.parent
    ip=Path('trial.txt').absolute();init=Path('trial.init').absolute();op=Path('trial.out').absolute()
    cmd=[R/'build/solve.exe',ip,init,lim,j['seed'],op,'A' if arm=='F' else arm,'none','none',target,0]
    def verify(line):
        w,u,b,v=nt.verify(poly,tuple(line[5:]))
        assert max(b,v)<=1.e-8 and abs(w*poly['scale']-float(line[4]))<1.e-7,(j,arm,b,v,w,line[:5])
        return u,b,v
    start=now()
    poly=nt.parse(c);nt.compile_geometry(poly,ip);nt.initial(poly,init)
    prepared=now()
    msgs=command(cmd)
    returned=now()
    lines=[row.split() for row in op.read_text().splitlines()]
    last=min((a for a in lines if float(a[0])<=lim),key=lambda row:float(row[4]))
    u,ob,ov=verify(last)
    end=now()
    clock,cert,stats=[v.split() for v in msgs]
    assert clock[0]=='CLOCK' and cert[:2]==['CERT','1'] and len(stats)==33
    s=list(map(float,stats));internal=float(cert[10]);launch=int(clock[1])*1.e-9-start
    assert prepared-start-1.e-5<=launch<=returned-start-internal+1.e-4,(j,arm,launch,internal,returned-start)
    assert s[21]==s[26]==s[32]==0 and (arm!='F' or s[29]==s[31]==0)
    assert len(lines)==int(s[14])+1 and all(float(a[0])<=float(b[0]) for a,b in zip(lines,lines[1:]))
    assert all(len(a)==5+3*m['n'] for a in lines)
    a,b=sha(ip),sha(init)
    assert (a,b)==(m['ip'],m['ini']),(c,a,b,m)
    hit=0;cap=lim;raw_u=0.;initial=None;trace=[]
    sig=hashlib.sha256()
    for row in lines:
        q,bd,vo=verify(row);ob=max(ob,bd);ov=max(ov,vo)
        if initial is None:initial=q
        stamp=float(row[0])
        if stamp+launch<=3.:raw_u=max(raw_u,q)
        if stamp<=lim and q>=target-1.e-8 and not hit:cap=stamp;hit=1
        trace.append([stamp,q])
        sig.update((' '.join(row[1:])+'\n').encode())
    if hit:assert last==lines[-1] and float(last[0])==cap
    elapsed=end-start;penalty=max(0.,lim-internal) if goal and not hit else 0.
    d=dict(arm=arm,goal=target,limit=lim,solver=internal,cap=cap,hit=hit,prep=prepared-start,launch=launch,process=returned-prepared,verify=end-returned,
           actual=elapsed,e2e=elapsed+penalty,penalty=penalty,initial=initial,u=u,raw_u=raw_u,grid=float(clock[2]),events=len(lines),late=sum(t>lim for t,_ in trace),
           neval=int(s[15]),nprobe=int(s[16]),decisions=int(s[28]),overrides=int(s[29]),members=int(s[30]),scoring=s[31]*1e-6,
           boundary=ob,overlap=ov,ini=b,ip=a,fingerprint=sig.hexdigest(),pose=last[5:],end=float(last[0]),trace=trace,extra_check=now()-end)
    return d
def ext_pose(d,place):
    ids=defaultdict(list)
    for key,deg,x,y,mirror in place:
        assert isinstance(key,int) and not mirror and all(math.isfinite(k) for k in [deg,x,y])
        ids[key].append((deg,x,y,mirror))
    assert Counter(i for i,_ in d['source'])==Counter({i:len(v) for i,v in ids.items()})
    return [[k,*ids[item][copy]] for k,(item,copy) in enumerate(d['source'])]
def geometry(d,arm,line):
    if arm=='S':
        _,_,width,place=line
        polys=[]
        for i,deg,x,y,mirror in ext_pose(d,place):
            a=round(deg/90)
            assert not mirror and a%4 in d['ori'][i] and abs(deg-90*a)<=1.e-4
            polys.append(sh.Polygon(nt.rot(d['orig'][i],a%4)+np.array([x,y])/d['scale']))
        w,u,b,v=nt.measures(d,polys)
        # Strip has no prescribed right edge. Charge actual farthest x, including any excess.
    else:
        width=float(line[4])
        w,u,b,v=nt.verify(d,tuple(line[5:]))
        assert abs(w*d['scale']-width)<1e-7
    assert 0<=u<=100.00001 and math.isfinite(w+b+v)
    return dict(width=w,nominal=width/d['scale'],excess=max(0.,w-width/d['scale']),u=u,edge=b,overlap=v,valid=int(max(b,v)<=1.e-8))
def readrow(meta,row):
    stamp=float(row[0])/FREQ if meta['arm']=='S' else meta['t0']+float(row[0])
    return stamp-meta['start'],stamp-meta['t0']
def evaluate(d,meta,lines):
    arm=meta['arm']
    records=[]
    for k,row in enumerate(lines):
        wall,ts=readrow(meta,row)
        assert -.000001<=ts and (not records or ts>=records[-1]['ts']) and wall<=meta['return_s']+1.e-5
        g=geometry(d,arm,row);g.update(wall=wall,ts=ts,idx=k)
        if arm=='S':
            assert row[1] in ['ExplFeas','CmprFeas','Final']
            g['stage']=row[1]
        else:
            g['stage']='grid' if meta['grid_at']>=0 and ts>=meta['grid_at'] else 'cont'
        records.append(g)
    assert len(records)>0
    if arm!='S':assert abs(records[0]['u']-meta['U0'])<1.e-7
    outputs={}
    for kind,axis in [('raw','wall'),('search','ts')]:
        observed=[r for r in records if r[axis]<=meta['limit']]
        good=[r for r in observed if r['valid']]
        q=max(good,key=lambda r:r['u']) if good else None
        def best(pred):
            z=[r['u'] for r in good if pred(r)]
            return max(z,default=0.)
        outputs[kind]=dict(u=q['u'] if q else 0.,best=q['idx'] if q else -1,success=int(bool(good)),
            time=q[axis] if q else None,events=len(observed),bad=len(observed)-len(good),
            lost=len(records)-len(observed),stage=q['stage'] if q else 'failure',
            nominal=100*d['area']/(d['H']*q['nominal']) if q else 0.,
            pregrid=best(lambda r:r['stage']=='cont'),at135=best(lambda r:r['ts']<=1.35),
            last_bad=int(bool(observed) and not observed[-1]['valid']),
            best_bad=int(bool(observed) and not max(observed,key=lambda r:r['u'])['valid']))
    extra=dict(events=len(records),invalid=sum(1-r['valid'] for r in records),max_edge=max(r['edge'] for r in records),max_excess=max(r['excess'] for r in records),
             max_overlap=max(r['overlap'] for r in records),initial_u=records[0]['u'],first=records[0]['wall'],
             valid0=records[0]['valid'],return_lag=meta['return_s']-meta['prep']-meta['solver'])
    return outputs,extra,records
def run_arm(j,r,arm,work,limit=LIMIT):
    c=j['case'];seed=j['seed'];p=nt.S/(c+'.json')
    assert sha(p)==r['source'] and os.environ['RAYON_NUM_THREADS']=='1'
    inp=work/'geom.txt';ini=work/'pose.init';out=work/'trace.txt'
    assert work.resolve()==work and not any(t.is_symlink() for t in (inp,ini,out))
    base=dict(case=c,arm=arm,seed=seed,order=j['order'].index(arm),rep=j['rep'],limit=limit,n=r['n'],U0=r['U0'])
    if arm=='S':
        cmd=[OLD/'time_sparrow13.exe',p,str(seed),str(limit),out]
        start=launch=now()
    else:
        cmd=[FROZEN/'build/solve.exe',inp,ini,str(limit),str(seed),out,'T' if arm=='T' else 'A','none','none','101','0']
        start=now()
        d=nt.parse(c);nt.compile_geometry(d,inp);nt.initial(d,ini);launch=now()
    pr=subprocess.run(cmd,cwd=FROZEN if arm!='S' else work,capture_output=True,timeout=200,creationflags=subprocess.CREATE_NO_WINDOW)
    end=now()
    if pr.returncode!=0:raise RuntimeError((j,arm,pr.returncode,pr.stderr[-1200:]))
    if arm=='S':
        obj=load(out);lines=obj['events']
        assert obj['seed']==seed and obj['n']==r['n'] and obj['case']==c
        assert obj['scale']==r['scale'] and obj['height']==r['height']*r['scale']
        assert obj['read_at']<=obj['prepared']<=obj['t0']<=obj['compression']<=obj['finish']
        assert lines[-1][1]=='Final' and lines[-1][2]==obj['last'] and lines[0][1]=='ExplFeas'
        t0=obj['t0']/FREQ
        base.update(solver=(obj['finish']-obj['t0'])/FREQ,grid_at=-1.,grid_width=0.,grid_eval=-1,
           grid_probe=-1,neval=0,nprobe=0,tries=0,compression=(obj['compression']-obj['t0'])/FREQ,read_at=obj['read_at']/FREQ-start,
           prepared=obj['prepared']/FREQ-start)
        d=nt.parse(c)
    else:
        lines=[s.split() for s in out.read_text().splitlines()]
        tim,cert,s=[line.split() for line in pr.stdout.decode().strip().splitlines()]
        assert tim[0]=='CLOCK' and cert[0]=='CERT' and int(cert[1])==1
        t0=int(tim[1])/1.e9
        assert len(s)==33 and all(float(s[k])==0 for k in [21,26,32]) and (arm=='T' or float(s[29])==float(s[31])==0)
        base.update(decisions=int(s[28]),overrides=int(s[29]),scoring=float(s[31])*1e-6)
        assert int(s[14])+1==len(lines) and len(cert)==12
        base.update(solver=float(cert[10]),grid_at=float(tim[2]),grid_width=float(tim[3]),grid_eval=int(tim[4]),grid_probe=int(tim[5]),
            neval=int(s[15]),nprobe=int(s[16]),tries=int(s[13]),compression=-1.,read_at=0.,prepared=launch-start)
    base.update(start=start,t0=t0,prep=t0-start,launch=launch-start,return_s=end-start)
    assert start<=launch<=t0<=end and base['solver']<=end-t0+.0001,(base,arm)
    # A single check on the returned layout is recorded as operational overhead.
    last=geometry(d,arm,lines[-1])
    checked=now()
    base['final_read_check']=checked-end;base['e2e']=checked-start
    if arm!='S':assert (sha(inp),sha(ini))==(r['ip_hash'],r['ini_hash'])
    scores,diagn,records=evaluate(d,base,lines)
    assert bool(last['valid'])==bool(records[-1]['valid'])
    return dict(meta=base,scores=scores,extra=diagn,records=records)

PHASES=['classic_goal','classic_fixed','jp_goal','jp_fixed','3','10','30','60']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=PHASES)
    p.add_argument('--case')
    p.add_argument('--seed',type=int)
    p.add_argument('--methods',help='Comma-separated subset of F,H,FT,S')
    p.add_argument('--out',type=Path,default=R/'runs/replay')
    p.add_argument('--list',action='store_true',help='Count matched jobs without invoking a solver')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions')
    timed=a.phase.isdigit()
    assert sha(R/'model/T.bin')=='e60fb6861075187b322c2dd08addc80f3772c41011540642e2cdcf134988ebef'
    table=R/'results'/('quality/trials_'+a.phase+'.csv' if timed else 'restart/'+a.phase+'_trials.csv')
    allowed={'F','FT','S' if timed else 'H'}
    names=set(a.methods.split(',')) if a.methods else allowed
    if not names<=allowed:p.error('Allowed: '+str(allowed))
    root=R/'data'/('converted' if a.phase.startswith('jp') else 'classic')
    out=a.out.resolve()/a.phase
    targets=load(R/'results/targets/targets.json')['goals']
    seen=set();jobs=[]
    with table.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            c=row['case'];seed=int(row['seed'])
            if (a.case and a.case!=c) or (a.seed is not None and a.seed!=seed) or (c,seed) in seen:continue
            seen.add((c,seed))
            jobs.append((c,seed,row))
    if not jobs:p.error('No matching case/seed')
    print(len(jobs),'blocks;',len(jobs)*len(names),'solver calls')
    if a.list:return
    out.mkdir(exist_ok=True,parents=True)
    meta=load(R/'data/evaluation.json')
    for c,seed,row in jobs:
        nt.S=root
        m=meta[c]
        path=root/(c+'.json')
        if not path.exists():raise FileNotFoundError('Prepare inputs with datasets.py: '+str(path))
        j=dict(phase=a.phase,case=c,seed=seed,order=row['order'],rep=int(row['rep']))
        for arm in row['order']:
            method='FT' if arm=='T' else arm
            if method not in names:continue
            dst=out/f'{c}_{seed}_{method}.json'
            if dst.exists():continue
            print(a.phase,c,seed,method,flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                old=Path.cwd()
                try:
                    os.chdir(tmp)
                    if timed:
                        res=run_arm(j,m,arm,Path(tmp),int(a.phase))
                        if a.phase=='60':
                            res['targets']=[]
                            for threshold in targets[c]:
                                hits=[z['wall'] for z in res['records'] if z['valid'] and z['wall']<=60 and z['u']>=threshold-1e-8]
                                res['targets'].append(dict(goal=threshold,hit=bool(hits),wall=min(hits,default=60.)))
                    else:
                        res=trial(j,dict(m,src=str(path),goal=float(row['goal'])),arm)
                finally:os.chdir(old)
            tmpfile=dst.with_suffix('.tmp')
            tmpfile.write_text(json.dumps(dict(job=j,method=method,result=res),allow_nan=False))
            tmpfile.replace(dst)
if __name__=='__main__':main()
