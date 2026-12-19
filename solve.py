"""Solve a single OR-Datasets strip instance with the frozen ranker. No training or target lookup."""
import argparse,math
import subprocess, tempfile, time, json
from pathlib import Path
import native as nt
import numpy as np
R=Path(__file__).resolve().parent
now=time.perf_counter
def command(args,cwd,timeout):
    return subprocess.run(list(map(str,args)),cwd=cwd,timeout=timeout,check=True,capture_output=True)

def choose(poly,lines,lim):
    scores=[]
    for row in lines:
        stamp=float(row[0]);w,u,b,v=nt.verify(poly,row[5:])
        assert abs(w*poly['scale']-float(row[4]))<1e-7 and max(b,v)<=1e-8
        if stamp<=lim:scores.append((u,stamp,w,row[5:]))
    if not scores:raise RuntimeError('no valid solution within the solver budget')
    return max(scores,key=lambda r:(r[0],-r[1]))
def use():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='Original OR-Datasets strip JSON, filename must be the case name.')
    p.add_argument('--seconds',type=float,default=3.0,help='Search budget in seconds, including model loading.')
    p.add_argument('--goal',type=float,help='Optional utilization percentage for early stopping.')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--method',choices=['F','H','FT'],default='FT')
    p.add_argument('--output',type=Path,required=True,help='New JSON file, including the verified poses.')
    a=p.parse_args()
    src=a.source.resolve(strict=True);dst=a.output.resolve()
    if dst.exists(): p.error('Output must be a new file')
    if not (a.seconds>0 and math.isfinite(a.seconds) and 0<=a.seed<2**32):p.error('Invalid duration or seed')
    if a.goal is not None and not 0<a.goal<=100:p.error('Goal is a percentage in (0,100]')
    if src.suffix.lower()!='.json':p.error('Expected a JSON input')
    if not __debug__:raise RuntimeError('Enable Python assertions for verification')
    if a.method=='FT' and nt.sha(R/'model/T.bin')!='e60fb6861075187b322c2dd08addc80f3772c41011540642e2cdcf134988ebef':
        raise RuntimeError('Unexpected weights')
    nt.S=src.parent
    with tempfile.TemporaryDirectory() as folder:
        g,i,o=[Path(folder)/f for f in ('geom.txt','init.txt','answer.txt')]
        start=now()
        poly=nt.parse(src.stem)
        nt.compile_geometry(poly,g);nt.initial(poly,i);t1=now()
        command([R/'build/solve.exe',g,i,a.seconds,a.seed,o,dict(F='A',H='H',FT='T')[a.method],'none','none',a.goal or 101,0],cwd=R,timeout=a.seconds+120)
        rows=[z.split() for z in o.read_text().splitlines()];t2=now()
        u,stamp,w,pose=choose(poly,rows,a.seconds)
        z=np.array(pose,float).reshape(-1,3)
        result=[]
        for (idx,copy),(rot,x,y) in zip(poly['source'],z):
            result.append(dict(item_id=idx,copy=copy,angle_deg=int(rot)*90,bbox_min_xy=[x/poly['scale'],y/poly['scale']]))
        answer=dict(case=src.stem,model=a.method,seed=a.seed,goal=a.goal,limit=a.seconds,utilization=u,
            target_reached=None if a.goal is None else bool(u>=a.goal-1e-8),width=w,height=poly['H'],solver_discovery=stamp,
            geometry_and_initial=t1-start,process=t2-t1,through_full_audit=now()-start,placements=result)
        dst.parent.mkdir(exist_ok=True,parents=True)
        with open(dst,'x',encoding='utf8') as f:json.dump(answer,f,ensure_ascii=False,indent=1,allow_nan=False)
        print(f"{answer['model']} {src.stem} U={u:.5f}% W={w:.7g} file={dst}")

if __name__=='__main__':use()
