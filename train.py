"""Fit from archived or regenerated samples; never overwrite the published model."""
from pathlib import Path
import json, argparse, hashlib
import numpy as np
R=Path(__file__).resolve().parent
import time,os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch as t
from torch import nn
t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32=False;t.use_deterministic_algorithms(True)
device=t.device('cuda' if t.cuda.is_available() else 'cpu')
SEED=31861011
STEPS=1200
class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(36,16);self.qkv=nn.Linear(16,48)
        self.mix=nn.Linear(16,16);self.norm1=nn.LayerNorm(16)
        self.ff=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,16))
        self.norm2=nn.LayerNorm(16);self.head=nn.Linear(16,1)
    def forward(self,x,mask):
        q0=self.proj(x)
        q,k,v=self.qkv(q0).reshape(len(q0),18,3,2,8).permute(2,0,3,1,4).unbind(0)
        soft=((q@k.transpose(-2,-1))/(8.**.5)).masked_fill(~mask[:,None,None,:],-1.e8).softmax(-1)
        z=self.norm1(q0+self.mix((soft@v).transpose(1,2).reshape(len(q0),18,16)))
        return self.head(self.norm2(z+self.ff(z))).squeeze(-1).masked_fill(~mask,-1.e8)
def load_data(folder):
    xs=[];masks=[];ys=[]
    for j in json.loads((R/'training/split.json').read_bytes()):
        if j['split']!='train':continue
        path=folder/(j['case']+'.npz')
        if folder.resolve()==(R/'training/samples').resolve():
            assert hashlib.sha256(path.read_bytes()).hexdigest()==j['sample']
        with np.load(path,allow_pickle=False) as data:
            h,x,y,mask=[data[k] for k in ('h','x','y','mask')]
        if len(h)==0:continue
        hit=y[:,:,:,1]; ev=np.minimum(1600.,y[:,:,:,3]); gain=1-y[:,:,:,2]/h[:,None,2,None]
        utility=hit*(.50+.25*(1.-ev/1600.)+.25*np.minimum(1.,gain/.002))
        assert np.isfinite(utility).all() and utility.min()>=0 and utility.max()<=1
        reward=utility.mean(1).astype('f4')
        xs.append(x);masks.append(mask);ys.append(reward)
    return tuple(np.concatenate(a) for a in (xs,masks,ys))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=Path,default=R/'training/samples')
    parser.add_argument('--output',type=Path,default=R/'runs/refit')
    parser.add_argument('--check',action='store_true',help='Check data and read frozen weights, no training')
    a=parser.parse_args()
    if not __debug__: raise RuntimeError('Assertions required')
    x,mask,reward=load_data(a.samples)
    print('states:',len(x),'informative:',int((reward.sum(1)>0).sum()))
    if a.check:
        net=Ranker()
        params=np.fromfile(R/'model/T.bin',dtype='<f4')
        assert len(params)==sum(p.numel() for p in net.parameters())==2833
        t.nn.utils.vector_to_parameters(t.from_numpy(params),net.parameters())
        with t.no_grad():
            assert t.isfinite(net(t.from_numpy(x[:16]),t.from_numpy(mask[:16]))).all()
        return
    a.output.mkdir(parents=True,exist_ok=False)
    t.manual_seed(SEED)
    idx=np.nonzero(reward.sum(1)>0)[0]
    assert len(idx)>300
    X,M,Y=[t.as_tensor(z,device=device) for z in (x,mask,reward)]
    net=Ranker().to(device)
    opt=t.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    schedule=t.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS)
    rng=np.random.default_rng(SEED+1)
    hist=[];tic=time.perf_counter()
    for step in range(1,STEPS+1):
        ii=t.as_tensor(rng.choice(idx,64),device=device,dtype=t.long)
        opt.zero_grad(set_to_none=True)
        scores=net(X[ii],M[ii])
        utility=Y[ii]; loss=-((scores.log_softmax(-1)*utility).sum(1)/utility.sum(1).sqrt()).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();schedule.step()
        if step%40==0:hist.append(dict(step=step,batch_loss=loss.item(),lr=opt.param_groups[0]['lr']))
    if device.type=='cuda':t.cuda.synchronize()
    net.cpu().eval()
    weights=np.concatenate([p.detach().numpy().ravel() for p in net.parameters()]).astype('<f4')
    assert len(weights)==2833 and np.isfinite(weights).all()
    weights.tofile(a.output/'T.bin')
    (a.output/'loss.json').write_text(json.dumps(hist,indent=2))
    print('Fit + export seconds',time.perf_counter()-tic)
    print('Identical to reference:',(a.output/'T.bin').read_bytes()==(R/'model/T.bin').read_bytes())
if __name__=='__main__': main()
