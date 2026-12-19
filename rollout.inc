// Offline only. The running solver is replayed against its own factual action.
namespace probe16 {
constexpr long long budget=1600;
int cap=0,samples=0,matches=0;
unsigned base_seed=0;
ofstream stream;
struct Outcome{long long ev,pr,ev0,pr0;double end;int step,tries;bool ok;};
vector<Outcome> pending;
void open(string path,int limit,unsigned seed){
    stream.open(path,ios::binary);if(!stream)throw runtime_error("branch file");
    cap=limit;base_seed=seed;
}
bool take(long long r){return samples<cap&&(r<=16||(r-16)%3==0);}
bool done(){return samples>=cap&&pending.empty();}
void close(){
    stream.close();
    if(!stream||matches!=samples||!pending.empty())throw runtime_error("unverified decisions");
    cout<<"REPLAY "<<samples<<' '<<matches<<endl;
}
void verify(bool ok,double B,int step){
    for(int k=int(pending.size())-1;k>=0;k--){
        auto &a=pending[k];long long e=neval-a.ev0,p=nprobe-a.pr0;
        if(!ok&&e<budget)continue;
        if(a.ev!=e||a.pr!=p||a.ok!=ok||a.tries!=step-a.step+1||B!=a.end)
            throw runtime_error("factual continuation mismatch");
        pending.erase(pending.begin()+k);++matches;
    }
}
bool advance(Layout& best,double& B,Pool& bank,int s,Gate& clone){
    if(s%330==0)bank.v.clear();
    clone.begin();
    double phase=(s%60)/60.;
    double f=phase<.35?.008:(phase<.65?.002:.00025);
    if(grid>1)f=max(f,.0006);
    W=B*(1.-f);
    int j=-1;
    if(!bank.v.empty()&&uni()>=.16)j=int(uni()*uni()*bank.v.size());
    Layout cur=j<0?best:bank.v[j].l;
    resetWeights();
    if(s!=0)shake(cur,1+rnd(uni()<.85?2:5),B,bank,s,1e12);
    return repair_path(cur,best,B,1e12,bank,s,clone);
}
void compare(const Pool& bank,const Layout& best,double B,int step,int actual){
    auto tic=Clock::now();
    const int count=int(bank.v.size());
    if(count<2||count>18||actual<0||actual>=count||dual::mode!="A"||gate.mode!="A")throw runtime_error("state");
    poolnet::features(bank,best,B,step);
    double head[6]={double(samples),double(step),B,double(count),double(actual),W};
    stream.write((char*)head,sizeof(head));
    stream.write((char*)poolnet::token,count*sizeof(poolnet::token[0]));
    const double init_w=W;
    const auto rng=gen;
    const auto e0=neval,p0=nprobe;
    static cert::Witness snap[N][N];
    static double ww[N][N],rr[N][N],ll[N];
    for(int i=0;i<n;i++){
        copy_n(cert::state[i]+i,n-i,snap[i]+i);
        copy_n(weights[i],n,ww[i]);copy_n(rawloss[i],n,rr[i]);
    }
    copy_n(loss,n,ll);
    auto reset=[&](){
        gen=rng;W=init_w;neval=e0;nprobe=p0;
        for(int i=0;i<n;i++){
            copy_n(snap[i]+i,n-i,cert::state[i]+i);
            copy_n(ww[i],n,weights[i]);copy_n(rr[i],n,rawloss[i]);
        }
        copy_n(ll,n,loss);
    };
    static Gate clone;
    clone.mode="A";
    for(int stream_id=0;stream_id<2;stream_id++){
        for(int j=0;j<count;j++){
            reset();
            if(stream_id)gen.seed((base_seed^0xace53d73u)+unsigned(step)*2654435761u);
            Pool local=bank;
            Layout cur=local.v[j].l,ret=best;
            double end=B;
            clone.calls=gate.calls;copy_n(gate.hist,64,clone.hist);clone.begin();
            resetWeights();
            auto begin=Clock::now();
            if(step!=0)shake(cur,1+rnd(uni()<.85?2:5),B,local,step,1e12);
            bool ok=repair_path(cur,ret,end,1e12,local,step,clone);
            int s=step+1;
            while(!ok&&neval-e0<budget)ok=advance(ret,end,local,s++,clone);
            double us=chrono::duration<double,micro>(Clock::now()-begin).count();
            if(ok&&!(end<B&&end>0))throw runtime_error("not improved");
            bool hit=ok&&neval-e0<=budget;
            double row[8]={double(j),double(hit),hit?end:B,double(neval-e0),double(nprobe-p0),double(s-step),double(ok),us};
            stream.write((char*)row,sizeof(row));
            if(hit)for(int i=0;i<n;i++){
                V p=ret.x.v[i]-half(i,ret.a[i]);
                double tr[3]={double(ret.a[i]),p.x,p.y};stream.write((char*)tr,sizeof(tr));
            }
            if(!stream_id&&j==actual)pending.push_back({neval-e0,nprobe-p0,e0,p0,end,step,s-step,ok});
        }
    }
    reset();samples++;
    if(!stream)throw runtime_error("incomplete branch write");
    t0+=Clock::now()-tic;
}
} // namespace probe16
