namespace dual {
constexpr int K=12,XD=24,NT=6,TD=12;
struct Inputs{float x[XD];float t[NT][TD];};
string mode;bool collect=false,check=false,fusion=false;
ofstream dump;
long long calls=0,changed=0,groups=0,refined=0,applied=0,matches=0;
double pick_us=0.;
mt19937 alt,random_pick; long long alternatives=0;
float anchor1[32][20],ab[32],anchor2[32],ab2;
void loadf(ifstream& f,void* m,int bytes){
    f.read((char*)m,bytes);if(!f)throw runtime_error("weight read error");
}
#define LOAD(p) loadf(f,&p,sizeof(p))
#include "network.hpp"
void init(string md,string shapes,string path,unsigned sd){
    mode=md;collect=md=="G";check=md=="CHECKF"||md=="CHECKM";fusion=md=="F"||md=="CHECKF";
    if(md=="A")return;
    if(md=="R"){alt.seed(sd^0x71f2ae51u);random_pick.seed(sd^0xc672ee55u);return;}
    if(!(collect||check||md=="M"||md=="F"))throw runtime_error("bad mode");
    alt.seed(sd^0x71f2ae51u);
    ifstream f("model/anchor.bin",ios::binary);
    LOAD(anchor1);LOAD(ab);LOAD(anchor2);LOAD(ab2);
    if(f.peek()!=EOF)throw runtime_error("excess weights");
    if(!collect)loadnet(fusion?"model/F.bin":"model/M.bin");
    if(collect||check){dump.open(path,ios::binary);if(!dump)throw runtime_error("dump file");}
}
double anchor(const float* x){
    double out=ab2;
    for(int j=0;j<32;j++){double z=ab[j];for(int p=0;p<20;p++)z+=anchor1[j][p]*x[p];out+=anchor2[j]*max(0.,z);}
    return out;
}
void feedback(const Layout& z,int i,int j,Inputs& res,bool local){
    V p=z.x.v[i],q=z.x.v[j],a=half(i,z.a[i]),b=half(j,z.a[j]);
    double u=sqrt(area/n),v=u*u;
    auto lc=[&](double x){return log1p(1e5*x/v)/8.;};
    double sum[2]={};
    double cs[4]={1,0,-1,0},sn[4]={0,1,0,-1};
    for(int r=0;r<2;r++){
        int src=r?j:i;V dest=r?p:q;
        double rank[3]={1e99,1e99,1e99};V pen[3]{};int js[3]={};
        for(int h=0;h<n;h++)if(h!=i&&h!=j){
            V delta=z.x.v[h]-dest;
            V d=obs(src,z.a[src],h,z.a[h]).penetration(delta);
            double sq=d.sq();sum[r]+=sq;
            if(!local)continue;
            double key=sq>1e-16?-sq:delta.sq();
            if(key>=rank[2])continue;
            int m=2;while(m>0&&key<rank[m-1]){rank[m]=rank[m-1];pen[m]=pen[m-1];js[m]=js[m-1];m--;}
            rank[m]=key;pen[m]=d;js[m]=h;
        }
        if(local)for(int k=0;k<3;k++){
            int h=js[k];V delta=z.x.v[h]-dest;V d=pen[k];V size=half(h,z.a[h]);
            double den=max(1e-8,sqrt(d.sq()));
            double vals[TD]={r?1.:-1.,delta.x/u,delta.y/u,size.x/u,size.y/u,cs[z.a[h]],sn[z.a[h]],lc(d.sq()),d.x/den,d.y/den,lc(loss[h]),partArea[kind[h]]/v};
            for(int o=0;o<TD;o++)res.t[r*3+k][o]=float(vals[o]);
        }
    }
    double vals[XD]={a.x/u,a.y/u,b.x/u,b.y/u,partArea[kind[i]]/v,partArea[kind[j]]/v,p.x/W,p.y/H,q.x/W,q.y/H,(p.x-q.x)/u,(p.y-q.y)/u,lc(loss[i]),lc(loss[j]),lc(wall(q,a).sq()),lc(wall(p,b).sq()),lc(sum[0]),lc(sum[1]),lc(rawloss[min(i,j)][max(i,j)]),area/(W*H),cs[z.a[i]],sn[z.a[i]],cs[z.a[j]],sn[z.a[j]]};
    for(int k=0;k<XD;k++)res.x[k]=float(vals[k]);
}
struct Future{bool ok;long long ev,probes;double width_,us;};
bool pending=false;
Future expected{};
long long beforeEv,beforeProbes;
void check_future(bool ok,double B){
    if(!pending)return;
    if(expected.ok!=ok||abs(B-expected.width_)>1e-7||expected.ev!=neval-beforeEv||expected.probes!=nprobe-beforeProbes)
        throw runtime_error("counterfactual replay differs");
    matches++;pending=false;
}
void label(const Layout& z,int i,int* js,Inputs* inputs,int chosen,double B,Pool& pool,int step,double until){
    auto t=Clock::now();double initialW=W;
    auto state=gen;auto ev=neval,pr=nprobe;
    static double weights0[N][N],raw0[N][N],loss0[N];
    auto restore=[&](){
        gen=state;W=initialW;neval=ev;nprobe=pr;
        copy_n(loss0,n,loss);
        for(int a=0;a<n;a++){copy_n(weights0[a],n,weights[a]);copy_n(raw0[a],n,rawloss[a]);}
    };
    copy_n(loss,n,loss0);
    for(int a=0;a<n;a++){copy_n(weights[a],n,weights0[a]);copy_n(rawloss[a],n,raw0[a]);}
    static Gate clone;
    clone.mode="A";
    for(int k=0;k<K;k++){
        restore();
        clone.calls=gate.calls;copy_n(gate.hist,64,clone.hist);clone.begin();
        Layout trial=z,best=z;swap(trial.x.v[i],trial.x.v[js[k]]);
        double after=B;Pool archive=pool;
        auto start=Clock::now();
        bool ok=repair_path(trial,best,after,1e12,archive,step,clone);
        double us=chrono::duration<double,micro>(Clock::now()-start).count();
        Future item={ok,neval-ev,nprobe-pr,after,us};
        if(ok&&!(after<B&&after>0))throw runtime_error("invalid width improvement");
        if(js[k]==chosen)expected=item;
        double hdr[10]={double(groups),double(i),double(js[k]),double(ok),double(item.ev),double(item.probes),B,after,us,double(js[k]==chosen)};
        dump.write((char*)hdr,sizeof(hdr));dump.write((char*)&inputs[k],sizeof(Inputs));
        if(ok)for(int h=0;h<n;h++){
            V p=best.x.v[h]-half(h,best.a[h]);double pose[3]={double(best.a[h]),p.x,p.y};
            dump.write((char*)pose,sizeof(pose));
        }
    }
    restore();t0+=Clock::now()-t;
    if(!dump)throw runtime_error("label file full");
    beforeEv=ev;beforeProbes=pr;pending=true;groups++;
}
int pick(const Layout& z,int i,int original,bool last,double B,Pool& pool,int step,double until){
    if(mode=="A")return original;
    ++calls;
    auto start=Clock::now();
    const int count=min(n-1,K);if(count<1)throw runtime_error("no partner");alternatives+=count;
    int js[K];js[0]=original;bool used[N]={};used[i]=used[original]=true;
    for(int k=1;k<count;k++){
        int best=-1;
        if(k<6){
            double d=1.e90;
            for(int j=0;j<n;j++)if(!used[j]){
                double t=(z.x.v[i]-z.x.v[j]).sq();if(t<d){d=t;best=j;}
            }
        }else do{best=int(alt()%n);}while(used[best]);
        used[best]=true;js[k]=best;
    }
    if(mode=="R"){
        int a=js[uniform_int_distribution<int>(0,count-1)(random_pick)];
        changed+=a!=original;pick_us+=chrono::duration<double,micro>(Clock::now()-start).count();
        return a;
    }
    bool sampling=last&&collect&&groups<120&&seconds()<until-.09;
    bool use=last&&!collect;
    if(use)applied++;
    Inputs inputs[K]{};int answer=original;double best=-1e60;
    for(int k=0;k<count;k++){
        int j=js[k];auto& f=inputs[k];feedback(z,i,j,f,use||sampling);
        double base=anchor(f.x);double val=base+(use?correction(f,fusion):0.);
        if(!isfinite(val))throw runtime_error("nonfinite score");
        if(check&&use&&applied<=10){
            double hdr[4]={double(i),double(j),base,val};
            dump.write((char*)hdr,sizeof(hdr));dump.write((char*)&f,sizeof(f));
        }
        refined++;
        if(val>best){best=val;answer=j;}
    }
    pick_us+=chrono::duration<double,micro>(Clock::now()-start).count();
    if(sampling)label(z,i,js,inputs,answer,B,pool,step,until);
    changed+=answer!=original;return answer;
}
}
