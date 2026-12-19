
// deployable policy additions (research copy)
#define main full_solver_main
// Joint, continuous strip refinement. All units are the original polygon coordinates.
// Inputs are precomputed translation obstacles and a learned placement, never a target score.
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <random>
#include <vector>
#include <string>
#include <stdexcept>
using namespace std;
using Clock=chrono::steady_clock;
constexpr int N=100;
struct V {
    double x=0,y=0;
    V operator+(V b)const{return {x+b.x,y+b.y};}
    V operator-(V b)const{return {x-b.x,y-b.y};}
    V operator*(double z)const{return {x*z,y*z};}
    double dot(V b)const{return x*b.x+y*b.y;}
    double sq()const{return x*x+y*y;}
    V rot(int k)const{switch(k%4){case 1:return {-y,x};case 2:return {-x,-y};case 3:return {y,-x};default:return *this;}}
};
struct Edge{V p,d; double inv, slope, endY;};
struct Obstacle{
    vector<Edge> edges;
    double w=0,h=0;
    void add(V a,V b){
        V d=b-a;if(d.sq()<1e-24)return;
        edges.push_back({a,d,1./d.sq(),d.y==0?0:d.x/d.y,b.y});
        w=max(w,abs(a.x)); h=max(h,abs(a.y));
    }
    V penetration(V p)const{
        if(abs(p.x)>=w || abs(p.y)>=h)return {};
        bool inside=false;
        for(auto &e:edges){
            // Test the stored endpoints directly. Subtracting before comparing can
            // make adjacent edges disagree on a crossing at a common vertex.
            double y=p.y-e.p.y;
            if((p.y<e.p.y)!=(p.y<e.endY) && p.x<e.p.x+y*e.slope)inside=!inside;
        }
        if(!inside)return {};
        double best=1e50; V res;
        for(auto &e:edges){
            V r=p-e.p;
            r=r-e.d*clamp(r.dot(e.d)*e.inv,0.,1.);
            if(r.sq()<best){best=r.sq();res=r;}
        }
        return res;
    }
};
int n,m,grid,kind[N];
// Quarter-turn codes for each demanded copy. Support fixed, half turn or all.
int stride[N];
inline bool allowed(int i,int a){return a>=0 && a<4 && a%stride[i]==0;}
double H,area,partArea[N],W; V halfSize[4*N];
vector<Obstacle> obstacles;
int ix(int a,int b){return a*4*m+b;}
struct X{V v[N];};
struct Layout{X x; int a[N];};
V half(int i,int a){return halfSize[4*kind[i]+a];}
const Obstacle& obs(int i,int a,int j,int b){return obstacles[ix(4*kind[i]+a,4*kind[j]+b)];}
double width(const Layout& l){
    double w=0;
    for(int i=0;i<n;i++)w=max(w,l.x.v[i].x+half(i,l.a[i]).x);
    return w;
}
void readData(string fn){
    ifstream f(fn);
    f>>n>>m>>H>>area>>grid;
    if(!f||n>N||n<=0||m>n)throw runtime_error("invalid input");
    obstacles.resize(16*m*m);
    for(int i=0;i<n;i++)f>>kind[i];
    for(int i=0;i<n;i++){
        f>>stride[i];
        if(!f || (stride[i]!=1 && stride[i]!=2 && stride[i]!=4))throw runtime_error("unexpected orientation set");
    }
    for(int i=0;i<m;i++){
        double w,h;f>>w>>h>>partArea[i];
        for(int a=0;a<4;a++)halfSize[4*i+a]=a%2?V{h/2,w/2}:V{w/2,h/2};
    }
    for(int i=0;i<m;i++)for(int j=i;j<m;j++)for(int a=0;a<4;a++){
        int nr;f>>nr;
        while(nr--){
            int k;f>>k;
            if(!f||k<3||k>10000)throw runtime_error("invalid obstacle");
            vector<V> ring(k);for(auto &p:ring)f>>p.x>>p.y;
            for(int z=0;z<4;z++){
                int u=4*i+z,v=4*j+(a+z)%4;
                for(int q=0;q<k;q++){
                    V l=ring[q].rot(z),r=ring[(q+1)%k].rot(z);
                    obstacles[ix(u,v)].add(l,r);
                    if(i!=j)obstacles[ix(v,u)].add(l*(-1.),r*(-1.));
                }
            }
        }
    }
    if(!f)throw runtime_error("truncated geometry");
}
Layout readInit(string fn){
    ifstream f(fn);Layout l{};
    for(int i=0;i<n;i++){
        int id,a;double x,y;f>>id>>a>>x>>y;
        if(!f||id!=i||!allowed(i,a))throw runtime_error("bad warm start");
        l.a[i]=a;l.x.v[i]=V{x,y}+half(i,a);
    }return l;
}
mt19937 gen;
double uni(){return gen()*(1./4294967296.);}
int rnd(int k){return int(uni()*k);}
int turn(int i,int a){
    int offset = 1 + rnd(max(1,4/stride[i]-1));
    return (a+offset*stride[i])%4;
}
V wall(V p,V d){
    return {min(0.,p.x-d.x)+max(0.,p.x+d.x-W),min(0.,p.y-d.y)+max(0.,p.y+d.y-H)};
}
double weights[N][N],loss[N],rawloss[N][N];
long long neval=0,nprobe=0;
double dot(const X& a,const X& b){
    double s=0;for(int i=0;i<n;i++)s+=a.v[i].dot(b.v[i]);return s;
}
X diff(const X& a,const X& b){
    X c;for(int i=0;i<n;i++)c.v[i]=a.v[i]-b.v[i];return c;
}
void add(X& a,const X& b,double k){for(int i=0;i<n;i++)a.v[i]=a.v[i]+b.v[i]*k;}
// Half the objective gradient is returned. Weights remain fixed during each solve.
template<bool report=false>
double energy(const Layout& l,X& g){
    neval++;
    double E=0;
    for(int i=0;i<n;i++){
        V r=wall(l.x.v[i],half(i,l.a[i]));
        double z=weights[i][i]*r.sq();g.v[i]=r*weights[i][i];E+=z;
        if constexpr(report){loss[i]=z;rawloss[i][i]=r.sq();}
    }
    for(int i=0;i<n;i++){
        const auto* row=&obstacles[ix(4*kind[i]+l.a[i],0)];
        for(int j=i+1;j<n;j++){
            V r=row[4*kind[j]+l.a[j]].penetration(l.x.v[j]-l.x.v[i]);
            if constexpr(report)rawloss[i][j]=r.sq();
            if(r.sq()==0)continue;
            double z=weights[i][j]*r.sq();E+=z;r=r*weights[i][j];
            g.v[i]=g.v[i]-r;g.v[j]=g.v[j]+r;
            if constexpr(report){loss[i]+=z;loss[j]+=z;}
        }
    }return E;
}
/* Within a single settle() angles do not change.  For each pair the projected
   displacement in either axis is at most twice the largest object displacement.
   Rebuild on any larger step INCLUDING rejected line search proposals. */
#include "contact.hpp"
struct ContactList {
    struct Link{int a,b;const Obstacle* ob;};
    Link pairs[N*(N-1)/2];
    double radius;
    int count;
    double ax[N],ay[N];
    void rebuild(const Layout& l){
        count=0;
        double extra=2*radius+1e-8;
        for(int i=0;i<n;i++){
            V p=l.x.v[i];ax[i]=p.x;ay[i]=p.y;
            auto row=&obstacles[ix(4*kind[i]+l.a[i],0)];
            for(int j=i+1;j<n;j++){
                auto o=row+4*kind[j]+l.a[j];
                V d=l.x.v[j]-p;
                if(abs(d.x)<o->w+extra && abs(d.y)<o->h+extra)pairs[count++]={i,j,o};
            }
        }
    }
    double eval(const Layout& l,X& g){
        neval++;double e=0,travel=0;
        for(int i=0;i<n;i++){
            V p=l.x.v[i];
            travel=max(travel,max(abs(p.x-ax[i]),abs(p.y-ay[i])));
            V r=wall(p,half(i,l.a[i]));
            double w=weights[i][i];g.v[i]=r*w;e+=w*r.sq();
        }
        if(travel>radius)rebuild(l);
        for(int k=0;k<count;k++){
            const auto& c=pairs[k];int i=c.a,j=c.b;
#if CERT
            V r=cert::query(*c.ob,l.x.v[j]-l.x.v[i],i,j);
#else
            V r=c.ob->penetration(l.x.v[j]-l.x.v[i]);
#endif
            if(r.sq()==0)continue;
            double w=weights[i][j];e+=w*r.sq();r=r*w;
            g.v[i]=g.v[i]-r;g.v[j]=g.v[j]+r;
        }
        return e;
    }
};

struct State{X s,y;double rho,alpha;};
double settle(Layout& l,int limit){
    // Limited memory BFGS with backtracking, jointly moving all part centers.
    constexpr int M=7;
    static State mem[M];static X g,ng,p;static Layout nl;
    for(int i=0;i<n;i++)nl.a[i]=l.a[i];
    int count=0;
    static ContactList links;
    links.radius=.055*sqrt(area/n);links.rebuild(l);
    double e=links.eval(l,g),scale=0.48;
    for(int it=0;it<limit && e>1e-17;it++){
        for(int i=0;i<n;i++)p.v[i]=g.v[i];
        for(int k=count-1;k>=max(0,count-M);k--){
            auto& r=mem[k%M];r.alpha=dot(r.s,p)*r.rho;add(p,r.y,-r.alpha);
        }
        for(int i=0;i<n;i++)p.v[i]=p.v[i]*scale;
        for(int k=max(0,count-M);k<count;k++){
            auto& r=mem[k%M];double b=dot(r.y,p)*r.rho;add(p,r.s,r.alpha-b);
        }
        double descent=dot(p,g);
        if(descent<=1e-22)break;
        double a=1,ne;
        for(;;){
            for(int i=0;i<n;i++)nl.x.v[i]=l.x.v[i]+p.v[i]*(-a);ne=links.eval(nl,ng);
            if(ne<e-1e-4*a*descent)break;
            a*=0.5;if(a<1e-7)return e;
        }
        double ys=0;
        for(int i=0;i<n;i++)ys+=(ng.v[i]-g.v[i]).dot(nl.x.v[i]-l.x.v[i]);
        if(ys>1e-25){
            State &d=mem[count%M];
            for(int i=0;i<n;i++){
                d.y.v[i]=ng.v[i]-g.v[i];d.s.v[i]=nl.x.v[i]-l.x.v[i];
            }
            d.rho=1./ys;d.alpha=0;count++;scale=clamp(ys/dot(d.y,d.y),1e-4,2.);
        }
        double delta=e-ne;e=ne;
        for(int i=0;i<n;i++){l.x.v[i]=nl.x.v[i];g.v[i]=ng.v[i];}
        if(e>1e-7 && delta<1e-7*e)break;
    }
    return e;
}
bool acceptable(const Layout& l,double e){
    if(e>=1e-15)return false;
    for(int i=0;i<n;i++){
        auto p=l.x.v[i],h=half(i,l.a[i]);
        if(p.x-h.x < -5e-10 || p.y-h.y < -5e-10 || p.y+h.y>H+5e-10)return false;
    }
    return true;
}
struct Move{V p;int a;double cost;};
double single(const Layout& l,int i,int a,V p,V& grad,double cutoff){
    nprobe++;
    V r=wall(p,half(i,a));double E=r.sq()*weights[i][i];grad=r*weights[i][i];
    const auto* row=&obstacles[ix(4*kind[i]+a,0)];
    for(int j=0;j<n;j++)if(j!=i){
        r=row[4*kind[j]+l.a[j]].penetration(l.x.v[j]-p);
        E+=r.sq()*weights[i][j];grad=grad-r*weights[i][j];
        if(E>cutoff)return E;
    }return E;
}
constexpr int P=16,Q=8,K=5,DIM=P+Q*K;
int policy=0;
ofstream dataout;
long long choices=0,changed=0,extra=0;
double rankus=0;
double param[8000],single_pre;
void initialize(string md,string path,string log){
 if(md=="A")return;if(md=="H"){policy=6;return;}
 if(md=="collect"){policy=1;dataout.open(log,ios::binary);if(!dataout)throw runtime_error("data file");return;}
 if(md=="oracle"){policy=2;return;}
 if(log.find("parity")!=string::npos)dataout.open(log,ios::binary);ifstream f(path);int len=0;f>>policy>>len;
 if(policy<3||len<1||len>8000)throw runtime_error("model");
 for(int j=0;j<len;j++)f>>param[j];
 if(!f)throw runtime_error("params");
}
struct Item {float y,cost,x[DIM];};
struct Group {int size,greedy,force,idx;Item item[5];};
void describe(const Layout& l,int i,const Move& c,Item& d,double scale){
 auto x=d.x;
 auto h=half(i,c.a);V p=c.p;
 auto ls=[](double v){return log1p(1e5*v)/8.;};
 double inv=1./scale,inv2=inv*inv;
 V wr=wall(p,h);
 double z=weights[i][i]*wr.sq(),peak=0,ss=0;
 V grad=wr*weights[i][i];
 x[0]=ls(c.cost*inv2);x[1]=ls(z*inv2);x[2]=h.x*inv;x[3]=h.y*inv;
 x[4]=min(p.x-h.x,W-p.x-h.x)*inv;x[5]=min(p.y-h.y,H-p.y-h.y)*inv;
 x[6]=sqrt((p-l.x.v[i]).sq())*inv;x[7]=partArea[kind[i]]*inv2;
 x[8]=c.a!=l.a[i];
 int deg=0,near=0;double minGap=100;
 double key[K];fill(key,key+K,-1e60);
 for(int j=0;j<n;j++)if(j!=i){
    V b=half(j,l.a[j]),v=l.x.v[j]-p;
    double gap=max(abs(v.x)-b.x-h.x,abs(v.y)-b.y-h.y)*inv;
    if(gap>.35)continue;
    near++;minGap=min(minGap,gap);
    V r=obs(i,c.a,j,l.a[j]).penetration(v);
    double w=weights[i][j],a=w*r.sq();
    grad=grad-r*w;ss+=a*a;peak=max(a,peak);deg+=a>1e-10;
    double value=a>1e-10?1+a:-gap;
    if(value<=key[K-1])continue;
    int k=K-1;
    while(k && key[k-1]<value){key[k]=key[k-1];copy_n(x+P+(k-1)*Q,Q,x+P+k*Q);--k;}
    key[k]=value;
    auto u=x+P+k*Q;
    V q=l.x.v[j]; double len=sqrt(r.sq()+1e-16);
    u[0]=ls(a*inv2);u[1]=gap;u[2]=r.x/len;u[3]=r.y/len;
    u[4]=b.x*inv;u[5]=b.y*inv;
    u[6]=(r.x<=0?W-q.x-b.x:q.x-b.x)*inv;
    u[7]=(r.y<=0?H-q.y-b.y:q.y-b.y)*inv;
 }
 x[9]=deg*.2;x[10]=near*.1;x[11]=ls(peak*inv2);x[12]=ls(grad.sq()*inv2);
 x[13]=ss/(1e-20+c.cost*c.cost);x[14]=min(minGap,1.);x[15]=ls(single_pre*inv2);
}
double scoreMove(const Item& d){
    const auto x=d.x;
    const double *p=param;
    double u[24]{};
    for(int i=0;i<P;i++)u[i]=x[i];
    int dim=P;
    if(policy!=3){
        int cnt=0;double z[K][8],a[K]{},mx=-1e100,q[8]{};
        if(policy==5)for(int b=0;b<8;b++){
            q[b]=p[72+128+b];
            for(int j=0;j<P;j++)q[b]+=p[72+b*P+j]*u[j];
        }
        for(int k=0;k<K;k++){
            auto y=x+P+k*Q;if(y[4]==0)break;cnt++;
            for(int b=0;b<8;b++){
                double v=p[64+b];for(int j=0;j<Q;j++)v+=p[8*b+j]*y[j];
                z[k][b]=tanh(v);a[k]+=z[k][b]*q[b];
            }
            mx=max(mx,a[k]);
        }
        double total=0;for(int k=0;k<cnt;k++)total+=a[k]=policy==5?exp((a[k]-mx)/sqrt(8.)):1.;
        for(int k=0;k<cnt;k++)for(int b=0;b<8;b++)u[P+b]+=a[k]*z[k][b]/total;
        p+=72+(policy==5?136:0);dim+=8;
    }
    double s=p[dim*16+32];
    for(int j=0;j<16;j++){
        double v=p[dim*16+j];
        for(int b=0;b<dim;b++)v+=p[j*dim+b]*u[b];
        s+=tanh(v)*p[dim*16+16+j];
    }
    return s;
}

Move choose(const Layout& l,int i,bool force,Move* cand,int num,Move best){
 if(force&&policy!=1)return best;auto st=Clock::now();++choices;
 if(policy==1 && (choices%3!=1 || choices>12000))return best;
 Group g{};g.size=num;g.force=force;g.idx=choices;
 double scale=sqrt(area/n),minval=1e100;
 int pick=0;
 if(policy==6){
    for(int k=0;k<num;k++){
       auto c=cand[k];double val=c.cost*((c.p-l.x.v[i]).sq()>.01*scale*scale?.125:1.);
       if(val<minval){minval=val;pick=k;}
    }
    changed+=(cand[pick].p-best.p).sq()>1e-16||cand[pick].a!=best.a;
    rankus+=chrono::duration<double,micro>(Clock::now()-st).count();
    return cand[pick];
 }
 V tmp; single_pre=single(l,i,l.a[i],l.x.v[i],tmp,1e60);
 for(int k=0;k<num;k++){
    auto c=cand[k];auto &d=g.item[k];d.cost=c.cost;
    if(c.cost==best.cost&&c.a==best.a&&(c.p-best.p).sq()<1e-20)g.greedy=k;
    describe(l,i,c,d,scale);
    double v=0;
    if(policy<=2){
       Layout z=l;z.x.v[i]=c.p;z.a[i]=c.a;auto e0=neval;
       v=settle(z,28);extra+=neval-e0;d.y=v;
    }else {v=scoreMove(d);if(choices<=10&&dataout.is_open()){dataout.write((char*)&d,sizeof(d));dataout.write((char*)&v,sizeof(v));}}
    if(v<minval){pick=k;minval=v;}
 }
 if(policy==1){dataout.write((char*)&g,sizeof(g));return best;}
 changed+=pick!=g.greedy;
 rankus+=chrono::duration<double,micro>(Clock::now()-st).count();
 return cand[pick];
}



Move relocate(const Layout& l,int i,int trials,bool force){
    V old=l.x.v[i];int a0=l.a[i];V g;
    Move best{old,a0,force?1e60:single(l,i,a0,old,g,1e60)};
    double rad=sqrt(partArea[kind[i]]);
    // Sample pivots in the entire strip, in the local neighborhood and at contacts.
    Move chosen[4];for(auto &v:chosen)v.cost=1e60;
    for(int k=0;k<trials;k++){
        int a=k<4?k:stride[i]*rnd(4/stride[i]);
        if(!allowed(i,a))continue;
        V d=half(i,a);
        if(d.x*2>W||d.y*2>H)continue;
        V p;
        if(k<4)p=old;
        else if(k%5==0)p=old+V{uni()-.5,uni()-.5}*rad*1.6;
        else if(k%5==1){
            int j=rnd(n-1);if(j>=i)j++;
            auto &es=obs(j,l.a[j],i,a).edges;
            auto &e=es[rnd(int(es.size()))];p=l.x.v[j]+e.p+e.d*(uni()<.6?0.:uni());
        }
        else p={d.x+(W-2*d.x)*uni(),d.y+(H-2*d.y)*uni()};
        p.x=clamp(p.x,d.x,W-d.x);p.y=clamp(p.y,d.y,H-d.y);
        if(force&&(p-old).sq()<0.12*rad*rad)continue;
        double cost=single(l,i,a,p,g,chosen[a].cost);
        if(cost<chosen[a].cost)chosen[a]={p,a,cost};
        if(cost<1e-20)return {p,a,cost};
    }
    Move cand[5];int num=0;
    if(!force)cand[num++]=best;
    for(auto c:chosen)if(c.cost<1e50){
        for(int k=0;k<9;k++){
            single(l,i,c.a,c.p,g,1e60);bool ok=false;
            if(g.sq()<1e-11)break;
            for(double t=.5;t>=.003;t*=.5){
                V q=c.p-g*t,gg;
                double val=single(l,i,c.a,q,gg,c.cost);
                if(val<c.cost){c.p=q;c.cost=val;ok=true;break;}
            }
            if(!ok)break;
        }
        cand[num++]=c;if(c.cost<best.cost)best=c;
    }
    if(policy && num>=2 && best.cost>1e-15)return choose(l,i,force,cand,num,best);
    return best;
}
Clock::time_point t0;
double seconds(){return chrono::duration<double>(Clock::now()-t0).count();}
int worst(){
    int i=0;double b=-1;
    for(int j=0;j<n;j++){double t=loss[j]*(.25+uni());if(t>b){i=j;b=t;}}
    return i;
}
void resetWeights(){
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)weights[i][j]=(i==j?2.:1.);
}
void penalize(){
    double peak=1e-20;
    for(int i=0;i<n;i++)for(int j=i;j<n;j++)peak=max(peak,rawloss[i][j]);
    for(int i=0;i<n;i++)for(int j=i;j<n;j++){
        double k=i==j?2.:1.;
        weights[j][i]=weights[i][j]=max(k,weights[i][j]*.94+2.5*sqrt(rawloss[i][j]/peak));
    }
}
void reinsert(Layout& l,int i,bool force){
    Move mv=relocate(l,i,force?160:90,force);
    l.x.v[i]=mv.p;l.a[i]=mv.a;
}
int g_mode=0;double g_limit=1e9,g_bestB=0;
int learn_move(Layout& l,double e,double low,int stale,int due);
// Intervention after three existing settle iterations. Original continuous geometry remains unchanged.
#include <sstream>
struct Gate{
double tok[N][16]{},last[N][3]{},emb[N][128]{},par[5000]{},hist[64]{},gateus=0,failed=0;
long long startEval=0;
void loadnet(string path){
 if(mode=="record"||mode=="A"||mode=="base")return;
 ifstream f(path); int count=0;f>>count;
 if(count<=0||count>5000)throw runtime_error("bad model");
 for(int i=0;i<count;i++)f>>par[i];
 if(mode=="D")for(int i=0;i<n;i++)for(double &x:emb[i])f>>x;
 if(!f)throw runtime_error("short model");
}
void features(const Layout& l){
 for(int i=0;i<n;i++){
 auto p=l.x.v[i],h=half(i,l.a[i]); auto x=tok[i];
 x[0]=p.x/W;x[1]=p.y/H;x[2]=h.x/W;x[3]=h.y/H;x[4]=l.a[i]/3.;
 x[5]=min(p.x-h.x,W-p.x-h.x)/W;x[6]=min(p.y-h.y,H-p.y-h.y)/H;
 x[7]=log1p(1e5*loss[i]*n/area)/6;x[8]=0;x[9]=0;x[10]=1;x[11]=x[12]=0;
 double peak=0;
 for(int j=0;j<n;j++)if(i!=j){
 auto q=l.x.v[j],b=half(j,l.a[j]);double a=rawloss[min(i,j)][max(i,j)];
 double dx=q.x-p.x,dy=q.y-p.y;
 double gap=max((abs(dx)-h.x-b.x)/W,(abs(dy)-h.y-b.y)/H);
 x[8]+=(a>1e-10)*.2;x[9]+=(gap<.02)*.1;x[10]=min(x[10],gap);
 if(a>peak){peak=a;x[11]=dx/W;x[12]=dy/H;}
 }
 }
}
double predict(){
 double *w=par;
 auto linear=[&](double *in,int d,double *out,int m,bool act){
 for(int j=0;j<m;j++){double y=w[d*m+j];for(int k=0;k<d;k++)y+=in[k]*w[j*d+k];out[j]=act?tanh(y):y;}w+=m*(d+1);};
 double u[64]={};copy(v,v+15,u);int d=15;
 if(mode!="B"){
 bool att=mode=="E"||mode=="F";int r=mode=="C"?13:8;
 double z[N][8],q[N][8],k[N][8],val[N][8],a[N][8]{};
 if(mode!="C"){
 auto start=w;
 for(int i=0;i<n;i++){
 w=start;double in[141];copy(tok[i],tok[i]+16,in);
 if(mode=="D")copy(emb[i],emb[i]+128,in+13);
 linear(in,mode=="D"?141:mode=="F"?16:13,z[i],8,true);
 if(att){linear(z[i],8,q[i],8,false);linear(z[i],8,k[i],8,false);linear(z[i],8,val[i],8,false);}
 }
 if(att){
 auto ff=w;
 for(int i=0;i<n;i++){
 double t[N],mx=-1e100,s=0;
 for(int j=0;j<n;j++){t[j]=0;for(int b=0;b<8;b++)t[j]+=q[i][b]*k[j][b];t[j]/=sqrt(8.);mx=max(mx,t[j]);}
 for(int j=0;j<n;j++)s+=t[j]=exp(t[j]-mx);
 for(int j=0;j<n;j++)for(int b=0;b<8;b++)a[i][b]+=t[j]/s*val[j][b];
 for(int b=0;b<8;b++)a[i][b]+=z[i][b];
 w=ff;linear(a[i],8,z[i],8,true);
 for(int b=0;b<8;b++)z[i][b]+=a[i][b];
 }}
 }
 double cnt=0;
 for(int i=0;i<n;i++){auto x=mode=="C"?tok[i]:z[i];bool active=tok[i][7]>0;cnt+=active;
 for(int j=0;j<r;j++){u[d+j]+=x[j]/n;if(active)u[d+r+j]+=x[j];}}
 for(int j=0;j<r;j++)u[d+r+j]/=max(1.,cnt);d+=2*r;
 }
 double h[12],y;linear(u,d,h,12,true);linear(h,12,&y,1,false);return y;
}

    static constexpr int D=15,M=12;
    string mode,auditfile;
    ofstream log;
    double W1[M][D],b1[M],W2[M],b2,threshold=0,geo_cut=0;
    int calls=0,basins=0,cut=0,rounds=0,improved=0,mcalls=0;
    long long mprobes=0; double mus=0,bus=0,raw0=0,raw1=0,at2=0,firstlow=0;
    bool record=false;
    ofstream coord;
    double beforeB,earlyE,lateE,earlyL;
    long long ev0,probe0,earlyWork;
    void pose(int branch,const Layout& l){
        coord<<basins<<' '<<branch;
        for(int i=0;i<n;i++){auto p=l.x.v[i]-half(i,l.a[i]);coord<<' '<<l.a[i]<<' '<<p.x<<' '<<p.y;}
        coord<<'\n';
    }
    void fork_stop(const Layout& keep,double B){
        // settle uses energy<false>, no loss/rawloss or RNG changes.
        double saved[N][N],prev=W;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)saved[i][j]=weights[i][j];
        Layout z=keep;beforeB=B;W=B*.998;resetWeights();auto ev=neval;
        earlyE=settle(z,45);earlyL=width(z);earlyWork=neval-ev;
        if(earlyE<1e-15)pose(0,z);
        W=prev;for(int i=0;i<n;i++)for(int j=0;j<n;j++)weights[i][j]=saved[i][j];
        ev0=neval;probe0=nprobe;lateE=1e60;
    }
    Clock::time_point start;
    double v[D]{};
    void setup(string name,string path,string logfile){
        mode=name;if(path.find("smoke")!=string::npos)auditfile=logfile+".test";loadnet(path);
        if(mode=="record"){coord.open(logfile+".layouts");coord<<setprecision(17);log.open(logfile);log<<setprecision(17);}
        if(mode=="nn"||mode=="rule"||mode=="coin"||mode=="trend"){
            ifstream f(path); f>>threshold>>geo_cut;
            for(auto &r:W1)for(auto &a:r)f>>a;
            for(auto &a:b1)f>>a;
            for(auto &a:W2)f>>a;
            f>>b2;
            if(!f)throw runtime_error("weight file missing");
        }
    }
    double score(){
        double y=b2;
        for(int j=0;j<M;j++){
            double z=b1[j];for(int i=0;i<D;i++)z+=v[i]*W1[j][i];
            y+=W2[j]*tanh(z);
        }return y;
    }
    void begin(){start=Clock::now();basins++;startEval=neval;record=false;at2=0;firstlow=0;}
    bool decide(const Layout& cur,double raw,double low,double e,int noimp,double B,int step,int iter){
        auto st=Clock::now();
 if(mode=="F"||mode=="record"){
 for(int i=0;i<n;i++){
 auto p=cur.x.v[i];auto h=last[i];double r=log1p(1e5*loss[i]*n/area)/6;
 if(iter==0){h[0]=p.x/W;h[1]=p.y/H;h[2]=r;}
 if(iter==2){tok[i][13]=p.x/W-h[0];tok[i][14]=p.y/H-h[1];tok[i][15]=r-h[2];}
 }}
 if(iter==0)raw0=raw;
        if(iter==1)raw1=raw;
        if(iter!=2){gateus+=chrono::duration<double,micro>(Clock::now()-st).count();return false;}
        at2=raw;firstlow=low;calls++;
        if(mode=="base"||mode=="native"||mode=="origmax"||mode=="origlearn")return false;
        double s=0,pk=0,wall=0,sz=0,pairs=0,active=0;
        for(int i=0;i<n;i++){
            active+=loss[i]>1e-10;
            for(int j=i;j<n;j++){
                double a=rawloss[i][j]*(i==j?2:1);
                if(a>1e-10)pairs++;
                if(i==j)wall+=a;
                pk=max(pk,a);s+=a*a;sz+=a;
            }
        }
        double unit=area/n,eps=1e-15;
        auto lr=[&](double x,double y){return clamp(std::log((x+eps)/(y+eps)),-6.,6.)/3.;};
        v[0]=log1p(1e5*low/unit)/6;v[1]=log1p(1e5*raw/unit)/6;
        v[2]=lr(raw1,raw0);v[3]=lr(raw,raw1);v[4]=lr(low,raw0);
        v[5]=lr(raw,low);v[6]=noimp*.5;v[7]=active/n;
        v[8]=pk/(sz+eps);v[9]=wall/(sz+eps);v[10]=s/((sz+eps)*(sz+eps));
        v[11]=min(2.,pairs/n);v[12]=lr(e,raw);v[13]=(B-W)/B*100;
        v[14]=log1p(pairs)/4;
        record=mode=="record";
        bool stop=false;
        if(mode=="nn")stop=score()<threshold;
        if(mode=="rule")stop=v[5]>geo_cut; // excess above best, calibrated on training groups
        if(mode=="trend")stop=noimp>=2;
        if(mode=="coin"){unsigned x=(unsigned)basins*2654435761u; x^=x>>16; stop=(x%10000)<3500;}
        if(mode!="A"&&mode!="B")features(cur);
 if(!record){
 double y=mode=="A"?-v[1]:predict();
 if(calls<=5&&!auditfile.empty()){
 ofstream test(auditfile,ios::app);test<<setprecision(17)<<y;
 for(double x:v)test<<' '<<x;
 for(int i=0;i<n;i++)for(double x:tok[i])test<<' '<<x;
 test<<endl;}
 int rank=0;for(double h:hist)rank+=h<y;
 stop=calls>64&&rank<22;hist[(calls-1)%64]=y;
 }
 gateus+=chrono::duration<double,micro>(Clock::now()-st).count();
 cut+=stop;return stop;
    }
    bool finish(bool ok,double low,int why,const Layout& final){
        improved+=ok;if(!ok)failed+=neval-startEval;
        auto us=chrono::duration<double,micro>(Clock::now()-start).count();
        bus+=us;
        if(record){
            if(ok)pose(1,final);
            log<<basins<<' '<<beforeB<<' '<<earlyE<<' '<<earlyL<<' '<<earlyWork<<' '<<lateE<<' '<<width(final)<<' '<<neval-ev0<<' '<<nprobe-probe0<<' '<<W<<' ';
            for(auto x:v)log<<x<<' ';
            log<<firstlow<<' '<<low<<' '<<ok<<' '<<why<<' '<<us;for(int i=0;i<n;i++)for(double x:tok[i])log<<' '<<x;log<<'\n';
        }
        return ok;
    }
} gate;

bool repair(Layout& l,int iters,double until){
    resetWeights();
    Layout best=l;double low=1e60;int stale=0;
    for(int it=0;it<iters && seconds()<until;it++){
        double e=settle(l,it==0?65:28);
        if(e<.1)e=settle(l,240);
        if(acceptable(l,e))return true;
        X g;energy<true>(l,g);double raw=0;
        for(int i=0;i<n;i++)for(int j=i;j<n;j++)raw+=rawloss[i][j];
        if(raw<low*.999){low=raw;best=l;stale=0;}
        else stale++;
        if(stale>=14){
            if(uni()<.65)l=best;
            resetWeights();stale=0;
            int i=rnd(n),j=rnd(n);
            if(uni()<.55)swap(l.x.v[i],l.x.v[j]);
            else reinsert(l,i,true);
            continue;
        }
        penalize();
        if(it%3!=0 || e>1.){
            if(it==0 && g_mode!=0){
            auto st=Clock::now();long long p=nprobe;
            if(g_mode==3){
                X z;energy<true>(l,z);int winner=0;
                for(int j=1;j<n;j++)if(loss[j]>loss[winner])winner=j;
                reinsert(l,winner,true);
            }else learn_move(l,e,low,stale,1);
            gate.mus+=chrono::duration<double,micro>(Clock::now()-st).count();
            gate.mcalls++;gate.mprobes+=nprobe-p;
            }
            else{int i=worst();reinsert(l,i,uni()<.15);if(uni()<.28)reinsert(l,rnd(n),true);}
        }
    }
    l=best;return false;
}

// Continue from nearby low-penalty states as well as the best feasible state.
// Avoid discarding a rearrangement just because it still has a few collisions.
struct PoolEntry {Layout l;double score,refW;};
struct Pool{
    vector<PoolEntry> v;
    void push(const Layout& z,double e){
        if(e>1e50)return;
        for(auto& y:v)if(abs(y.score-e)<.0005*e+1e-8)return;
        v.push_back({z,e,W});
        sort(v.begin(),v.end(),[](const auto& a,const auto& b){return a.score<b.score;});
        if(v.size()>18)v.pop_back();
    }
    Layout get(){
        return v[int(uni()*uni()*v.size())].l;
    }
};
bool repair_path(Layout& cur,Layout& best,double& B,double until,Pool& archive,int step,Gate& gstate){
    Layout keep=cur;double low=1e60;
    int noimp=0;
    for(int it=0;it<25 && seconds()<until;it++){
        gstate.rounds++;double e=settle(cur,it?28:55);
        if(e<.2)e=settle(cur,240);
        if(acceptable(cur,e)){best=cur;B=width(cur);return gstate.finish(true,0.,1,best);}
        X g;energy<true>(cur,g);double raw=0;
        for(int i=0;i<n;i++)for(int j=i;j<n;j++)raw+=rawloss[i][j]*(i==j?2.:1.);
        if(raw<low*.999){low=raw;keep=cur;noimp=0;}
        else if(++noimp>=7)break;
        if(gstate.decide(cur,raw,low,e,noimp,B,step,it))break;
        if(it==2&&gstate.record)gstate.fork_stop(keep,B);
        penalize();
        int id=worst();
        if(it%3!=0){
            if(uni()<.85)reinsert(cur,id,uni()<.25);
            else cur.a[id]=turn(id,cur.a[id]);
        }
    }
    if(low<1e50){
        // Re-score at a common target for pool diversity.
        W=B*.998;resetWeights();
        double score=settle(keep,45);gstate.lateE=score;
        archive.push(keep,score);
        if(acceptable(keep,score)){best=keep;B=width(keep);return gstate.finish(true,low,2,best);}
    }
    return gstate.finish(false,low,0,best);
}

#include "policy.hpp"
void shake(Layout& z,int k,double B,Pool& archive,int step,double until){
    for(int j=0;j<k;j++){
        X g;energy<true>(z,g);
        int i=uni()<.60?worst():rnd(n);
        double draw=uni();
        if(draw<.33){
            int other=rnd(n-1);if(other>=i)other++;
            if(uni()<.5){
                double dist=1e50;
                for(int r=0;r<6;r++){
                    int b=rnd(n);if(i==b||kind[i]==kind[b])continue;
                    double d=(z.x.v[b]-z.x.v[i]).sq();
                    if(d<dist){dist=d;other=b;}
                }
            }
            other=dual::pick(z,i,other,j+1==k,B,archive,step,until);swap(z.x.v[i],z.x.v[other]);
        }else if(draw<.55){
            z.a[i]=turn(i,z.a[i]);
        }else reinsert(z,i,true);
    }
}
#include "poolnet.hpp"
#include "../width_rule.hpp"
#if SAMPLE
#include "../rollout.inc"
#endif
bool withT=false,greedy=false; double scoring_us=0;
long long rankings=0,overrides=0,members=0;
bool basin(Layout& best,double& B,double until,Pool& archive,int step){
    // Larger moves early, fine compression at the end of each cycle.
    gate.begin();double phase=(step%60)/60.;
    double saving=phase<.35?.008:(phase<.65?.002:.00025);
    if(grid>1)saving=max(saving,.0006);
    W=B*(1.-saving);
    int j=-1;
    if(!archive.v.empty()&&uni()>=.16)j=int(uni()*uni()*archive.v.size());
    if(j>=0&&archive.v.size()>=2){
        rankings++;members+=archive.v.size();
#if SAMPLE
        if(probe16::take(rankings))probe16::compare(archive,best,B,step,j);
#endif
        if(width17::enabled){
            auto tick=Clock::now();
            int chosen=width17::select(archive,best,B,step);
            overrides+=chosen!=j;j=chosen;
            scoring_us+=chrono::duration<double,micro>(Clock::now()-tick).count();
        }
        if(withT){
            auto tick=Clock::now();
            poolnet::features(archive,best,B,step);
            int chosen=poolnet::predict(int(archive.v.size()));
            overrides+=chosen!=j;j=chosen;
            scoring_us+=chrono::duration<double,micro>(Clock::now()-tick).count();
        }
    }
    Layout cur=j<0?best:archive.v[j].l;
    resetWeights();
    if(step!=0)shake(cur,1+rnd(uni()<.85?2:5),B,archive,step,until);
    bool ok=repair_path(cur,best,B,dual::pending?1e12:until,archive,step,gate);
    dual::check_future(ok,B);
#if SAMPLE
    probe16::verify(ok,B,step);
#endif
    return ok;
}
// On a coarse common lattice the set of translations is small enough to scan.
// The lookup uses the same vector obstacles. Contacts are checked again on raw polygons.
struct Table{
    int dx,dy,pitch;
    vector<float> val;
    float at(int x,int y)const{
        if(abs(x)>dx||abs(y)>dy)return 0;
        return val[(y+dy)*pitch+dx+x];
    }
};
vector<Table> tbl;
int gw[4*N],gh[4*N];
void makeTables(){
    tbl.resize(obstacles.size());
    for(int u=0;u<4*m;u++){
        gw[u]=int(round(2*halfSize[u].x/grid));
        gh[u]=int(round(2*halfSize[u].y/grid));
    }
    for(int u=0;u<4*m;u++)for(int v=0;v<4*m;v++){
        Table &t=tbl[ix(u,v)];t.dx=max(gw[u],gw[v]);t.dy=max(gh[u],gh[v]);
        t.pitch=2*t.dx+1;t.val.resize(t.pitch*(2*t.dy+1));
        auto& ob=obstacles[ix(u,v)];
        for(int y=1-gh[v];y<gh[u];y++)for(int x=1-gw[v];x<gw[u];x++){
            V d=V{x*double(grid),y*double(grid)}+halfSize[v]-halfSize[u];
            double q=ob.penetration(d).sq()/(grid*grid);
            if(q>1e-9)t.val[(y+t.dy)*t.pitch+t.dx+x]=float(.4+sqrt(q));
        }
    }
}
struct Pos{int u,x,y;};
struct GridSol{Pos p[N];};
int nx,ny;
const Table& lookup(int u,int v){return tbl[ix(u,v)];}
GridSol project(const Layout& z){
    GridSol s;
    for(int i=0;i<n;i++){
        int u=kind[i]*4+z.a[i];
        if(gw[u]>nx||gh[u]>ny){
            if(stride[i]!=1)throw runtime_error("no allowed grid projection");
            u=kind[i]*4+((z.a[i]+1)%4);
        }
        V p=z.x.v[i]-halfSize[u];
        s.p[i]={u,clamp(int(round(p.x/grid)),0,nx-gw[u]),clamp(int(round(p.y/grid)),0,ny-gh[u])};
    }
    return s;
}
Layout unproject(const GridSol& s){
    Layout l{};
    for(int i=0;i<n;i++){
        auto p=s.p[i];l.a[i]=p.u%4;
        l.x.v[i]=V{p.x*double(grid),p.y*double(grid)}+halfSize[p.u];
    }
    return l;
}
double conflicts(const GridSol& s){
    fill(loss,loss+n,0.);
    double sum=0;
    for(int i=0;i<n;i++)for(int j=0;j<i;j++){
        auto a=s.p[i],b=s.p[j];
        double v=lookup(a.u,b.u).at(b.x-a.x,b.y-a.y);
        sum+=v;loss[i]+=weights[i][j]*v;loss[j]+=weights[i][j]*v;
        rawloss[j][i]=v;
    }
    return sum;
}
void gridMove(GridSol& s,int i,bool force){
    double bestCost=1e60;Pos best=s.p[i],old=best;
    int count=0;
    static vector<float> cost;
    cost.resize((nx+1)*(ny+1));
    for(int u=4*kind[i];u<4*kind[i]+4;u+=stride[i]){
        int cols=nx-gw[u]+1,rows=ny-gh[u]+1;
        if(cols<=0||rows<=0)continue;
        fill(cost.begin(),cost.begin()+rows*cols,0.f);
        for(int j=0;j<n;j++)if(j!=i){
            auto b=s.p[j];const auto& t=lookup(b.u,u);
            int l=max(0,b.x-gw[u]+1),r=min(cols,b.x+gw[b.u]);
            int lo=max(0,b.y-gh[u]+1),hi=min(rows,b.y+gh[b.u]);
            float w=float(weights[i][j]);
            for(int y=lo;y<hi;y++){
                auto q=&t.val[(y-b.y+t.dy)*t.pitch+t.dx+l-b.x];
                auto ptr=cost.data()+y*cols+l;
                for(int k=0;k<r-l;k++)ptr[k]+=w*q[k];
            }
        }
        for(int b=0;b<cols*rows;b++){
            if(cost[b]>bestCost+1e-5)continue;
            int x=b%cols,y=b/cols;
            if(force&&abs(x-old.x)+abs(y-old.y)<max(2,(gw[u]+gh[u])/3))continue;
            if(u==old.u&&old.x==x&&old.y==y)continue;
            if(cost[b]<bestCost-1e-5){bestCost=cost[b];count=0;}
            if(rnd(++count)==0)best={u,x,y};
        }
    }
    s.p[i]=best;
}
bool lattice(Layout& best,double& B,double until){
    if(tbl.empty())makeTables();
    nx=int(floor((B-.01)/grid));ny=int(round(H/grid));
    if(nx*ny*grid*grid<area)return false;
    for(int i=0;i<n;i++){
        int u=4*kind[i];if((gw[u]>nx||gh[u]>ny)&&(stride[i]!=1||gh[u]>nx||gw[u]>ny))return false;
    }
    GridSol start=project(best),s=start,elite=start;
    double low=1e50;
    int stale=0,prev=-1,epoch=0;
    resetWeights();
    for(int it=0;seconds()<until;it++){
        double e=conflicts(s);
        if(e==0){best=unproject(s);B=width(best);return true;}
        if(e<low-1e-6){elite=s;low=e;stale=0;}
        else stale++;
        if(stale>1400){
            epoch++;
            if(epoch%6==0)s=start;else if(epoch%3!=0)s=elite;
            resetWeights();stale=0;
            int k=2+rnd(n/3);
            while(k--)gridMove(s,rnd(n),true);
            prev=-1;continue;
        }
        if(prev>=0)loss[prev]*=.07;
        int i=worst();prev=i;
        for(int j=0;j<n;j++)if(i!=j){
            double q=rawloss[min(i,j)][max(i,j)];
            if(q>0)weights[j][i]=weights[i][j]+=0.42+0.5*uni();
        }
        if(it%45==0)for(int j=0;j<n;j++)for(int k=0;k<j;k++)
            weights[k][j]=weights[j][k]=max(1.,weights[j][k]*.91);
        if(uni()<.075)i=rnd(n);
        gridMove(s,i,uni()<.09);
    }
    return false;
}


#undef main
#include <sstream>
#include <vector>

struct MLP{
    std::vector<std::vector<double>> W[3];std::vector<double> b[3];
    double mu[21],sd[21];int dims[4]={21,64,32,1};bool loaded=false;
    void load(const string& wf,const string& sf){
        ifstream f(wf);string tag;int r,c;
        f>>dims[0]>>dims[1]>>dims[2]>>dims[3];
        for(int li=0;li<3;li++){f>>tag>>r>>c;W[li].assign(r,std::vector<double>(c));
            for(int i=0;i<r;i++)for(int j=0;j<c;j++)f>>W[li][i][j];
            f>>tag;b[li].assign(r,0);for(int i=0;i<r;i++)f>>b[li][i];}
        ifstream g(sf);for(int i=0;i<21;i++)g>>mu[i];for(int i=0;i<21;i++)g>>sd[i];
        if(!f||!g)throw runtime_error("bad model files");loaded=true;
    }
    double forward(const double* feat)const{
        double x[21];for(int i=0;i<21;i++)x[i]=(feat[i]-mu[i])/sd[i];
        double h1[64],h2[32];
        for(int i=0;i<64;i++){double s=b[0][i];for(int j=0;j<21;j++)s+=W[0][i][j]*x[j];h1[i]=s>0?s:0;}
        for(int i=0;i<32;i++){double s=b[1][i];for(int j=0;j<64;j++)s+=W[1][i][j]*h1[j];h2[i]=s>0?s:0;}
        double o=b[2][0];for(int j=0;j<32;j++)o+=W[2][0][j]*h2[j];
        return 1.0/(1.0+exp(-o));
    }
};
MLP g_mlp;

void feat_vec(const Layout& l,const Layout& z,int part,int act,double saved[],int deg[],
              double e,double low,int stale,int due,double* out){
    int j=max(0,part);
    V d=half(j,z.a[j]),p=z.x.v[j];V od=half(j,l.a[j]),op=l.x.v[j];
    X gg;double ew=energy(z,gg);
    resetWeights();X gu;double eu=energy(z,gu);
    out[0]=ew;out[1]=eu;out[2]=wall(p,d).sq();out[3]=saved[j];out[4]=deg[j];
    out[5]=partArea[kind[j]];out[6]=kind[j];out[7]=((z.a[j]-l.a[j])%4+4)%4;
    out[8]=hypot(p.x-op.x,p.y-op.y);out[9]=d.x;out[10]=d.y;out[11]=od.x;out[12]=od.y;
    double prog=seconds()/g_limit;int band=prog<.2?0:(prog<.6?1:2);
    out[13]=e;out[14]=W;out[15]=g_bestB;out[16]=n;out[17]=band;out[18]=due;out[19]=low;out[20]=stale;
}

int learn_move(Layout& l,double e,double low,int stale,int due){
    X g;energy<true>(l,g);
    double saved[N];int deg[N]={};
    for(int i=0;i<n;i++){saved[i]=loss[i];
        for(int j=0;j<n;j++)if(j!=i&&rawloss[min(i,j)][max(i,j)]>1e-12)deg[i]++;}
    double wcur[N][N];for(int i=0;i<n;i++)for(int j=0;j<n;j++)wcur[i][j]=weights[i][j];
    double bestscore=-1e300;int bpart=-1,ba=0;V bp{};double fv[21];
    auto consider=[&](int part,int act,const Layout& z){
        feat_vec(l,z,part,act,saved,deg,e,low,stale,due,fv);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)weights[i][j]=wcur[i][j];
        double score=(g_mode==2)?g_mlp.forward(fv):((act==3)?saved[max(0,part)]:-1e299);
        if(score>bestscore){bestscore=score;bpart=part;if(part>=0){ba=z.a[part];bp=z.x.v[part];}}
    };
    consider(-1,-1,l);
    for(int i=0;i<n;i++){
        for(int a=0;a<3;a++){Layout z=l;z.a[i]=(z.a[i]+1+a)%4;if(!allowed(i,z.a[i]))continue;consider(i,a,z);}
        {Layout z=l;reinsert(z,i,true);consider(i,3,z);}
    }
    if(bpart>=0){l.a[bpart]=ba;l.x.v[bpart]=bp;}
    return bpart;
}

struct Snap{
    long long id=0,tries=0,neval0=0,nprobe0=0;int band=0,n=0,due=0,stale=0,fails=0;
    double prog=0,elapsed=0,remaining=0,W=0,B=0,H=0,e=0,low=0,frac=0;
    mt19937 rng;Layout l{},best{};double w[N][N]{};
};
Snap load_snap(const string& fn){
    ifstream f(fn);Snap s;
    f>>s.id>>s.tries>>s.band>>s.prog>>s.elapsed>>s.remaining>>s.W>>s.B>>s.H>>s.n
     >>s.e>>s.due>>s.low>>s.stale>>s.fails>>s.frac>>s.neval0>>s.nprobe0;
    f>>s.rng;
    for(int i=0;i<s.n;i++){int a;double x,y;f>>a>>x>>y;s.l.a[i]=a;s.l.x.v[i]=V{x,y};}
    for(int i=0;i<s.n;i++)for(int j=0;j<s.n;j++)f>>s.w[i][j];
    for(int i=0;i<s.n;i++){int a;double x,y;f>>a>>x>>y;s.best.a[i]=a;s.best.x.v[i]=V{x,y};}
    if(!f)throw runtime_error("bad snapshot");return s;
}
int gencheck(int argc,char** argv){
    readData(argv[1]);Snap s=load_snap(argv[2]);unsigned prop_seed=stoul(argv[4]);
    g_limit=s.remaining>0?s.elapsed+s.remaining:40.0;g_bestB=s.B;W=s.W;
    gen.seed(prop_seed);t0=Clock::now();
    Layout l=s.l;double low=s.low;int stale=s.stale;
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)weights[i][j]=s.w[i][j];
    X g;energy<true>(l,g);
    double saved[N];int deg[N]={};
    for(int i=0;i<n;i++){saved[i]=loss[i];
        for(int j=0;j<n;j++)if(j!=i&&rawloss[min(i,j)][max(i,j)]>1e-12)deg[i]++;}
    double wcur[N][N];for(int i=0;i<n;i++)for(int j=0;j<n;j++)wcur[i][j]=weights[i][j];
    ofstream out(argv[5]);out<<setprecision(17);
    auto emit=[&](int part,int act,const Layout& z){
        double fv[21];feat_vec(l,z,part,act,saved,deg,s.e,low,stale,s.due,fv);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)weights[i][j]=wcur[i][j];
        int j=max(0,part);
        out<<part<<' '<<act<<' '<<l.a[j]<<' '<<z.a[j]<<' '<<z.x.v[j].x<<' '<<z.x.v[j].y;
        for(int k=0;k<21;k++)out<<' '<<fv[k];out<<'\n';
    };
    emit(-1,-1,l);
    for(int i=0;i<n;i++){
        for(int a=0;a<3;a++){Layout z=l;z.a[i]=(z.a[i]+1+a)%4;if(!allowed(i,z.a[i]))continue;emit(i,a,z);}
        {Layout z=l;reinsert(z,i,true);emit(i,3,z);}
    }
    cout<<"gencheck_done n="<<n<<endl;return 0;
}

int main(int argc,char** argv){
    if(argc>=6 && string(argv[3])=="gencheck")return gencheck(argc,argv);
    if(argc<6)return 1;
    readData(argv[1]);Layout start=readInit(argv[2]);
    double limit=stod(argv[3]);gen.seed(stoul(argv[4]));
    if(argc<9)return 2;
    string md=argv[6];g_mode=md=="native"?0:md=="origmax"?1:md=="origlearn"?2:3;
    if(md!="A"&&md!="T"&&md!="H")return 3;
    width17::enabled=(md=="H");if(width17::enabled)md="A";
    t0=Clock::now();withT=md=="TM"||md=="T"||md=="TR";greedy=md=="GM";if(withT)poolnet::load();dual::init(md=="A"||md=="T"?"A":md=="TR"?"R":"M",argv[7],argv[8],stoul(argv[4]));md="A";gate.setup(md,argv[7],argv[8]);gate.gateus=seconds()*1e6;
    if(g_mode==2){if(argc<9)throw runtime_error("learn needs weights+scaler");g_mlp.load(argv[7],argv[8]);}
    g_limit=min(3.,limit);
    Layout best=start;double B=width(best);W=B;g_bestB=B;
    ofstream out(argv[5]);out<<setprecision(17);
    double lower=area/H;
    for(int i=0;i<n;i++)lower=max(lower,2*(stride[i]==1?min(half(i,0).x,half(i,0).y):half(i,0).x));
    int tries=0,success=0;
    auto save=[&](){
        for(int i=0;i<n;i++)if(!allowed(i,best.a[i]))throw runtime_error("angle at output");
        out<<seconds()<<' '<<tries<<' '<<neval<<' '<<nprobe<<' '<<B;
        for(int i=0;i<n;i++){V p=best.x.v[i]-half(i,best.a[i]);out<<' '<<best.a[i]<<' '<<p.x<<' '<<p.y;}
        out<<endl;
    };
    save();
    double frac=.04;int fails=0;Pool archive;int steps=0;
    const double goal=argc>9?stod(argv[9]):101.;
    const long long quota=argc>10?stoll(argv[10]):0;
    #if SAMPLE
    if(argc!=13 || withT || quota==0)throw runtime_error("collector args");
    probe16::open(argv[11],stoi(argv[12]),stoul(argv[4]));
#endif
    double gridAt=-1,gridB=0;long long gridEval=-1,gridProbe=-1;
    while(seconds()<limit){
        #if SAMPLE
        if(probe16::done() || (neval>=quota && probe16::pending.empty()))break;
#else
        if(quota>0&&neval>=quota)break;
#endif
        if(100.*area/H/B>=goal-1.e-8)break;
        tries++;g_bestB=B;
        if(!quota && grid>=5 && H/grid<=80 && B/grid<=120 && seconds()>g_limit*.45){
            if(gridAt<0){gridAt=seconds();gridB=B;gridEval=neval;gridProbe=nprobe;}
            if(lattice(best,B,limit)){success++;save();continue;}break;
        }
        if(fails>=4){
            double prev=B;
            if(basin(best,B,limit,archive,steps++)){success++;save();if(prev-B>B*.003)archive.v.clear();frac=.002;fails=0;}
            if(steps%330==0)archive.v.clear();continue;
        }
        double delta=max(.00012*B,frac*B);W=max(lower,B-delta);
        if(W>=B-1e-7)break;
        Layout trial=best;double cut=uni()*B;
        for(int i=0;i<n;i++){auto &x=trial.x.v[i].x;if(tries%3==0){if(x>cut)x-=B-W;}else x*=W/B;}
        resetWeights();
        if(fails>1){int times=1+rnd(1+min(3,fails/3));
            while(times--){int i=rnd(n),j=rnd(n);if(uni()<.52)swap(trial.x.v[i],trial.x.v[j]);else reinsert(trial,i,true);}}
        if(repair(trial,24+min(8,fails)*9,limit)){best=trial;B=width(best);success++;save();fails=0;frac=min(.045,frac*1.28);}
        else{frac=max(.00015,frac*.53);fails++;if(fails%6==0)frac=(.001+.008*uni())*max(0.,1.-seconds()/g_limit);}
    }
    #if SAMPLE
    probe16::close();
#endif
    double finished=seconds();
#if VALIDATE17
    cout<<"CHECK17 "<<width17::states<<' '<<width17::checked<<' '<<width17::changedFirst<<' '<<width17::roundTies<<' '<<setprecision(17)<<width17::maxScaled<<' '<<width17::maxToken<<endl;
#endif
    cout<<"CLOCK "<<chrono::duration_cast<chrono::nanoseconds>(t0.time_since_epoch()).count()<<' '<<setprecision(17)<<gridAt<<' '<<gridB<<' '<<gridEval<<' '<<gridProbe<<endl;
    auto &met=cert::meter;
    cout<<"CERT "<<CERT<<' '<<met.calls<<' '<<met.box<<' '<<met.outside<<' '<<met.inside<<' '<<met.cross<<' '<<met.miss<<' '<<met.near<<' '<<met.changed<<' '<<setprecision(17)<<finished<<' '<<gen()<<endl;
    cout<<setprecision(12)<<gate.mcalls<<' '<<gate.mprobes<<' '<<gate.mus<<' '<<gate.basins<<' '<<gate.calls<<' '<<gate.cut<<' '<<gate.rounds<<' '<<gate.improved<<' '<<gate.gateus<<' '<<gate.failed<<' '<<gate.bus<<' ';
    cout<<setprecision(8)<<area/H/B<<' '<<seconds()<<' '<<tries<<' '<<success<<' '<<neval<<' '<<nprobe<<' '<<choices<<' '<<changed<<' '<<rankus<<' '<<extra<<' '<<dual::calls<<' '<<dual::changed<<' '<<dual::groups<<' '<<dual::refined<<' '<<setprecision(12)<<dual::pick_us<<' '<<dual::applied<<' '<<dual::matches<<' '<<rankings<<' '<<overrides<<' '<<members<<' '<<scoring_us<<' '<<dual::alternatives<<endl;
    return 0;
}
