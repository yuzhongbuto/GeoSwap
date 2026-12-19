// Contact witness for one pair. Stored per solve, keyed by the exact oriented NFP.
namespace cert {
struct Metrics{long long calls=0,box=0,outside=0,inside=0,miss=0,near=0,cross=0,changed=0;};
static Metrics meter;
#if CERT == 2
#define NOTE(x) (++cert::meter.x)
#else
#define NOTE(x) ((void)0)
#endif
struct Witness{
    const Obstacle *ob=nullptr;
    const Edge *nearest=nullptr;
    V center{};
    double outside2=0,safe2=0,cross_bound=0,side=0;
    __declspec(noinline) V update(const Obstacle& o,V x){
        NOTE(miss);
        bool inside=false;
        double d0=1e50,d1=1e50,foot=0;const Edge *winner=nullptr;
        V best{};
        for(const auto& e:o.edges){
            V d=x-e.p;
            if((x.y<e.p.y)!=(x.y<e.endY) && x.x<e.p.x+d.y*e.slope)inside=!inside;
            double t=d.dot(e.d)*e.inv;
            V r=d-e.d*clamp(t,0.,1.);
            double v=r.sq();
            if(v<d0){d1=d0;d0=v;best=r;winner=&e;foot=t;}
            else d1=min(d1,v);
        }
        double pad=1.e-12*(1+o.w+o.h);
        double first=sqrt(d0);
        outside2=inside?0.:max(0.,first-pad)*max(0.,first-pad);
        ob=&o;center=x;nearest=winner;safe2=0;
        if(winner && foot>1.e-10 && foot<1.-1.e-10 && first>pad){
            double gap=max(0.,.5*(sqrt(d1)-first)-pad);
            if(gap*gap>outside2){
                const V a=winner->d,b=x-winner->p;
                double cross=a.x*b.y-a.y*b.x;
                double bound=pad*(abs(a.x)+abs(a.y));
                if(abs(cross)>bound){
                    safe2=gap*gap;cross_bound=bound;
                    side=((cross>0)==inside)?1.:-1.;
                }
            }
        }
        return inside?best:V{};
    }
    V get(const Obstacle& o,V p){
        NOTE(calls);
        if(abs(p.x)>=o.w||abs(p.y)>=o.h){NOTE(box);return {};}
        if(ob==&o){
            double travel=(p-center).sq();
            if(travel<outside2){NOTE(outside);return {};}
            if(travel<safe2){
                const Edge& e=*nearest;
                V r=p-e.p;double t=r.dot(e.d)*e.inv;
                if(t>1.e-10&&t<1.-1.e-10){
                    double c=(e.d.x*r.y-e.d.y*r.x)*side;
                    if(c>cross_bound){NOTE(inside);return r-e.d*clamp(t,0.,1.);}
                    if(c< -cross_bound){NOTE(cross);return {};}
                }
                NOTE(near);
                return o.penetration(p);
            }
        }else NOTE(changed);
        return update(o,p);
    }
};
static Witness state[N][N];
inline V query(const Obstacle& o,V p,int i,int j){
    V x=state[i][j].get(o,p);
#if CERT == 2
    V y=o.penetration(p);
    if(x.x!=y.x||x.y!=y.y){
        cerr<<setprecision(17)<<"contact mismatch "<<i<<" "<<j<<" "<<p.x<<" "<<p.y<<" -> "<<x.x<<" "<<x.y<<" expected "<<y.x<<" "<<y.y<<endl;
        throw runtime_error("invalid contact certificate");
    }
#endif
    return x;
}
}
