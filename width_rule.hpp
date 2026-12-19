// Local minimizer of the stored energy corrected for the current target strip width.
// No feature tensor or network is used by the deployment path.
namespace width17 {
bool enabled=false;
#if VALIDATE17
long long checked=0,states=0,changedFirst=0,roundTies=0;
double maxScaled=0,maxToken=0;
double direct(const Layout& l){
    double e=0;
    for(int i=0;i<n;i++){
        e+=2.*wall(l.x.v[i],half(i,l.a[i])).sq();
        for(int j=i+1;j<n;j++){
            const auto& o=obs(i,l.a[i],j,l.a[j]);
            e+=o.penetration(l.x.v[j]-l.x.v[i]).sq();
        }
    }
    return e;
}
#endif
inline double residual(const PoolEntry& c){
    const Layout& a=c.l;
    double stored=0,current=0;
    for(int i=0;i<n;i++){
        V p=a.x.v[i], h=half(i,a.a[i]);
        const double left=min(0.,p.x-h.x);
        const double right=p.x+h.x;
        const double v=min(0.,p.y-h.y)+max(0.,p.y+h.y-H);
        const double x0=left+max(0.,right-c.refW);
        const double x1=left+max(0.,right-W);
        stored+=x0*x0+v*v;
        current+=x1*x1+v*v;
    }
    return max(0.,c.score-2.*stored)+2.*current;
}
int select(const Pool& pool,const Layout& best,double B,int step){
    const int m=int(pool.v.size());
    int id=0;double low=1.e100;
#if VALIDATE17
    poolnet::features(pool,best,B,step);
    double exact[18],minExact=1.e100;
    int f32=0;
#endif
    for(int j=0;j<m;j++){
        double u=residual(pool.v[j]);
        if(u<low){low=u;id=j;}
#if VALIDATE17
        double z=exact[j]=direct(pool.v[j].l);
        minExact=min(z,minExact);
        double err=abs(z-u)/(1.+abs(z));
        double tk=abs(log1p(1.e5*u/(area/n))/6.-poolnet::token[j][25]);
        if(!isfinite(z)||!isfinite(u)||err>1.e-7||tk>2.e-6)throw runtime_error("energy mismatch");
        maxScaled=max(err,maxScaled);maxToken=max(tk,maxToken);
        if(poolnet::token[j][25]<poolnet::token[f32][25])f32=j;
        ++checked;
#endif
    }
#if VALIDATE17
    if(exact[id]-minExact>1.e-7*(1.+minExact))throw runtime_error("argmin mismatch");
    ++states;changedFirst+=(id!=0);roundTies+=(id!=f32);
#endif
    return id;
}
}
