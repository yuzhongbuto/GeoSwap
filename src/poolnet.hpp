namespace poolnet{
constexpr int D=36;
struct Net{
    float proj[16][D],bias[16],qkv[48][16],qb[48],out[16][16],ob[16],g1[16],b1[16],
          w1[32][16],f1[32],w2[16][32],f2[16],g2[16],b2[16],head[16],hb;
} net;
float token[18][D],scores[18];
void load(){
    ifstream f("model/T.bin",ios::binary);
    f.read((char*)&net,sizeof(net));if(!f||f.peek()!=EOF)throw runtime_error("wrong export");
}
void features(const Pool& pool,const Layout& best,double B,int step){
    const double scale=sqrt(area/n),tiny=1.e-30;
    int m=int(pool.v.size());
    auto lx=[&](double a){return log1p(1.e5*a/(scale*scale))/6;};
    double low=lx(pool.v[0].score),mid=lx(pool.v[m/2].score);
    for(int j=0;j<m;j++){
        const Layout& a=pool.v[j].l;
        double score=lx(pool.v[j].score),dr=0,dist=0,mx=0,nmove=0,right=0,walln=0,wall2=0,w=0,spread=0,dx=0,dy=0,rot=0;
        double initWall=0,curPeak=0,exposed=0,activeArea=0,nearHeight=0,rightShift=0,iw=pool.v[j].refW;
        for(int i=0;i<n;i++){
            V p=a.x.v[i],h=half(i,a.a[i]);V delta=p-best.x.v[i];
            double radius=sqrt(delta.sq())/scale,loss=wall(p,h).sq();
            double rx=p.x+h.x;
            double ox=min(0.,p.x-h.x)+max(0.,rx-iw);
            double oy=min(0.,p.y-h.y)+max(0.,p.y+h.y-H);
            initWall+=ox*ox+oy*oy;
            curPeak=max(curPeak,loss);
            if(rx>W-.05*scale){
                exposed++;activeArea+=partArea[kind[i]];nearHeight+=2*h.y;
                rightShift+=fabs(delta.x)/scale;
            }
            dr+=a.a[i]!=best.a[i];dist+=min(4.,radius);mx=max(mx,radius);nmove+=radius>.25;
            right+=p.x+h.x>W-.1*scale;
            walln+=loss>1.e-10;wall2+=loss;w=max(w,p.x+h.x);
            spread+=fabs(p.x/B-.5);dx+=min(3.,fabs(delta.x)/scale);dy+=min(3.,fabs(delta.y)/scale);rot+=a.a[i]%2;
        }
        double internal=max(0.,pool.v[j].score-2.*initWall),now=internal+2.*wall2;
        double arr[D]={score,score-low,score-mid,low,mid,double(j)/(m-1),double(m)/18,(B-W)/B*100,area/(H*B),n/60.,
            (step%60)/60.,log1p(step)/8.,dr/n,dist/n,mx/10.,nmove/n,right/n,walln/n,lx(wall2),(w-B)/scale,spread/n,dx/n,dy/n,rot/n,
            lx(internal),lx(now),lx(now)-score,lx(curPeak),2.*wall2/(now+tiny),curPeak/(wall2+tiny),
            min(2.,exposed/5.),min(2.,nearHeight/H),activeArea/area,min(3.,rightShift/max(1.,exposed)),
            (iw-W)/scale, (w-W)/scale};
        for(int d=0;d<D;d++)token[j][d]=float(arr[d]);
    }
}
template<int R,int C> void lin(float (&w)[R][C],float (&b)[R],float *x,float *y){
    for(int i=0;i<R;i++){float u=b[i];for(int j=0;j<C;j++)u+=w[i][j]*x[j];y[i]=u;}
}
void norm(float *v,float *a,float *b){
    double m=0,s=0;for(int i=0;i<16;i++)m+=v[i]/16.;
    for(int i=0;i<16;i++)s+=(v[i]-m)*(v[i]-m);
    s=1./sqrt(s/16.+1.e-5);
    for(int i=0;i<16;i++)v[i]=float((v[i]-m)*s*a[i]+b[i]);
}
int predict(int m){
    float z[18][16],qkv[18][48];
    for(int i=0;i<m;i++){
        lin(net.proj,net.bias,token[i],z[i]);
        lin(net.qkv,net.qb,z[i],qkv[i]);
    }
    int id=0;
    for(int i=0;i<m;i++){
        float att[16]{},v[16],f[32];
        for(int p=0;p<16;p+=8){
            double a[18]{},peak=-1.e60,sum=0;
            for(int j=0;j<m;j++){
                for(int k=p;k<p+8;k++)a[j]+=qkv[i][k]*qkv[j][16+k];
                a[j]/=sqrt(8.);peak=max(peak,a[j]);
            }
            for(int j=0;j<m;j++)sum+=a[j]=exp(a[j]-peak);
            for(int j=0;j<m;j++)for(int k=p;k<p+8;k++)att[k]+=float(a[j]/sum*qkv[j][32+k]);
        }
        lin(net.out,net.ob,att,v);
        for(int j=0;j<16;j++)v[j]+=z[i][j];
        norm(v,net.g1,net.b1);
        lin(net.w1,net.f1,v,f);for(float& u:f)u=max(0.f,u);
        lin(net.w2,net.f2,f,z[i]);
        for(int j=0;j<16;j++)v[j]+=z[i][j];
        norm(v,net.g2,net.b2);
        float q=net.hb;for(int j=0;j<16;j++)q+=net.head[j]*v[j];
        if(!isfinite(q))throw runtime_error("bad output");
        scores[i]=q;if(scores[i]>scores[id])id=i;
    }
    return id;
}
}
