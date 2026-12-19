// One two-head cross-attention block followed by a live-state MLP.
// In the matched control, replace softmax attention by the token mean.
struct Net{
    float wx[8][24],bx[8],wv[8][12],bv[8],wo[8][8],bo[8];
    float g1[8],d1[8],ff[16][8],fb[16],ff2[8][16],fb2[8],g2[8],d2[8];
    float h[32][32],hb[32],y[32],yb,q[8][8],qb[8],k[8][12],kb[8];
} net;
void loadnet(const string& file){
    ifstream f(file,ios::binary);
    LOAD(net);
    if(f.peek()!=EOF)throw runtime_error("extra network weights");
}
template<int R,int C> inline void dense(float (&w)[R][C],float (&b)[R],const float *x,float* y){
    for(int r=0;r<R;r++){float v=b[r];for(int j=0;j<C;j++)v+=w[r][j]*x[j];y[r]=v;}
}
inline void norm8(float *x,float *gain,float *bias){
    double ave=0,s=0;
    for(int j=0;j<8;j++)ave+=x[j];
    ave/=8;
    for(int j=0;j<8;j++)s+=(x[j]-ave)*(x[j]-ave);
    double scale=1./sqrt(s/8+1e-5);
    for(int j=0;j<8;j++)x[j]=float((x[j]-ave)*scale*gain[j]+bias[j]);
}
double correction(const Inputs& f,bool attention){
    float z[8],a[8]{},r[8],ff[16],input[32],h[32];
    dense(net.wx,net.bx,f.x,z);
    if(attention){
        float q[8],k[6][8],val[6][8];
        dense(net.q,net.qb,z,q);
        for(int j=0;j<6;j++){
            dense(net.k,net.kb,f.t[j],k[j]);
            dense(net.wv,net.bv,f.t[j],val[j]);
        }
        for(int p=0;p<8;p+=4){
            double score[6]{},m=-1.e100,sum=0;
            for(int j=0;j<6;j++){
                for(int l=p;l<p+4;l++)score[j]+=.5*q[l]*k[j][l];
                m=max(m,score[j]);
            }
            for(int j=0;j<6;j++)sum+=score[j]=exp(score[j]-m);
            for(int j=0;j<6;j++)for(int l=p;l<p+4;l++)a[l]+=float(score[j]/sum*val[j][l]);
        }
    }else{
        float mean[12]={};
        for(int j=0;j<6;j++)for(int l=0;l<12;l++)mean[l]+=f.t[j][l];
        for(auto& u:mean)u/=6;
        dense(net.wv,net.bv,mean,a);
    }
    dense(net.wo,net.bo,a,r);
    for(int j=0;j<8;j++)z[j]+=r[j];
    norm8(z,net.g1,net.d1);
    dense(net.ff,net.fb,z,ff);for(auto& t:ff)t=max(0.f,t);
    dense(net.ff2,net.fb2,ff,r);
    for(int j=0;j<8;j++)z[j]+=r[j];
    norm8(z,net.g2,net.d2);
    copy_n(f.x,24,input);copy_n(z,8,input+24);
    dense(net.h,net.hb,input,h);
    double v=net.yb;
    for(int j=0;j<32;j++)v+=max(0.f,h[j])*net.y[j];
    return v;
}
