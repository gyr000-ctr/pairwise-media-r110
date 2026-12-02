#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============ proven iterative radix-2 DIT (cached plans) ============ */
typedef struct { int n; int *bitrev; int stage_count; int *half; double **tw_re, **tw_im; } FftPlan;
static FftPlan *plans = NULL; static int plan_count = 0, plan_cap = 0;
static FftPlan *find_plan(int n){ for(int i=0;i<plan_count;i++) if(plans[i].n==n) return &plans[i]; return NULL; }
static FftPlan *build_plan(int n){
    FftPlan *p = find_plan(n); if (p) return p;
    if (plan_count==plan_cap){ plan_cap = plan_cap? plan_cap*2:8; plans=(FftPlan*)realloc(plans,sizeof(FftPlan)*plan_cap); }
    p=&plans[plan_count++]; p->n=n;
    int *br=(int*)malloc(sizeof(int)*n); int j=0; br[0]=0;
    for(int i=1;i<n;i++){ int bit=n>>1; while(j&bit){j^=bit; bit>>=1;} j^=bit; br[i]=j; }
    p->bitrev=br;
    int stages=0; for(int m=n;m>1;m>>=1) stages++;
    p->stage_count=stages;
    p->half=(int*)malloc(sizeof(int)*stages);
    p->tw_re=(double**)malloc(sizeof(double*)*stages);
    p->tw_im=(double**)malloc(sizeof(double*)*stages);
    int s=0;
    for(int m=2;m<=n;m<<=1,s++){
        int half=m>>1; p->half[s]=half;
        double *re=(double*)malloc(sizeof(double)*half), *im=(double*)malloc(sizeof(double)*half);
        double ang=-2.0*M_PI/m, c=cos(ang), si=sin(ang), cr=1.0, ci=0.0;
        re[0]=1.0; im[0]=0.0;
        for(int k=1;k<half;k++){ double nr=cr*c-ci*si, ni=cr*si+ci*c; cr=nr; ci=ni; re[k]=cr; im[k]=ci; }
        p->tw_re[s]=re; p->tw_im[s]=im;
    }
    return p;
}
static void cfft_r2(double *a, int n, int sign){
    FftPlan *p=build_plan(n);
    for(int i=1;i<n;i++){ int jj=p->bitrev[i]; if(i<jj){
        double tr=a[2*i],ti=a[2*i+1];
        a[2*i]=a[2*jj]; a[2*i+1]=a[2*jj+1];
        a[2*jj]=tr; a[2*jj+1]=ti;
    }}
    for(int s=0;s<p->stage_count;s++){
        int half=p->half[s], m=half<<1; const double *re=p->tw_re[s], *im=p->tw_im[s];
        for(int k=0;k<n;k+=m) for(int jj=0;jj<half;jj++){
            double wr,wi;
            if(sign<0){wr=re[jj];wi=im[jj];} else {wr=re[jj];wi=-im[jj];}
            int u=k+jj, v=u+half;
            double tr=wr*a[2*v]-wi*a[2*v+1], ti=wr*a[2*v+1]+wi*a[2*v];
            double ur=a[2*u], ui=a[2*u+1];
            a[2*u]=ur+tr; a[2*u+1]=ui+ti;
            a[2*v]=ur-tr; a[2*v+1]=ui-ti;
        }
    }
}
static int is_pow2(int n){ return n>0 && (n&(n-1))==0; }
static int spf(int n){ if(n%2==0) return 2; for(int d=3;(long long)d*d<=n;d+=2) if(n%d==0) return d; return n; }

/* ============ naive O(n^2) DFT for tiny leaves (raw, unscaled; cached roots) ============ */
static double NR[2][65][4096], NI[2][65][4096]; static int NReady[2][65];
static void naive_dft(const double *in, double *out, int n, int sign){
    int si=(sign<0)?0:1; double sigma=(sign<0)?-1.0:1.0;
    if(!NReady[si][n]){
        for(int k=0;k<n;k++) for(int j=0;j<n;j++){
            double ang=sigma*2.0*M_PI*(double)j*(double)k/(double)n;
            NR[si][n][k*n+j]=cos(ang); NI[si][n][k*n+j]=sin(ang);
        }
        NReady[si][n]=1;
    }
    const double *rr=NR[si][n], *ri=NI[si][n];
    for(int k=0;k<n;k++){
        double sr=0, si2=0; const double *kr=rr+k*n, *ki=ri+k*n;
        for(int j=0;j<n;j++){
            double c=kr[j], s=ki[j], xr=in[2*j], xi=in[2*j+1];
            sr += xr*c - xi*s;
            si2+= xr*s + xi*c;
        }
        out[2*k]=sr; out[2*k+1]=si2;
    }
}

/* ============ Bluestein for rough large primes (cached kernel spectrum) ============ */
typedef struct { int n; int sign; double *H; } BluCache;
static BluCache bc[8]; static int bc_count=0;
static double *bluestein_H(int n, int sign, int M){
    for(int i=0;i<bc_count;i++) if(bc[i].n==n && bc[i].sign==sign) return bc[i].H;
    double *B=(double*)calloc((size_t)2*M,sizeof(double));
    double sigma=(sign<0)?-1.0:1.0;
    for(int j=0;j<n;j++){
        double bang=-sigma*M_PI*(double)j*(double)j/(double)n;
        double bc2=cos(bang), bs=sin(bang);
        B[2*j]=bc2; B[2*j+1]=bs;
        if(j>0){ B[2*(M-j)]=bc2; B[2*(M-j)+1]=bs; }
    }
    cfft_r2(B,M,-1);
    if(bc_count<8){ bc[bc_count].n=n; bc[bc_count].sign=sign; bc[bc_count].H=B; bc_count++; }
    return B; /* caller must NOT free when cached; if cache full, caller frees */
}
static void bluestein(const double *in, double *out, int n, int sign){
    int M=1; while(M < 2*n-1) M<<=1;
    double *A=(double*)calloc((size_t)2*M,sizeof(double));
    double *C=(double*)malloc((size_t)2*M*sizeof(double));
    double *H=bluestein_H(n,sign,M);
    int cached=0; for(int i=0;i<bc_count;i++) if(bc[i].H==H) cached=1;
    double sigma=(sign<0)?-1.0:1.0;
    for(int j=0;j<n;j++){
        double ang=sigma*M_PI*(double)j*(double)j/(double)n;
        double c=cos(ang), s=sin(ang), xr=in[2*j], xi=in[2*j+1];
        A[2*j]=xr*c-xi*s; A[2*j+1]=xr*s+xi*c;
    }
    cfft_r2(A,M,-1);
    for(int i=0;i<2*M;i+=2){
        double ar=A[i],ai=A[i+1],br=H[i],bi=H[i+1];
        C[i]=ar*br-ai*bi; C[i+1]=ar*bi+ai*br;
    }
    cfft_r2(C,M,+1);
    double invM=1.0/(double)M;
    for(int k=0;k<n;k++){
        double cr=C[2*k]*invM, ci=C[2*k+1]*invM;
        double ang=sigma*M_PI*(double)k*(double)k/(double)n;
        double c=cos(ang), s=sin(ang);
        out[2*k]=cr*c-ci*s; out[2*k+1]=cr*s+ci*c;
    }
    free(A); free(C);
    if(!cached) free(H);
}

/* ============ cached small-radix roots ============ */
static double RR[2][17][256], RI[2][17][256]; static int RReady[2][17];
static void get_roots(int p,int sign,double **re,double **im){
    int si=(sign<0)?0:1; double sigma=(sign<0)?-1.0:1.0;
    if(!RReady[si][p]){
        for(int q=0;q<p;q++) for(int ja=0;ja<p;ja++){
            double ang=sigma*2.0*M_PI*(double)ja*(double)q/(double)p;
            RR[si][p][q*p+ja]=cos(ang); RI[si][p][q*p+ja]=sin(ang);
        }
        RReady[si][p]=1;
    }
    *re=RR[si][p]; *im=RI[si][p];
}

#define NAIVE_LIMIT 64
#define MIXED_MAX_RADIX 16

/* ============ recursive exact mixed-radix DFT (raw, unscaled) ============ */
static void dft_rec(const double *in, double *out, int n, int sign){
    if(is_pow2(n)){ memcpy(out,in,(size_t)2*n*sizeof(double)); cfft_r2(out,n,sign); return; }
    if(n<=NAIVE_LIMIT){ naive_dft(in,out,n,sign); return; }
    int p=spf(n);
    if(p>MIXED_MAX_RADIX){ bluestein(in,out,n,sign); return; }
    int m=n/p;
    double *F=(double*)malloc((size_t)2*n*sizeof(double));
    double *rin=(double*)malloc((size_t)2*m*sizeof(double));
    double *rout=(double*)malloc((size_t)2*m*sizeof(double));
    for(int ja=0;ja<p;ja++){
        for(int jb=0;jb<m;jb++){ int src=ja+p*jb; rin[2*jb]=in[2*src]; rin[2*jb+1]=in[2*src+1]; }
        dft_rec(rin,rout,m,sign);
        memcpy(F+2*ja*m,rout,(size_t)2*m*sizeof(double));
    }
    double sigma=(sign<0)?-1.0:1.0;
    double wr[16],wi[16],wcr[16],wci[16],gr[16],gi[16];
    for(int ja=0;ja<p;ja++){
        double ang=sigma*2.0*M_PI*(double)ja/(double)n;
        wcr[ja]=cos(ang); wci[ja]=sin(ang); wr[ja]=1.0; wi[ja]=0.0;
    }
    double *rre,*rim; get_roots(p,sign,&rre,&rim);
    for(int kp=0;kp<m;kp++){
        for(int ja=0;ja<p;ja++){
            double fr=F[2*(ja*m+kp)], fi=F[2*(ja*m+kp)+1];
            gr[ja]=fr*wr[ja]-fi*wi[ja];
            gi[ja]=fr*wi[ja]+fi*wr[ja];
            double ntr=wr[ja]*wcr[ja]-wi[ja]*wci[ja];
            double nti=wr[ja]*wci[ja]+wi[ja]*wcr[ja];
            wr[ja]=ntr; wi[ja]=nti;
        }
        for(int q=0;q<p;q++){
            double sr=0,si2=0;
            const double *rr=rre+q*p, *ri2=rim+q*p;
            for(int ja=0;ja<p;ja++){
                double cr2=rr[ja], ci2=ri2[ja];
                sr += gr[ja]*cr2 - gi[ja]*ci2;
                si2+= gr[ja]*ci2 + gi[ja]*cr2;
            }
            int idx=kp+m*q;
            out[2*idx]=sr; out[2*idx+1]=si2;
        }
    }
    free(F); free(rin); free(rout);
}

int cfft_any(double *a, int n, int sign){
    if(n<1) return -1;
    if(n==1) return 0;
    if(is_pow2(n)){ cfft_r2(a,n,sign); }
    else {
        double *tmp=(double*)malloc((size_t)2*n*sizeof(double));
        if(!tmp) return -2;
        dft_rec(a,tmp,n,sign);
        memcpy(a,tmp,(size_t)2*n*sizeof(double));
        free(tmp);
    }
    if(sign>0){ double inv=1.0/(double)n; for(int i=0;i<2*n;i++) a[i]*=inv; }
    return 0;
}
int as_finite(const double *a,int n){ for(int i=0;i<n;i++) if(!isfinite(a[i])) return 0; return 1; }
