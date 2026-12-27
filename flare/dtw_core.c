/* Four-channel squared DTW, 21 samples and Sakoe-Chiba half-width two.
   DBA shares the time warp across channels. Input arrays are row major. */
#include <float.h>
#include <math.h>
#include <stddef.h>
#define L 21
#define D 4
#define W 2
#define N (L * D)
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static double dist(const double *x, const double *c, unsigned char *prev) {
    double row[2][L + 1];
    for(int k=0; k<=L; k++) row[0][k] = row[1][k] = DBL_MAX;
    row[0][0] = 0;
    for(int i=1;i<=L;i++) {
        double *a = row[(i-1)&1], *b = row[i&1];
        int lo = i<=W ? 1 : i-W, hi = i+W>L ? L : i+W;
        b[lo-1] = DBL_MAX;
        if(hi<L)b[hi+1]=DBL_MAX;
        for(int j=lo;j<=hi;j++) {
            double cost=0;
            for(int k=0;k<D;k++){
                double d=x[(i-1)*D+k]-c[(j-1)*D+k];
                cost+=d*d;
            }
            unsigned char move=0;
            double m=a[j-1];
            if(a[j]<m){m=a[j];move=1;}
            if(b[j-1]<m){m=b[j-1];move=2;}
            b[j]=m+cost;
            if(prev)prev[(i-1)*L+j-1]=move;
        }
    }
    return row[L&1][L];
}

API void dtw_dist(const double *x, int n, const double *c, int k, double *out){
    for(int i=0;i<n;i++)
        for(int j=0;j<k;j++) out[(size_t)i*k+j]=dist(x+N*i,c+N*j,NULL);
}

API void dtw_update(const double *x,int n,const double *c,const int *lab,
                    double *sum, double *count) {
    unsigned char prev[L*L];
    for(int m=0;m<n;m++){
        int z=lab[m];
        const double *u=x+N*m;
        dist(u,c+N*z,prev);
        int i=L-1, j=L-1;
        while(i>=0 && j>=0){
            int v=z*L+j;
            count[v]++;
            for(int d=0;d<D;d++) sum[v*D+d]+=u[i*D+d];
            unsigned char move=prev[i*L+j];
            if(move!=2)i--;
            if(move!=1)j--;
        }
    }
}
