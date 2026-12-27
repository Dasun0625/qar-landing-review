"""Optional constrained DTW / DBA for synthetic 21 x 4 curves. Requires GCC."""
from pathlib import Path
import os, ctypes, subprocess, platform
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
libfile=HERE/('dtw_core.dll' if platform.system()=='Windows' else 'dtw_core.so')
if not libfile.exists() or libfile.stat().st_mtime < (HERE/'dtw_core.c').stat().st_mtime:
    subprocess.run([os.getenv('CC','gcc'),'-O3','-std=c99','-shared',
                    '-static-libgcc' if os.name=='nt' else '-fPIC','-o',str(libfile),str(HERE/'dtw_core.c')],check=True)
lib=ctypes.CDLL(str(libfile))
C=ctypes.c_int
ND=lambda tp:np.ctypeslib.ndpointer(dtype=tp,flags='C_CONTIGUOUS')
R=ND(np.float64)
lib.dtw_dist.argtypes=[R,C,R,C,R];lib.dtw_dist.restype=None
lib.dtw_update.argtypes=[R,C,R,ND(np.int32),R,R];lib.dtw_update.restype=None

def asx(x):
    x=np.ascontiguousarray(x,dtype=np.float64)
    assert x.ndim==3 and x.shape[1:]==(21,4) and len(x) and np.all(np.isfinite(x))
    return x

def distance(x,c):
    """Accumulated squared cost. Apply square root for the DTW distance."""
    x,c=asx(x),asx(c)
    out=np.empty((len(x),len(c)))
    lib.dtw_dist(x,len(x),c,len(c),out)
    return out

def dba(x,c,label):
    x,c=asx(x),asx(c)
    label=np.ascontiguousarray(label,dtype=np.int32)
    assert label.shape==(len(x),) and min(label)>=0 and max(label)<len(c)
    sums=np.zeros_like(c);counts=np.zeros(c.shape[:2])
    lib.dtw_update(x,len(x),c,label,sums,counts)
    if counts.min()<1:raise ArithmeticError("Empty cluster")
    return sums/counts[:,:,None]

def check():
    rng=np.random.default_rng(19011)
    x=rng.normal(size=(13,21,4))
    c=rng.normal(size=(2,21,4))
    lab=np.arange(len(x))%2
    expected=distance(x,c)
    sums=np.zeros_like(c);counts=np.zeros(c.shape[:2])
    for m,t in enumerate(x):
        v=c[lab[m]]
        dp=np.full((22,22),np.inf);dp[0,0]=0
        for i in range(1,22):
            for j in range(1,22):
                if abs(i-j)<=2:
                    dp[i,j]=np.sum((t[i-1]-v[j-1])**2)+min(dp[i-1,j-1],dp[i-1,j],dp[i,j-1])
        np.testing.assert_allclose(expected[m,lab[m]],dp[-1,-1],rtol=1e-12)
        i=j=21
        while i and j:
            sums[lab[m],j-1]+=t[i-1]
            counts[lab[m],j-1]+=1
            direction=np.argmin((dp[i-1,j-1],dp[i-1,j],dp[i,j-1]))
            if direction!=2:i-=1
            if direction!=1:j-=1
        assert i==0 and j==0
    np.testing.assert_allclose(dba(x,c,lab),sums/counts[:,:,None],atol=1e-12)
    np.testing.assert_allclose(expected,distance(c,x).T,atol=1e-12)
    assert not distance(x,x).diagonal().any()
    print('Reference DP, path averages and distance checks passed.',flush=True)

def solve(x,k,seed,maxiter=45):
    """One Euclidean warm start and two DTW++ starts. Minimise training cost."""
    rng=np.random.default_rng(seed)
    records=[];best=np.inf
    for trial in range(3):
        if trial==0:
            c=KMeans(k,n_init=10,random_state=seed).fit(x.reshape(len(x),-1)).cluster_centers_.reshape(k,21,4)
        else:
            chosen=[rng.integers(len(x))]
            while len(chosen)<k:
                e=distance(x,x[chosen]).min(1)
                chosen.append(rng.choice(len(x),p=e/e.sum()))
            c=x[chosen]
        old=np.inf
        for step in range(maxiter+1):
            d=distance(x,c)
            value=d.min(1).mean()
            assert value<=old*(1+1e-10)
            if step==maxiter or old-value<=max(1e-6*value,1e-12):break
            old=value
            c=dba(x,c,d.argmin(1))
        records.append(dict(init=trial,steps=step,objective=float(value)))
        if value<best:
            best,centers=value,c.copy()
    return centers,records


def compare(x_train, x_test):
    """Fit centroids in two splits. Compare assignments to the same test rows."""
    x, y = asx(x_train), asx(x_test)
    c, trace = solve(x, 2, 87)
    c_test, _ = solve(y, 2, 71)
    pred = distance(y, c).argmin(1)
    reclustered = distance(y, c_test).argmin(1)
    return dict(ari=float(ari(pred, reclustered)),
                silhouette_euclidean=float(silhouette_score(y.reshape(len(y),-1), pred)),
                best_cost=min(item["objective"] for item in trace))

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check()
        rng = np.random.default_rng(341)
        u = np.linspace(0,1,21)[None,:,None]
        shifts = rng.normal(0,.045,(400,1,1))
        amplitude = rng.normal(0,1,(400,1,1))
        template = np.sin((u+shifts)*np.arange(1,5)[None,None,:]*np.pi)
        x = amplitude * template + rng.normal(0,0.3,(400,21,4))
        print("Synthetic DTW example", compare(x[:250], x[250:]))
