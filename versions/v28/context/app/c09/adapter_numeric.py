"""Verbatim arithmetic from original adapter.fit, with file I/O replaced by x,y,bp."""
from adapter import *
def fit(x,y,bp):
    width=x.shape[1]; check(width==24,'schema'); centers=np.unique(np.rint(x[:,21])); idx=assignments(x[:,21],centers); K=len(centers); check(1<=K<=24,'unexpected regime count'); qi,qj=np.triu_indices(width+1); f=width+1+len(qi)+D
    a={'centers':centers,'qi':qi,'qj':qj,'mu':np.zeros((K,width)),'sd':np.ones((K,width)),'whitener':np.zeros((K,width,width)),'bmu':np.zeros(K),'bsd':np.ones(K),'omega':np.zeros((K,width+1,D)),'phase':np.zeros((K,D)),'fm':np.zeros((K,f)),'fs':np.ones((K,f)),'offset':np.zeros(K),'coef':np.zeros((K,f))}; counts=[]; batches=0
    for g in range(K):
        sel=idx==g; xx=x[sel]; b=bp[sel]; target=y[sel]-b; n=len(xx); counts.append(n); check(n>=2,'empty regime'); a['mu'][g]=xx.mean(0); sd=xx.std(0); sd[sd<1e-8*np.maximum(1,abs(a['mu'][g]))]=1; a['sd'][g]=sd; a['bmu'][g]=b.mean(); a['bsd'][g]=max(b.std(),1.0)
        zz=np.clip((xx-a['mu'][g])/sd,-8,8); ev,vec=np.linalg.eigh(zz.T@zz/n); a['whitener'][g]=vec/np.sqrt(np.maximum(ev,0.03)); rng=np.random.default_rng(np.random.SeedSequence([SEED,g])); rank=max(1,(ev>0.03).sum()); a['omega'][g]=(rng.normal(size=(width+1,D))/np.sqrt(rank+1))*np.repeat([0.75,1.5],D//2); a['phase'][g]=rng.uniform(0,2*np.pi,D)
        # Float64 batched sufficient statistics; no validation-based early stopping/calibration.
        gram=np.zeros((f,f)); s=np.zeros(f); rhs=np.zeros(f); tmean=target.mean(); a['offset'][g]=tmean
        for i in range(0,n,BATCH):
            h=basis(xx[i:i+BATCH],b[i:i+BATCH],g,a); gram+=h.T@h; s+=h.sum(0); rhs+=h.T@(target[i:i+BATCH]-tmean); batches+=1
        fm=s/n; cov=gram/n-np.outer(fm,fm); fs=np.sqrt(np.maximum(np.diag(cov),0)); fs[fs<1e-7]=1; a['fm'][g]=fm; a['fs'][g]=fs; cov/=fs[:,None]*fs[None,:]; cov.flat[::f+1]+=LAMBDA; a['coef'][g]=np.linalg.solve(cov,rhs/(fs*n)); check(np.isfinite(a['coef'][g]).all(),'nonfinite extension')
    return a
