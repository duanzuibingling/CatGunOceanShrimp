"""Pure numeric CART histogram boosting; no I/O, keys, fold metadata, or external estimator."""
import numpy as np
from boost09 import features,regime

def fit(x,y,p):
    assert x.shape==(len(y),24) and p.shape==y.shape and all(v.dtype==np.float64 and np.isfinite(v).all() for v in (x,y,p));rng=np.random.default_rng(190809);c=np.unique(np.rint(x[:,21]));g=regime(x,c);s={'centers':c};tmp={k:[] for k in ['mu','sd','zca','pm','ps','horizon']}
    for j in range(len(c)):
        i=g==j;xx=x[i];b=p[i];mu=xx.mean(0);sd=xx.std(0);sd[sd<1e-7*np.maximum(abs(mu),1)]=1;z=np.clip((xx[:,:21]-mu[:21])/sd[:21],-8,8);e,V=np.linalg.eigh(z.T@z/len(z));vals=(mu,sd,(V/np.sqrt(np.maximum(.08,e)))@V.T,b.mean(),max(b.std(),1),np.quantile(b,[.85,.97]));
        for k,v in zip(tmp,vals):tmp[k].append(v)
    s.update({k:np.asarray(v) for k,v in tmp.items()});X,_=features(x,p,s);n,nf=X.shape;edges=[];B=np.empty((nf,n),np.uint8);qs=np.r_[.005,np.arange(1,48)/48,.995];eligible=[]
    for j,v in enumerate(X.T):
        unique=np.unique(v);ed=(unique[:-1] if len(unique)<=len(qs)+1 else np.unique(np.quantile(v,qs)));ed=ed[ed<unique[-1]];edges.append(ed);B[j]=np.searchsorted(ed,v,side='left');
        if len(ed):eligible.append(j)
    N=96;fmat=np.zeros((N,7),dtype=np.int16);tmat=np.full((N,7),np.finfo(np.float64).max);steps=np.zeros((N,8));TL=np.zeros_like(steps);TH=TL.copy();f=np.zeros(n);r=y-p
    # Fixed, bounded emphasis, independent of domains or entity keys. Use raw labels throughout.
    weights=1+.42*np.minimum(np.maximum(-r-35,0)/65,1.75)**2+.38*np.minimum(np.maximum(r-55,0)/85,1.75)**2
    for it in range(N):
        ix=np.sort(rng.choice(n,int(.60*n),replace=False));cols=np.sort(rng.choice(eligible,max(1,int(.65*len(eligible))),replace=False));grad=weights*(r-f);parts=[ix];full=np.zeros(n,np.int16)
        for depth in range(3):
            new=[]
            for q,ii in enumerate(parts):
                node=(1<<depth)-1+q;jbest=-1;cut=-1;best=0.;
                if len(ii)>=320:
                    gi=grad[ii];wi=weights[ii];G=gi.sum();W=wi.sum()
                    for j in cols:
                        bb=B[j,ii];nb=len(edges[j])+1;cnt=np.cumsum(np.bincount(bb,minlength=nb))[:-1];ww=np.cumsum(np.bincount(bb,weights=wi,minlength=nb))[:-1];gg=np.cumsum(np.bincount(bb,weights=gi,minlength=nb))[:-1];sc=gg*gg/(ww+96)+(G-gg)**2/(W-ww+96)-G*G/(W+96);valid=(cnt>=160)&(len(ii)-cnt>=160);sc[~valid]=-np.inf;u=int(np.argmax(sc));
                        if sc[u]>best:best=sc[u];jbest=j;cut=u
                if jbest<0:new.extend([ii,ii[:0]]);continue
                fmat[it,node]=jbest;tmat[it,node]=edges[jbest][cut];mask=B[jbest,ii]<=cut;new.extend([ii[mask],ii[~mask]])
            raw_node=(1<<depth)-1+full;cols_full=fmat[it,raw_node];full=2*full+(X[np.arange(n),cols_full]>tmat[it,raw_node]);parts=new
        for k,ii in enumerate(parts):
            if len(ii):
                steps[it,k]=.075*np.clip(grad[ii].sum()/(weights[ii].sum()+96),-48,48);TL[it,k],TH[it,k]=np.quantile(r[ii],[.02,.98])
        f+=steps[it,full]
    s.update(features=fmat,thresholds=tmat,steps=steps,lo=TL,hi=TH);assert all(np.isfinite(z).all() for z in s.values());return s
