import numpy as np
import adapter

def guard_fit(x,m,a):
    gi=adapter.assignments(x[:,21],a['centers']);lim=[]
    for g in range(len(a['centers'])):
        xx=x[gi==g];ds=[]
        for i in range(0,len(xx),2048):
            v=xx[i:i+2048];b=m.predict(v);h=adapter.basis(v,b,g,a);ds.append(a['offset'][g]+((h-a['fm'][g])/a['fs'][g])@a['coef'][g])
        lim.append(np.quantile(np.concatenate(ds),(.01,.99),method='linear'))
    return np.array(lim)

def r4single(x,m,a,lim):
    raw=np.empty(len(x));guard=raw.copy();g=adapter.assignments(x[:,21],a['centers']);base=raw.copy()
    for i,j in enumerate(g):
        xx=x[i:i+1];b=m.predict(xx);base[i]=b[0];h=adapter.basis(xx,b,j,a)[0];d=float(a['offset'][j]+((h-a['fm'][j])/a['fs'][j])@a['coef'][j]);lo,hi=lim[j];raw[i]=max(0.,b[0]+d);guard[i]=max(0.,b[0]+min(max(d,lo),hi))
    return base,raw,guard

def single(fn,x,b,s):return np.fromiter((fn(x[i:i+1],b[i:i+1],s)[0] for i in range(len(b))),float,count=len(b))
