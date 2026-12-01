"""Current-frame features and deployment tree evaluator. No training data paths, OS calls, or ID fields."""
import numpy as np

def regime(x,c):return np.abs(x[:,21,None]-c).argmin(1)
def features(x,p,s):
    g=regime(x,s['centers']);z=np.clip((x-s['mu'][g])/s['sd'][g],-8.,8.);v=np.empty((len(x),21))
    for k in np.unique(g):
        ix=(g==k);v[ix]=z[ix,:21]@s['zca'][k]
    pairs=[(7,12),(8,13),(6,11),(19,20)];thermal=z[:,[1,2,3,10,14]].mean(1);flow=z[:,[6,11,19,20]].mean(1)
    return np.column_stack((z,np.clip(v,-7,7),*[a for l,r in pairs for a in (z[:,l]-z[:,r],(z[:,l]+z[:,r])*.5)],thermal-flow,thermal,flow,s['centers'][g],p,(p-s['pm'][g])/s['ps'][g])),g

def apply(x,p,s):
    X,g=features(x,p,s);nt=len(s['features']);tid=np.arange(nt);out=np.empty_like(p,dtype='d')
    for start in range(0,len(p),512):
        sl=slice(start,start+512);xx=X[sl];bs=p[sl];row=np.arange(len(xx))[:,None];node=np.zeros((len(xx),nt),np.int32)
        for _ in range(3):
            col=s['features'][tid,node];th=s['thresholds'][tid,node];node=2*node+1+(xx[row,col]>th)
        leaf=node-7;score=s['steps'][tid,leaf].sum(1);lo=s['lo'][tid,leaf].mean(1);hi=s['hi'][tid,leaf].mean(1);over=1+np.maximum(-lo,0)/10;under=1+np.maximum(hi,0)/13;q,h=s['horizon'][g[sl]].T;fade=np.clip((h-bs)/np.maximum(1,h-q),0,1);delta=.64*30*np.tanh(score/30);out[sl]=np.maximum(0,bs+np.maximum(delta,0)*fade*np.clip(under/over,.45,1)+np.minimum(delta,0)*np.clip(over/under,.45,1))
    return out
