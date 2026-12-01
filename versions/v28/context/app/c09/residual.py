"""C08: same strongly shrunk tensor-spline residual for OOF and, only if admitted, actual C06."""
import numpy as np

def route(x,c):return np.abs(x[:,21,None]-c).argmin(1)
def hats(v,k):
    h=np.zeros((len(v),len(k)))
    if len(k)==1:h[:,0]=1;return h
    i=np.clip(np.searchsorted(k,v,side='right')-1,0,len(k)-2);f=np.clip((v-k[i])/(k[i+1]-k[i]),0,1);j=np.arange(len(v));h[j,i]=1-f;h[j,i+1]=f;return h

def axes(x,a):
    z=np.clip((x[:,:21]-a['m'])/a['sd'],-8,8);return np.column_stack(((z[:,7]+z[:,12])/2,z[:,7]-z[:,12],(z[:,8]+z[:,13])/2,z[:,8]-z[:,13],z[:,[1,2,3]].mean(1)-z[:,[6,11,19,20]].mean(1),z[:,5],z[:,9]))

def features(v,b,a):
    hp=hats(b,a['pknots']);return hp,np.column_stack([hp]+[(hp[:,:,None]*hats(v[:,t],a[f'k{t}'])[:,None,:]).reshape(len(b),-1) for t in range(v.shape[1])])

def weighted_q(t,w):
    i=w>0
    if not i.any():return np.quantile(t,[.02,.98]);
    v=t[i];w=w[i];ii=np.argsort(v);w=np.cumsum(w[ii]);return np.interp(w[-1]*np.array([.02,.98]),w,v[ii])

def fit(x,y,b):
    assert x.shape==(len(y),24) and y.shape==b.shape and np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(b).all();c=np.unique(np.rint(x[:,21]));idx=route(x,c);out={'centers':c}
    for j in range(len(c)):
        i=idx==j;xx=x[i];pp=b[i];r=y[i]-pp;m=xx[:,:21].mean(0);sd=xx[:,:21].std(0);sd[sd<1e-7*np.maximum(abs(m),1)]=1;a=dict(m=m,sd=sd,pknots=np.unique(np.quantile(pp,[.02,.15,.35,.55,.75,.90,.98])),uplimits=np.quantile(pp,[.85,.98]));v=axes(xx,a)
        for t in range(v.shape[1]):a[f'k{t}']=np.unique(np.quantile(v[:,t],[.05,.25,.50,.75,.95]))
        hp,F=features(v,pp,a);w=1+.4*np.minimum(abs(r)/np.where(r>=0,85,65),2.5)**2;G=(F.T*w)@F;G.flat[::len(G)+1]+=.008*w.sum();a['coef']=np.linalg.solve(G,F.T@(w*r));a['tails']=np.array([weighted_q(r,u) for u in hp.T]);out.update({f'{j}_{k}':v for k,v in a.items()})
    assert all(np.isfinite(z).all() for z in out.values());return out

def apply(x,b,s):
    idx=route(x,s['centers']);out=np.array(b,copy=True,dtype='d');
    for j in np.unique(idx):
        i=idx==j;a={k.split('_',1)[1]:val for k,val in s.items() if k.startswith(f'{j}_')};p=b[i];hp,F=features(axes(x[i],a),p,a);delta=.32*35*np.tanh((F@a['coef'])/35);lo,hi=(hp@a['tails']).T;over=1+np.maximum(-lo,0)/10;under=1+np.maximum(hi,0)/13;q,h=a['uplimits'];fade=np.clip((h-p)/max(h-q,1),0,1);out[i]=np.maximum(0,p+np.maximum(0,delta)*np.clip(under/over,.35,1)*fade+np.minimum(0,delta)*np.clip(over/under,.35,1))
    return out
