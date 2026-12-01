"""Conditional local regression; groups are learned from sensor vectors alone. No filesystem IO."""
import numpy as np

def group(x,c):return np.abs(x[:,21,None]-c).argmin(1)
def get(a,j):return {k[len(str(j))+1:]:v for k,v in a.items() if k.startswith(str(j)+'_')}
def phi(z,v,a):
    q=z@a['rot'];l=a['ql'];r=a['qr'];return np.column_stack((np.ones(len(z)),z,np.clip(q,-8,8),np.clip(v[:,l]*v[:,r],-14,14)))
def resp(v,mu,L,log):
    logits=np.column_stack([log[h]-.5*np.sum(((v-mu[h])@L[h])**2,axis=1) for h in range(len(mu))]); e=np.exp(np.maximum(-70,logits-logits.max(1,keepdims=True)));return e/e.sum(1,keepdims=True)
def wq(vals,w,qq):
    i=np.argsort(vals);s=np.cumsum(w[i]);return np.interp(np.array(qq)*s[-1],s,vals[i])

def fit(x,y,r4_output):
    c=np.unique(np.rint(x[:,21]));gs=group(x,c);out={'centers':c};
    for j in range(len(c)):
        i=gs==j;xx=x[i,:21];yy=y[i];m=xx.mean(0);sd=xx.std(0);sd[sd<1e-7*np.maximum(1,abs(m))]=1;z=np.clip((xx-m)/sd,-7,7);e,V=np.linalg.eigh(z.T@z/len(z));ids=np.argsort(e)[::-1];rot=V[:,ids]/np.sqrt(np.maximum(e[ids],.035));sel=ids[:min(8,(e>.04).sum())];proj=V[:,sel]/np.sqrt(np.maximum(e[sel],.15));v=np.clip(z@proj,-6,6);dim=v.shape[1];rng=np.random.default_rng(61731+j);K=18;mu=[v[rng.integers(len(v))]];distance=np.full(len(v),np.inf)
        for _ in range(K-1):
            distance=np.minimum(distance,np.sum((v-mu[-1])**2,axis=1));mu.append(v[rng.choice(len(v),p=distance/distance.sum())]);
        mu=np.array(mu);L=np.tile(np.eye(dim),(K,1,1));log=np.full(K,-np.log(K));
        for _ in range(17):
            w=resp(v,mu,L,log);mass=w.sum(0);mu=(w.T@v)/mass[:,None];
            for h in range(K):
                a=v-mu[h];cov=(a.T*w[:,h])@a/mass[h];eig,U=np.linalg.eigh(.93*cov+.07*np.eye(dim));L[h]=U/np.sqrt(np.maximum(eig,.035));log[h]=np.log(mass[h]/len(v))-.5*np.log(np.maximum(eig,.035)).sum()
        w=resp(v,mu,L,log);ql,qr=np.triu_indices(dim);a=dict(m=m,sd=sd,proj=proj,rot=rot,mu=mu,L=L,log=log,ql=ql,qr=qr);f=phi(z,v,a);coef=[];bounds=[];reg=np.ones(f.shape[1])*.012;reg[0]=1e-7
        for h in range(K):
            wh=w[:,h];mass=wh.sum(); G=(f.T*wh)@f/mass;G.flat[::len(G)+1]+=reg;par=np.linalg.solve(G,f.T@(wh*yy)/mass);res=yy-f@par;bounds.append(wq(res,wh,[.01,.99]));coef.append(par)
        a.update(coef=np.array(coef),bounds=np.array(bounds),horizons=np.quantile(r4_output[i],[.78,.96,.99]));out.update({str(j)+'_'+k:v for k,v in a.items()});
    return out

def apply(x,p,a):
    g=group(x,a['centers']);o=np.empty(len(p));
    for j in np.unique(g):
        s=g==j;b=p[s];v=get(a,j);z=np.clip((x[s,:21]-v['m'])/v['sd'],-7,7);u=np.clip(z@v['proj'],-6,6);w=resp(u,v['mu'],v['L'],v['log']);f=phi(z,u,v);pred=(w*(f@v['coef'].T)).sum(1);bands=w@v['bounds'];lo,hi=(pred[:,None]+bands).T;bal=(13*lo+10*hi)/23;est=.70*pred+.30*bal;d=.70*55*np.tanh((est-b)/55);l,h,ex=v['horizons'];uplim=np.clip((h-b)/(h-l),0,1);low_risk=np.maximum(0,b-lo)/10;high_risk=np.maximum(0,hi-b)/13;downlim=np.clip((low_risk+1)/(high_risk+1),.15,1);brake=np.minimum(5,.09*np.maximum(b-ex,0))*np.clip(low_risk/(high_risk+1),0,1);o[s]=np.maximum(0,b+np.maximum(0,d)*uplim+np.minimum(0,d)*downlim-brake)
    return o
