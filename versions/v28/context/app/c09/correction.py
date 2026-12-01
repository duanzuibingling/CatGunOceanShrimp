"""No IO. Fit accepts exactly the numeric current frame, authorized target and clean R4 forecast."""
import numpy as np

def regime(x,c):return np.abs(x[:,21,None]-c).argmin(1)
def design(x,b,a):
    c=a['centers'];g=regime(x,c);z=np.clip((x[:,:21]-a['mu'][g])/a['sd'][g],-8,8);v=np.empty_like(z);l=[8,7,6,19];r=[13,12,11,20];u=(z[:,l]-a['slope'][g]*z[:,r])/a['noise'][g]
    for j in np.unique(g):
        s=g==j;v[s]=z[s]@a['zca'][j]
    return np.column_stack((z,np.clip(v,-6,6),np.clip(u,-6,6),np.eye(len(c))[g],np.clip((b-100)/80,-2,5))),g

def calc(X,W):
    h=np.tanh(X@W['w1']+W['b1']);v=np.tanh(h@W['w2']+W['b2']);o=v@W['w3']+W['b3'];a=o[:,:3];g=np.exp(a-a.max(1,keepdims=True));g/=g.sum(1,keepdims=True);ex=o[:,3:].reshape(-1,3,3);return h,v,g,ex,(g[:,:,None]*ex).sum(1)

def apply(x,b,a):
    f,g=design(x,b,a);pred=calc(f,a)[-1]*70; m,lo,hi=pred.T; q85,q975,q985,heavy=a['limits'][g].T;d=70*.88*np.tanh(m/70);up=np.clip((q975-b)/np.maximum(q975-q85,1),0,1);under_risk=np.clip((hi-heavy)/np.maximum(heavy,1),0,1);width=np.maximum(0,hi-lo);brake=np.minimum(10,.16*np.maximum(0,b-q985))*np.clip(width/150,0,1);return np.maximum(0,b+np.minimum(d,0)*(1-.6*under_risk)+np.maximum(d,0)*up-brake)

def fit(x,y,r4_output):
    b=r4_output;c=np.unique(np.rint(x[:,21]));g=regime(x,c); a={'centers':c};out={k:[] for k in ['mu','sd','zca','slope','noise','limits']};l=[8,7,6,19];r=[13,12,11,20]
    for j in range(len(c)):
        i=g==j;v=x[i,:21];mu=v.mean(0);sd=v.std(0);sd[sd<1e-7*np.maximum(1,abs(mu))]=1;z=np.clip((v-mu)/sd,-8,8);e,V=np.linalg.eigh(z.T@z/len(z));zca=(V/np.sqrt(np.maximum(e,.04)))@V.T;slope=(z[:,l]*z[:,r]).mean(0)/np.maximum(.02,(z[:,r]**2).mean(0));noise=np.maximum(.08,(z[:,l]-slope*z[:,r]).std(0));limits=[*np.quantile(b[i],[.85,.975,.985]),float(np.quantile(y[i]-b[i],.93))];
        for k in out:out[k].append(locals()[k]);
    a.update({k:np.array(v) for k,v in out.items()});X=design(x,b,a)[0].astype('f');t=((y-b)/70).astype('f');rng=np.random.default_rng(51037);W={}
    for j,(ni,no) in enumerate(zip([X.shape[1],96,48],[96,48,12]),1):
        W['w'+str(j)]=(rng.normal(size=(ni,no))*np.sqrt(2/(ni+no))).astype('f');W['b'+str(j)]=np.zeros(no,'f')
    W['b3'][3:]=np.tile([0,-1,1],3);M={k:np.zeros_like(v) for k,v in W.items()};S={k:np.zeros_like(v) for k,v in W.items()};step=0
    for ep in range(52):
        ix=rng.permutation(len(t));lr=.00012+.00128*(1+np.cos(np.pi*ep/51))*.5
        for st in range(0,len(t),512):
            i=ix[st:st+512];f=X[i];h,v,gate,ex,p=calc(f,W);d=np.column_stack((p[:,0]-t[i],.22*((p[:,1]>t[i]).astype('f')-.05),.22*((p[:,2]>t[i]).astype('f')-.95)))/len(i);dg=gate*((ex-p[:,None,:])*d[:,None,:]).sum(2);de=gate[:,:,None]*d[:,None,:];do=np.column_stack((dg,de.reshape(len(i),9)));d2=(do@W['w3'].T)*(1-v*v);d1=(d2@W['w2'].T)*(1-h*h);gr=dict(w3=v.T@do,b3=do.sum(0),w2=h.T@d2,b2=d2.sum(0),w1=f.T@d1,b1=d1.sum(0));step+=1
            for k,val in W.items():
                gg=gr[k];M[k]*=.9;M[k]+=.1*gg;S[k]*=.999;S[k]+=.001*gg*gg;val-=lr*((M[k]/(1-.9**step))/(np.sqrt(S[k]/(1-.999**step))+1e-8)+(.0004*val if k[0]=='w' else 0))
    return {**a,**{k:v.astype('d') for k,v in W.items()}}
