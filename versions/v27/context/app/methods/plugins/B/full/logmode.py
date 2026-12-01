"""Concave target power chosen within authorized training devices."""
import numpy as np
import lifetime
from modes import teacher,predict

def fit(z,y,groups,k):
    powers=[0.,.5,.75]
    cv_sse={}
    def target(a,power):
        return np.log1p(a) if power==0 else (np.power(1.+a,power)-1.)/power
    def inv(a,power):
        return np.expm1(np.clip(a,0.,12.)) if power==0 else np.power(np.maximum(1.,power*a+1.),1./power)-1.
    for g in (np.unique(groups) if len(np.unique(groups))>1 else []):
        tr=groups!=g
        mode=teacher(z[tr],y[tr],groups[tr],k)
        vals=[]
        for pw in powers:
            fold_k=int(mode.max())+1
            st=dict(mode_k=np.array(fold_k))
            lifetime.ridge(z[tr],np.eye(fold_k)[mode],"mode_gate_",st)
            for j in range(fold_k):
                idx=mode==j
                lifetime.ridge(z[tr][idx],target(y[tr][idx],pw),f"mode_expert{j}_",st)
            q=inv(predict(z[~tr],st),pw)
            vals.append(float(np.sum((q-y[~tr])**2)))
        cv_sse[str(g)]=vals
    scores=np.sqrt(np.sum(list(cv_sse.values()),axis=0)/len(y)) if cv_sse else np.zeros(len(powers))
    pw=powers[np.argmin(scores)]
    mode=teacher(z,y,groups,k); st=dict(mode_k=np.array(k))
    lifetime.ridge(z,np.eye(k)[mode],"mode_gate_",st)
    for j in range(k):
        idx=mode==j
        lifetime.ridge(z[idx],target(y[idx],pw),f"mode_expert{j}_",st)
    return {**{"power_"+key:v for key,v in st.items()},"transform_power":np.array(pw)},dict(grid=powers,cv_rmse=scores.tolist(),fold_sse=cv_sse,selected=pw)


def transformed(z, stored):
    st={key[6:]:v for key,v in stored.items() if key.startswith("power_")}
    q=predict(z,st); pw=float(stored["transform_power"])
    return np.expm1(np.clip(q,0.,12.)) if pw==0 else np.power(np.maximum(1.,pw*q+1.),1./pw)-1.
