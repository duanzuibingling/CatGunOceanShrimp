import numpy as np
D=256; SEED=6629; LAMBDA=0.0005; BATCH=2048

def check(b,s):
    if not b: raise ValueError(s)

def assignments(xkeys,centers): return np.argmin(abs(np.asarray(xkeys).reshape(-1,1)-centers),axis=1)

def basis(x,base,g,a):
    # Remove sensor scales and attenuate ill-conditioned directions with a fixed eigenvalue floor.
    z=np.clip((x-a['mu'][g])/a['sd'][g],-8,8)@a['whitener'][g]; z=np.clip(z,-6,6)
    u=np.column_stack((z,np.clip((base-a['bmu'][g])/a['bsd'][g],-6,6)))
    q=u[:,a['qi']]*u[:,a['qj']]; fourier=np.cos(u@a['omega'][g]+a['phase'][g]); return np.column_stack((u,q,fourier))
