"""Single-frame mixture of lifetime experts with alternative train-only gate objectives."""
import numpy as np
import experts
import modes


KEYS = ("inverse","logistic","temperature","unit_logistic","joint","oracle","geometric","pool")


def probabilities(logits):
    logits = logits - np.max(logits,axis=1,keepdims=True)
    exp = np.exp(np.clip(logits,-60,0))
    return exp/exp.sum(axis=1,keepdims=True)


def gate_design(z, state):
    a = np.clip((z-state["center"])/state["scale"], -5.,5.)
    return np.column_stack((np.ones(len(a)), a,np.cos(a@state["directions"]+state["phase"])))


def gate_fit(phi, targets, weights, values=None, y=None):
    # All targets and optional price-of-error terms come only from this release.
    coef = np.zeros((phi.shape[1],targets.shape[1]))
    m,v = np.zeros_like(coef),np.zeros_like(coef)
    probability = weights/weights.sum()
    rng=np.random.default_rng(628)
    for step in range(1,501):
        ix = rng.choice(len(phi),min(len(phi),160),p=probability)
        p = probabilities(phi[ix]@coef)
        error = p-targets[ix]
        if values is not None:
            pred = np.sum(p*values[ix],axis=1)
            delta = 2*(pred-y[ix])[:,None] * p * (values[ix]-pred[:,None])
            error = delta + .12*error
        gradient=phi[ix].T@error/len(ix)+.012*coef
        m*=.9
        m+=.1*gradient
        v*=.999
        v+=.001*gradient**2
        coef-=.012*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return coef


def expert_fit(z, target, mask):
    return experts.train_ridge(z[mask],target[mask],np.ones(mask.sum()),33472)


def expert_values(z,state):
    k=int(state["k"])
    return np.column_stack([experts.ridge_predict(z,f"mode{j}_",state) for j in range(k)])


def fit(x,y,groups,paths,key):
    if key not in KEYS:
        raise ValueError("Unknown gate experiment")
    z=modes.features(x,paths)
    labels=modes.teacher(z,y,groups,min(3,len(np.unique(groups))))
    k=int(labels.max()+1)
    target=experts.transformed(y,.75)
    onehot=np.eye(k)[labels]
    rng=np.random.default_rng(404)
    state=dict(center=z.mean(axis=0), scale=np.maximum(z.std(axis=0),.03),k=np.array(k),
               directions=rng.normal(size=(z.shape[1],128))/np.sqrt(z.shape[1]),
               phase=rng.uniform(0,2*np.pi,128),key=np.array(key))
    phi=gate_design(z,state)
    root_count=np.zeros(len(y))
    folds=np.zeros(len(y),dtype=int)
    prototypes=[]
    prototype_classes=[]
    for group in np.unique(groups):
        ix=np.flatnonzero(groups==group)
        root_count[ix]=len(ix)
        chunks=np.array_split(ix[np.argsort(y[ix])],min(15,len(ix)))
        for i,part in enumerate(chunks):
            folds[part]=i%3
            prototypes.append(np.median(z[part],axis=0))
            prototype_classes.append(labels[part[0]])
    for j in range(k):
        st=expert_fit(z,target,labels==j)
        state.update({f"mode{j}_{n}":v for n,v in st.items()})
        base=experts.train_ridge(z,onehot[:,j],np.ones(len(y)),33472)
        state.update({f"gate{j}_{n}":v for n,v in base.items()})
    if key in ("inverse","geometric"):
        if key=="geometric":
            state.update(prototypes=np.asarray(prototypes),prototype_classes=np.asarray(prototype_classes))
        return state
    weights=root_count**(-.5) if key=="unit_logistic" else np.ones(len(y))
    state["softmax"]=gate_fit(phi,onehot,weights)
    if key in ("temperature","joint","oracle","pool"):
        hold_values=np.zeros((len(y),k))
        hold_gate=np.zeros_like(hold_values)
        for f in np.unique(folds):
            va=folds==f
            tr=~va
            if not tr.any():
                raise ValueError("Need more than one training block for held-block gate fitting")
            hold_gate[va]=phi[va]@gate_fit(phi[tr],onehot[tr],weights[tr])
            for j in range(k):
                ix=tr&(labels==j)
                if ix.any():
                    st=expert_fit(z,target,ix)
                    v=experts.design(z[va],st)@st["coef"]+st["offset"]
                else:
                    v=np.full(va.sum(),target[tr].mean())
                hold_values[va,j]=experts.recover(v,.75)
        temps=(.45,.70,1.,1.4,2.,3.)
        errors=[np.mean((np.sum(probabilities(hold_gate/t)*hold_values,axis=1)-y)**2) for t in temps]
        state["temperature"]=np.array(temps[int(np.argmin(errors))])
        if key in ("joint","oracle","pool"):
            scale=max(1.,float(y.std()))
            if key in ("joint","pool"):
                state["joint"]=gate_fit(phi,onehot,weights,hold_values/scale,y/scale)
            if key in ("oracle","pool"):
                loss=((hold_values-y[:,None])/scale)**2
                oracle=probabilities(-loss/.45)
                state["oracle"]=gate_fit(phi,.25*onehot+.75*oracle,weights)
    return state


def predict(x,paths,state):
    key=str(state["key"])
    k=int(state["k"])
    z=modes.features(x,paths)
    values=experts.recover(expert_values(z,state),.75)
    if key in ("inverse","geometric"):
        p=np.maximum(.01,np.column_stack([experts.ridge_predict(z,f"gate{j}_",state) for j in range(k)]))
        p/=p.sum(axis=1,keepdims=True)
        if key=="geometric":
            gap=(z[:,None,:]-state["prototypes"][None,:,:])/state["scale"]
            dist=np.mean(np.minimum(gap**2,16),axis=2)
            score=np.column_stack([-np.min(dist[:,state["prototype_classes"]==j],axis=1) for j in range(k)])
            p=.5*p+.5*probabilities(3*score)
    else:
        phi=gate_design(z,state)
        p=probabilities((phi@state["softmax"])/float(state.get("temperature",1.)))
        if key=="joint":
            p=probabilities(phi@state["joint"])
        elif key=="oracle":
            p=probabilities(phi@state["oracle"])
        elif key=="pool":
            p=(p+probabilities(phi@state["joint"])+probabilities(phi@state["oracle"]))/3.
    return np.sum(p*values,axis=1)
