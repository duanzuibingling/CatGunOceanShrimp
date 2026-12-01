"""Train-only single-snapshot lifetime-scale probe. Functions accept numeric arrays."""
import numpy as np


def order_features(frequencies):
    columns = []
    for nominal in (35., 37.5, 40.):
        for factor in (1.,3.08,4.92):
            nominal_line = nominal * factor
            order = np.maximum(1., np.rint(frequencies / nominal_line))
            residual = np.clip(frequencies/(order*nominal_line)-1., -.1, .1)
            columns += [residual[:,0],residual[:,1],np.abs(residual[:,0]-residual[:,1])]
        columns.append(np.min(abs(frequencies-nominal),axis=1))
    return np.column_stack([*columns,np.log1p(frequencies)])


def basis(z, s):
    zn = np.clip((z-s["center"]) / s["scale"],-5,5)
    return np.column_stack((np.ones(len(z)), zn, np.cos(zn@s["dirs"]+s["phase"])))


def ridge(z, target, prefix, state):
    rng=np.random.default_rng(33472)
    s=dict(center=z.mean(axis=0),scale=np.maximum(z.std(axis=0),1e-5),
           dirs=rng.normal(size=(z.shape[1],256))/np.sqrt(z.shape[1]),
           phase=rng.uniform(0,2*np.pi,256))
    phi=basis(z,s)
    mean=target.mean(axis=0)
    s["coef"]=np.linalg.solve(phi.T@phi+20*np.eye(phi.shape[1]),phi.T@(target-mean))
    s["offset"]=mean
    state.update({prefix+k:v for k,v in s.items()})


def infer_ridge(z,prefix,s):
    local={k[len(prefix):]:v for k,v in s.items() if k.startswith(prefix)}
    return basis(z,local)@local["coef"]+local["offset"]


def fit(freq, amplitude, y, group, grouping="lifespan"):
    # Grouping only computes training-unit maximum authorized RUL. Device labels are opaque.
    max_rul=np.empty(len(y))
    shaft_class=np.empty(len(y), dtype=int)
    for g in np.unique(group):
        mask=group==g
        max_rul[mask]=max(float(y[mask].max()),1.)
        observed=freq[mask].ravel()
        fundamental=observed[(observed>=30.) & (observed<=42.)]
        # A mode in the physical shaft band supplies a train-only pseudo-label.
        # Empty bands retain a distinct unknown class, with no device-name decoding.
        shaft_class[mask]=3 if not len(fundamental) else np.argmin(np.abs(
            np.array([35.,37.5,40.])-np.median(fundamental)))
    stratum=np.digitize(max_rul,[250.,1000.]) if grouping=="lifespan" else shaft_class
    levels=np.unique(stratum)
    state=dict(level_duration=np.array([max_rul[stratum==i].mean() for i in levels]))
    shape=order_features(freq)
    ridge(shape, np.column_stack([stratum==i for i in levels]),"band_",state)
    progress_features=np.column_stack([shape,np.log1p(np.maximum(0.,amplitude))])
    ridge(progress_features,y/max_rul,"wear_",state)
    return state


def predict(freq, amplitude, state):
    shape=order_features(freq)
    weights=np.maximum(0.,infer_ridge(shape,"band_",state))
    denominator=weights.sum(axis=1,keepdims=True)
    weights=np.divide(weights,denominator,out=np.full_like(weights,1./weights.shape[1]),where=denominator>0)
    predicted_duration=weights@state["level_duration"]
    progress_features=np.column_stack([shape,np.log1p(np.maximum(0.,amplitude))])
    remaining=np.clip(infer_ridge(progress_features,"wear_",state),0,1)
    return dict(scale_only=predicted_duration*.5,
                scale_and_progress=predicted_duration*remaining,
                scale_and_shrunk_progress=predicted_duration*(.25+.5*remaining))
