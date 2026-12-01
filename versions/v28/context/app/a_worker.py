"""V21 classification worker. Gets only the verified checkpoint and projected train rows."""
import json, sys
from pathlib import Path
import numpy as np
import a_numeric as a

STARTER = 'fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757'

def recipe(digest, round_index):
    cold = digest == STARTER
    return cold, 24 if cold else 6, .003 if cold else .003 * .9**max(0, round_index-1)

def run(src, cp, out, digest, index):
    if np.__version__ != '2.0.2': raise ValueError('v21 ABI required')
    ck = a.load_ckpt(cp); meta = ck['meta']; xs, ys = [], []
    with src.open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line); v, p = a.features_with_paths(row['inputs'])
            if p != meta['paths']: raise ValueError('A feature schema')
            xs.append(v); ys.append(meta['classes'].index(row['answer']))
    x,y = np.asarray(xs),np.asarray(ys, dtype=np.float64)
    cold, epochs, lr = recipe(digest, index)
    if cold:
        x,y,count = a._a_rare3x(x,y,meta['classes'])
        meta.update(a_training_arm='acetaldehyde_rare3x_ep24',a_rare3x_parent_sha256=STARTER,
                    a_rare3x_original_rows=len(ys),a_rare3x_weighted_rows=len(y),a_rare3x_duplicated_rows=2*count)
    a.train_epochs(ck,x,y,epochs=epochs,lr=lr,task='classification')
    a._finite(ck); a.save_ckpt(ck,out/'checkpoint.npz')

if __name__ == '__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4],int(sys.argv[5]))
