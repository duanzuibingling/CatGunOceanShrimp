"""Executed under the locked v16 musl/NumPy runtime."""
import json, sys
from pathlib import Path
import numpy as np
import b_numeric as bn
import b_long

def run(source,checkpoint,output,round_index):
    if np.__version__!='2.0.2': raise ValueError('v16 B ABI required')
    with source.open(encoding='utf8') as f: rows=[json.loads(l) for l in f]
    ck=bn.load_ckpt(checkpoint); x,y,g=bn._reg_rows(rows,'B'); del rows
    if ck['meta'].get('long_train_done'):
        bn.train_epochs(ck,x,y,60,.001,task='regression')
    else:
        if len(y)<126: raise ValueError('too few rows for v16 raw')
        cm=bn._CkptModel(ck); cm.meta['seed']+=max(0,round_index-1)
        b_long.fit_variant(cm,x,y,g,600,.025,126,b_long.build_cfg('raw'))
        cm.meta.update(long_train_done=True,long_epochs=600); cm.export()
    bn._finite(ck); bn.save_ckpt(ck,output/'checkpoint.npz')

if __name__=='__main__': run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
