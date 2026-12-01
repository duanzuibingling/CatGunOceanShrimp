"""A-H3 approved research asset: exact-byte intake, never reads other datasets."""
from hashlib import sha256
import io
import sys
from pathlib import Path
import numpy as np

QUOTA=(35,35,35,35,34,34)
ASSET='a_external_h3.npz'
MAX_BYTES=150_000


def training_receipt(x,y):
    a=np.ascontiguousarray(x,dtype='<f8'); b=np.ascontiguousarray(y,dtype='<i8')
    if a.shape!=(445,128) or b.shape!=(445,) or not np.isfinite(a).all() or not np.array_equal(y,b):
        raise ValueError('official training projection')
    return sha256(b'A-H3-b01-f8-i8/1\0'+a.tobytes()+b.tobytes()).hexdigest()


def load_for_round(x,y,root,expected_asset,expected_train):
    if training_receipt(x,y)!=expected_train:
        raise ValueError('official projection digest')
    asset=Path(root)/ASSET
    if asset.is_symlink() or not asset.is_file(): raise ValueError('asset missing or unsafe')
    with asset.open('rb') as f: raw=f.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES or sha256(raw).hexdigest()!=expected_asset:
        raise ValueError('asset digest or size')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        if sorted(z.files)!=['features','labels','origin']:raise ValueError('asset arrays')
        xx,yy,ix=z['features'],z['labels'],z['origin']
    if (xx.shape!=(208,128) or xx.dtype.str!='<f4' or not np.isfinite(xx).all() or yy.shape!=(208,) or yy.dtype.str!='|u1'
      or not np.array_equal(yy,np.repeat(np.arange(6),QUOTA)) or ix.shape!=(208,2) or ix.dtype.str!='<i4'
      or len({tuple(i) for i in ix})!=208 or np.any((ix[:,0]<3)|(ix[:,0]>9)) or np.any(ix[:,1]<0)):
        raise ValueError('asset feature, source or label contract')
    return np.vstack((x,xx)), np.r_[y,yy], dict(algorithm='a_h3_balanced_external_ep24',
        source_doi='10.24432/C5RP6W',source_batches='03-09',external_rows=208,
        external_sha256=expected_asset,external_bytes=len(raw),source_rows=445,weighted_rows=653,duplicated_rows=0)
