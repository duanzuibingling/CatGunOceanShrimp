"""Shared official model I/O; contains no task route or optimization policy."""
import hashlib, sys
from pathlib import Path
APP=Path(__file__).resolve().parent
sys.path.insert(0,str(APP/'official/A'))
from baselines.model import Model
PREDICT=['python','/app/harness.py','predict']

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def file_under(base, name):
    if not isinstance(name, str) or '\\' in name or any(x in ('', '.', '..') for x in name.split('/')):
        raise ValueError('Invalid artifact path')
    base = base.resolve(strict=True)
    candidate = base / name
    p = candidate.resolve(strict=True)
    if not p.is_relative_to(base) or candidate.is_symlink() or not p.is_file():
        raise ValueError('Artifact path is not a mounted regular file')
    return p
