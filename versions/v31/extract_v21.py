"""Extract A's numerical kernels only, from the verified formal-submission source."""
import argparse
import ast
import hashlib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('--check', action='store_true')
a = p.parse_args()
raw = a.source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'd95d4b0e1787fdb97d11295632ec3d4b4c1fd0c2120681afe2cd9391cfc7f9b6'
text = raw.decode('utf-8-sig')
members = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
names = ('_a_rare3x','load_ckpt','save_ckpt','_finite','features_with_paths','train_epochs','_forward_logits')
parts = [ast.get_source_segment(text, members[k]) for k in names]
pred = ast.get_source_segment(text, members['predict'])
tail = pred[pred.index('    z = np.exp(logits - logits.max())'):]
code = '"""Numerics from platform submission v21 (not the sdk-v21 tag)."""\nimport json, math\nimport numpy as np\n\n' + '\n\n'.join(parts) + '\n\ndef scores(model, logits):\n' + tail + '\n'
output = Path(__file__).resolve().parent / 'context/app/a_numeric.py'
if a.check:
    assert output.read_bytes() == code.encode('utf8')
else:
    output.write_bytes(code.encode('utf8'))
