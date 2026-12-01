"""Copy the v16 numeric ABI only; never copy the v16 application or data."""
import shutil
from pathlib import Path

dst=Path('/opt/v16'); prefix=dst/'usr/local'; (prefix/'bin').mkdir(parents=True); (prefix/'lib').mkdir()
for rel in ('bin/python3.12','lib/libpython3.12.so.1.0'):
    shutil.copy2(Path('/usr/local')/rel,prefix/rel)
ignore=shutil.ignore_patterns('site-packages','__pycache__','tests','test','ensurepip','idlelib','tkinter','lib2to3','*.pyc','*.pickle','*.npy','*.npz','*.whl','*.pth')
lib=Path('/usr/local/lib/python3.12'); target=prefix/'lib/python3.12'; shutil.copytree(lib,target,ignore=ignore)
sp=target/'site-packages'; sp.mkdir()
for name in ('numpy','numpy.libs','numpy-2.0.2.dist-info'):
    shutil.copytree(lib/'site-packages'/name,sp/name,ignore=ignore)
(dst/'lib').mkdir(); shutil.copy2('/lib/ld-musl-x86_64.so.1',dst/'lib/ld-musl-x86_64.so.1')
(dst/'lib/libc.musl-x86_64.so.1').symlink_to('ld-musl-x86_64.so.1')
for name in ('libz.so.1','libbz2.so.1','liblzma.so.5','libcrypto.so.3','libssl.so.3','libffi.so.8'):
    shutil.copy2(Path('/usr/lib')/name,dst/'lib'/name)
