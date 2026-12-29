"""Build a Windows or Linux x64 wheel with optional CPython extensions."""
import base64
import hashlib
import pathlib
import struct
import sysconfig
import sys
import zipfile

root = pathlib.Path(__file__).resolve().parents[1]
platform = sysconfig.get_platform()
windows = platform == 'win-amd64'
if not windows and platform != 'linux-x86_64':
    sys.exit('Run on Windows or Linux x64')
version = '1.0.0rc6'
name = 'pairax_bpe-' + version
info = name + '.dist-info/'
bridge = pathlib.Path(sys.argv[3]) if len(sys.argv) in (4, 5, 7) else None
tag = ('cp310-abi3-' if bridge else 'py3-none-') + ('win_amd64' if windows else 'linux_x86_64')
url = 'https://github.com/MKLEE222/Pairax'
description = (root/'README.md').read_text(encoding='utf8').replace('](docs/', f']({url}/blob/main/docs/')
description = description.replace('](tools/', f']({url}/blob/main/tools/').replace('](#', f']({url}#')
if description.startswith('<picture>'):
    description = '# Pairax BPE\n\n' + description.split('</picture>', 1)[1].lstrip()
metadata = f'''Metadata-Version: 2.1
Name: pairax-bpe
Version: {version}
Summary: Exact byte-pair encoding for cl100k_base and o200k_base with a native Rust engine
Requires-Python: >=3.10
License: MIT
Project-URL: Source, {url}
Project-URL: Issues, {url}/issues
Description-Content-Type: text/markdown

{description}
'''
files = {
    'pairax_bpe/_encodings.py': (root/'python/pairax_bpe/_encodings.py').read_bytes(),
    'pairax_bpe/__init__.py': (root/'python/pairax_bpe/__init__.py').read_bytes(),
    info+'LICENSE': (root/'LICENSE').read_bytes(),
    info+'METADATA': metadata.encode(),
    info+'WHEEL': f'Wheel-Version: 1.0\nGenerator: pairax\nRoot-Is-Purelib: false\nTag: {tag}\n'.encode(),
}
if len(sys.argv) == 7:
    for cpu, path in zip(("generic", "v3"), sys.argv[5:]):
        prefix = "pairax_bpe/" + cpu + "/"
        files[prefix + "__init__.py"] = b""
        files[prefix + ("_owned.pyd" if windows else "_owned.abi3.so")] = pathlib.Path(path).read_bytes()
if len(sys.argv) in (5, 7):
    files['pairax_bpe/' + ('_adaptive.pyd' if windows else '_adaptive.abi3.so')] = pathlib.Path(sys.argv[4]).read_bytes()
if bridge:
    files['pairax_bpe/' + ('_short.pyd' if windows else '_short.abi3.so')] = bridge.read_bytes()
for path, suffix in zip(sys.argv[1:3] if bridge else sys.argv[1:], ['', '_v3'], strict=True):
    dll = pathlib.Path(path).read_bytes()
    if windows:
        pos = struct.unpack_from('<I', dll, 60)[0]
        valid = dll[pos:pos+6] == b'PE\0\0\x64\x86'
        library = f'pairax_bpe{suffix}.dll'
    else:
        valid = dll[:6] == b'\x7fELF\x02\x01' and dll[16:20] == b'\x03\0\x3e\0'
        library = f'libpairax_bpe{suffix}.so'
    if not valid or b'pairax_pool_packed' not in dll:
        sys.exit('Expected Pairax x64 shared library')
    files['pairax_bpe/'+library] = dll
for f in [root/'docs/NOTICE.md', *sorted((root/'docs/upstream').iterdir())]:
    files[info+'licenses/'+f.relative_to(root/'docs').as_posix()] = f.read_bytes()
record = ""
for filename, data in files.items():
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
    record += f'{filename},sha256={digest},{len(data)}\n'
files[info+'RECORD'] = (record + info+'RECORD,,\n').encode()
(root/'dist').mkdir(exist_ok=True)
with zipfile.ZipFile(root/'dist'/f'{name}-{tag}.whl', 'w') as wheel:
    for filename, data in files.items():
        wheel.writestr(zipfile.ZipInfo(filename), data, compress_type=zipfile.ZIP_DEFLATED)
