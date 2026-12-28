"""Build a Windows x64 ctypes wheel from two local Rust builds."""
import base64
import hashlib
import pathlib
import struct
import sysconfig
import sys
import zipfile

root = pathlib.Path(__file__).resolve().parents[1]
if sysconfig.get_platform() != 'win-amd64':
    sys.exit('Run on Windows x64')
version = '1.0.0rc5'
name = 'pairax_bpe-' + version
info = name + '.dist-info/'
tag = 'py3-none-win_amd64'
files = {
    'pairax_bpe/__init__.py': (root/'python/pairax_bpe/__init__.py').read_bytes(),
    info+'LICENSE': (root/'LICENSE').read_bytes(),
    info+'METADATA': f'Metadata-Version: 2.1\nName: pairax-bpe\nVersion: {version}\nSummary: Pairax BPE tokenizer\nRequires-Python: >=3.10\nLicense: MIT\n\n'.encode(),
    info+'WHEEL': f'Wheel-Version: 1.0\nGenerator: pairax\nRoot-Is-Purelib: false\nTag: {tag}\n'.encode(),
}
for path, suffix in zip(sys.argv[1:], ['', '_v3'], strict=True):
    dll = pathlib.Path(path).read_bytes()
    pos = struct.unpack_from('<I', dll, 60)[0]
    if dll[pos:pos+6] != b'PE\0\0\x64\x86' or b'pairax_pool_packed' not in dll:
        sys.exit('Expected Pairax x64 DLL')
    files['pairax_bpe/pairax_bpe'+suffix+'.dll'] = dll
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
