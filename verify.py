"""Offline verification using only Python's standard library."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
def check(ok,name):
    if not ok:raise ValueError('Mismatch: '+str(name))
def main():
    expected=json.loads((R/'checksums.json').read_bytes())
    for name,digest in expected.items():
        check(hashlib.sha256((R/name).read_bytes()).hexdigest()==digest,name)
    upstream=json.loads((R/'sparrow/upstream_tree.json').read_bytes())
    for name,oid in upstream.items():
        b=(R/'sparrow/upstream'/name).read_bytes()
        check(hashlib.sha1(b'blob '+str(len(b)).encode()+bytes(1)+b).hexdigest()==oid,name)
    check((R/'model/T.bin').stat().st_size==4*2833,'T.bin length')
    print('Verified',len(expected),'files including',len(upstream),'upstream Git blobs.')
if __name__=='__main__':main()
