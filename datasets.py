"""Prepare public inputs from pinned sources. No download occurs on import."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
import numpy as np
import shapely as sh
R=Path(__file__).resolve().parent/'data'

def parse_instance(fp):
    lines = [l.strip() for l in fp.read_text().splitlines() if l.strip()]
    n = int(lines[0].split()[0])
    hdr = lines[1].split()
    w, h = float(hdr[0]), float(hdr[1])
    polys = []
    for line in lines[2:2 + n]:
        v = list(map(float, line.split()))
        k = int(v[0]); coords = v[1:]
        assert len(coords) == 2 * k, (fp, k, len(coords))
        polys.append(np.asarray(coords, dtype=float).reshape(-1, 2))
    assert len(polys) == n, (fp, n, len(polys))
    return n, w, h, polys



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['classic','terashima'])
    p.add_argument('--source',type=Path,help='Local directory containing JSON files or terashima1 and terashima2 folders')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions required')
    if a.dataset=='terashima' and not a.source:p.error('Please supply --source for ESICUP')
    manifest=json.loads((R/(a.dataset+'.json')).read_bytes())
    out=R/('classic' if a.dataset=='classic' else 'converted')
    out.mkdir(exist_ok=True)
    for c,m in manifest.items():
        dst=out/(c+'.json')
        if a.dataset=='classic':
            if a.source: buf=(a.source/dst.name).read_bytes()
            elif dst.exists():buf=dst.read_bytes()
            else:
                url=m['url'].replace('github.com/','raw.githubusercontent.com/').replace('/blob/','/')
                with urllib.request.urlopen(url,timeout=40) as r:buf=r.read()
            assert hashlib.sha256(buf).hexdigest()==m['sha256'],c
        else:
            fp=a.source/m['folder']/m['src']
            assert hashlib.sha256(fp.read_bytes()).hexdigest()==m['sha256'],fp
            name=c
            n, w, h, polys = parse_instance(fp)
            assert abs(w - 1000) < 1e-9 and abs(h - 1000) < 1e-9, (fp, w, h)
            items = []
            area = 0.0
            for i, p in enumerate(polys):
                poly = sh.Polygon(p)
                assert poly.is_valid and poly.area > 0, (fp, i)
                # make sure the ring does not repeat its first vertex
                assert not np.array_equal(p[0], p[-1]), (fp, i)
                area += poly.area
                items.append({
                    "id": i,
                    "demand": 1,
                    "allowed_orientations": [0.0, 90.0, 180.0, 270.0],
                    "shape": {"type": "simple_polygon", "data": p.tolist()},
                })
            obj = {"name": name, "strip_height": float(h), "items": items}
            buf=json.dumps(obj).encode()
        if dst.exists():assert dst.read_bytes()==buf,dst
        else:dst.write_bytes(buf)
    print('Verified',len(manifest),'inputs in',out)

if __name__=='__main__':main()
