"""Prepare non-upscaled JPEGs in a private cache, keeping normalized annotations."""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import cv2
import numpy as np
from .v3 import CACHE,WORK,ROOT,require,records

JPEG=CACHE/'jpeg'

def convert(job):
    r,check=job
    k=r['id']
    raw=(ROOT/r['path']).read_bytes()
    require(sha256(raw).hexdigest()==r['sha'],k)
    size=max(check['size'])
    factor=4 if size>=5120 else 2 if size>=2560 else 1
    flags={4:cv2.IMREAD_REDUCED_COLOR_4,2:cv2.IMREAD_REDUCED_COLOR_2,1:cv2.IMREAD_COLOR}
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),flags[factor])
    h,w=im.shape[:2]
    a,b=check['size']
    require(abs(w*factor-a)<factor and abs(h*factor-b)<factor,k)
    if max(h,w)>1280:
        scale=1280/max(h,w)
        im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    ok,content=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,93])
    require(ok,k)
    payload=content.tobytes()
    (JPEG/(k+'.jpg')).write_bytes(payload)
    return k,dict(sha=r['sha'],jpeg=sha256(payload).hexdigest())

def main():
    JPEG.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    checks={r['id']:r for r in map(json.loads,(WORK/'source_check.jsonl').read_text().splitlines())}
    jobs=[(r,checks[r['id']]) for r in records() if r['source']=='SH17' and r['split']!='test'
          and not checks[r['id']]['flags'] and any(c in ('person','helmet','safety-vest') for c,*b in r['raw'])]
    selected={r['id'] for r in json.loads((CACHE/'candidates.json').read_text())}
    jobs.sort(key=lambda j:j[0]['id'] not in selected)
    with ThreadPoolExecutor(max_workers=5) as pool,(CACHE/'jpeg.jsonl').open('w') as out:
        for i,(k,entry) in enumerate(pool.map(convert,jobs)):
            out.write(json.dumps([k,entry])+'\n')
            if i%500==0:
                out.flush()
                print(i,flush=True)
    print('ok',len(jobs))

if __name__=='__main__':
    main()
