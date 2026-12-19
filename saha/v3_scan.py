"""Small local previews for SH17 review and scene checks, including held-out sources."""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
from .data import ROOT, WORK, SH, records
from .release import require

CACHE = WORK/'school_review'  # local cache folder of the V3 build (not in the repository)
THUMB = CACHE/'thumb'

def scan(item):
    r, check = item
    path = ROOT/r['path']
    raw = path.read_bytes()
    require(sha256(raw).hexdigest()==r['sha'],path)
    require(sha256((SH/'voc_labels'/(path.stem+'.xml')).read_bytes()).hexdigest()==check['label_sha'], path)
    im = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_COLOR_4)
    require(im is not None, path)
    h,w=im.shape[:2]
    f=min(1.,320/max(w,h))
    resized=cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
    require(cv2.imwrite(str(THUMB/(r['id']+'.jpg')), resized),path)

def main():
    THUMB.mkdir(parents=True,exist_ok=True)
    checks={r['id']:r for r in map(json.loads,(WORK/'source_check.jsonl').read_text().splitlines())}
    cv2.setNumThreads(1)
    jobs=[(r,checks[r['id']]) for r in records() if r['source']=='SH17']
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,_ in enumerate(pool.map(scan,jobs)):
            if i%1000==0:print(i,flush=True)
    print('ok',len(jobs))

if __name__=='__main__':
    main()
