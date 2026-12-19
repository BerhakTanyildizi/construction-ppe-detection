"""Retrieve overlapping scenes using local feature matches without a global color threshold."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import json
import cv2
import numpy as np
from .release import WORK, RELEASE, THREE, STAGE, ROOT, records

def read(item):
    key,raw=item
    if isinstance(raw,tuple):
        path,(x,y,u,v)=raw
        im=cv2.imread(str(path),0)[y:v,x:u]
    else:
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
    flipped=key.startswith('images/train/')
    sift=cv2.SIFT_create(nfeatures=140)
    results=[]
    for f in ([False] if flipped else [False,True]):
        pts,desc=sift.detectAndCompute(im[:,::-1].copy() if f else im,None)
        if desc is not None:
            results.append((key,f,np.array([p.pt for p in pts],dtype='f'),desc))
    return results

def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    with ZipFile(RELEASE/(THREE+'.zip')) as z:
        byid={r['id']:r for r in records()}
        def items():
            for k in sorted(z.namelist()):
                if k.endswith('.jpg'):yield k,z.read(k)
            for r in json.loads((STAGE/'shel.json').read_text()):
                if r['split']=='test':
                    yield 'images/test/'+r['id']+'.jpg',(ROOT/byid[r['id']]['path'],r['crop'])
        with ThreadPoolExecutor(max_workers=5) as pool:
            samples=[s for results in pool.map(read,items()) for s in results]
    print(len(samples),flush=True)
    # Local descriptors from real training images are indexed only once.
    candidates=[]
    for family in ('PPE','SHEL5K'):
        train=[s for s in samples if s[0].startswith('images/train/'+family+'_')]
        matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=3),dict(checks=32))
        matcher.add([a[-1] for a in train])
        matcher.train()
        print('index',family,len(train),flush=True)
        for name,flip,pts,desc in samples:
            if name.startswith('images/train/'):continue
            votes=Counter(m.imgIdx for m,t in matcher.knnMatch(desc,k=2) if m.distance<.9*t.distance)
            for idx,count in votes.most_common(5):
                if count<5:break
                other,_,p,d=train[idx]
                if len(d)<2:continue
                matches=[m for m,t in cv2.BFMatcher().knnMatch(desc,d,k=2) if m.distance<.78*t.distance]
                if len(matches)<7:continue
                a=np.array([pts[m.queryIdx] for m in matches])
                b=np.array([p[m.trainIdx] for m in matches])
                mat,mask=cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=4.)
                if mat is None:continue
                unique=np.unique(np.round(b[mask.ravel().astype(bool)]),axis=0)
                if len(unique)<6 or np.ptp(unique,axis=0).min()<24:continue
                candidates.append(dict(a=other,b=name,matched=len(unique),flip=flip))
        del matcher
    candidates.sort(key=lambda r:-r['matched'])
    (WORK/'cross_matches.json').write_text(json.dumps(candidates,indent=1))
    print('pairs',len(candidates),flush=True)
if __name__=='__main__':
    main()
