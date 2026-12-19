"""Additional checks for similar scenes, including mirrored and recompressed copies."""
import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import cv2
import numpy as np
from .release import RELEASE, THREE, WORK

def load(info):
    k,raw=info
    a=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    a=cv2.resize(a,(256,192),interpolation=cv2.INTER_AREA if a.shape[1]>256 else cv2.INTER_LINEAR)
    return k,a

def find():
    cv2.setNumThreads(1)
    with ZipFile(RELEASE/(THREE+'.zip')) as z,ThreadPoolExecutor(max_workers=5) as pool:
        names=sorted(n for n in z.namelist() if n.endswith('.jpg'))
        imgs=dict(pool.map(load,((n,z.read(n)) for n in names)))
    # Train, validation and reserved images. Reserved scenes never enter a training archive.
    from .data import ROOT, records
    from .curation import STAGE
    byid={r['id']:r for r in records()}
    for r in json.loads((STAGE/'shel.json').read_text()):
        if r['split']!='test':continue
        a=cv2.imread(str(ROOT/byid[r['id']]['path']),0)
        x,y,u,v=r['crop']
        imgs['images/test/'+r['id']+'.jpg']=cv2.resize(a[y:v,x:u],(256,192),interpolation=cv2.INTER_AREA)
    keys=list(imgs)
    print('Checking',len(keys),flush=True)
    desc=np.asarray([cv2.resize(im,(20,15),interpolation=cv2.INTER_AREA) for im in imgs.values()],dtype='f')
    desc-=desc.mean(axis=(1,2),keepdims=True)
    desc/=np.maximum(np.linalg.norm(desc,axis=(1,2),keepdims=True),1e-6)
    matrix=desc.reshape(len(keys),-1)
    pairs=[]
    for flip in [False,True]:
        other=desc[:,:,::-1].copy().reshape(len(keys),-1) if flip else matrix
        for start in range(0,len(keys),250):
            scores=matrix[start:start+250]@other.T
            i,j=np.where(scores>.70)
            pairs.extend((a+start,b,flip,float(scores[a,b])) for a,b in zip(i,j) if a+start<b)
    print('Candidates',len(pairs),flush=True)
    def features(key):
        idx,flip=key
        a=imgs[keys[idx]]
        sift=cv2.SIFT_create(nfeatures=150)
        pts,des=sift.detectAndCompute(a[:,::-1].copy() if flip else a,None)
        return key,(np.asarray([p.pt for p in pts]),des.astype('f') if des is not None else None)
    needed={(i,False) for i,_,_,_ in pairs}|{(j,f) for _,j,f,_ in pairs}
    with ThreadPoolExecutor(max_workers=5) as pool:
        cache=dict(pool.map(features,sorted(needed)))
    print('Descriptors',len(cache),flush=True)
    def match(item):
        i,j,flip,corr=item
        matcher=cv2.BFMatcher()
        p,a=cache[i,False]
        q,b=cache[j,flip]
        if a is None or b is None or len(b)<2:return
        good=[s for s,t in matcher.knnMatch(a,b,k=2) if s.distance<.73*t.distance]
        if len(good)<9:return
        first=np.array([p[m.queryIdx] for m in good])
        second=np.array([q[m.trainIdx] for m in good])
        mat,mask=cv2.estimateAffinePartial2D(first,second,ransacReprojThreshold=3.)
        if mat is None:return
        src=first[mask.ravel().astype(bool)]
        if len(src)<9 or np.ptp(src,axis=0).min()<38:return
        return dict(a=keys[i],b=keys[j],flip=flip,corr=round(corr,4),matched=len(src))
    hits=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for offset in range(0,len(pairs),10000):
            hits.extend(x for x in pool.map(match,pairs[offset:offset+10000]) if x)
            print(offset,len(hits),flush=True)
    hits.sort(key=lambda x:-x['matched'])
    (WORK/'scene_matches.json').write_text(json.dumps(hits,indent=1))
    print('Matches',len(hits),flush=True)
if __name__=='__main__':
    find()
