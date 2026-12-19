"""Block high-similarity SH17 photos against other splits, including horizontal reflections."""
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import cv2
import numpy as np
from .v3 import THUMB,CACHE,BASE,ROOT,STAGE,records,json,require

def main():
    cv2.setNumThreads(1)
    data={r['id']:r for r in records()}
    shel={r['id']:r for r in json.loads((STAGE/'shel.json').read_text())}
    def small(k):
        r=data[k]
        if r['source']=='SH17':
            im=cv2.imread(str(THUMB/(k+'.jpg')),0)
        else:
            im=cv2.imread(str(ROOT/r['path']),cv2.IMREAD_REDUCED_GRAYSCALE_4 if r['source']=='PPE' else 0)
            if k in shel:
                x,y,u,v=shel[k]['crop']
                im=im[y:v,x:u]
        return cv2.resize(im,(24,18),interpolation=cv2.INTER_AREA)
    keys=list(data)
    with ThreadPoolExecutor(max_workers=5) as pool:
        desc=np.asarray(list(pool.map(small,keys)),dtype='f')
    desc-=desc.mean(axis=(1,2),keepdims=True)
    desc/=np.maximum(np.linalg.norm(desc,axis=(1,2),keepdims=True),1e-6)
    matches={}
    target=[i for i,k in enumerate(keys) if data[k]['source']=='SH17' and data[k]['split']!='test']
    for flip in [False,True]:
        matrix=(desc[:,:,::-1].copy() if flip else desc).reshape(len(keys),-1)
        for start in range(0,len(target),180):
            idx=target[start:start+180]
            sim=desc[idx].reshape(len(idx),-1)@matrix.T
            left,right=np.where(sim>.83)
            for i,j in zip(left,right):
                a,b=keys[idx[i]],keys[j]
                if a==b:continue
                s=float(sim[i,j])
                if data[a]['split']==data[b]['split'] and s<.947:continue
                pair=tuple(sorted((a,b)))
                matches[pair]=max(s,matches.get(pair,0))
    print('similar scenes',len(matches),flush=True)
    (CACHE/'scenes.json').write_text(json.dumps([[a,b,round(v,5)] for (a,b),v in sorted(matches.items())]))

if __name__=='__main__':
    main()
