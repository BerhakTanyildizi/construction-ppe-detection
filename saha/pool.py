"""Generate train-only proposals. No change to review records or original annotations."""
import json
import os
from collections import Counter
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import time

import numpy as np
from PIL import Image
from .data import ROOT, WORK, CLASSES, records

WEIGHTS=ROOT/'models/yolo26s_best.pt'
CACHE=WORK/'proposals'

def load(r):
    payload=(ROOT/r['path']).read_bytes()
    if sha256(payload).hexdigest()!=r['sha']:
        raise ValueError(r['id'])
    with Image.open(BytesIO(payload)) as im:
        if im.format=='JPEG':
            im.draft('RGB',(768,768))
        im.thumbnail((960,960))
        return np.ascontiguousarray(np.asarray(im.convert('RGB'))[:,:,::-1])

def predictions(result, flip):
    boxes=[]
    for box,c,conf in zip(result.boxes.xyxyn.tolist(),result.boxes.cls.tolist(),
                          result.boxes.conf.tolist()):
        x,y,u,v=box
        if flip:
            x,u=1-u,1-x
        if u>x and v>y:
            boxes.append([int(c),*[round(a,7) for a in (x,y,u,v)],round(conf,5)])
    return boxes

def priority(r):
    names=Counter(t[0] for t in r['raw'])
    if r['source']=='SHEL5K':
        count=names['person_with_helmet']+names['person_no_helmet']
        return (0 if count and names['person_no_helmet']==names['head'] and
                names['person_with_helmet']==names['helmet'] else 2,r['id'])
    return (1 if names['helmet'] or names['safety-vest'] else 3,r['id'])

def propose():
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    SETTINGS.update({'sync':False})
    model=YOLO(WEIGHTS)
    if model.names!=dict(enumerate(CLASSES)):
        raise ValueError('Weight classes differ')
    CACHE.mkdir(parents=True,exist_ok=True)
    key=sha256(WEIGHTS.read_bytes()).hexdigest()
    rows=sorted((r for r in records() if r['split']=='train' and
                 r['source']!='PPE' and not r['duplicate']),key=priority)
    todo=[]
    for r in rows:
        path=CACHE/(r['id']+'.json')
        if path.exists():
            old=json.loads(path.read_text())
            if (old['model'],old['sha'])==(key,r['sha']):
                continue
        todo.append(r)
    print('Kalan',len(todo),'GPU',torch.cuda.is_available(),flush=True)
    step=12 if torch.cuda.is_available() else 4
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending=[]
        for i in range(0,len(todo),step):
            batch=todo[i:i+step]
            jobs=pending or [pool.submit(load,r) for r in batch]
            pending=[pool.submit(load,r) for r in todo[i+step:i+step*2]]
            images=[j.result() for j in jobs]
            opts=dict(conf=.13,verbose=False,rect=False,quantize='fp16' if torch.cuda.is_available() else None,save=False)
            left=model.predict(images,imgsz=640,**opts)
            right=model.predict([np.ascontiguousarray(x[:,::-1]) for x in images],imgsz=768,**opts)
            for r,a,b in zip(batch,left,right,strict=True):
                result=dict(model=key,sha=r['sha'],normal=predictions(a,False),
                            flipped=predictions(b,True))
                path=CACHE/(r['id']+'.json')
                temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(result,separators=(',',':')))
                os.replace(temp,path)
            if i%(step*20)==0 or i+step>=len(todo):
                print(i+len(batch),priority(batch[0])[0],round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    propose()
