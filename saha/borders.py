"""Detect symmetric reflected letterboxing by matching both outer strips to the interior."""
import json
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import cv2
import numpy as np

from .data import ROOT, WORK, records

def edge(a):
    # compare top 18px to a vertical reflection 18-176px inside the frame
    n=len(a)
    k=18
    patch=a[:k][::-1]
    if patch.std()<3: return (0,0)
    match=cv2.matchTemplate(a[k:int(.86*n)],patch,cv2.TM_CCOEFF_NORMED)[:,0]
    pos=int(np.argmax(match))+k
    return (int(round((pos+k)*.5)),float(match[pos-k]))

def border(r):
    with Image.open(ROOT/r['path']) as im:
        a=np.array(im.convert('L'))
    edges=[]
    for arr in (a,a.T):
        x,c=edge(arr)
        y,d=edge(arr[::-1])
        edges.append([x,y,round(c,4),round(d,4)])
    return r['id'],edges

def region(edges,w,h):
    crop=[0,0,w,h]
    for i,(a,b,l,r) in sorted(enumerate(edges),key=lambda e: -min(e[1][2:])):
        if abs(a-b)<=3 and min(l,r)>.85 and max(l,r)>.92 and max(a,b)>18:
            crop[1-i]=a
            crop[3-i]-=b
            break
    return crop

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        edges=dict(pool.map(border,(r for r in records() if r['source']=='SHEL5K'),chunksize=20))
    (WORK/'borders.json').write_text(json.dumps(edges))
    from collections import Counter
    print(Counter(tuple(i for i,x in enumerate(region(e,416,416)) if x!=[0,0,416,416][i]) for e in edges.values()))
