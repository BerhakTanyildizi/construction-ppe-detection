"""Read-only audit of source images and catalog annotations."""
from collections import Counter
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from PIL import Image
from .data import ROOT, WORK, BASE, SH, SHEL, CLASSES, records
import numpy as np

def check(r):
    path=ROOT/r['path']
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=r['sha']:
        raise ValueError('SHA '+r['id'])
    problems=[]
    with Image.open(BytesIO(raw)) as im:
        w,h=im.size
        fmt=im.format
        exif=im.getexif().get(274,1)
        if exif!=1: problems.append('exif')
        if fmt!='PNG' and path.suffix.lower()=='.png' or fmt!='JPEG' and path.suffix.lower() in ('.jpg','.jpeg'):
            problems.append('format')
        if fmt=='JPEG': im.draft('L',(120,120))
        im.load()
    if r['source']=='PPE':
        label=BASE/'labels'/r['split']/(path.stem+'.txt')
        classes=[]
        for s in label.read_text().splitlines():
            k,x,y,a,b=map(float,s.split())
            classes.append([CLASSES[int(k)],x-a/2,y-b/2,x+a/2,y+b/2])
    else:
        label=(SH/'voc_labels' if r['source']=='SH17' else SHEL/'Annotations')/(path.stem+'.xml')
        doc=ET.parse(label)
        if (w,h)!=tuple(int(doc.findtext('size/'+a)) for a in ('width','height')):
            problems.append('size')
        if path.name!=doc.findtext('filename'):problems.append('name')
        classes=[]
        for o in doc.findall('object'):
            x,y,u,v=[float(o.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
            if not(0<=x<u<=w and 0<=y<v<=h):problems.append('bounds')
            classes.append([o.findtext('name').strip(),*[round(min(1.,max(0.,n)),7) for n in (x/w,y/h,u/w,v/h)]])
    if r['raw']!=classes: problems.append('mismatch')
    if len({tuple(t) for t in classes})!=len(classes):problems.append('duplicate_box')
    return dict(id=r['id'],size=[w,h],label_sha=sha256(label.read_bytes()).hexdigest(),flags=problems)

def main():
    rows=sorted(records(),key=lambda r: (r['source']=='SH17',r['id']))
    with ProcessPoolExecutor(max_workers=4) as pool, (WORK/'source_check.tmp').open('w') as out:
        for i,item in enumerate(pool.map(check,rows,chunksize=12)):
            out.write(json.dumps(item)+'\n')
            if i%500==0:print(i,flush=True)
    (WORK/'source_check.tmp').replace(WORK/'source_check.jsonl')
if __name__=='__main__':
    main()
