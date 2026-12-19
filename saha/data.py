"""Local five-class detection workflow. Review other sources before exporting."""
import json
from pathlib import Path
from hashlib import sha256
import os
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from io import BytesIO

from PIL import Image
from notebooks.prepare_ppe import image_signature, CLASSES

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'datasets/ppe_v1'
WORK = ROOT/'datasets/ppe_v2'
INDEX = WORK/'catalog.jsonl'
REVIEW = WORK/'review'
SH = ROOT/'Datas/SH17'
SHEL = ROOT/'Datas/SHEL5K/Safety Helmet Wearing Dataset'
# Keep full-person status annotations separate from bare-head boxes.
MAP = {'person':0, 'person_with_helmet':0, 'person_no_helmet':0,
       'helmet':1, 'safety-vest':3}

def read_image(path):
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as im:
        w,h = im.size
        im.draft('L',(160,160))
        signature = image_signature(im)
    tag = path.stem
    if BASE in path.parents:
        source = 'PPE'
        labels = BASE/'labels'/path.parent.name/(tag+'.txt')
        raw = []
        for line in labels.read_text().splitlines():
            c,x,y,bw,bh = map(float,line.split())
            raw.append([CLASSES[int(c)], x-bw/2,y-bh/2,x+bw/2,y+bh/2])
        group = None
    else:
        source = 'SH17' if SH in path.parents else 'SHEL5K'
        group = None
        if source=='SH17':
            group = json.loads((SH/'meta-data'/(tag+'.json')).read_text()).get('photographer_id')
            labels = SH/'voc_labels'/(tag+'.xml')
        else:
            labels = SHEL/'Annotations'/(tag+'.xml')
        xml = ET.parse(labels)
        raw = []
        for obj in xml.findall('object'):
            box = obj.find('bndbox')
            coords = [min(1.,max(0.,float(box.findtext(k))/lim))
                      for k,lim in zip(('xmin','ymin','xmax','ymax'),(w,h,w,h))]
            if coords[0]<coords[2] and coords[1]<coords[3]:
                raw.append([obj.findtext('name').strip(), *[round(c,7) for c in coords]])
    return dict(id=source+'_'+tag, source=source, path=str(path.relative_to(ROOT)),
                sha=sha256(data).hexdigest(), signature=signature, author=group, raw=raw,
                split=path.parent.name if source=='PPE' else None)

def assign(rows):
    # Six disjoint bands ensure no missed pair within 5 pHash bit differences.
    parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def join(a,b):
        a,b=root(a),root(b)
        parent[max(a,b)]=min(a,b)
    authors, hashes, bands = {}, {}, defaultdict(list)
    pairs=[]
    for i,r in enumerate(rows):
        if r['author'] is not None:
            join(i,authors.setdefault(r['author'],i))
        join(i,hashes.setdefault(r['sha'],i))
        p,d,a=r['signature']
        candidates=set()
        for k in range(6):
            key=(k,(p>>(11*k))&2047)
            candidates.update(bands[key])
            bands[key].append(i)
        for j in sorted(candidates):
            q,e,b=rows[j]['signature']
            if abs(a-b)<=.065 and (p^q).bit_count()<=5 and (d^e).bit_count()<=8:
                join(i,j)
                pairs.append([rows[j]['id'],r['id']])
    fixed={}
    for i,r in enumerate(rows):
        if r['split'] and fixed.setdefault(root(i),r['split'])!=r['split']:
            raise ValueError('Similar images found across the v1 train and validation splits.')
    for i,r in enumerate(rows):
        g=root(i)
        r['group']=rows[g]['id']
        n=int(sha256(r['group'].encode()).hexdigest()[:8],16)%100
        r['split']=fixed.get(g,'test' if n<10 else 'val' if n<20 else 'train')
        r['duplicate']=hashes[r['sha']]!=i
    return pairs

def catalog():
    paths=sorted((BASE/'images').glob('*/*.jpg'))
    for directory in [SH/'images',SHEL/'Images']:
        paths+=sorted(f for f in directory.iterdir() if f.suffix.lower() in {'.jpg','.jpeg','.png'})
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(read_image,paths,chunksize=12))
    if len({r['id'] for r in rows})!=len(rows) or not all(Counter(r['source'] for r in rows)[s] for s in ['PPE','SH17','SHEL5K']):
        raise ValueError('A data source is missing or a name is duplicated.')
    pairs=assign(rows)
    WORK.mkdir(exist_ok=True)
    with NamedTemporaryFile('w',dir=WORK,delete=False) as out:
        for r in rows:
            out.write(json.dumps(r,separators=(',',':'))+'\n')
    Path(out.name).replace(INDEX)
    (WORK/'similar.json').write_text(json.dumps(pairs,indent=1))
    print(Counter((r['source'],r['split']) for r in rows),len(pairs),'similar pairs',sum(r['duplicate'] for r in rows),'exact copies')

def records():
    with INDEX.open() as f:
        for line in f:
            yield json.loads(line)

def candidates(rows):
    # Prioritize relevant scenes and mixed helmet statuses in the first review pass.
    buckets=defaultdict(list)
    for r in rows:
        if r['source']=='PPE' or r['duplicate'] or r['split']=='test':
            continue
        names={o[0] for o in r['raw']}
        if r['source']=='SH17':
            k=0 if 'safety-vest' in names else 2 if 'helmet' in names else 4
        else:
            k=1 if {'person_with_helmet','person_no_helmet'}<=names else 3
        buckets[k].append(r)
    for pair in [(0,1),(2,3),(4,)]:
        for i in range(max(len(buckets[k]) for k in pair)):
            for k in pair:
                if i<len(buckets[k]):
                    yield buckets[k][i]

def valid(box):
    c,x,y,u,v = box
    return type(c) is int and 0<=c<len(CLASSES) and 0<=x<u<=1 and 0<=y<v<=1

def label_text(boxes):
    lines=[]
    for b in boxes:
        if not valid(b):
            raise ValueError(f'Invalid box {b}')
        c,x,y,u,v=b
        lines.append(f'{c} {(x+u)/2:.9f} {(y+v)/2:.9f} {u-x:.9f} {v-y:.9f}\n')
    if len(set(lines))!=len(lines):
        raise ValueError('The same box was added twice.')
    return ''.join(lines)

def export(target=None, review=REVIEW):
    rows=list(records())
    chosen=[]
    decisions=set(review.glob("*.json"))
    for r in rows:
        if r['source']=='PPE':
            chosen.append((r,None))
            continue
        src=review/(r['id']+'.json')
        if src not in decisions or r['duplicate'] or r['split']=='test':
            continue
        rec=json.loads(src.read_text())
        if rec['sha']!=r['sha'] or rec['split']!=r['split']:
            raise ValueError('A reviewed image or its split has changed: '+r['id'])
        if rec['approved'] is True:
            chosen.append((r,label_text(rec['boxes'])))
    if not any(r['source']!='PPE' and r['split']=='train' for r,_ in chosen):
        raise ValueError('No new training image approved yet. Use the Label review screen first.')
    target=target or WORK/'ppe_v2.zip'
    if target.exists() or target.with_suffix('.json').exists():
        raise FileExistsError('Output already exists. Choose another version name.')
    counts=Counter()
    with NamedTemporaryFile(dir=target.parent) as temp:
        with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=1) as z:
            sources=sorted({r['source'] for r,_ in chosen})
            hashes=json.loads((BASE/'manifest.json').read_text()).get('sha256',{})
            z.writestr('data.yaml','# Extra sources: '+', '.join(sources)+' · internal working copy\n'+(BASE/'data.yaml').read_text().replace('ppe_v1','ppe_v2'))
            for r,txt in chosen:
                path=ROOT/r['path']
                data=path.read_bytes()
                if sha256(data).hexdigest()!=r['sha']:
                    raise ValueError('Image changed: '+str(path))
                split=r['split']
                if txt is None:
                    key=f'labels/{split}/{path.stem}.txt'
                    txt=(BASE/key).read_text()
                    if (sha256(txt.encode()).hexdigest()!=hashes[key] or
                            r['sha']!=hashes[str(path.relative_to(BASE))]):
                        raise ValueError('v1 source changed: '+key)
                else:
                    with Image.open(BytesIO(data)) as im:
                        im.thumbnail((1920,1920))
                        out=BytesIO()
                        im.convert('RGB').save(out,format='JPEG',quality=94)
                        data=out.getvalue()
                z.writestr(f"images/{split}/{r['id']}.jpg",data,compress_type=ZIP_STORED)
                z.writestr(f"labels/{split}/{r['id']}.txt",txt)
                counts[split]+=1
        with ZipFile(temp) as z:
            if z.testzip() or len(z.namelist())!=len(chosen)*2+1:
                raise ValueError('ZIP check failed.')
        os.link(temp.name,target)
    target.with_suffix('.json').write_text(json.dumps([{'id':r['id'],'split':r['split'],'sha':r['sha']} for r,_ in chosen],indent=1))
    return counts

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['catalog','export'])
    parser.add_argument('--out', type=Path)
    args=parser.parse_args()
    if args.action=='catalog':
        catalog()
    else:
        print(export(args.out))
