"""Reproducible, local YOLO releases for Saha. No changes to the live review queue."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import yaml
from PIL import Image

from .data import ROOT, WORK, BASE, CLASSES, records, label_text
from .curation import STAGE, intersect, area, iou, cluster_exclusions

RELEASE=WORK/'release'
DECISIONS=Path(__file__).parent/'labels/shel_torso.json'
FIVE='saha_ppe_v2'
THREE='saha_baret_3sinif'
NOTICE="""# Ultralytics Construction-PPE, Ultralytics team, November 2026, CC BY 4.0
# https://docs.ultralytics.com/datasets/detect/construction-ppe/
# SHEL5K, Munkhjargal Gochoo, v4, 2022, CC BY 4.0
# https://doi.org/10.17632/9rcv8mm682.4
# https://creativecommons.org/licenses/by/4.0/
# Changes: grouped splits, filtering, mirror border removal, class and coordinate conversion.
"""

def digest(path):
    with path.open('rb') as handle:
        import hashlib
        return hashlib.file_digest(handle,'sha256').hexdigest()

def require(ok,msg):
    if not ok:raise ValueError(msg)

def near_pairs(rows,clean):
    bands=defaultdict(list)
    for r in rows:
        key=r['id']
        p,d,a=clean.get(key,r)['signature']
        near=set()
        for i in range(6):
            code=(i,(p>>(11*i))&2047)
            near.update(bands[code])
            bands[code].append((key,p,d,a))
        for other,q,e,b in near:
            if abs(a-b)<=.065 and (p^q).bit_count()<=5 and (d^e).bit_count()<=8:
                yield other,key

def heads_ok(boxes):
    people=[b[1:] for b in boxes if b[0]==0]
    heads=[b[1:] for b in boxes if b[0] in (1,2)]
    if not people or len(people)!=len(heads):return False
    owners=[]
    for h in heads:
        possible=[]
        for i,p in enumerate(people):
            height=((h[1]+h[3])/2-p[1])/(p[3]-p[1])
            cover=intersect(p,h)/area(h)
            if -.05<=height<=.53 and cover>=.55:
                possible.append((cover-abs(height-.15)*.1,i))
        if not possible: return False
        owners.append(max(possible)[1])
    return len(set(owners))==len(people)

def torso_ok(boxes):
    people=[b[1:] for b in boxes if b[0]==0]
    torsos=[b[1:] for b in boxes if b[0]>=3]
    if not people or len(people)!=len(torsos):return False
    owners=set()
    for b in torsos:
        options=[]
        for i,p in enumerate(people):
            h=((b[1]+b[3])/2-p[1])/(p[3]-p[1])
            cover=intersect(b,p)/area(b)
            ratio=area(b)/area(p)
            if .15<=h<=.82 and cover>=.7 and .055<=ratio<=.88:
                options.append((cover*ratio,i))
        if not options:return False
        owners.add(max(options)[1])
    return len(owners)==len(people)

def source_issues(s):
    boxes=s['boxes']
    if not boxes or not any(b[0]==0 for b in boxes):return 'no_person'
    if not any(b[0] in (1,2) for b in boxes):return 'no_head'
    for i,(c,*b) in enumerate(boxes):
        for k,*p in boxes[:i]:
            if c==k and iou(b,p)>.86:return 'overlap'
            if {c,k}=={1,2} and iou(b,p)>.35:return 'conflict'
    return None

def inventory():
    rows=list(records())
    data={r['id']:r for r in rows}
    checks={r['id']:r for r in map(json.loads,(WORK/'source_check.jsonl').read_text().splitlines())}
    shel={r['id']:r for r in json.loads((STAGE/'shel.json').read_text())}
    curated=json.loads(DECISIONS.read_text())
    require(data.keys()==checks.keys() and len(data)==len(rows),'Source check inconsistent')
    require(set(shel)=={k for k in data if data[k]['source']=='SHEL5K'},'SHEL5K inventory mismatch')
    groups={}
    for r in rows:
        require(groups.setdefault(r['group'],r['split'])==r['split'],'Group split conflict')
    skip=cluster_exclusions(rows)
    near=list(near_pairs(rows,shel))
    for a,b in near:
        # Never move a held-out scene into training or change the pilot split.
        priorities={'test':0,'val':1,'train':2}
        drop=max((a,b),key=lambda k:(data[k]['source']=='SHEL5K',priorities[data[k]['split']],k))
        require(data[drop]['source']!='PPE','Similar copy inside v1')
        skip.add(drop)
    details=[]
    for k,r in data.items():
        info=dict(id=k,source=r['source'],split=r['split'],group=r['group'],
                  input_sha=r['sha'],flags=checks[k]['flags'],five=False,three=False)
        details.append(info)
        if r['source']=='SH17':
            info['reason']='restricted_source'
            continue
        if r['source']=='PPE':
            require(not checks[k]['flags'] and k not in skip,k)
            info.update(five=True,three=True,reason='source_v1')
            continue
        s=shel[k]
        require(s['sha']==r['sha'] and s['split']==r['split'] and
                s['size']==checks[k]['size'],k)
        info['crop']=s['crop']
        if k in skip or r['duplicate']:
            info['reason']='similar'
            continue
        if checks[k]['flags']:
            info['reason']='source_flag'
            continue
        reason=source_issues(s)
        if reason:
            info['reason']=reason
            continue
        if r['split']=='test':
            info['reason']='held_out'
            continue
        info['three']=True
        info['reason']='no_confirmed_vest'
        if k in curated:
            audit=curated[k]
            require(audit['crop']==s['crop'] and audit['sha']==r['sha'] and r['split']=='train',k)
            full=s['boxes']+audit['torso']
            if not heads_ok(full) or not torso_ok(full):
                info['reason']='ambiguous_geometry'
                continue
            info.update(five=True,reason='visual_screening',sheet=audit['sheet'])
    return data,shel,curated,details,near

def put(z,name,payload):
    entry=ZipInfo(name)
    entry.external_attr=0o100644<<16
    if name.endswith(('.txt','.yaml')):entry.compress_type=ZIP_DEFLATED
    z.writestr(entry,payload)

def config(n):
    names=dict(enumerate(CLASSES[:n]))
    changes=('# Additional training-only vest and no_vest boxes: assisted proposals, visual screening and corrections.\n'
             if n==5 else '# Helmet branch only. No vest categories in this archive.\n')
    return NOTICE+changes+yaml.safe_dump(dict(train='images/train',val='images/val',nc=n,names=names),sort_keys=False)

def check_zip(path,n,expected,classes=None):
    classes=CLASSES[:n] if classes is None else classes
    require(len(classes)==n,'Class count')
    stats=defaultdict(Counter)
    hashes=set()
    with ZipFile(path) as z:
        names=z.namelist()
        require(len(set(names))==len(names)==1+2*len(expected),str(path))
        cfg=yaml.safe_load(z.read('data.yaml'))
        require(cfg['names']==dict(enumerate(classes)) and cfg['nc']==n,'Class order')
        for r in expected:
            k=r['id']
            split=r['split']
            content=z.read(f'images/{split}/{k}.jpg')
            with Image.open(BytesIO(content)) as im:
                require(im.format=='JPEG',k)
                im.load()
            image_sha=sha256(content).hexdigest()
            require(image_sha not in hashes and image_sha==r['image_sha'],k)
            hashes.add(image_sha)
            labels=z.read(f'labels/{split}/{k}.txt')
            require(sha256(labels).hexdigest()==r['labels_sha'][str(n)],k)
            lines=labels.decode().splitlines()
            require(len(lines)==len(set(lines)),k)
            if not lines:stats[split]['background']+=1
            stats[split]['images']+=1
            stats[split][r['source']]+=1
            for line in lines:
                c,*v=line.split()
                c=int(c)
                x,y,w,h=map(float,v)
                require(0<=c<n and 0<w<=1 and 0<h<=1 and
                        -1e-8<=x-w/2<x+w/2<=1+1e-8 and -1e-8<=y-h/2<y+h/2<=1+1e-8,k)
                stats[split][classes[c]]+=1
                stats[split]['boxes']+=1
    return {'splits':dict(stats),'sha256':digest(path),'bytes':path.stat().st_size}

def build(stage,refined=False):
    data,shel,curated,details,pairs=inventory()
    revision={}
    if refined:
        from .refine import apply_review
        revision=apply_review(data,shel,curated,details)
    hashes=json.loads((BASE/'manifest.json').read_text())['sha256']
    projects=[(FIVE,'five',5),(THREE,'three',3)]
    with ZipFile(stage/(FIVE+'.zip'),'w') as five, ZipFile(stage/(THREE+'.zip'),'w') as three:
        put(five,'data.yaml',config(5))
        put(three,'data.yaml',config(3))
        for info in details:
            if not info['three']:continue
            k=info['id']
            path=ROOT/data[k]['path']
            split=info['split']
            raw=path.read_bytes()
            require(sha256(raw).hexdigest()==info['input_sha'],k)
            if info['source']=='PPE':
                key=f'labels/{split}/{path.stem}.txt'
                txt=(BASE/key).read_bytes()
                require(sha256(txt).hexdigest()==hashes[key] and
                        info['input_sha']==hashes[str(path.relative_to(BASE))],k)
                basic=b''.join(line for line in txt.splitlines(keepends=True) if int(line.split()[0])<3)
            else:
                with Image.open(BytesIO(raw)) as im:
                    crop=im.crop(info['crop']).convert('RGB')
                    buf=BytesIO()
                    crop.save(buf,format='JPEG',quality=96,subsampling=0)
                    raw=buf.getvalue()
                base=shel[k]['boxes']
                basic=label_text(base).encode()
                if info['five']: txt=label_text(base+curated[k]['torso']).encode()
            info['image_sha']=sha256(raw).hexdigest()
            info['labels_sha']={}
            for z,n in [(three,3),(five,5)]:
                if n==5 and not info['five']:continue
                content=txt if n==5 else basic
                info['labels_sha'][str(n)]=sha256(content).hexdigest()
                put(z,f'images/{split}/{k}.jpg',raw)
                put(z,f'labels/{split}/{k}.txt',content)
    report={'inventory':len(details),'review':revision,'reason':Counter(r['reason'] for r in details),
            'post_crop_pairs':len(pairs),'source_flags':Counter(f for r in details for f in r['flags']),
            'torso_decisions_sha256':digest(DECISIONS),'catalog_sha256':digest(WORK/'catalog.jsonl')}
    (stage/'inventory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in details))
    (stage/'near_pairs.json').write_text(json.dumps(pairs))
    for name,key,n in projects:
        chosen=[r for r in details if r[key]]
        ids={r['id'] for r in chosen}
        require(all(r['split'] in ('train','val') for r in chosen),'Test images leaked')
        require(not any(a in ids and b in ids for a,b in pairs),'Similarity check')
        require(all(r['source']!='SH17' for r in chosen),'Source restriction')
        report[name]=check_zip(stage/(name+'.zip'),n,chosen)
        print(name,report[name],flush=True)
    (stage/'report.json').write_text(json.dumps(report,indent=2))
    print(report['reason'],flush=True)
    return report

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--refined',action='store_true')
    refined=parser.parse_args().refined
    target=WORK/'evren_v2_1' if refined else RELEASE
    if target.exists():raise FileExistsError('This release already exists. Choose a separate release folder.')
    with TemporaryDirectory(dir=WORK) as tmp:
        stage=Path(tmp)/'release'
        stage.mkdir()
        build(stage,refined)
        stage.rename(target)

if __name__=='__main__':
    main()
