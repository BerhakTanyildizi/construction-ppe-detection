"""Versioned non-commercial V3 export. Never changes the product release."""
import argparse
from collections import Counter
from hashlib import sha256
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import yaml
from .data import CLASSES, ROOT, WORK, SH, records, label_text
from .release import digest,require,check_zip,put,config,FIVE,THREE,heads_ok,torso_ok
from .v3 import CACHE,BASE,REVIEW
from .v3_images import JPEG

DEST=WORK.parent/'v3'
MAIN='baret_ve_yelek_tespiti_v3_5sinif'
AUX='kisi_baret_yelek_v3_3sinif'
NOTICE="""# SH17: Hafiz Mughees Ahmad and Afshin Rahimi (2024), Pexels photos
# https://doi.org/10.1016/j.jnlssr.2024.09.002
# https://github.com/ahmadmughees/SH17dataset
# SH17 changes: filtered, resized, grouped by photographer, remapped labels.
# SH17 adaptation: CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/
# Educational noncommercial use. Retain all source credits.
"""

def configuration(aux):
    if aux:
        return NOTICE+"""# Ultralytics Construction-PPE, Nov 2026, CC BY 4.0
# https://docs.ultralytics.com/datasets/detect/construction-ppe/
# https://creativecommons.org/licenses/by/4.0/
# Source object labels only, selected and reindexed.
"""+yaml.safe_dump(dict(train='images/train',val='images/val',nc=3,
                        names={0:'person',1:'helmet',2:'vest'}),sort_keys=False)
    return (NOTICE+'# SH17 no_helmet and no_vest: derived, visually screened at thumbnail size, training only.\n'
            +'# Additional SHEL5K training-only no_vest torso guides screened at thumbnail size.\n'+config(5))

def prepare(aux):
    items={r['id']:r for r in records()}
    src={r['id']:r for r in map(json.loads,(BASE/'inventory.jsonl').read_text().splitlines())}
    require(items.keys()==src.keys(),'catalog changed')
    reports=json.loads((BASE/'report.json').read_text())
    require(digest(WORK/'catalog.jsonl')==reports['catalog_sha256'],'catalog hash')
    require(digest(BASE/(FIVE+'.zip'))==reports[FIVE]['sha256'],'base zip')
    candidates={r['id']:r for r in json.loads((CACHE/'candidates.json').read_text())}
    excluded=json.loads((CACHE/'excluded.json').read_text())
    review={} if aux else json.loads(REVIEW.read_text())
    if not aux:
        require(review['sha']==digest(CACHE/'candidates.json'),'review source changed')
        require(review['shel_sha']==digest(CACHE/'shel_options.json'),'SHEL review source changed')
        require(digest(BASE/(THREE+'.zip'))==reports[THREE]['sha256'],'base helmet zip')
        candidates.update({r['id']:r for r in json.loads((CACHE/'shel_options.json').read_text())})
    additional=set(review.get('shel_accepted',[]))
    accepted=set(review.get('accepted',[]))
    require(accepted<=candidates.keys(),'review id')
    decisions={}
    for k,r in items.items():
        old=src[k]
        if r['source']!='SH17':
            if k in additional:
                s=candidates[k]
                require(old['three'] and not old['five'] and old['reason']=='no_confirmed_vest'
                        and r['source']=='SHEL5K' and r['split']=='train' and r['sha']==s['sha']
                        and s['crop']==old['crop'] and heads_ok(s['boxes']) and torso_ok(s['boxes']),k)
                decisions[k]='shel_guided_torso'
            if old['five'] and (not aux or r['source']=='PPE'):
                decisions[k]='v2.1_'+old['reason']
            continue
        if old['flags'] or r['duplicate'] or r['split']=='test' or excluded.get(k)=='similar':continue
        if aux:
            if any(c in ('person','helmet','safety-vest') for c,*_ in r['raw']):
                decisions[k]='sh17_source'
        elif k in accepted:
            s=candidates[k]
            require(r['split']=='train' and s['sha']==r['sha'],k)
            decisions[k]='sh17_'+('source_vest' if s['score']==2 else 'guided_torso' if s['score']==0 else 'assisted_torso')
    removed={}
    for a,b,score in json.loads((CACHE/'scenes.json').read_text()):
        x,y=items[a],items[b]
        if x['split']!=y['split']:
            for r in (x,y):
                if r['source']=='SH17' and r['split']=='train':
                    removed[r['id']]='protected_scene'
                elif r['source']=='SH17' and r['split']=='val':
                    removed[r['id']]='protected_scene'
        elif a in decisions and b in decisions and a not in removed and b not in removed:
            drop=max((a,b),key=lambda k:(items[k]['source']=='SH17',-len(items[k]['raw']),k))
            require(items[drop]['source']=='SH17',drop)
            removed[drop]='repeated_scene'
    for k in removed:decisions.pop(k,None)
    for a,b,_ in json.loads((CACHE/'scenes.json').read_text()):
        require(not (a in decisions and b in decisions),(a,b))
    return items,src,candidates,excluded,decisions,removed

def build(stage,aux):
    name=AUX if aux else MAIN
    items,src,candidates,excluded,decisions,removed=prepare(aux)
    images=dict(map(json.loads,(CACHE/'jpeg.jsonl').read_text().splitlines()))
    groups={}
    inventory=[]
    summary=Counter()
    with ZipFile(BASE/(FIVE+'.zip')) as base,ZipFile(BASE/(THREE+'.zip')) as helmet,ZipFile(stage/(name+'.zip'),'w') as z:
        put(z,'data.yaml',configuration(aux))
        for k,r in items.items():
            sp=r['split']
            require(groups.setdefault(r['group'],sp)==sp,k)
            reason=decisions.get(k)
            row=dict(id=k,source=r['source'],group=r['group'],split=sp,selected=bool(reason),input_sha=r['sha'])
            inventory.append(row)
            if not reason:
                row['reason']=removed.get(k) or (('skip_or_holdout' if aux else excluded.get(k,'screened_out_or_not_reviewed'))
                               if r['source']=='SH17' else 'outside_base')
                continue
            row['reason']=reason
            summary[reason]+=1
            require(sp in ('train','val') and not src[k]['flags'],k)
            img=f'images/{sp}/{k}.jpg'
            lab=f'labels/{sp}/{k}.txt'
            if r['source']=='SH17':
                image=(JPEG/(k+'.jpg')).read_bytes()
                require(images[k]==dict(sha=r['sha'],jpeg=sha256(image).hexdigest()),k)
                meta=json.loads((SH/'meta-data'/(k[5:]+'.json')).read_text())
                row.update(photographer=meta['photographer'],url=meta['url'])
                if aux:
                    ids={'person':0,'helmet':1,'safety-vest':2}
                    boxes=[[ids[c],*b] for c,*b in r['raw'] if c in ids]
                else:
                    boxes=candidates[k]['boxes']
                labels=label_text(boxes).encode()
            elif reason=='shel_guided_torso':
                image=helmet.read(img)
                boxes=candidates[k]['boxes']
                require(helmet.read(lab)==label_text([b for b in boxes if b[0]<3]).encode(),k)
                labels=label_text(boxes).encode()
            else:
                image=base.read(img)
                labels=base.read(lab)
                if aux:
                    labels=b''.join((b'2'+line[1:] if line.startswith(b'3 ') else line)
                                    for line in labels.splitlines(keepends=True) if line[:1] in (b'0',b'1',b'3'))
            put(z,img,image)
            put(z,lab,labels)
            row['image_sha']=sha256(image).hexdigest()
            row['labels_sha']={str(3 if aux else 5):sha256(labels).hexdigest()}
    (stage/'inventory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in inventory))
    classes=['person','helmet','vest'] if aux else CLASSES
    print(summary,flush=True)
    result=check_zip(stage/(name+'.zip'),len(classes),[r for r in inventory if r['selected']],classes=classes)
    report={name:result,'sources':summary,'class_order':classes,'base_sha256':digest(BASE/(FIVE+'.zip')),
            'scene_hash':digest(CACHE/'scenes.json'),'review_hash':None if aux else digest(REVIEW)}
    (stage/'report.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--aux', action='store_true')
    args=parser.parse_args()
    dest=DEST/'ek' if args.aux else DEST
    dest.parent.mkdir(exist_ok=True)
    require(not dest.exists() or (not args.aux and dest.is_dir() and
            all(p.name=='ek' for p in dest.iterdir())),dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage=dest.parent/tmp/'stage'
        stage.mkdir()
        build(stage,args.aux)
        if dest.exists():
            for file in stage.iterdir():
                require(not (dest/file.name).exists(),file.name)
                file.rename(dest/file.name)
        else:
            stage.rename(dest)
