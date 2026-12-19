"""Build visual QA sheets and traceable draft labels. Never use predictions as validation labels."""
import json
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
from .data import ROOT, WORK, records
from .pool import CACHE, WEIGHTS, sha256

STAGE=WORK/'curation'
MAPPING={'person_no_helmet':0,'person_with_helmet':0,'person':0,'helmet':1,'head':2}
COLORS=['#4af7ff','#bbff00','#ff5461','#24ff94','#ffac25']

def area(b):
    return (b[2]-b[0])*(b[3]-b[1])

def intersect(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def iou(a,b):
    common=intersect(a,b)
    return common/max(1e-9,area(a)+area(b)-common)

def source_boxes(r):
    return [[MAPPING[c],*box] for c,*box in r['raw'] if c in MAPPING]

def cluster_exclusions(rows):
    # Do not use photographer groups for removal. Collapse only direct near-duplicate components.
    ids={r['id']:r for r in rows}
    graph={}
    for a,b in json.loads((WORK/'similar.json').read_text()):
        graph.setdefault(a,set()).add(b)
        graph.setdefault(b,set()).add(a)
    skip=set()
    seen=set()
    for start in graph:
        if start in seen: continue
        todo=[start]
        group=set()
        while todo:
            a=todo.pop()
            if a in group:continue
            group.add(a)
            todo.extend(graph[a])
        seen.update(group)
        # prefer existing PPE or the member with more labeled objects
        keep=min(group,key=lambda k:(ids[k]['source']!='PPE',-len(ids[k]['raw']),k))
        skip.update(group-{keep})
    return skip

def draft(r,pred):
    boxes=source_boxes(r)
    persons=[a[1:] for a in boxes if a[0]==0]
    if not persons or len(persons)>6: return
    detected=[]
    for key in ('normal','flipped'):
        for c,x,y,u,v,score in pred[key]:
            if c not in (3,4): continue
            b=[x,y,u,v]
            owners=[]
            for j,p in enumerate(persons):
                relheight=((y+v)/2-p[1])/(p[3]-p[1])
                cover=intersect(b,p)/area(b)
                if cover>.65 and .15<relheight<.85:
                    owners.append((cover*area(b)/area(p),j))
            if owners:
                detected.append((max(owners)[1],key,c,b,score))
    confidence=[]
    for j in range(len(persons)):
        per=[a for a in detected if a[0]==j]
        if not per:return
        _,key,c,b,s=max(per,key=lambda a:a[-1])
        match=[a for a in per if a[1]!=key and a[2]==c and iou(a[3],b)>.45]
        if match:
            *_,b2,s2=max(match,key=lambda a:a[-1])
            b=[round((x+y)*.5,7) for x,y in zip(b,b2)]
            confidence.append(round((s+s2)/2,4))
        else:confidence.append(-s)
        boxes.append([c,*b])
    return dict(id=r['id'],boxes=boxes,score=confidence,sha=r['sha'])

def render(rows,folder,cols=8,lines=6,width=170):
    folder.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',13)
    by_id={r['id']:r for r in records()}
    for start in range(0,len(rows),cols*lines):
        tile_h=128 if folder.name=='clean' else width
        canvas=Image.new('RGB',(cols*width,lines*(tile_h+18)),'#10151c')
        draw=ImageDraw.Draw(canvas)
        for i,s in enumerate(rows[start:start+cols*lines]):
            r=by_id[s['id']]
            with Image.open(ROOT/r['path']) as im:
                if 'crop' in s: im=im.crop(s['crop'])
                im.thumbnail((width-2,tile_h-2))
                dx=i%cols*width
                dy=i//cols*(tile_h+18)
                canvas.paste(im,(dx,dy+18))
                for c,x,y,u,v in s['boxes']:
                    draw.rectangle((dx+x*im.width,dy+18+y*im.height,dx+u*im.width,dy+18+v*im.height),outline=COLORS[c],width=1)
                draw.text((dx+1,dy),str(i+start)+'   '+' '.join(str(a[0]) for a in s['boxes'] if a[0]>2),font=font,fill='white')
        canvas.save(folder/f'{start:04}.jpg',quality=92,subsampling=0)

def prepare():
    rows=list(records())
    skip=cluster_exclusions(rows)
    options=[]
    model_hash=sha256(WEIGHTS.read_bytes()).hexdigest()
    for r in rows:
        if r['source']!='SHEL5K' or r['split']!='train' or r['id'] in skip:continue
        p=json.loads((CACHE/(r['id']+'.json')).read_text())
        assert p['sha']==r['sha'] and p['model']==model_hash
        result=draft(r,p)
        if result: options.append(result)
    options.sort(key=lambda a:(min(a['score'])<0,-abs(min(a['score'])),a['id']))
    STAGE.mkdir(exist_ok=True)
    (STAGE/'drafts.json').write_text(json.dumps(options))
    print(len(options),Counter(min(r['score'])>0 for r in options),flush=True)
    render(options,STAGE/'sheets')

if __name__=='__main__':
    prepare()
