"""SH17 training candidates for dataset V3. No edits to source or review approvals."""
import json
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image, ImageDraw,ImageFont
from .data import ROOT,WORK,SH,records
from .release import heads_ok,torso_ok,require,digest,near_pairs,source_issues
from .curation import area,intersect,iou,cluster_exclusions,COLORS,STAGE
from .v3_scan import CACHE,THUMB
from .pool import CACHE as PRED,WEIGHTS

BASE=WORK/'evren_v2_1'
REVIEW=Path(__file__).parent/'labels/sh17_v3.json'

def owner(box,people,is_head):
    choices=[]
    for i,p in enumerate(people):
        y=((box[1]+box[3])/2-p[1])/(p[3]-p[1])
        cover=intersect(box,p)/area(box)
        if is_head:
            if -.05<=y<=.53 and cover>=.55:
                choices.append((cover-abs(y-.15)*.1,i))
        elif .15<=y<=.82 and cover>=.7 and .055<=area(box)/area(p)<=.88:
            choices.append((cover*area(box)/area(p),i))
    return max(choices)[1] if choices else None

def align(r, pred):
    by=defaultdict(list)
    for c,*b in r['raw']:by[c].append(b)
    people=by['person']
    if not people or len(people)>8:return 'people'
    heads={}
    for h in by['head']:
        k=owner(h,people,True)
        if k is None or k in heads:return 'ambiguous_head'
        heads[k]=h
    helmets={}
    for b in by['helmet']:
        k=owner(b,people,True)
        if k is None or k in helmets:return 'ambiguous_helmet'
        if k in heads and intersect(b,heads[k])/min(area(b),area(heads[k]))<.36:
            return 'unpaired_helmet'
        helmets[k]=b
    if len(set(heads)|set(helmets))!=len(people):return 'incomplete_head'
    boxes=[[0,*p] for p in people]+[[1,*b] for b in helmets.values()]
    boxes.extend([2,*h] for k,h in heads.items() if k not in helmets)
    if not heads_ok(boxes) or source_issues({'boxes':boxes}):return 'conflict'
    vests={}
    for b in by['safety-vest']:
        k=owner(b,people,False)
        if k is None or k in vests:return 'ambiguous_vest'
        vests[k]=b
    support=defaultdict(list)
    for view in ('normal','flipped'):
        for c,x,y,u,v,s in pred[view]:
            b=[x,y,u,v]
            k=owner(b,people,c in (1,2))
            if c==1 and k not in helmets and s>.32 and not helmets:return 'helmet_disagreement'
            if c==3 and k not in vests and s>.38 and not (vests or helmets):return 'vest_disagreement'
            if c==4 and k is not None:
                support[k].append((s,view,b))
    scores=[]
    for i,p in enumerate(people):
        if i in vests:
            boxes.append([3,*vests[i]])
            continue
        h=heads.get(i,helmets.get(i))
        x,y,u,v=p
        w,t=u-x,v-y
        hh=h[3]-h[1]
        if t<.105 or hh>.46*t or w<.028:return 'limited_view'
        options=sorted(support[i],reverse=True)
        b=None
        if options:
            score,view,b=options[0]
            paired=next(((s,d) for s,f,d in options if f!=view and iou(b,d)>.48),None)
            if paired:
                b=[round((a+c)/2,7) for a,c in zip(b,paired[1])]
                score=(score+paired[0])/2+.35
            if b[3]<h[3]+.12*t or b[1]<h[1]-.03 or intersect(b,h)/area(h)>.65:b=None
        if b is None:
            # Review guides only. No automatic acceptance on absence of a source label.
            center=.72*(x+u)/2+.28*(h[0]+h[2])/2
            top=max(y+.11*t,h[3]-.10*hh)
            bottom=min(v,top+min(.55*t,max(.34*t,2.25*hh)))
            b=[round(a,7) for a in (max(x,center-.405*w),top,min(u,center+.405*w),bottom)]
            score=0.
        boxes.append([4,*b])
        scores.append(score)
    if not torso_ok(boxes):return 'unmatched_torso'
    return dict(id=r['id'],sha=r['sha'],boxes=boxes,score=min(scores,default=2.),
                positive=bool(helmets or vests),vest=bool(vests),author=r['author'],
                tools=bool(by['tools'] or by['gloves'] or by['ear-mufs'] or by['safety-suit']))

def shortlist():
    rows=list(records())
    skip=cluster_exclusions(rows)
    checks={r['id']:r for r in map(json.loads,(WORK/'source_check.jsonl').read_text().splitlines())}
    shel={r['id']:r for r in json.loads((STAGE/'shel.json').read_text())}
    for a,b in near_pairs(rows,shel):
        for k in (a,b):
            if k.startswith('SH17_'):skip.add(k)
    weights=digest(WEIGHTS)
    choices=[]
    excluded={}
    for r in rows:
        if r['source']!='SH17':continue
        k=r['id']
        if r['split']!='train':excluded[k]='protected_'+r['split']
        elif checks[k]['flags']:excluded[k]='flag'
        elif k in skip or r['duplicate']:excluded[k]='similar'
        else:
            pred=json.loads((PRED/(k+'.json')).read_text())
            require((pred['model'],pred['sha'])==(weights,r['sha']),k)
            item=align(r,pred)
            if isinstance(item,str):excluded[k]=item
            else:choices.append(item)
    import re
    for a in choices:
        alt=json.loads((SH/'meta-data'/(a['id'][5:]+'.json')).read_text()).get('alt') or ''
        a['industry']=bool(re.search(r'factory|construction|workshop|machine|wood|worker|build|lumber|carpenter|saw |warehouse|car |metal|mechanic|engineer|industri|paint|electric|technician|weld|truck|repair|brick|architect|manufactur|craft|equipment|steel|pipe|drill|rooftop|factory|ladder|concrete|logistics|tool|timber|hammer|automotive',alt,re.I))
    choices.sort(key=lambda a:(not a['positive'],not a['vest'],a['score']==0,not (a['industry'] or a['tools']),-a['score'],a['id']))
    print(len(choices),Counter((s['positive'],s['tools'],s['score']>0,s['score']>.45) for s in choices))
    print(Counter(excluded.values()))
    (CACHE/'candidates.json').write_text(json.dumps(choices))
    (CACHE/'excluded.json').write_text(json.dumps(excluded))
    return choices

def sheets(items):
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',12)
    for start in range(0,len(items),100):
        board=Image.new('RGB',(1240,1200),'#10161c')
        draw=ImageDraw.Draw(board)
        for idx,r in enumerate(items[start:start+100]):
            with Image.open(THUMB/(r['id']+'.jpg')) as im:
                im.thumbnail((122,103))
                x=idx%10*124
                y=idx//10*120
                board.paste(im,(x,y+16))
                draw.text((x,y),str(idx)+' '+''.join(str(b[0]) for b in r['boxes'] if b[0]),font=font)
                for c,a,b,u,v in r['boxes']:
                    if c:draw.rectangle((x+a*im.width,y+16+b*im.height,x+u*im.width,y+16+v*im.height),outline=COLORS[c])
        board.save(CACHE/f'{start}.jpg',quality=92,subsampling=0)

if __name__=='__main__':
    shortlist()
