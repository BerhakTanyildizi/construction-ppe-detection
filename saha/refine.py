"""Generate a visual worklist. Geometry alone never determines a label in a release."""
from .release import inventory, heads_ok, torso_ok, STAGE, intersect, area
from .curation import render
import json

def guides(boxes):
    people=[p[1:] for p in boxes if p[0]==0]
    result=[]
    for c,*head in boxes:
        if c==0:continue
        def match(p):
            dy=((head[1]+head[3])/2-p[1])/(p[3]-p[1])
            if not -.05<=dy<=.53:return -1.
            return intersect(p,head)/area(head)-abs(dy-.15)*.1
        x,y,u,v=max(people,key=match)
        width,height=u-x,v-y
        if height<.15 or width<.042:return []
        center=.65*(x+u)/2+.35*(head[0]+head[2])/2
        left=max(x,center-width*.42)
        right=min(u,center+width*.42)
        top=max(y+.1*height,head[3]-(head[3]-head[1])*.14)
        bottom=min(v,top+min(.53*height,max(.35*height,2.45*(head[3]-head[1]))))
        result.append([4,*[round(q,7) for q in (left,top,right,bottom)]])
    return result

def shortlist():
    _,shel,_,details,_=inventory()
    rows=[]
    for info in details:
        if info['source']!='SHEL5K' or info['split']!='train' or not info['three'] or info['five']:continue
        r=shel[info['id']]
        if not heads_ok(r['boxes']):continue
        bare=sum(b[0]==2 for b in r['boxes'])
        if not bare:continue
        guide=guides(r['boxes'])
        if not guide or not torso_ok(r['boxes']+guide):continue
        rows.append(dict(id=r['id'],sha=r['sha'],crop=r['crop'],boxes=r['boxes']+guide,bare=bare))
    rows.sort(key=lambda r:(-r['bare'],r['id']))
    (STAGE/'bare_guides.json').write_text(json.dumps(rows))
    print(len(rows),sum(r['bare'] for r in rows),flush=True)
    render(rows,STAGE/'bare',cols=6,lines=5,width=232)

if __name__=='__main__':
    shortlist()

def inconsistent_head(raw, sample):
    """Filter ambiguous associations. Never infer a bare head from a full body."""
    from .clean import clip
    expected = {'person_with_helmet': 1, 'person_no_helmet': 2, 'person': 0}
    people = clip([[expected[c], *b] for c, *b in raw if c in expected],
                  sample['crop'], *sample['size'])
    for kind, *head in sample['boxes']:
        if kind not in (1, 2):
            continue
        candidates = []
        for status, *person in people:
            height = ((head[1]+head[3])/2-person[1]) / (person[3]-person[1])
            cover = intersect(person, head) / area(head)
            if -.05 <= height <= .53 and cover >= .55:
                candidates.append((cover-abs(height-.15)*.1, status))
        if candidates and max(candidates)[1] not in (0, kind):
            return True
    return False


def apply_review(data, shel, curated, details):
    """Replay the second visual pass by immutable image ID instead of list position."""
    from collections import Counter
    from .release import DECISIONS, require, digest
    supplement=DECISIONS.with_name('supplement.json')
    scenes=DECISIONS.with_name('same_scene.json')
    updates=json.loads(supplement.read_text())
    pairs=json.loads(scenes.read_text())
    byid={x['id']:x for x in details}
    for k,record in updates['added'].items():
        s=shel[k]
        row=byid[k]
        require(row['three'] and not row['five'] and row['split']=='train' and
                s['sha']==record['sha'] and s['crop']==record['crop'],k)
        require(heads_ok(s['boxes']) and torso_ok(s['boxes']+record['torso']),k)
        curated[k]=record
        row.update(five=True,reason='guided_visual_screening',sheet=record['sheet'])
    for k in updates['remove_five']:
        byid[k].update(five=False,reason='second_pass_excluded')
    for k in updates['remove_three']:
        byid[k].update(five=False,three=False,reason='second_pass_excluded')
    for k in updates['unclear_torso']:
        require(k in updates['added'], k)
        byid[k].update(five=False, reason='unclear_torso')
    for k in updates['unclear_head']:
        require(k in updates['added'], k)
        byid[k].update(five=False, three=False, reason='unclear_head')
    for a,b in pairs:
        for x,y in [(a,b),(b,a)]:
            if byid[x]['split']=='train' and byid[y]['split']!='train':
                byid[x].update(five=False,three=False,reason='same_scene_holdout')
    for k, row in byid.items():
        if row['three'] and k in shel and inconsistent_head(data[k]['raw'], shel[k]):
            row.update(five=False, three=False, reason='head_status_mismatch')
    # Greedy independent set for same-split duplicates. Prefer complete five-class rows.
    for a,b in pairs:
        x,y=byid[a],byid[b]
        if not (x['three'] and y['three'] and x['split']==y['split']):continue
        if x['source']==y['source']=='PPE':continue
        drop=min((x,y),key=lambda z:(z['five'],z['id']))
        drop.update(five=False,three=False,reason='same_scene_repeat')
    for a,b in pairs:
        for x,y in [(a,b),(b,a)]:
            if byid[x]['three'] and byid[x]['split']=='train':
                require(byid[y]['split']=='train',x)
    for r in details:
        require(not r['five'] or r['three'],r['id'])
    return dict(supplement_sha256=digest(supplement),same_scene_sha256=digest(scenes),
                scene_links=len(pairs),removed_from_train=dict(Counter(
                r['source'] for r in details if r['reason']=='same_scene_holdout')))
