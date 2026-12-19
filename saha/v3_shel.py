"""Additional SHEL review with cropped coordinates and per-person torso guides."""
from .v3 import *
from .refine import guides
from .curation import render

def options():
    db={r['id']:r for r in json.loads((STAGE/'shel.json').read_text())}
    samples=[]
    for r in map(json.loads,(BASE/'inventory.jsonl').read_text().splitlines()):
        if not(r['source']=='SHEL5K' and r['split']=='train' and r['reason']=='no_confirmed_vest'):continue
        s=db[r['id']]
        if not heads_ok(s['boxes']) or any(c==2 for c,*b in s['boxes']):continue
        t=guides(s['boxes'])
        if t and torso_ok(s['boxes']+t):
            samples.append({**s,'boxes':s['boxes']+t})
    return sorted(samples,key=lambda x:(len(x['boxes']),x['id']))

if __name__=='__main__':
    samples=options()
    print(len(samples),Counter(len(r['boxes']) for r in samples),flush=True)
    (CACHE/'shel_options.json').write_text(json.dumps(samples))
    render(samples,CACHE/'shel',cols=10,lines=10,width=108)
