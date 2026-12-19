"""Clip SHEL5K boxes and remove mirrored padding before any training export."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from PIL import Image
from .data import ROOT, WORK, records, image_signature
from .borders import region
from .curation import source_boxes, STAGE, cluster_exclusions, iou, intersect, area

def clip(boxes,crop,w,h):
    a,b,u,v=crop
    output=[]
    for c,x,y,r,t in boxes:
        original=[x*w,y*h,r*w,t*h]
        inside=intersect(original,crop)
        # Remove copies with centers in the padding and tiny fragments.
        if inside/area(original)<.45:continue
        x,y=max(0,x*w-a),max(0,y*h-b)
        r,t=min(u-a,r*w-a),min(v-b,t*h-b)
        if min(r-x,t-y)<1.5:continue
        new=[c,round(x/(u-a),7),round(y/(v-b),7),round(r/(u-a),7),round(t/(v-b),7)]
        if any(p[0]==c and iou(new[1:],p[1:])>.965 for p in output):continue
        output.append(new)
    return output

def base_row(args):
    r,edges=args
    with Image.open(ROOT/r['path']) as im:
        w,h=im.size
        crop=region(edges,w,h)
        boxes=clip(source_boxes(r),crop,w,h)
        signature=image_signature(im.crop(crop))
    return dict(id=r['id'],sha=r['sha'],split=r['split'],size=[w,h],
                crop=crop,boxes=boxes,signature=signature)

def clean():
    rows=list(records())
    edges=json.loads((WORK/'borders.json').read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:
        processed=list(pool.map(base_row,((r,edges[r['id']]) for r in rows if r['source']=='SHEL5K'),chunksize=20))
    (STAGE/'shel.json').write_text(json.dumps(processed))
    print(len(processed),Counter((r['crop'][0]>0,r['crop'][1]>0) for r in processed))
    sheets()
    
def sheets():
    from .curation import render
    processed={r['id']:r for r in json.loads((STAGE/'shel.json').read_text())}
    drafts=json.loads((STAGE/'drafts.json').read_text())
    options=[]
    for i,d in enumerate(drafts):
        r=processed[d['id']]
        boxes=clip(d['boxes'],r['crop'],*r['size'])
        ctr=Counter(b[0] for b in boxes)
        if not(ctr[0]==ctr[3]+ctr[4]>0 and ctr[1]+ctr[2]>=ctr[0]):continue
        if any(iou(b[1:],p[1:])>.75 for j,b in enumerate(boxes) for p in boxes[:j] if b[0]==p[0]):continue
        options.append(dict(id=r['id'],boxes=boxes,crop=r['crop'],score=d['score'],sha=d['sha']))
    (STAGE/'choices.json').write_text(json.dumps(options))
    print(len(options),flush=True)
    render(options,STAGE/'clean',cols=8,lines=8,width=161)
if __name__=='__main__':
    clean()
