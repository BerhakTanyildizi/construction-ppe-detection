"""V4 training candidates from SH17 train photos not used in V3. No change to V3 or source labels.

Labels per photo:
- person, helmet, vest: SH17 source boxes.
- no_helmet: SH17 head boxes not covered by a helmet (same pairing rules as V3, saha.v3.owner).
- no_vest: torso box from YOLO26s-pose shoulders and hips. The box rule was fitted to the
  Construction-PPE train no_vest boxes (mean IoU 0.73, 90 % >= 0.5).
A photo is used only when every labelled person has a head label and a vest or visible torso.
V3 (weights pinned in saha.app) is run on every candidate; boxes where V3 disagrees with the
derived labels are flagged for visual checking, never relabelled automatically.

  ./run.sh -m saha.v4 scan      # predictions cache (GPU, a few minutes)
  ./run.sh -m saha.v4 label     # candidates.json and disagreement counts
"""
import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256

from .data import WORK, records
from .release import heads_ok, torso_ok, source_issues, require, digest
from .curation import area, intersect, iou
from .v3 import owner, CACHE as V3_CACHE, BASE
from .v3_images import JPEG

V3DIR = WORK.parent/'v3'
OUT = WORK/'v4'
PRED = OUT/'predictions.jsonl'
TORSO = (.40, .20, .10)        # side margin x shoulder/hip width, top and bottom x torso height
VISIBLE = .5
AGREE = .5                     # V3 confidence that counts as a disagreement

def eligible():
    """SH17 train photos outside V3, not flagged, not near-duplicate, with at least one person."""
    excluded = json.loads((V3_CACHE/'excluded.json').read_text())
    used = {r['id'] for r in map(json.loads, (V3DIR/'inventory.jsonl').read_text().splitlines()) if r['selected']}
    jpeg = dict(map(json.loads, (V3_CACHE/'jpeg.jsonl').read_text().splitlines()))
    rows = []
    for r in records():
        k = r['id']
        if (r['source'] != 'SH17' or r['split'] != 'train' or r['duplicate'] or k in used
                or excluded.get(k) in ('flag', 'similar') or k not in jpeg):
            continue
        if any(c == 'person' for c, *_ in r['raw']):
            require(jpeg[k]['sha'] == r['sha'], k)
            rows.append(r)
    return rows, jpeg

def scan():
    """Run V3 (960 px) and YOLO26s-pose (640 px) on the cached JPEGs. Resumable."""
    from PIL import Image
    from ultralytics import YOLO
    from .app import MODELS, POSE, verified
    verified(MODELS['v3']['path'], MODELS['v3']['sha256'])
    verified(POSE['path'], POSE['sha256'])
    det, pose = YOLO(str(MODELS['v3']['path'])), YOLO(str(POSE['path']))
    rows, jpeg = eligible()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if PRED.exists():
        done = {json.loads(l)['id'] for l in PRED.read_text().splitlines()}
    with PRED.open('a') as out:
        for i, r in enumerate(rows):
            k = r['id']
            if k in done:
                continue
            payload = (JPEG/(k+'.jpg')).read_bytes()
            require(sha256(payload).hexdigest() == jpeg[k]['jpeg'], k)
            with Image.open(JPEG/(k+'.jpg')) as im:
                im = im.convert('RGB')
                W, H = im.size
                p = det.predict(im, imgsz=960, conf=.25, device='0', verbose=False)[0]
                q = pose.predict(im, imgsz=640, conf=.25, device='0', verbose=False)[0]
            out.write(json.dumps(dict(
                id=k, sha=r['sha'], size=[W, H],
                det=[[int(c), round(s, 4), *[round(t, 6) for t in b]] for b, s, c in
                     zip(p.boxes.xyxyn.tolist(), p.boxes.conf.tolist(), p.boxes.cls.tolist())],
                pose=[dict(box=[round(t, 6) for t in b], kpts=[[round(x/W, 5), round(y/H, 5), round(c, 3)] for x, y, c in kp])
                      for b, kp in zip(q.boxes.xyxyn.tolist(), q.keypoints.data.tolist())]),
                separators=(',', ':'))+'\n')
            if i % 250 == 0:
                out.flush()
                print(i, len(rows), flush=True)
    print('done', len(rows), flush=True)

def torso(k, person):
    """Torso box from keypoints (normalised), clipped to the person box. None if not visible."""
    sh = [k[i] for i in (5, 6) if k[i][2] >= VISIBLE]
    hp = [k[i] for i in (11, 12) if k[i][2] >= VISIBLE]
    if len(sh) < 2 or not hp:
        return None
    xs = [p[0] for p in sh+hp]
    x0, x1 = min(xs), max(xs)
    top, bottom = min(p[1] for p in sh), max(p[1] for p in hp)
    w, t = x1-x0, bottom-top
    if t <= 0 or w <= 0:
        return None
    a, b, c = TORSO
    box = [max(person[0], x0-a*w), max(person[1], top-b*t), min(person[2], x1+a*w), min(person[3], bottom+c*t)]
    if box[2]-box[0] <= 0 or box[3]-box[1] <= 0:
        return None
    return [round(v, 7) for v in box]

def label(r, pred):
    """Five-class boxes and disagreement flags, or a rejection reason."""
    by = defaultdict(list)
    for c, *b in r['raw']:
        by[c].append(b)
    people = by['person']
    if not people or len(people) > 8:
        return 'people'
    if min(p[3]-p[1] for p in people) < .1:
        return 'small_person'
    heads, helmets, vests = {}, {}, {}
    for h in by['head']:
        k = owner(h, people, True)
        if k is None or k in heads:
            return 'ambiguous_head'
        heads[k] = h
    for b in by['helmet']:
        k = owner(b, people, True)
        if k is None or k in helmets:
            return 'ambiguous_helmet'
        if k in heads and intersect(b, heads[k])/min(area(b), area(heads[k])) < .36:
            return 'unpaired_helmet'
        helmets[k] = b
    if len(set(heads) | set(helmets)) != len(people):
        return 'incomplete_head'
    for b in by['safety-vest']:
        k = owner(b, people, False)
        if k is None or k in vests:
            return 'ambiguous_vest'
        vests[k] = b
    poses = pred['pose']
    pairs = sorted(((iou(p, q['box']), i, j) for i, p in enumerate(people) for j, q in enumerate(poses)), reverse=True)
    matched, used = {}, set()
    for o, i, j in pairs:
        if o < .5:
            break
        if i not in matched and j not in used:
            matched[i] = poses[j]['kpts']
            used.add(j)
    boxes = [[0, *p] for p in people]+[[1, *b] for b in helmets.values()]
    boxes += [[2, *h] for k, h in heads.items() if k not in helmets]
    for i, p in enumerate(people):
        if i in vests:
            boxes.append([3, *vests[i]])
            continue
        t = torso(matched[i], p) if i in matched else None
        if t is None:
            return 'no_torso'
        boxes.append([4, *t])
    if not heads_ok(boxes) or not torso_ok(boxes) or source_issues({'boxes': boxes}):
        return 'conflict'
    flags = Counter()
    for c, s, *b in pred['det']:
        if s < AGREE:
            continue
        if c == 0:
            if max((iou(b, p) for p in people), default=0) < .3 and b[3]-b[1] >= .1:
                flags['v3_extra_person'] += 1
            continue
        same = [x for x in boxes if x[0] in ((1, 2) if c in (1, 2) else (3, 4))]
        best = max(same, key=lambda x: iou(b, x[1:]), default=None)
        if best is None or iou(b, best[1:]) < .3:
            continue
        if best[0] != c:
            flags[{1: 'v3_helmet_on_bare', 2: 'v3_bare_on_helmet', 3: 'v3_vest_on_novest', 4: 'v3_novest_on_vest'}[c]] += 1
    return dict(id=r['id'], sha=r['sha'], boxes=boxes, flags=dict(flags),
                counts=dict(Counter(b[0] for b in boxes)), author=r['author'])

def build_candidates():
    rows, _ = eligible()
    preds = {}
    for line in PRED.read_text().splitlines():
        p = json.loads(line)
        preds[p['id']] = p
    reasons, items = Counter(), []
    for r in rows:
        p = preds.get(r['id'])
        require(p is not None and p['sha'] == r['sha'], r['id'])
        item = label(r, p)
        if isinstance(item, str):
            reasons[item] += 1
        else:
            items.append(item)
    (OUT/'candidates.json').write_text(json.dumps(items))
    print('uygun', len(rows), 'aday', len(items), 'elenen', reasons.most_common(), flush=True)
    print('flagged', Counter(f for i in items for f in i['flags']), 'unflagged', sum(not i['flags'] for i in items))
    print('boxes', Counter(c for i in items for c in i['counts'] for _ in range(i['counts'][c])))
    return items

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['scan', 'label'])
    args = parser.parse_args()
    scan() if args.step == 'scan' else build_candidates()
