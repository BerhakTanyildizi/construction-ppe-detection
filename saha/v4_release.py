"""V4 five-class package: the V3 main package byte for byte, plus selected SH17 train photos.

Selection of saha.v4 candidates:
- industrial or work context (Pexels description, or tool / glove / ear-muff / suit labels),
  or a helmet / vest in the photo; general portraits and office photos are left out;
- no V3 disagreement on vests or persons; helmet disagreements only after the visual check
  in saha/labels/v4_review.json, minus the photos dropped there;
- no similar scene in another split, no repeated scene in training (V3 scene list).
Never writes into datasets/v3.

  ./run.sh -m saha.v4_release           # datasets/v4/
  ./run.sh -m saha.check_release --v4   # Ultralytics loader check
"""
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .data import CLASSES, SH, WORK, records, label_text
from .release import digest, require, check_zip, put
from .v3 import CACHE
from .v3_images import JPEG
from .v3_release import DEST as V3, MAIN as V3_NAME, configuration
from .v4 import OUT as CANDIDATES

DEST = WORK.parent/'v4'
NAME = 'baret_ve_yelek_tespiti_v4_5sinif'
REVIEW = Path(__file__).parent/'labels/v4_review.json'
BLOCKING = {'v3_vest_on_novest', 'v3_novest_on_vest', 'v3_bare_on_helmet', 'v3_extra_person'}
CONTEXT = re.compile(r'factory|construction|workshop|machine|wood|worker|build|lumber|carpenter|saw |warehouse|car |'
                     r'metal|mechanic|engineer|industri|paint|electric|technician|weld|truck|repair|brick|architect|'
                     r'manufactur|craft|equipment|steel|pipe|drill|rooftop|ladder|concrete|logistics|tool|timber|'
                     r'hammer|automotive|site|plant|labor|farm|field', re.I)
WORK_LABELS = {'tools', 'gloves', 'ear-mufs', 'safety-suit', 'face-guard'}

def select():
    items = {r['id']: r for r in records()}
    candidates = json.loads((CANDIDATES/'candidates.json').read_text())
    review = json.loads(REVIEW.read_text())
    require(review['candidates_sha256'] == digest(CANDIDATES/'candidates.json'), 'candidates changed after review')
    v3 = [r for r in map(json.loads, (V3/'inventory.jsonl').read_text().splitlines()) if r['selected']]
    v3_ids = {r['id'] for r in v3}
    chosen, reasons = {}, Counter()
    for c in candidates:
        k = c['id']
        r = items[k]
        require(r['source'] == 'SH17' and r['split'] == 'train' and r['sha'] == c['sha'] and k not in v3_ids, k)
        flags = set(c['flags'])
        if flags & BLOCKING:
            reasons['v3_disagreement'] += 1
            continue
        if 'v3_helmet_on_bare' in flags:
            require(k in review['checked'], k)
            if k in review['dropped']:
                reasons['review_'+review['dropped'][k]] += 1
                continue
        alt = json.loads((SH/'meta-data'/(k[5:]+'.json')).read_text()).get('alt') or ''
        positive = any(b[0] in (1, 3) for b in c['boxes'])
        work = any(o[0] in WORK_LABELS for o in r['raw'])
        if not (positive or work or CONTEXT.search(alt)):
            reasons['general_context'] += 1
            continue
        chosen[k] = ('sh17_v4_hard_head' if 'v3_helmet_on_bare' in flags else
                     'sh17_v4_positive' if positive else 'sh17_v4_work')
    split = {k: r['split'] for k, r in items.items()}
    for a, b, _ in json.loads((CACHE/'scenes.json').read_text()):
        for x, y in ((a, b), (b, a)):
            if x not in chosen:
                continue
            if split[y] != 'train':
                chosen.pop(x)
                reasons['protected_scene'] += 1
            elif y in v3_ids or (y in chosen and x > y):
                chosen.pop(x)
                reasons['repeated_scene'] += 1
    for a, b, _ in json.loads((CACHE/'scenes.json').read_text()):
        require(not ((a in chosen or a in v3_ids) and (b in chosen or b in v3_ids) and (a in chosen or b in chosen)), (a, b))
    return items, {c['id']: c for c in candidates}, v3, chosen, reasons

def build(stage):
    items, candidates, v3, chosen, reasons = select()
    jpeg = dict(map(json.loads, (CACHE/'jpeg.jsonl').read_text().splitlines()))
    v3_report = json.loads((V3/'report.json').read_text())
    require(digest(V3/(V3_NAME+'.zip')) == v3_report[V3_NAME]['sha256'], 'V3 zip changed')
    rows = []
    with ZipFile(V3/(V3_NAME+'.zip')) as base, ZipFile(stage/(NAME+'.zip'), 'w') as z:
        put(z, 'data.yaml', configuration(False).replace(
            '# Educational noncommercial use.',
            '# V4: V3 plus SH17 work photos; no_vest from YOLO26s-pose torso, no_helmet from source heads.\n'
            '# Educational noncommercial use.'))
        for r in v3:
            for kind, ext in (('images', 'jpg'), ('labels', 'txt')):
                key = f"{kind}/{r['split']}/{r['id']}.{ext}"
                put(z, key, base.read(key))
            rows.append(dict(r))
        for k in sorted(chosen):
            r = items[k]
            image = (JPEG/(k+'.jpg')).read_bytes()
            require(jpeg[k] == dict(sha=r['sha'], jpeg=sha256(image).hexdigest()), k)
            labels = label_text(candidates[k]['boxes']).encode()
            meta = json.loads((SH/'meta-data'/(k[5:]+'.json')).read_text())
            put(z, f'images/train/{k}.jpg', image)
            put(z, f'labels/train/{k}.txt', labels)
            rows.append(dict(id=k, source='SH17', group=r['group'], split='train', selected=True, input_sha=r['sha'],
                             reason=chosen[k], image_sha=sha256(image).hexdigest(),
                             labels_sha={'5': sha256(labels).hexdigest()},
                             photographer=meta['photographer'], url=meta['url']))
    groups = {}
    for r in rows:
        require(groups.setdefault(r['group'], r['split']) == r['split'], r['id'])
    (stage/'inventory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result = check_zip(stage/(NAME+'.zip'), 5, rows, classes=CLASSES)
    report = {NAME: result, 'sources': Counter(r['reason'] for r in rows), 'excluded': reasons,
              'class_order': list(CLASSES), 'v3_sha256': v3_report[V3_NAME]['sha256'],
              'candidates_sha256': digest(CANDIDATES/'candidates.json'), 'review_sha256': digest(REVIEW),
              'scene_hash': digest(CACHE/'scenes.json')}
    (stage/'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1), flush=True)

if __name__ == '__main__':
    require(not DEST.exists(), f'{DEST} already exists. Choose another folder for a new release.')
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        stage = Path(tmp)/'stage'
        stage.mkdir()
        build(stage)
        stage.rename(DEST)
