"""Compare the V1 pilot and V3 weights on the same 200 validation images and settings.

Three views on the same frames:
1. Ultralytics metrics (mAP@50, mAP@50-95, precision, recall), library defaults conf=0.001, iou=0.7.
2. Operating point of the app: fixed confidence (0.35), one-to-one matching at IoU >= 0.5,
   with the class each missed or false box was confused with.
3. Person status: saha.app.people() on labels and on predictions, compared per labelled person.
No training, no change to the pilot report in models/local_val.json.
"""
import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .data import CLASSES
from .validate import ROOT, SOURCE, measure

OUT = ROOT/'models/eval'
WEIGHTS = {'v1': ROOT/'models/yolo26s_best.pt', 'v3': ROOT/'models/yolo26s_v3_best.pt'}
MATCH_IOU = .5
STATES = ['seen', 'missing', 'unknown']

def iou(a, b):
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    inter = w*h
    return inter/max(1e-12, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

SETS = {
    'ppe': dict(images=SOURCE/'images/val', labels=SOURCE/'labels/val', classes=5,
                text='Construction-PPE, `datasets/ppe_v1/images/val`'),
    'shel': dict(images=ROOT/'models/eval/shel_val/images', labels=ROOT/'models/eval/shel_val/labels', classes=3,
                 text='SHEL5K validation, never used for training in any package; labelled for person, helmet and no_helmet only'),
}

def ground_truth(images=SOURCE/'images/val', labels=SOURCE/'labels/val'):
    frames = {}
    for path in sorted(images.glob('*.jpg')):
        boxes = []
        for line in (labels/(path.stem+'.txt')).read_text().splitlines():
            c, x, y, w, h = map(float, line.split())
            boxes.append(dict(c=int(c), box=[x-w/2, y-h/2, x+w/2, y+h/2]))
        frames[path] = boxes
    return frames

def predict(weights, frames, imgsz, conf, device):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    out, times = {}, []
    for i, path in enumerate(frames):
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert('RGB')
        start = perf_counter()
        pred = model.predict(image, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        if i >= 3:  # skip warm-up frames in the latency figure
            times.append(1000*(perf_counter()-start))
        out[path] = [dict(c=int(c), score=float(s), box=b) for b, s, c in
                     zip(pred.boxes.xyxyn.tolist(), pred.boxes.conf.tolist(), pred.boxes.cls.tolist())]
    times.sort()
    return out, dict(median_ms=round(times[len(times)//2], 1), p90_ms=round(times[int(len(times)*.9)], 1))

def match(gt, pred):
    """Greedy same-class matching by score. Returns matched pred indices and gt indices."""
    used_gt, tp_pred = set(), set()
    for j in sorted(range(len(pred)), key=lambda j: -pred[j]['score']):
        best, best_iou = None, MATCH_IOU
        for i, g in enumerate(gt):
            if i in used_gt or g['c'] != pred[j]['c']:
                continue
            o = iou(g['box'], pred[j]['box'])
            if o >= best_iou:
                best, best_iou = i, o
        if best is not None:
            used_gt.add(best)
            tp_pred.add(j)
    return tp_pred, used_gt

def operating(frames, preds):
    """Per-class TP/FP/FN at the app threshold, with confusions for missed and false boxes."""
    tp, fp, fn = Counter(), Counter(), Counter()
    missed_as = defaultdict(Counter)   # gt class -> predicted class at same place, or 'none'
    false_on = defaultdict(Counter)    # predicted class -> gt class at same place, or 'background'
    errors = []
    for path, gt in frames.items():
        pred = preds[path]
        tp_pred, used_gt = match(gt, pred)
        for i, g in enumerate(gt):
            if i in used_gt:
                tp[g['c']] += 1
                continue
            fn[g['c']] += 1
            other = max(((iou(g['box'], p['box']), p['c']) for p in pred if p['c'] != g['c']), default=(0, None))
            kind = CLASSES[other[1]] if other[0] >= MATCH_IOU else 'none'
            missed_as[CLASSES[g['c']]][kind] += 1
            errors.append(dict(kind='missed', path=path, c=g['c'], box=g['box'], other=kind))
        for j, p in enumerate(pred):
            if j in tp_pred:
                continue
            fp[p['c']] += 1
            other = max(((iou(g['box'], p['box']), g['c']) for g in gt if g['c'] != p['c']), default=(0, None))
            kind = CLASSES[other[1]] if other[0] >= MATCH_IOU else 'background'
            false_on[CLASSES[p['c']]][kind] += 1
            errors.append(dict(kind='false', path=path, c=p['c'], box=p['box'], other=kind, score=p['score']))
    classes = {}
    for c, name in enumerate(CLASSES):
        p = tp[c]/max(1, tp[c]+fp[c])
        r = tp[c]/max(1, tp[c]+fn[c])
        classes[name] = dict(tp=tp[c], fp=fp[c], fn=fn[c], precision=round(p, 4), recall=round(r, 4),
                             f1=round(2*p*r/max(1e-9, p+r), 4),
                             missed_as=dict(missed_as[name]), false_on=dict(false_on[name]))
    return classes, errors

def person_status(frames, preds):
    """Compare saha.app.people() on labels with the same rule on predictions, per labelled person."""
    from .app import people
    table = {part: Counter() for part in ('helmet', 'vest')}
    for path, gt in frames.items():
        truth = people([dict(d) for d in gt])
        found = people([dict(d) for d in preds[path]])
        pairs = sorted(((iou(a['box'], b['box']), i, j) for i, a in enumerate(truth)
                        for j, b in enumerate(found)), reverse=True)
        owner, taken = {}, set()
        for o, i, j in pairs:
            if o < MATCH_IOU:
                break
            if i not in owner and j not in taken:
                owner[i] = j
                taken.add(j)
        for i, t in enumerate(truth):
            for part in table:
                got = found[owner[i]][part] if i in owner else 'no_person'
                table[part][f"{t[part]}->{got}"] += 1
    result = {}
    for part, counts in table.items():
        total = lambda state: sum(v for k, v in counts.items() if k.startswith(state+'->'))
        result[part] = dict(
            matrix=dict(sorted(counts.items())),
            missing_caught=round(counts['missing->missing']/max(1, total('missing')), 4),
            missing_called_seen=counts['missing->seen'],
            seen_called_missing=counts['seen->missing'],
            labelled=dict((s, total(s)) for s in STATES))
    return result

def sheet(errors, name, title, limit=30, tile=170):
    """Contact sheet of error crops: labelled box green, predicted box red."""
    if not errors:
        return None
    errors = sorted(errors, key=lambda e: (e['path'].name, e['box']))[:limit]
    cols = 6
    rows = (len(errors)+cols-1)//cols
    canvas = Image.new('RGB', (cols*tile, rows*(tile+16)+22), '#10151c')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 12)
    except OSError:
        font = ImageFont.load_default()
    draw.text((4, 4), title, font=font, fill='white')
    for k, e in enumerate(errors):
        with Image.open(e['path']) as src:
            im = ImageOps.exif_transpose(src).convert('RGB')
        W, H = im.size
        x, y, u, v = e['box'][0]*W, e['box'][1]*H, e['box'][2]*W, e['box'][3]*H
        side = max(u-x, v-y)*2.2+20
        cx, cy = (x+u)/2, (y+v)/2
        crop = [int(max(0, cx-side/2)), int(max(0, cy-side/2)), int(min(W, cx+side/2)), int(min(H, cy+side/2))]
        piece = im.crop(crop)
        d = ImageDraw.Draw(piece)
        d.rectangle((x-crop[0], y-crop[1], u-crop[0], v-crop[1]),
                    outline='#5dff8a' if e['kind'] == 'missed' else '#ff4d4d', width=max(2, int(side/90)))
        piece.thumbnail((tile-4, tile-4))
        ox, oy = k % cols*tile, 22+k//cols*(tile+16)
        canvas.paste(piece, (ox+2, oy+16))
        label = e['other'] if e['kind'] == 'missed' else f"{e['other']} {e.get('score', 0):.2f}"
        draw.text((ox+2, oy+1), label[:24], font=font, fill='#ffd166')
    OUT.joinpath('errors').mkdir(parents=True, exist_ok=True)
    path = OUT/'errors'/f'{name}.jpg'
    canvas.save(path, quality=90)
    return str(path.relative_to(ROOT))

def markdown(report):
    s = report['settings']
    lines = ['# '+' vs '.join(dict.fromkeys(r['model'].upper() for r in report['runs']))+' comparison', '',
             f"The same {s['images']} validation images ({s.get('set_text', 'Construction-PPE')}). "
             f"Device `{s['device']}`, batch {s['batch']}. mAP with Ultralytics defaults "
             f"(conf {s['map_conf']}, IoU {s['map_iou']}). Operating point: confidence {s['app_conf']}, "
             f"matching IoU ≥ {MATCH_IOU}. This set comes from a single source and is no substitute for an independent field test.", '']
    lines += ['## Overall (Ultralytics)', '', '| Model | imgsz | mAP@50 | mAP@50–95 | Precision | Recall | Latency (median) |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for run in report['runs']:
        o = run['ultralytics']['overall']
        lines.append(f"| {run['model'].upper()} | {run['imgsz']} | {o['map50']:.3f} | {o['map50_95']:.3f} | "
                     f"{o['precision']:.3f} | {o['recall']:.3f} | {run['latency']['median_ms']} ms |")
    lines += ['', '## Per class (Ultralytics)', '',
              '| Class | ' + ' | '.join(f"{r['model'].upper()}@{r['imgsz']} P / R / mAP50" for r in report['runs']) + ' |',
              '|---|' + '---:|'*len(report['runs'])]
    for name in CLASSES:
        cells = []
        for run in report['runs']:
            c = run['ultralytics']['classes'].get(name)
            cells.append(f"{c['precision']:.3f} / {c['recall']:.3f} / {c['map50']:.3f}" if c else '—')
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    lines += ['', f"## At the app threshold (conf {s['app_conf']})", '',
              '| Class | ' + ' | '.join(f"{r['model'].upper()}@{r['imgsz']} P / R" for r in report['runs']) + ' |',
              '|---|' + '---:|'*len(report['runs'])]
    for name in CLASSES[:s.get('classes', 5)]:
        lines.append(f'| {name} | ' + ' | '.join(
            f"{r['operating'][name]['precision']:.3f} / {r['operating'][name]['recall']:.3f}" for r in report['runs']) + ' |')
    lines += ['', '### no_helmet and no_vest errors', '']
    for run in report['runs']:
        op = run['operating']
        lines.append(f"**{run['model'].upper()}@{run['imgsz']}**")
        for name in ('no_helmet', 'no_vest')[:1 if s.get('classes', 5) < 5 else 2]:
            lines.append(f"- {name}: {op[name]['fn']} missed (predicted there instead: {op[name]['missed_as']}), "
                         f"{op[name]['fp']} false (label at that place: {op[name]['false_on']})")
        lines.append('')
    lines += ['## Per-person status (`people()`)', '',
              'The same rule is applied to the labels and to the predictions, then compared per labelled person.', '',
              '| Model | Helmet: missing caught | Missing → seen | Seen → missing | Vest: missing caught | Missing → seen | Seen → missing |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for run in report['runs']:
        h, v = run['people']['helmet'], run['people']['vest']
        lines.append(f"| {run['model'].upper()}@{run['imgsz']} | {h['missing_caught']:.1%} ({h['labelled']['missing']}) | "
                     f"{h['missing_called_seen']} | {h['seen_called_missing']} | {v['missing_caught']:.1%} ({v['labelled']['missing']}) | "
                     f"{v['missing_called_seen']} | {v['seen_called_missing']} |")
    lines += ['', 'Error samples: ' + ', '.join(f"[{Path(p).stem}]({Path(p).relative_to('models/eval')})"
                                                  for run in report['runs'] for p in run['sheets'].values() if p), '']
    return '\n'.join(lines)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imgsz', type=int, nargs='+', default=[640, 960])
    parser.add_argument('--device', default=None, help='Default: 0 if a GPU is available, else cpu')
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--conf', type=float, default=.35, help='Default confidence threshold of the app')
    parser.add_argument('--weights', nargs='+', metavar='NAME=PATH', help='Default: v1 and v3')
    parser.add_argument('--set', choices=sorted(SETS), default='ppe', help='Validation set')
    parser.add_argument('--out', default='v1_v3_comparison', help='Report name under models/eval')
    args = parser.parse_args()
    import torch
    device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
    weights_map = dict(WEIGHTS) if not args.weights else {
        k: (ROOT/v if not Path(v).is_absolute() else Path(v)) for k, v in (w.split('=', 1) for w in args.weights)}
    data = SETS[args.set]
    frames = ground_truth(data['images'], data['labels'])
    runs = []
    for imgsz in args.imgsz:
        for key, weights in weights_map.items():
            print(f'== {key} @ {imgsz} · {args.set}', flush=True)
            classes, overall = measure(weights, imgsz, device, args.batch, images=data['images'], labels=data['labels'])
            preds, latency = predict(weights, frames, imgsz, args.conf, device)
            if data['classes'] < 5:  # the set has no vest labels: ignore vest predictions
                preds = {p: [d for d in v if d['c'] < data['classes']] for p, v in preds.items()}
            op, errors = operating(frames, preds)
            stem = f'{args.out}_{key}_{imgsz}' if args.out != 'v1_v3_comparison' else f'{key}_{imgsz}'
            kinds = [('missed', 2, 'missed_no_helmet', 'missed no_helmet (green = label, above: prediction at that place)'),
                     ('missed', 4, 'missed_no_vest', 'missed no_vest (green = label, above: prediction at that place)'),
                     ('false', 2, 'false_no_helmet', 'false no_helmet (red = prediction, above: label at that place)'),
                     ('false', 4, 'false_no_vest', 'false no_vest (red = prediction, above: label at that place)')]
            sheets = {f'{kind}_{CLASSES[c]}': sheet([e for e in errors if e['kind'] == kind and e['c'] == c],
                                                    stem+'_'+suffix, f'{stem}: {title}')
                      for kind, c, suffix, title in kinds if c < data['classes']}
            runs.append(dict(model=key, weights=str(weights.relative_to(ROOT)),
                             sha256=sha256(weights.read_bytes()).hexdigest(), imgsz=imgsz,
                             ultralytics=dict(overall=overall, classes=classes), operating=op,
                             people=person_status(frames, preds), latency=latency, sheets=sheets))
            print(json.dumps({k: runs[-1][k] for k in ('model', 'imgsz', 'latency')}),
                  {n: (round(v['precision'], 3), round(v['recall'], 3)) for n, v in op.items()}, flush=True)
    report = dict(settings=dict(images=len(frames), set=args.set, set_text=data['text'], classes=data['classes'],
                                device=device, batch=args.batch, map_conf=0.001, map_iou=0.7,
                                app_conf=args.conf, match_iou=MATCH_IOU,
                                note='Ultralytics val: rect batches, fp32. Latency: model.predict on PIL frames, warm-up excluded.'),
                  runs=runs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/f'{args.out}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (OUT/f'{args.out}.md').write_text(markdown(report))
    print('Saved:', OUT/f'{args.out}.md')

if __name__ == '__main__':
    main()
