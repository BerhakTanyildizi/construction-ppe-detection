"""Measure a weight file on the 200 local validation images, without touching v1.

Without arguments this reproduces the pilot report in models/local_val.json.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'datasets/ppe_v1'
PILOT = ROOT/'models/yolo26s_best.pt'
FIELDS = ['precision', 'recall', 'map50', 'map50_95']

def stage(tmp, images=None, labels=None):
    """Link validation images and labels (default: the 200 v1 images) into a temporary YOLO layout."""
    folders = {'images': images or SOURCE/'images/val', 'labels': labels or SOURCE/'labels/val'}
    cfg = yaml.safe_load((SOURCE/'data.yaml').read_text())
    cfg['path'] = str(tmp)
    for kind in ('images', 'labels'):
        (tmp/kind/'val').mkdir(parents=True)
        for f in folders[kind].glob('*'):
            (tmp/kind/'val'/f.name).symlink_to(f)
    data = tmp/'data.yaml'
    data.write_text(yaml.safe_dump(cfg))
    return data

def measure(weights, imgsz=640, device='cpu', batch=4, conf=None, iou=None, images=None, labels=None):
    """Return per-class and overall Ultralytics metrics. conf/iou None keep library defaults."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        options = dict(data=str(stage(tmp, images, labels)), imgsz=imgsz, batch=batch, workers=0, plots=False,
                       project=str(tmp), name='audit', device=device)
        if conf is not None:
            options['conf'] = conf
        if iou is not None:
            options['iou'] = iou
        metrics = model.val(**options)
    classes = {model.names[int(c)]: dict(zip(FIELDS, map(float, metrics.box.class_result(i))))
               for i, c in enumerate(metrics.box.ap_class_index)}
    overall = dict(zip(FIELDS, map(float, metrics.box.mean_results())))
    return classes, overall

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='Weight file. Without it the pilot report is regenerated.')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--conf', type=float)
    parser.add_argument('--iou', type=float)
    parser.add_argument('--out', type=Path, help='JSON output. Required together with --weights.')
    args = parser.parse_args()
    if args.weights is None:
        # Legacy pilot report: same weights, settings and file format as before.
        classes, _ = measure(PILOT, 640, 'cpu', 4)
        print(classes)
        (ROOT/'models/local_val.json').write_text(json.dumps(classes, indent=2))
        return
    if args.out is None:
        parser.error('--weights also needs --out. The pilot report models/local_val.json is kept.')
    if args.out.resolve() == (ROOT/'models/local_val.json').resolve():
        parser.error('The pilot report is never overwritten. Choose another --out.')
    classes, overall = measure(args.weights, args.imgsz, args.device, args.batch, args.conf, args.iou)
    report = dict(weights=str(args.weights), imgsz=args.imgsz, device=args.device, batch=args.batch,
                  conf=args.conf, iou=args.iou, overall=overall, classes=classes)
    print(json.dumps(report, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
