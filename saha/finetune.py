"""Controlled local fine-tune from V3 weights, to compare datasets with everything else fixed.

Model training normally runs on EVREN. Local GPU training needs the user's explicit approval for
each run, given here with --approved.

  ./run.sh -m saha.finetune --approved --data datasets/v4/baret_ve_yelek_tespiti_v4_5sinif.zip --name ab_v4
  ./run.sh -m saha.finetune --approved --data datasets/v3/baret_ve_yelek_tespiti_v3_5sinif.zip --name ab_v3

Each run extracts its ZIP into models/experiments/<name>/data, trains with the V3 recipe
(960 px, no mosaic, scale 0.2, seed 42) and keeps best.pt. The app never loads these weights.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import yaml

from .app import MODELS, verified
from .release import require
from .validate import ROOT

EXPERIMENTS = ROOT/'models/experiments'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fraction', type=float, default=1.0, help='Fraction of the training data to use (for trials)')
    parser.add_argument('--approved', action='store_true', help='The project owner explicitly approved this local run')
    args = parser.parse_args()
    if not args.approved:
        parser.error('Training runs on EVREN. Local GPU training starts only with explicit approval, via --approved.')
    run = EXPERIMENTS/args.name
    require(not (run/'train').exists(), f'{run} zaten var')
    data = run/'data'
    if not (data/'data.yaml').exists():
        with ZipFile(args.data) as z:
            require(all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in z.namelist()), 'zip path')
            z.extractall(data)
    cfg = yaml.safe_load((data/'data.yaml').read_text())
    cfg['path'] = str(data.resolve())
    (data/'local.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    from copy import deepcopy
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    verified(MODELS['v3']['path'], MODELS['v3']['sha256'])
    # V3 was trained with Ultralytics 8.3.0, whose yolo26s head (reg_max 16) differs from the local
    # 8.4 definition. Rebuilding from the YAML would re-initialise ~200 tensors, so train the
    # checkpoint's own network instead.
    ckpt = torch.load(MODELS['v3']['path'], map_location='cpu', weights_only=False)
    source = (ckpt.get('ema') or ckpt['model']).float()

    class FromCheckpoint(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            net = deepcopy(source)
            for p in net.parameters():
                p.requires_grad_(True)
            return net

    model = YOLO(str(MODELS['v3']['path']))
    model.train(trainer=FromCheckpoint, fraction=args.fraction,
                data=str(data/'local.yaml'), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, device=0, seed=42, deterministic=True, mosaic=0.0, scale=0.2,
                close_mosaic=0, fliplr=0.5, optimizer='auto', patience=100, plots=False, amp=True,
                project=str(run), name='train', exist_ok=False, cache=False, val=True)
    (run/'source.json').write_text(json.dumps(dict(data=str(args.data), epochs=args.epochs, batch=args.batch,
                                                   imgsz=args.imgsz, start='models/yolo26s_v3_best.pt'), indent=2))

if __name__ == '__main__':
    main()
