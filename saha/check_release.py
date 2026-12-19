"""Independent import smoke test with Ultralytics, in a temporary workspace."""
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile
import json
import yaml
import numpy as np
from .release import FIVE, THREE, RELEASE, WORK, digest, require

def run(folder=RELEASE,names=(FIVE,THREE)):
    from ultralytics.data.dataset import YOLODataset
    report=json.loads((folder/'report.json').read_text())
    checked={}
    for name in names:
        with TemporaryDirectory(dir=folder.parent) as tmp:
            root=Path(tmp)
            path=folder/(name+'.zip')
            require(digest(path)==report[name]['sha256'],name)
            with ZipFile(path) as z:
                require(all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in z.namelist()),name)
                z.extractall(root)
            config=yaml.safe_load((root/'data.yaml').read_text())
            checked[name]={}
            for sp in ('train','val'):
                ds=YOLODataset(img_path=str(root/config[sp]),data=config,
                               augment=False,cache=False,imgsz=640,task='detect')
                labels=np.concatenate([r['cls'].ravel() for r in ds.labels]).astype(int)
                entry=dict(images=len(ds),boxes=int(len(labels)),counts=np.bincount(labels).tolist())
                expected=report[name]['splits'][sp]
                require((len(ds),len(labels))==(expected['images'],expected['boxes']),str(entry))
                require(entry['counts']==[expected[v] for v in config['names'].values()],sp)
                for i in [0,len(ds)//2,len(ds)-1]:
                    require(ds[i]['img'].shape==(3,640,640),sp)
                checked[name][sp]=entry
                print(sp,entry,flush=True)
    (folder/'loader_check.json').write_text(json.dumps(checked,indent=2))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--refined',action='store_true')
    parser.add_argument('--v3',choices=['main','aux'])
    parser.add_argument('--v4',action='store_true')
    args=parser.parse_args()
    if args.v4:
        from .v4_release import DEST,NAME
        run(DEST,[NAME])
    elif args.v3:
        from .v3_release import DEST,MAIN,AUX
        run(DEST if args.v3=='main' else DEST/'ek',[MAIN if args.v3=='main' else AUX])
    else:
        run(WORK/'evren_v2_1' if args.refined else RELEASE)
