"""Single-user, local PPE assistant. No frame storage on the inference API."""
from pathlib import Path
from functools import lru_cache
from io import BytesIO
from threading import Lock
from time import perf_counter
import json
import os
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
from PIL import Image, ImageOps
from .data import (ROOT, BASE, INDEX, REVIEW, WORK, MAP, candidates, records, label_text, valid,
                   export, CLASSES)
from hashlib import sha256
from .person import people

WEB=Path(__file__).parent/'web'
# Known weights only: the SHA-256 is checked before the checkpoint is unpickled.
MODELS={
    'v3':dict(path=ROOT/'models/yolo26s_v3_best.pt',name='YOLO26s V3',imgsz=960,
              sha256='d346c2cbdcbbec3793efee107aeddf0dd5d8c180b036e82703ec6e79d50169de'),
    'v4':dict(path=ROOT/'models/yolo26s_v4_best.pt',name='YOLO26s V4',imgsz=960,
              sha256='c43b131c0e9fbf4f76642419807a3116f84eef2a35b471d2f0db907dfa072fbc'),
    'v1':dict(path=ROOT/'models/yolo26s_best.pt',name='YOLO26s V1 pilot',imgsz=640,
              sha256='ccc93892a47ebad26987cfcab45631389b25468adbb53ee9f5ec52e811f4a5d2'),
}
DEFAULT_MODEL='v4'
# Official Ultralytics YOLO26s-pose (COCO 17 keypoints), github.com/ultralytics/assets v8.4.0.
POSE=dict(path=ROOT/'models/yolo26s-pose.pt',name='YOLO26s-pose',imgsz=640,
          sha256='a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646')
LABELS=CLASSES

def min_head():
    """Head boxes below this many model-input pixels are too small to judge. 0 disables."""
    value=int(os.environ.get('SAHA_MIN_HEAD','8'))
    if not 0<=value<=128:
        raise RuntimeError('SAHA_MIN_HEAD must be between 0 and 128.')
    return value

def verified(path,expected):
    if not path.is_file():
        raise RuntimeError(f'{path.relative_to(ROOT)} not found.')
    with path.open('rb') as handle:
        import hashlib
        digest=hashlib.file_digest(handle,'sha256').hexdigest()
    if digest!=expected:
        raise RuntimeError(f'{path.relative_to(ROOT)} is not the expected weight file (SHA-256 mismatch).')
    return digest
# Three Construction-PPE validation photos (CC BY 4.0), kept in the repository so the app runs without datasets.
EXAMPLES=[ROOT/'examples'/f'example{i}.jpg' for i in (1,2,3)]
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
app.mount('/static',StaticFiles(directory=WEB),name='static')
model_lock=Lock()
review_lock=Lock()

@app.middleware('http')
async def local_only(request:Request,call_next):
    origin=request.headers.get('origin')
    if origin and urlsplit(origin).netloc!=request.headers.get('host'):
        return JSONResponse({'detail':'Local access only.'},403)
    if request.method=='POST' and request.headers.get('x-saha')!='1':
        return JSONResponse({'detail':'Invalid request.'},403)
    response=await call_next(request)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Frame-Options']='DENY'
    return response

@app.get('/')
def home():
    return FileResponse(WEB/'index.html')

@app.get('/example/{i}')
def example(i:int):
    if not 0<=i<len(EXAMPLES):
        raise HTTPException(404)
    return FileResponse(EXAMPLES[i])

@lru_cache(maxsize=1)
def get_model():
    """Load the weights chosen by SAHA_MODEL (v4 default, v3, v1 pilot), SAHA_IMGSZ and SAHA_DEVICE."""
    import torch
    from ultralytics import YOLO
    key=os.environ.get('SAHA_MODEL',DEFAULT_MODEL).strip().lower()
    if key not in MODELS:
        raise RuntimeError(f'SAHA_MODEL={key} is unknown. Options: '+', '.join(MODELS))
    spec=MODELS[key]
    path=spec['path']
    digest=verified(path,spec['sha256'])
    imgsz=int(os.environ.get('SAHA_IMGSZ') or spec['imgsz'])
    if not (320<=imgsz<=1920 and imgsz%32==0):
        raise RuntimeError('SAHA_IMGSZ must be between 320 and 1920 and a multiple of 32.')
    device=(os.environ.get('SAHA_DEVICE') or ('0' if torch.cuda.is_available() else 'cpu')).strip().lower()
    if device!='cpu' and not (device.isdigit() and int(device)<torch.cuda.device_count()):
        raise RuntimeError(f'SAHA_DEVICE={device} is not available. Use cpu or an existing GPU index.')
    m=YOLO(str(path))
    if m.names!=dict(enumerate(LABELS)):
        raise RuntimeError('The five classes in the weights are not in the expected order.')
    label='cpu' if device=='cpu' else f'cuda:{device} · '+torch.cuda.get_device_name(int(device))
    return m,dict(key=key,name=spec['name'],file=str(path.relative_to(ROOT)),sha256=digest,
                  imgsz=imgsz,device=label,_device=device)

def model_info():
    """Public description of the active weights, as shown in the UI and exported JSON."""
    return {k:v for k,v in get_model()[1].items() if not k.startswith('_')}

def detect(image,threshold):
    with model_lock:
        model,info=get_model()
        pred=model.predict(image,conf=threshold,imgsz=info['imgsz'],device=info['_device'],verbose=False)[0]
        return [dict(c=int(c),score=round(score,4),box=[round(t,6) for t in coords])
                for coords,score,c in zip(pred.boxes.xyxyn.tolist(),pred.boxes.conf.tolist(),
                                          pred.boxes.cls.tolist())]

@lru_cache(maxsize=1)
def get_pose():
    """Pose model, loaded on first use on the same device as the detector."""
    from ultralytics import YOLO
    verified(POSE['path'],POSE['sha256'])
    m=YOLO(str(POSE['path']))
    if m.names!={0:'person'} or list(m.model.yaml.get('kpt_shape',[]))!=[17,3]:
        raise RuntimeError('The pose model is not a 17-keypoint COCO person model.')
    return m

def detect_pose(image):
    """Persons with 17 COCO keypoints [x, y, confidence], normalised to the image."""
    with model_lock:
        device=get_model()[1]['_device']
        pred=get_pose().predict(image,conf=.25,imgsz=POSE['imgsz'],device=device,verbose=False)[0]
    W,H=image.size
    points=pred.keypoints.data.tolist() if pred.keypoints is not None else []
    return [dict(box=[round(t,6) for t in b],kpts=[[round(x/W,5),round(y/H,5),round(c,3)] for x,y,c in k])
            for b,k in zip(pred.boxes.xyxyn.tolist(),points)]

def process(data,threshold,pose=False):
    start=perf_counter()
    try:
        with Image.open(BytesIO(data)) as src:
            if src.width*src.height>16_000_000:
                raise HTTPException(413,'Image is too large.')
            image=ImageOps.exif_transpose(src).convert('RGB')
    except (OSError,Image.DecompressionBombError,ValueError,ImportError):
        # ImportError: Ultralytics patches Image.open and looks for pi-heif on unknown formats.
        raise HTTPException(400,'Could not read the image.')
    items=detect(image,threshold)
    info=model_info()
    k=info['imgsz']/max(image.size)  # letterbox scale: normalised box -> model-input pixels
    poses=None
    if pose:
        try:
            poses=detect_pose(image)
        except RuntimeError as exc:
            raise HTTPException(409,'Pose check unavailable: '+str(exc))
    rules=dict(min_head=min_head(),pose=bool(pose))
    if pose:
        rules['pose_model']=dict(name=POSE['name'],file=str(POSE['path'].relative_to(ROOT)),
                                 sha256=POSE['sha256'],imgsz=POSE['imgsz'])
    result=dict(detections=items,people=people(items,(image.width*k,image.height*k),poses,rules['min_head']),
                ms=round(1000*(perf_counter()-start)),model=info,rules=rules)
    if poses is not None:
        result['poses']=poses
    return result

@app.get('/model')
def active_model():
    with model_lock:
        return model_info()

@app.post('/predict')
async def predict(request:Request,threshold:float=Query(.35,ge=.1,le=.95),pose:bool=False):
    data=bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data)>10_000_000:
            raise HTTPException(413,'File exceeds the 10 MB limit.')
    return await run_in_threadpool(process,data,threshold,pose)

@lru_cache(maxsize=1)
def queue():
    if not INDEX.exists():
        raise HTTPException(409,'Build the data catalog first.')
    return list(candidates(records()))

def at(i):
    rows=queue()
    if not 0<=i<len(rows):
        raise HTTPException(404,'Review queue finished.')
    return rows[i]

def decision(r):
    return REVIEW/(r['id']+'.json')

def iou(a,b):
    x,y,u,v=a
    l,t,r,h=b
    intersection=max(0,min(u,r)-max(x,l))*max(0,min(v,h)-max(y,t))
    return intersection/max(1e-9,(u-x)*(v-y)+(r-l)*(h-t)-intersection)

@app.get('/review/{i}/image')
def review_image(i:int):
    r=at(i)
    with Image.open(ROOT/r['path']) as im:
        im.thumbnail((1720,1720))
        buf=BytesIO()
        im.convert('RGB').save(buf,format='JPEG',quality=93)
    return Response(buf.getvalue(),media_type='image/jpeg')

@app.get('/review/{i}')
def review(i:int):
    if i==-1:
        reviewed=set(REVIEW.glob('*.json'))
        i=next((j for j,r in enumerate(queue()) if decision(r) not in reviewed),0)
    r=at(i)
    boxes=[]
    for name,*coords in r['raw']:
        if name in MAP and valid([MAP[name],*coords]) and [MAP[name],*coords] not in boxes:
            boxes.append([MAP[name],*coords])
    n=len(boxes)
    state=None
    if decision(r).exists():
        saved=json.loads(decision(r).read_text())
        if saved['sha']!=r['sha'] or saved['split']!=r['split']:
            raise HTTPException(409,'The catalog has changed. Check the earlier decision.')
        boxes=saved['boxes']
        state=saved['approved']
        n=len(boxes)
    elif r['split']=='train':
        with Image.open(ROOT/r['path']) as im:
            im.thumbnail((1720,1720))
            for d in detect(im.convert('RGB'),.3):
                if valid([d['c'],*d['box']]) and not any(
                    b[0]==d['c'] and iou(b[1:],d['box'])>.4 for b in boxes):
                    boxes.append([d['c'],*d['box']])
    return dict(i=i,total=len(queue()),key=r['id'],source=r['source'],split=r['split'],
                boxes=boxes,original=n,state=state,sha=r['sha'])

@app.post('/review/{i}')
def save(i:int,payload:dict):
    r=at(i)
    boxes=payload.get('boxes')
    approved=payload.get('approved')
    if (payload.get('sha')!=r['sha'] or type(approved) is not bool or
        not isinstance(boxes,list) or len(boxes)>1000):
        raise HTTPException(422,'Invalid decision or image id.')
    try:
        label_text(boxes)
    except (ValueError,TypeError):
        raise HTTPException(422,'Invalid or duplicate box.')
    if approved and not boxes and payload.get('empty') is not True:
        raise HTTPException(422,'Confirm an empty image explicitly.')
    with review_lock:
        REVIEW.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile('w',dir=REVIEW,delete=False) as tmp:
            json.dump(dict(sha=r['sha'],split=r['split'],approved=approved,boxes=boxes),tmp)
        os.replace(tmp.name,decision(r))
    return {'saved':True}

@app.post('/export')
def package():
    with review_lock:
        digest=sha256(INDEX.read_bytes())
        for path in sorted(REVIEW.glob('*.json')):
            rec=json.loads(path.read_text())
            if rec['approved']:
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
        target=WORK/('ppe_v2_'+digest.hexdigest()[:12]+'.zip')
        if not target.exists():
            try:
                export(target,REVIEW)
            except ValueError as exc:
                raise HTTPException(409,str(exc))
        return {'file':str(target.relative_to(ROOT))}

if __name__=='__main__':
    import argparse
    import uvicorn
    parser=argparse.ArgumentParser(description='Saha local app')
    parser.add_argument('--model',choices=sorted(MODELS),help='Default v4. Others: v3 and the v1 pilot. Also settable with SAHA_MODEL.')
    parser.add_argument('--imgsz',type=int,help='Inference size. Default: 960 for V3 and V4, 640 for V1.')
    parser.add_argument('--device',help='GPU index (0) or cpu. Default: 0 if a GPU is available.')
    parser.add_argument('--min-head',type=int,help='Heads smaller than this many pixels make the helmet status Uncertain. Default 8, 0 disables.')
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    for name,value in [('SAHA_MODEL',args.model),('SAHA_IMGSZ',args.imgsz),('SAHA_DEVICE',args.device),
                       ('SAHA_MIN_HEAD',args.min_head)]:
        if value is not None:
            os.environ[name]=str(value)
    with model_lock:
        info=model_info()
    print(f"Model: {info['name']} · {info['file']} · {info['imgsz']} px · {info['device']}",flush=True)
    print(f"Small-head threshold: {min_head()} px · Pose check: "
          +('available in the UI' if POSE['path'].is_file() else 'models/yolo26s-pose.pt missing'),flush=True)
    print(f'Open in your browser: http://127.0.0.1:{args.port}  (Ctrl+C to stop)',flush=True)
    # Live video sends many requests per second; keep them out of the terminal.
    uvicorn.run(app,host='127.0.0.1',port=args.port,access_log=False)
