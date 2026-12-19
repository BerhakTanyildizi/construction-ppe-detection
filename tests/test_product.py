import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
from fastapi.testclient import TestClient
from saha import app as web
from saha.data import records, candidates, label_text, export, WORK, INDEX, BASE
import unittest

# A fresh clone has the V4 weights and the code, but no datasets and no older weights.
HAS_DATA=INDEX.exists() and (BASE/'manifest.json').exists()
HAS_OLD=all(web.MODELS[k]['path'].is_file() for k in ('v1','v3'))

def det(c,b=(0,0,1,1)):
    return {'c':c,'box':b}

@contextmanager
def model_env(**values):
    """Run with only the given SAHA_* model settings, then restore the default model cache."""
    keys={'SAHA_MODEL','SAHA_IMGSZ','SAHA_DEVICE'}
    clean={k:v for k,v in os.environ.items() if k not in keys}
    clean.update(values)
    web.get_model.cache_clear()
    try:
        with patch.dict(os.environ,clean,clear=True):
            yield
    finally:
        web.get_model.cache_clear()

class Product(TestCase):
    def test_uncertain(self):
        head=(.35,.02,.6,.15)
        for items in ([det(0)],[det(0),det(1,(.2,.55,.4,.72))],
                      [det(0),det(1,head),det(2,head)],
                      [det(0),det(0),det(1,head)]):
            for p in web.people(items):
                self.assertEqual((p['helmet'],p['vest']),('unknown','unknown'))

    def test_two_people(self):
        a,b=web.people([det(0,(0,0,.5,1)),det(0,(.5,0,1,1)),det(2,(.1,.03,.3,.2)),det(3,(.6,.3,.9,.6))])
        self.assertEqual((a['helmet'],a['vest']),('missing','unknown'))
        self.assertEqual((b['helmet'],b['vest']),('unknown','seen'))

    @unittest.skipUnless(HAS_DATA,'Requires the local datasets')
    def test_groups(self):
        groups={}
        ids={}
        for r in records():
            self.assertEqual(groups.setdefault(r['group'],r['split']),r['split'])
            ids[r['id']]=r['group']
        for a,b in json.loads((WORK/'similar.json').read_text()):
            self.assertEqual(ids[a],ids[b])
        self.assertTrue(all(r['split']!='test' for r in candidates(records())))

    def test_model(self):
        with model_env(), TestClient(web.app) as client:
            post=lambda x: client.post('/predict',headers={'X-Saha':'1'},content=x)
            self.assertEqual(post(b'abc').status_code,400)
            self.assertEqual(client.post('/predict').status_code,403)
            data=post(client.get('/example/0').content).json()
            self.assertGreater(len(data['people']),0)
            # V4 is the default and the response names the weights that produced it.
            info=client.get('/model').json()
            self.assertEqual((info['key'],info['imgsz'],info['file']),('v4',960,'models/yolo26s_v4_best.pt'))
            self.assertEqual(info['sha256'],web.MODELS['v4']['sha256'])
            self.assertEqual(data['model'],info)
            self.assertEqual(data['rules'],{'min_head':8,'pose':False})
            self.assertNotIn('poses',data)
            if web.POSE['path'].is_file():
                posed=client.post('/predict?pose=true',headers={'X-Saha':'1'},content=client.get('/example/0').content).json()
                self.assertTrue(posed['rules']['pose'])
                self.assertEqual(posed['rules']['pose_model']['sha256'],web.POSE['sha256'])
                self.assertGreater(len(posed['poses']),0)
                self.assertTrue(all(len(p['kpts'])==17 for p in posed['poses']))

    def test_model_choice(self):
        for bad in [dict(SAHA_MODEL='v2'),dict(SAHA_IMGSZ='1000'),dict(SAHA_DEVICE='7')]:
            with model_env(**bad), self.assertRaises(RuntimeError):
                web.get_model()
        with model_env(), patch.dict(web.MODELS['v4'],sha256='0'*64), self.assertRaises(RuntimeError):
            web.get_model()
        with model_env(SAHA_IMGSZ='640',SAHA_DEVICE='cpu'):
            info=web.model_info()
            self.assertEqual((info['key'],info['imgsz'],info['device']),('v4',640,'cpu'))

    @unittest.skipUnless(HAS_OLD,'Requires the V1 and V3 weights')
    def test_older_models(self):
        with model_env(SAHA_MODEL='v1'), TestClient(web.app) as client:
            data=client.post('/predict',headers={'X-Saha':'1'},content=client.get('/example/0').content).json()
            self.assertEqual((data['model']['key'],data['model']['imgsz']),('v1',640))
            self.assertEqual(data['model']['sha256'],web.MODELS['v1']['sha256'])
        with model_env(SAHA_MODEL='v3',SAHA_DEVICE='cpu'):
            info=web.model_info()
            self.assertEqual((info['key'],info['imgsz'],info['file']),('v3',960,'models/yolo26s_v3_best.pt'))
        with model_env(SAHA_MODEL='v3',SAHA_IMGSZ='640',SAHA_DEVICE='cpu'):
            info=web.model_info()
            self.assertEqual((info['key'],info['imgsz'],info['device']),('v3',640,'cpu'))

    @unittest.skipUnless(HAS_DATA,'Requires the local datasets')
    def test_export(self):
        for b in ([0,0,0,0,1],[7,0,0,1,1],[1,-.1,.1,.5,.6]):
            with self.assertRaises(ValueError):
                label_text([b])
        with model_env(), tempfile.TemporaryDirectory() as tmp, patch.object(web,'REVIEW',Path(tmp)), TestClient(web.app) as client:
            target=Path(tmp)/'demo.zip'
            with self.assertRaises(ValueError):
                export(target,Path(tmp))
            q=web.queue()
            i=next(j for j,r in enumerate(q) if r['split']=='train')
            r=q[i]
            # Review proposals now come from the active default weights; they stay valid boxes.
            shown=client.get(f'/review/{i}').json()
            self.assertEqual((shown['key'],shown['state']),(r['id'],None))
            self.assertTrue(all(web.valid(b) for b in shown['boxes']))
            def send(boxes):
                return client.post(f'/review/{i}',headers={'X-Saha':'1'},json=dict(boxes=boxes,approved=True,sha=r['sha']))
            self.assertEqual(send([]).status_code,422)
            self.assertTrue(send([[0,.1,.1,.9,.9]]).is_success)
            self.assertEqual(export(target,Path(tmp)),{'train':801,'val':200})
            with ZipFile(target) as z:
                self.assertEqual(len(z.namelist()),2003)
                name='labels/train/'+r['id']+'.txt'
                self.assertTrue(z.read(name).startswith(b'0 0.500'))
            with self.assertRaises(FileExistsError):
                export(target,Path(tmp))
