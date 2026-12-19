"""V3 dataset contract checks, with no network or model inference."""
import json
import unittest
from zipfile import ZipFile
import yaml
from saha.v3 import align, BASE, CACHE
from saha.v3_release import MAIN,AUX,DEST,configuration,FIVE

class V3Tests(unittest.TestCase):
    def scene(self,*extra):
        return align(dict(id='sample',author=1,sha='abc',raw=[
            ['person',.2,.1,.7,.9],['head',.31,.11,.49,.29],*extra]),dict(normal=[],flipped=[]))

    def test_head_under_helmet(self):
        frame=self.scene(['helmet',.30,.09,.5,.18],['safety-vest',.21,.3,.68,.63])
        self.assertEqual([b[0] for b in frame['boxes']],[0,1,3])

    def test_separate_helmet(self):
        self.assertIsInstance(self.scene(['helmet',.75,.6,.87,.73]),str)

    def test_unconfirmed_torso(self):
        frame=self.scene()
        self.assertEqual(frame['score'],0.)
        self.assertEqual([b[0] for b in frame['boxes']],[0,2,4])

    def test_distinct_classes(self):
        self.assertEqual(yaml.safe_load(configuration(False))['names'][2],'no_helmet')
        self.assertEqual(yaml.safe_load(configuration(True))['names'][2],'vest')

    @unittest.skipUnless((DEST/f'{MAIN}.zip').exists() and (DEST/'ek'/f'{AUX}.zip').exists(),'Requires the local V3 packages')
    def test_outputs(self):
        groups={}
        # The auxiliary package lives in the local folder datasets/v3/ek.
        for mode,name in [('main',MAIN),('aux',AUX)]:
            d=DEST if mode=='main' else DEST/'ek'
            report=json.loads((d/'report.json').read_text())
            observed=json.loads((d/'loader_check.json').read_text())[name]
            rows=[r for r in map(json.loads,(d/'inventory.jsonl').read_text().splitlines()) if r['selected']]
            ids={r['id'] for r in rows}
            self.assertEqual(len(ids),len(rows))
            self.assertEqual(len({r['image_sha'] for r in rows}),len(rows))
            for r in rows:
                self.assertIn(r['split'],['train','val'])
                self.assertEqual(groups.setdefault(r['group'],r['split']),r['split'])
                if mode=='main' and r['split']=='val':
                    self.assertEqual(r['source'],'PPE')
            for a,b,_ in json.loads((CACHE/'scenes.json').read_text()):
                self.assertFalse(a in ids and b in ids)
            for sp in ['train','val']:
                expected=report[name]['splits'][sp]
                self.assertEqual(observed[sp]['counts'],[expected[c] for c in report['class_order']])
                self.assertEqual(observed[sp]['images'],sum(r['split']==sp for r in rows))
        with ZipFile(BASE/f'{FIVE}.zip') as base,ZipFile(DEST/f'{MAIN}.zip') as current:
            for key in base.namelist():
                if key!='data.yaml':
                    self.assertEqual(base.read(key),current.read(key))
