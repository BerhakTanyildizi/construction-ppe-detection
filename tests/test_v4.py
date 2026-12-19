"""V4 label derivation: pose torso boxes, head pairing, V3 disagreement flags."""
import json
import unittest
from saha.v4 import torso, label, TORSO, OUT
from saha.v4_release import DEST, NAME

def kpts(shoulders=1., hips=1.):
    k = [[0., 0., 0.] for _ in range(17)]
    k[5], k[6] = [.30, .30, shoulders], [.50, .30, shoulders]
    k[11], k[12] = [.32, .60, hips], [.48, .60, hips]
    return k

PERSON = [.2, .1, .6, .95]

class V4Labels(unittest.TestCase):
    def test_torso_box(self):
        a, b, c = TORSO
        box = torso(kpts(), PERSON)
        self.assertAlmostEqual(box[0], .30-a*.2)
        self.assertAlmostEqual(box[1], .30-b*.3)
        self.assertAlmostEqual(box[3], .60+c*.3)
        self.assertIsNone(torso(kpts(hips=.2), PERSON))
        self.assertIsNone(torso(kpts(shoulders=.2), PERSON))
        # clipped to the person box
        self.assertGreaterEqual(torso(kpts(), [.25, .1, .55, .95])[0], .25)

    def record(self, *extra):
        return dict(id='SH17_x', sha='s', author=1,
                    raw=[['person', *PERSON], ['head', .33, .12, .47, .27], *extra])

    def test_bare_head_and_torso(self):
        r = label(self.record(), dict(det=[], pose=[dict(box=list(PERSON), kpts=kpts())]))
        self.assertEqual(sorted(b[0] for b in r['boxes']), [0, 2, 4])
        self.assertEqual(r['flags'], {})

    def test_helmet_and_vest_from_source(self):
        r = label(self.record(['helmet', .32, .10, .48, .2], ['safety-vest', .26, .3, .54, .66]),
                  dict(det=[], pose=[]))
        self.assertEqual(sorted(b[0] for b in r['boxes']), [0, 1, 3])

    def test_rejections_and_flags(self):
        self.assertEqual(label(self.record(), dict(det=[], pose=[])), 'no_torso')
        no_head = dict(id='SH17_y', sha='s', author=1, raw=[['person', *PERSON]])
        self.assertEqual(label(no_head, dict(det=[], pose=[])), 'incomplete_head')
        pred = dict(det=[[1, .8, .33, .12, .47, .27], [0, .9, .7, .1, .9, .9]],
                    pose=[dict(box=list(PERSON), kpts=kpts())])
        r = label(self.record(), pred)
        self.assertEqual(r['flags'], {'v3_helmet_on_bare': 1, 'v3_extra_person': 1})

    @unittest.skipUnless((DEST/'inventory.jsonl').exists(), 'V4 package not built')
    def test_package(self):
        report = json.loads((DEST/'report.json').read_text())
        loader = json.loads((DEST/'loader_check.json').read_text())[NAME]
        rows = [json.loads(l) for l in (DEST/'inventory.jsonl').read_text().splitlines()]
        self.assertEqual(len({r['id'] for r in rows}), len(rows))
        self.assertTrue(all(r['source'] == 'PPE' for r in rows if r['split'] == 'val'))
        for sp in ('train', 'val'):
            expected = report[NAME]['splits'][sp]
            self.assertEqual(loader[sp]['counts'], [expected[c] for c in report['class_order']])
        v3 = {json.loads(l)['id'] for l in (DEST.parent/'v3/inventory.jsonl').read_text().splitlines()
              if json.loads(l)['selected']}
        self.assertTrue(v3 <= {r['id'] for r in rows})
