"""Rules that turn person votes into 'unknown': small heads and pose contradictions."""
import unittest
from saha.person import people, NOTES

PERSON = {'c': 0, 'box': [.2, .1, .6, .95]}

def pose(hips=1., head=1.):
    k = [[0, 0, 0.]]*17
    k = [list(p) for p in k]
    for i in range(5):
        k[i] = [.4, .15, head]
    k[5], k[6] = [.32, .27, 1.], [.48, .27, 1.]
    k[11], k[12] = [.34, .55, hips], [.46, .55, hips]
    return [dict(box=list(PERSON['box']), kpts=k)]

def one(*items, **options):
    return people([dict(PERSON)]+[dict(c=c, box=b) for c, b in items], **options)[0]

class PersonRules(unittest.TestCase):
    def test_default_unchanged(self):
        p = one((1, [.48, .25, .58, .33]), (3, [.45, .3, .58, .5]))
        self.assertEqual((p['helmet'], p['vest']), ('seen', 'seen'))
        self.assertNotIn('notes', p)

    def test_worn(self):
        p = one((1, [.34, .08, .46, .17]), (3, [.3, .25, .5, .6]), poses=pose())
        self.assertEqual((p['helmet'], p['vest']), ('seen', 'seen'))

    def test_carried_helmet(self):
        p = one((1, [.48, .25, .58, .33]), poses=pose())
        self.assertEqual(p['helmet'], 'unknown')
        self.assertEqual(p['notes']['helmet'], NOTES['carried'])

    def test_vest_not_on_torso(self):
        p = one((3, [.45, .3, .58, .5]), poses=pose())
        self.assertEqual((p['vest'], p['notes']['vest']), ('unknown', NOTES['not_worn']))

    def test_missing_needs_visible_body(self):
        p = one((4, [.3, .25, .5, .6]), (2, [.34, .08, .46, .17]), poses=pose(hips=0., head=0.))
        self.assertEqual((p['helmet'], p['vest']), ('unknown', 'unknown'))
        self.assertEqual(p['notes'], {'helmet': NOTES['no_head'], 'vest': NOTES['no_torso']})
        p = one((4, [.3, .25, .5, .6]), (2, [.34, .08, .46, .17]), poses=pose())
        self.assertEqual((p['helmet'], p['vest']), ('missing', 'missing'))

    def test_small_head(self):
        box = [.395, .1, .405, .11]    # 9.6 x 6.4 px at 960 x 640
        self.assertEqual(one((2, box), scale=(960, 640))['helmet'], 'missing')
        p = one((2, box), scale=(960, 640), min_head=16)
        self.assertEqual((p['helmet'], p['notes']['helmet']), ('unknown', NOTES['small']))
        self.assertEqual(one((2, box), scale=(9600, 6400), min_head=16)['helmet'], 'missing')

    def test_close_up_torso(self):
        # Person cut by the lower edge: the vest sits low in the box but is still worn.
        def status(bottom):
            return people([dict(c=0, box=[.5, .07, 1., bottom]), dict(c=3, box=[.55, .54, .95, 1.])])[0]['vest']
        self.assertEqual(status(1.), 'seen')
        whole = people([dict(c=0, box=[.2, .0, .6, .9]), dict(c=3, box=[.25, .6, .55, .85])])[0]
        self.assertEqual(whole['vest'], 'unknown')
