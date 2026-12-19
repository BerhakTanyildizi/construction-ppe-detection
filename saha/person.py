"""Per-person helmet and vest status from detections, with optional size and pose checks.

Without options this is the original conservative geometric association: an equipment or
missing-equipment box votes for the single person whose head or torso band contains it.
Optional checks can only turn a vote into 'unknown', never create new positive or negative evidence:

- min_head: helmet / no_helmet boxes whose shorter side is below this many pixels at model
  input resolution are too small to judge.
- poses: COCO keypoints per person (YOLO pose). A helmet away from the head points may be
  carried; a vest that does not cover the torso centre may not be worn; a missing-equipment
  box needs the head or torso points to be visible.
"""
HEAD_POINTS = range(0, 5)        # nose, eyes, ears
TORSO_POINTS = (5, 6, 11, 12)    # shoulders, hips
VISIBLE = .5
NOTES = {
    'small': 'Head too small',
    'carried': 'Helmet not on the head, may be carried',
    'no_head': 'Head not visible',
    'not_worn': 'Vest does not cover the torso',
    'no_torso': 'Torso not visible',
    'conflict': 'Conflicting or shared box',
}

def iou(a, b):
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    inter = w*h
    return inter/max(1e-12, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def match_poses(persons, poses):
    """One-to-one person/pose pairs by box IoU >= 0.5, best first."""
    pairs = sorted(((iou(p['box'], q['box']), i, j) for i, p in enumerate(persons)
                    for j, q in enumerate(poses)), reverse=True)
    owner, used = {}, set()
    for o, i, j in pairs:
        if o < .5:
            break
        if i not in owner and j not in used:
            owner[i] = poses[j]
            used.add(j)
    return owner

def points(pose, index):
    return [(x, y) for k, (x, y, c) in enumerate(pose['kpts']) if k in index and c >= VISIBLE]

def inside(pt, box, margin=0.):
    x, y, u, v = box
    mx, my = (u-x)*margin, (v-y)*margin
    return x-mx <= pt[0] <= u+mx and y-my <= pt[1] <= v+my

def pose_check(d, pose):
    """Return a note key when the pose contradicts the box, else None."""
    c, box = d['c'], d['box']
    if c in (1, 2):
        head = points(pose, HEAD_POINTS)
        if not head:
            return 'no_head' if c == 2 else None
        hx = sum(p[0] for p in head)/len(head)
        hy = sum(p[1] for p in head)/len(head)
        if c == 1:
            w, h = box[2]-box[0], box[3]-box[1]
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            # Worn helmet: centred over the head points, not below them.
            if abs(cx-hx) > .75*w or cy > hy+.6*h:
                return 'carried'
        elif not inside((hx, hy), box, .35):
            return 'no_head'
        return None
    torso = points(pose, TORSO_POINTS)
    shoulders = points(pose, (5, 6))
    hips = points(pose, (11, 12))
    if c == 3:
        if len(torso) >= 2:
            centre = (sum(p[0] for p in torso)/len(torso), sum(p[1] for p in torso)/len(torso))
            if not inside(centre, box, .15):
                return 'not_worn'
        return None
    if not shoulders or not hips:
        return 'no_torso'
    return None

def people(dets, scale=None, poses=None, min_head=0):
    """Status per detected person. scale=(sx, sy) converts normalised boxes to model-input pixels."""
    persons = [d for d in dets if d['c'] == 0]
    votes = [[set(), set()] for _ in persons]
    notes = [[None, None] for _ in persons]
    owner = match_poses(persons, poses) if poses else {}
    for d in dets:
        if d['c'] == 0:
            continue
        x, y, u, v = d['box']
        area = (u-x)*(v-y)
        if area <= 0:
            continue
        part = 0 if d['c'] in (1, 2) else 1
        possible = []
        for i, p in enumerate(persons):
            a, b, g, h = p['box']
            if g <= a or h <= b:
                continue
            cx = ((x+u)/2-a)/(g-a)
            cy = ((y+v)/2-b)/(h-b)
            overlap = max(0, min(g, u)-max(x, a))*max(0, min(h, v)-max(y, b))/area
            if overlap < .65 or not .08 <= cx <= .92:
                continue
            # Legs cut off by the lower image edge: the torso then fills the lower part of the box.
            low = .9 if h >= .985 else .72
            if (-.04 <= cy <= .31 if part == 0 else .16 <= cy <= low):
                possible.append(i)
        if len(possible) == 1:
            i = possible[0]
            d['owner'] = i+1
            reason = None
            if part == 0 and min_head and scale and min((u-x)*scale[0], (v-y)*scale[1]) < min_head:
                reason = 'small'
            elif i in owner:
                reason = pose_check(d, owner[i])
            if reason:
                votes[i][part].add(-1)
                notes[i][part] = notes[i][part] or reason
            else:
                votes[i][part].add(d['c'])
        elif len(possible) > 1:
            for i in possible:
                votes[i][part].add(-1)
                notes[i][part] = notes[i][part] or 'conflict'
    def status(values):
        if not values or len(values) > 1 or -1 in values:
            return 'unknown'
        return 'seen' if values & {1, 3} else 'missing'
    result = []
    for i, (p, (h, v)) in enumerate(zip(persons, votes)):
        item = dict(id=i+1, box=p['box'], helmet=status(h), vest=status(v))
        why = {k: NOTES[n] for k, n, s in (('helmet', notes[i][0], item['helmet']), ('vest', notes[i][1], item['vest']))
               if n and s == 'unknown'}
        if why:
            item['notes'] = why
        result.append(item)
    return result
