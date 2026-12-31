"""Finds the seams of pieces that were put on the body: edges that face each other over a gap."""

import numpy as np

from . import arrange, drape

FAR = 0.17  # metres between the two edges, on average
SHOULDER = 0.32
ALIKE = 0.06  # how much their lengths may differ
STRAIGHT = 0.965  # chord over length: side seams and shoulders, not necklines and armholes
SHORT = 0.03


def _evenly(points, count=24):
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    at = np.linspace(0, far[-1], count)
    return np.stack([np.interp(at, far, points[:, k]) for k in range(3)], 1), float(far[-1])


def _flat_length(flats):
    steps = np.linalg.norm(np.diff(flats, axis=0), axis=1)
    return float(np.linalg.norm(flats[-1] - flats[0])), float(steps.sum())


def find(scene, obj, garment):
    """Returns runs (vertices a, vertices b), each from the same end."""
    body = arrange.body_of(scene)
    placed = set(obj.get(arrange.PLACED, []))
    if body is None or not placed:
        return []
    props = scene.stitcher
    sewn = {r.segment_id for p in scene.sew_pairs for g in (p.group_a, p.group_b) for r in g}
    co = drape.world_points(obj)
    edges = []
    for seg in props.seam_segments:
        if seg.object_name != obj.name or seg.segment_id in sewn or len(seg.vertices) < 3:
            continue
        run = np.array([v.vertex_index for v in seg.vertices])
        places = garment.run(run)
        if (places < 0).any() or int(garment.owner[places[0]]) not in placed or run[0] == run[-1]:
            continue
        chord, long = _flat_length(garment.local[places])
        if long < SHORT or chord < STRAIGHT * long:
            continue
        edges.append((run, int(garment.owner[places[0]]), *_evenly(co[run]), long))
    found = []
    for i, (_ra, pa, a, _la, long_a) in enumerate(edges):
        for j in range(i + 1, len(edges)):
            _rb, pb, b, _lb, long_b = edges[j]
            if abs(long_a - long_b) > ALIKE * max(long_a, long_b):
                continue
            ahead = np.linalg.norm(a - b, axis=1)
            back = np.linalg.norm(a - b[::-1], axis=1)
            turned = back.mean() < ahead.mean()
            gap, other = (back, b[::-1]) if turned else (ahead, b)
            far = float(gap.mean())
            if far < FAR and far < 0.9 * long_a:
                if pa == pb and far > 0.75 * FAR:
                    continue
                if min(np.linalg.norm(e[-1] - e[0]) for e in (a, b)) < 0.92 * long_a:
                    continue  # a hem goes round the body
                if _through(body, a, other):  # two hems, front and back of the body
                    continue
            elif not (pa != pb and far < SHOULDER and _over_shoulder(body, a, other)):
                continue
            found.append((far, i, j, turned))
    out, taken = [], set()
    for _far, i, j, turned in sorted(found, key=lambda f: f[0]):
        if i in taken or j in taken:
            continue
        taken |= {i, j}
        a, b = edges[i][0], edges[j][0]
        out.append((a.tolist(), (b[::-1] if turned else b).tolist()))
    return out


def _through(body, a, b):
    """Does the way from one edge to the other lead through the body?"""
    deep = 0
    for p, q in zip(a[::3], b[::3]):
        m = (p + q) / 2
        near, normal, _face, far = body.tree.find_nearest(m)
        deep += near is not None and far > 0.04 and (m - np.array(near)) @ np.array(normal) < 0
    return deep > 0.4 * len(a[::3])


def _over_shoulder(body, a, b):
    """One before and one behind the same shoulder, both near its top."""
    low = body.shoulder - 0.05
    level = np.ptp(a[:, 2]) < 0.6 * np.linalg.norm(a[-1] - a[0])
    y = body.heart[1]
    return (level and a[:, 2].min() > low and b[:, 2].min() > low
            and (a[:, 1].mean() - y) * (b[:, 1].mean() - y) < 0 and abs(a[:, 0].mean() - b[:, 0].mean()) < 0.05)
