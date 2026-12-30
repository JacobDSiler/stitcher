"""Bent quads that cut through each other. No bpy.

A quad is drawn as two triangles. Where cloth is folded flat on itself, as at the tip
of a collar, two quads lie back to back and share a corner. If one is split along one
diagonal and one along the other, their triangles cross and the wrong side shows.
"""

import numpy as np

LEAST = 0.002  # a cut is only that if it is this deep, against the length of the edge


def _cross(a, b):  # np.cross is slow on small arrays
    x, y, z = a.T
    u, v, w = b.T
    return np.stack([y * w - z * v, z * u - x * w, x * v - y * u], 1)


class Facets:
    """Triangles and quads as arrays; faces with more corners are left out."""

    def __init__(self, faces):
        self.size = np.array([len(f) for f in faces], np.int64)
        self.corner = np.full((len(faces), 4), -1, np.int64)
        for many in (3, 4):
            here = np.nonzero(self.size == many)[0]
            if len(here):
                self.corner[here, :many] = [faces[f] for f in here.tolist()]
        self.first = self.corner[:, 0].copy()
        self.quad = self.size == 4
        self.ids = np.nonzero((self.size == 3) | self.quad)[0]
        f, k = np.nonzero(self.corner >= 0)
        v = self.corner[f, k]
        order = np.argsort(v, kind="stable")
        self._face, self._vertex = f[order], v[order]

    def around(self, vertices):
        """The faces that have one of these points."""
        low = np.searchsorted(self._vertex, vertices)
        high = np.searchsorted(self._vertex, vertices, side="right")
        return np.unique(np.concatenate([self._face[a:b] for a, b in zip(low.tolist(), high.tolist())] or [low[:0]]))

    def triangles(self, points, ids=None):
        """As Blender splits a quad: from its first corner, unless that folds it over."""
        ids = self.ids if ids is None else ids
        three, four = ids[~self.quad[ids]], ids[self.quad[ids]]
        q = self.corner[four]
        a, b, c, d = (points[q[:, k]] for k in range(4))
        other = (_cross(b - a, c - a) * _cross(c - a, d - a)).sum(1) < 0
        one, two = q[:, [0, 1, 2]], q[:, [0, 2, 3]]
        one[other], two[other] = q[other][:, [0, 1, 3]], q[other][:, [1, 2, 3]]
        return np.concatenate([self.corner[three, :3], one, two]), np.concatenate([three, four, four])

    def cuts(self, points, ids=None):
        """(pairs of faces that share a point and cut through each other there, how deep)."""
        tris, of = self.triangles(points, ids)
        none = np.zeros((0, 2), np.int64), np.zeros(0)
        if not len(tris):
            return none
        vertex = tris.reshape(-1)
        order = np.argsort(vertex, kind="stable")
        v = vertex[order]
        first = np.nonzero(np.concatenate([[True], v[1:] != v[:-1]]))[0]
        many = np.diff(np.concatenate([first, [len(v)]]))
        # every corner with every other one at the same point
        partners = np.repeat(many, many)
        i = np.repeat(np.arange(len(v)), partners)
        j = (np.repeat(np.repeat(first, many), partners) + np.arange(len(i))
             - np.repeat(np.cumsum(partners) - partners, partners))
        i, j = order[i], order[j]
        s, t = i // 3, j // 3
        keep = of[s] != of[t]
        i, j, s, t = i[keep], j[keep], s[keep], t[keep]
        # The edge across from the shared point, against the other triangle
        p = points[tris.reshape(-1)[i]]
        a, b = tris[s, (i + 1) % 3], tris[s, (i + 2) % 3]
        c, d = tris[t, (j + 1) % 3], tris[t, (j + 2) % 3]
        apart = (a != c) & (a != d) & (b != c) & (b != d)
        s, t, p = s[apart], t[apart], p[apart]
        a, b, q, r = points[a[apart]], points[b[apart]], points[c[apart]], points[d[apart]]
        n = _cross(q - p, r - p)
        da, db = ((a - p) * n).sum(1), ((b - p) * n).sum(1)
        near = np.nonzero(da * db < 0)[0]
        a, b, p, q, r, n, da, db, s, t = (x[near] for x in (a, b, p, q, r, n, da, db, s, t))
        at = a + (b - a) * (da / (da - db))[:, None]
        least = 1e-6 * (n * n).sum(1)
        deep = np.minimum(np.abs(da), np.abs(db)) / np.maximum(np.linalg.norm(n, axis=1), 1e-30)
        hit = deep > LEAST * np.linalg.norm(b - a, axis=1)
        for u, w in ((p, q), (q, r), (r, p)):
            hit &= (_cross(w - u, at - u) * n).sum(1) > least
        if not hit.any():
            return none
        return np.stack([of[s[hit]], of[t[hit]]], 1), deep[hit]

    def turn(self, faces):
        """Split these quads along their other diagonal."""
        self.corner[faces] = np.roll(self.corner[faces], -1, axis=1)

    @property
    def turned(self):
        """Per face: is it split otherwise than it was given?"""
        return self.quad & (self.corner[:, 0] != self.first) & (self.corner[:, 2] != self.first)

    def uncross(self, points, rounds=4):
        """Split quads the other way where that leaves fewer cuts. Returns the pairs left."""
        pairs, _deep = self.cuts(points)
        for _ in range(rounds):
            moved = False
            for f, g in np.unique(np.sort(pairs, axis=1), axis=0).tolist():
                around = self.around(np.unique(self.corner[[f, g]][self.corner[[f, g]] >= 0]))
                best, choice = self.cuts(points, around)[1].sum(), None
                for option in ([f], [g], [f, g]):
                    if best <= 0 or not self.quad[option].all():
                        continue
                    self.turn(option)
                    found = self.cuts(points, around)[1].sum()
                    if found < 0.8 * best:
                        best, choice = found, option
                    self.turn(option)
                    self.turn(option)
                    self.turn(option)
                if choice:
                    self.turn(choice)
                    moved = True
            pairs, _deep = self.cuts(points)
            if not moved or not len(pairs):
                break
        return pairs

    def loosen(self, points, ids_of, tries, rounds=4):
        """Move points until faces no longer cut through each other. ``ids_of(points)``
        names the things that may move; ``tries(v)`` gives (the points that move with it,
        places to try, what to call with the number of the one taken). Changes
        ``points``; returns the pairs that are left."""
        pairs, _deep = self.cuts(points)
        for _ in range(rounds):
            if not len(pairs):
                break
            moved = False
            corners = self.corner[np.unique(pairs)]
            for v in ids_of(np.unique(corners[corners >= 0])):
                ids, places, kept = tries(v)
                mine = self.corner[self.around(np.array(ids))]
                around = self.around(np.unique(mine[mine >= 0]))
                best, was, choice = self.cuts(points, around)[1].sum(), points[ids].copy(), None
                for k, place in enumerate(places):
                    if best <= 0:
                        break
                    points[ids] = place
                    now = self.cuts(points, around)[1].sum()
                    if now < 0.8 * best:
                        best, choice = now, k
                points[ids] = was if choice is None else places[choice]
                if choice is not None:
                    kept(choice)
                    moved = True
            pairs, _deep = self.cuts(points)
            if not moved:
                break
        return pairs
