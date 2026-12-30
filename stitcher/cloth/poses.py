"""Wear test: move the body through poses and simulate the garment on it. No bpy.

The skin follows a skeleton. The cloth is carried along with the skin beneath it,
frame by frame, and then finds its own way as in any simulation: it slides, hangs
and bunches. How it lies in each pose, against how it lay at rest, says where a
low poly version needs its polygons.
"""

import numpy as np
from mathutils.bvhtree import BVHTree

from .. import deform, linalg
from . import rig, solver

MOVE = 12  # frames to get into a pose
SETTLE = 10, 28  # and to come to rest in it: at least, at most
CALM = 0.12  # m/s; slower than this is at rest
SIDES = ("L", 1.0), ("R", -1.0)


def _pose(name, arms=None, elbow=0, hip=(0, 0), knee=(0, 0), spread=0, bend=0, lean=0, twist=0):
    """Left and right in pairs. ``arms`` is where the upper arms point, (out, forward,
    up), or None to leave them; angles in degrees, forward and outward positive."""
    if arms is not None and not isinstance(arms[0], tuple):
        arms = (arms, arms)
    return dict(name=name, arms=arms, elbow=elbow if isinstance(elbow, tuple) else (elbow, elbow),
                hip=hip, knee=knee, spread=spread, bend=bend, lean=lean, twist=twist)


POSES = (
    _pose("Arms down", (0.22, 0.05, -1)),
    _pose("Arms out", (1, 0, 0)),
    _pose("Arms up", (0.45, 0.1, 1)),
    _pose("Arms forward", (0.12, 1, 0)),
    _pose("Elbows bent", (0.45, 0.25, -1), elbow=110),
    _pose("Step", ((0.25, -0.5, -1), (0.25, 0.6, -1)), elbow=(30, 60), hip=(48, -18), knee=(35, 25)),
    _pose("Step, other leg", ((0.25, 0.6, -1), (0.25, -0.5, -1)), elbow=(60, 30), hip=(-18, 48), knee=(25, 35)),
    _pose("Sit", (0.3, 0.45, -1), elbow=45, hip=(85, 85), knee=(85, 85), spread=6),
    _pose("Legs apart", (0.5, 0.1, -1), spread=28),
    _pose("Bend forward", (0.2, 0.7, -1), bend=55),
    _pose("Lean", lean=30),
    _pose("Lean, other way", lean=-30),
    _pose("Twist", (0.4, 0.4, -1), elbow=40, twist=50),
    _pose("Twist, other way", (0.4, 0.4, -1), elbow=40, twist=-50),
)


def _turn(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _between(a, b):
    """Axis and angle of the shortest turn from one direction to another."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    size = np.linalg.norm(axis)
    if size < 1e-6:
        return (0.0, 1.0, 0.0), 0.0
    return axis / size, float(np.arctan2(size, a @ b))


def matrices(skeleton, pose, share=1.0):
    """What each bone does to the skin, ``share`` of the way into a pose. Facing -Y."""
    turns = {}
    for name in ("spine1", "spine2", "chest"):
        turns[name] = (_turn((0, 0, 1), np.radians(pose["twist"]) / 3 * share)
                       @ _turn((0, 1, 0), np.radians(pose["lean"]) / 3 * share)
                       @ _turn((1, 0, 0), np.radians(pose["bend"]) / 3 * share))
    for k, (side, sign) in enumerate(SIDES):
        arm = skeleton.index(f"upperarm.{side}")
        along = skeleton.tail[arm] - skeleton.head[arm]
        if pose["arms"] is not None:
            out, ahead, up = pose["arms"][k]
            axis, angle = _between(along, np.array([sign * out, -ahead, up]))
            turns[f"upperarm.{side}"] = _turn(axis, angle * share)
        ahead = np.array([0.0, -1.0, 0.0])
        turns[f"forearm.{side}"] = _turn(np.cross(along, ahead), np.radians(pose["elbow"][k]) * share)
        turns[f"thigh.{side}"] = (_turn((0, 1, 0), -sign * np.radians(pose["spread"]) * share)
                                  @ _turn((1, 0, 0), -np.radians(pose["hip"][k]) * share))
        turns[f"shin.{side}"] = _turn((1, 0, 0), np.radians(pose["knee"][k]) * share)
    out = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    for b, name in enumerate(skeleton.names):  # parents come first
        here = np.eye(4)
        here[:3, :3] = turns.get(name, np.eye(3))
        here[:3, 3] = skeleton.head[b] - here[:3, :3] @ skeleton.head[b]
        p = skeleton.parent[b]
        out[b] = out[p] @ here if p >= 0 else here
    return out


def _full(index, weight, count):
    out = np.zeros((len(index), count))
    np.put_along_axis(out, index, weight, 1)
    return out


def _even(weight, tris, rounds):
    """Weights blended over a mesh, so that nothing creases where bones meet."""
    n = len(weight)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    many = np.maximum(np.bincount(e.ravel(), minlength=n), 1)
    used = np.nonzero(weight.any(0))[0]
    out = weight.copy()
    for b in used:
        w = out[:, b]
        for _ in range(rounds):
            w = (w + (np.bincount(e[:, 0], w[e[:, 1]], n) + np.bincount(e[:, 1], w[e[:, 0]], n)) / many) / 2
        out[:, b] = w
    return out / np.maximum(out.sum(1, keepdims=True), 1e-9)


class WearTest:
    """A garment (the light copy), the body it hangs on, and the skeleton in that.

    ``place`` turns the world into the skeleton's space, where the body faces -Y.
    ``skin`` are weights per point of the body and bone, if it has a rig."""

    def __init__(self, light, skeleton, verts, tris, make_cloth, place=None, skin=None):
        self.place = np.eye(4) if place is None else place
        self.back = linalg.inv(self.place)
        self.light, self.skeleton, self.make_cloth = light, skeleton, make_cloth
        self.verts, self.tris = verts, tris
        count = len(skeleton.names)
        if skin is None:
            here = verts @ self.place[:3, :3].T + self.place[:3, 3]
            skin = _even(_full(*deform.skin_weights(here, skeleton), count), tris, 25)
        self.skin = skin
        self.heads = skeleton.head @ self.back[:3, :3].T + self.back[:3, 3]
        self.carried = self._carry(count)
        self.band = self._waistbands()
        t = light.tris
        # Bends run across seams, so neighbours are found through the sewing
        self.pairs, _edges = deform.face_adjacency(light.weld[t])
        self.need = np.zeros((0, len(light.start)))
        self.poses = [p for p in POSES if self._matters(p)]

    def _change(self, pose, share=1.0):
        return self.back @ matrices(self.skeleton, pose, share) @ self.place

    def _carry(self, count):
        """How much each bone carries each particle: as the skin beneath it does."""
        x = self.light.start
        tree = BVHTree.FromPolygons(self.verts.tolist(), self.tris.tolist())
        found = [tree.find_nearest(p) for p in x.tolist()]
        row, far = np.array([f[2] for f in found]), np.array([f[3] for f in found])
        out = self.skin[self.tris[row]].mean(1)
        # Skirts and coat tails hang from the hips; the legs only push them
        legs = [b for b, n in enumerate(self.skeleton.names) if n.startswith(("thigh", "shin", "foot"))]
        loose = np.clip((far - 0.03) / 0.07, 0, 1)
        moved = out[:, legs] * loose[:, None]
        out[:, legs] -= moved
        out[:, self.skeleton.index("pelvis")] += moved.sum(1)
        # Evened out, over seams too
        weld, t = self.light.weld, self.light.weld[self.light.tris]
        n = int(weld.max()) + 1
        size = np.bincount(weld, minlength=n)
        joined = np.stack([np.bincount(weld, out[:, b], n) for b in range(count)], 1) / size[:, None]
        return _even(joined, t, 6)[weld]

    def _waistbands(self):
        """The top edge of whatever does not hang from the shoulders. A skirt or a pair
        of trousers is fastened there, and would slide off if nobody did it up."""
        weld, t = self.light.weld, self.light.weld[self.light.tris]
        n = int(weld.max()) + 1
        part = np.arange(n)
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]])
        while True:
            low = np.minimum(part[e[:, 0]], part[e[:, 1]])
            new = part.copy()
            np.minimum.at(new, e[:, 0], low)
            np.minimum.at(new, e[:, 1], low)
            new = new[new]
            if (new == part).all():
                break
            part = new
        part = part[weld]
        z = self.light.start[:, 2]
        top = np.full(n, -np.inf)
        np.maximum.at(top, part, z)
        shoulders = self.skeleton.head[self.skeleton.index("upperarm.L"), 2] - 0.06 * self.skeleton.scale
        return np.nonzero((top[part] < shoulders) & (z > top[part] - 0.03))[0]

    def _matters(self, pose):
        """Does the pose move any of this garment at all?"""
        change = self._change(pose)
        x = self.light.start
        there = self._apply(np.einsum("nb,bij->nij", self.carried, change), x)
        return (np.linalg.norm(there - x, axis=1) > 0.03).mean() > 0.03

    @staticmethod
    def _apply(m, x):
        return np.einsum("nij,nj->ni", m[:, :3, :3], x) + m[:, :3, 3]

    def begin(self, name):
        self.name = name
        self.cloth = self.make_cloth()
        self.others = self.cloth.bodies[1:]
        self.gap = self.cloth.bodies[0].gap, self.cloth.bodies[0].friction
        self.at = 0
        self.before = np.tile(np.eye(4), (len(self.light.start), 1, 1))
        self.body = self.verts

    def _move(self, change, body=None):
        """The body moves, and takes the cloth along."""
        cloth = self.cloth
        if body is None:
            body = self._apply(np.einsum("nb,bij->nij", self.skin, change), self.verts)
        self.body = body
        now = np.einsum("nb,bij->nij", self.carried, change)
        on = now @ linalg.inv(self.before)
        self.before = now
        each = np.maximum(np.bincount(cloth.point), 1)
        there = self._apply(on, cloth.particles())
        cloth.x = np.stack([np.bincount(cloth.point, there[:, k]) for k in range(3)], 1) / each[:, None]
        cloth.v *= 0.5
        if len(self.band):
            cloth.hold(self.band, self._apply(now, self.light.start)[self.band])
        cloth.bodies = [solver.Body(self.body, self.tris, self.gap[1], self.gap[0]), *self.others]

    def _frame(self):
        self.cloth.frame()
        if not np.isfinite(self.cloth.x).all():
            raise FloatingPointError(f"the cloth came apart in {self.name}")

    def reach(self, body):
        """One of the MOVE frames that lead from how the body stands to where an
        animation starts. Returns True while there is more to come."""
        self.at += 1
        if self.at == 1:
            self.goal = rig.movement(self.verts, body, self.skin, self.skeleton.parent)
            self.rest = body - self._apply(np.einsum("nb,bij->nij", self.skin, self.goal), self.verts)
        s = self.at / MOVE
        s = s * s * (3 - 2 * s)
        change = rig.between(self.goal, self.heads, self.skeleton.parent, s)
        self._move(change, self._apply(np.einsum("nb,bij->nij", self.skin, change), self.verts) + s * self.rest)
        self._frame()
        return self.at < MOVE

    def follow(self, body):
        """One frame of an animation: the body as it is now."""
        self._move(rig.movement(self.verts, body, self.skin, self.skeleton.parent), body)
        self._frame()

    def step(self, pose):
        """One frame. Returns True while there is more to come."""
        self.at += 1
        cloth = self.cloth
        if self.at <= MOVE:
            s = self.at / MOVE
            self._move(self._change(pose, s * s * (3 - 2 * s)))
        self._frame()
        rest = self.at - MOVE
        return rest < SETTLE[0] or (rest < SETTLE[1] and cloth.speed > CALM)

    def finish(self):
        """Note what the pose did to the cloth."""
        x, y, t = self.light.start, self.cloth.particles(), self.light.tris
        wide, narrow, *_rest = deform.strain(x, y, t)
        pull = np.maximum(np.log(np.clip(wide, 0.3, 3)), -np.log(np.clip(narrow, 0.3, 3)))
        bend = np.zeros(len(t))
        a, b = self.pairs.T
        n0, n1 = deform._normals(x, t), deform._normals(y, t)
        turn = np.abs(np.arccos(np.clip((n1[a] * n1[b]).sum(1), -1, 1)) - np.arccos(np.clip((n0[a] * n0[b]).sum(1), -1, 1)))
        np.maximum.at(bend, a, turn)
        np.maximum.at(bend, b, turn)
        face = np.hypot(np.minimum(pull, 1.0) / 0.5, np.minimum(bend, 1.6) / 0.9)
        weld = self.light.weld
        n = int(weld.max()) + 1
        many = np.bincount(weld[t].ravel(), minlength=n)
        point = sum(np.bincount(weld[t[:, k]], face, n) for k in range(3)) / np.maximum(many, 1)
        self.need = np.vstack([self.need, point[weld]])

    def result(self):
        """Per particle, how much the cloth changes shape over all poses."""
        if not len(self.need):
            return np.zeros(len(self.light.start))
        many = max(3, int(np.ceil(0.1 * len(self.need))))  # one stray crease is not a joint
        top = np.sort(self.need, 0)[::-1][:many]
        out = top.mean(0)
        x = self.light.start @ self.place[:3, :3].T + self.place[:3, 3]  # clothes are cut the same left and right, folds fall differently
        from mathutils.kdtree import KDTree

        tree = KDTree(len(x))
        for i, p in enumerate(x.tolist()):
            tree.insert(p, i)
        tree.balance()
        other = np.array([tree.find((-p[0], p[1], p[2]))[1:] for p in x.tolist()])
        twin, far = other[:, 0].astype(np.int64), other[:, 1]
        return np.where(far < 4 * self.light.h, (out + out[twin]) / 2, out)
