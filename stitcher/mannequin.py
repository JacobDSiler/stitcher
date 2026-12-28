"""A plain dress-form mannequin, made from measurements. No bpy.

The body is a distance function: rounded shapes for torso, limbs, head, hands and
feet, melted into each other. The same function gives the surface, the tape
measurements and the fit to a garment. It is our own shape, drawn from ordinary
clothing sizes, and has no features beyond a shop dummy's.

Metres, Z up, feet on the floor, facing -Y, as garments from MD do.
"""

from dataclasses import dataclass, replace

import numpy as np

from . import linalg


@dataclass(frozen=True)
class Measures:
    """What a tape would say, in metres, and the pose, in degrees."""

    height: float = 1.72
    bust: float = 0.88
    waist: float = 0.68
    hip: float = 0.94
    neck: float = 0.34
    shoulders: float = 0.385  # from one shoulder point to the other
    arm: float = 0.575  # shoulder point to wrist
    upper_arm: float = 0.27
    inseam: float = 0.79
    thigh: float = 0.54
    arm_angle: float = 45.0  # from hanging straight down
    arm_forward: float = 0.0
    elbow: float = 9.0  # bent forward
    leg_angle: float = 5.0
    leg_forward: float = 0.0
    form: float = 1.0  # 1 a woman's dress form, 0 a man's


WOMAN = Measures()
MAN = Measures(height=1.83, bust=1.0, waist=0.84, hip=0.99, neck=0.39, shoulders=0.45, arm=0.63,
               upper_arm=0.315, inseam=0.83, thigh=0.565, form=0.0)
GIRTHS = "bust", "waist", "hip"
MITT = 0.105  # hand length, as a share of the height


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _melt(a, b, k):
    """The nearer of two shapes, with the crease between them filled."""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def _ellipsoid(p, centre, radii, axes=None):
    q = p - centre
    if axes is not None:
        q = q @ np.asarray(axes).T
    radii = np.asarray(radii, float)
    k0 = np.sqrt(_dot(q / radii, q / radii))
    k1 = np.sqrt(_dot(q / radii ** 2, q / radii ** 2))
    return np.where(k1 > 1e-9, k0 * (k0 - 1) / np.maximum(k1, 1e-9), -radii.min())


def _limb(p, a, b, at, radii, flat=1.0, side=None):
    """A round limb from ``a`` to ``b`` with a radius that varies along it.
    ``flat`` squeezes it across ``side``."""
    axis = b - a
    long = np.linalg.norm(axis)
    axis = axis / long
    q = p - a
    t = _dot(q, axis)
    within = np.clip(t, 0, long)
    r = np.interp(within / long, at, radii)
    off = q - within[..., None] * axis
    if side is not None:
        off = off + side * (_dot(off, side) * (1 / flat - 1))[..., None]
    return np.sqrt(_dot(off, off)) - r


def _smooth(at, z, values, width):
    """Values between the rings, rounded over ``width``."""
    fine = np.linspace(z[0] - 4 * width, z[-1] + 4 * width, 400)
    line = np.interp(fine, z, values)
    step = fine[1] - fine[0]
    n = int(3 * width / step) + 1
    bell = np.exp(-0.5 * (np.arange(-n, n + 1) * step / width) ** 2)
    line = np.convolve(np.pad(line, n, mode="edge"), bell / bell.sum(), "valid")
    return np.interp(at, fine, line), np.interp(at, fine, np.gradient(line, step))


def _round(circumference, ratio):
    """Half width and half depth of an ellipse with this girth."""
    h = ((1 - ratio) / (1 + ratio)) ** 2
    a = circumference / (np.pi * (1 + ratio) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))))
    return a, a * ratio


class Body:
    """The mannequin for some measurements. ``girth`` corrects the three torso
    rings for what the shapes melted onto them add."""

    def __init__(self, measures, girth=(1.0, 1.0, 1.0)):
        self.measures, self.girth = measures, tuple(girth)
        m = measures
        H, f = m.height, m.form
        crotch = m.inseam
        top = H * (0.818 + 0.002 * f)  # shoulder point
        waist = crotch + (top - crotch) * (0.47 + 0.02 * f)
        hip = crotch + 0.032 * H
        bust = crotch + (top - crotch) * (0.735 + 0.005 * f)
        self.levels = {"bust": bust, "waist": waist, "hip": hip}
        bust_ring = _round(m.bust * girth[0] * (0.955 - 0.035 * f), 0.72 + 0.0 * f)
        waist_ring = _round(m.waist * girth[1], 0.76 - 0.02 * f)
        hip_ring = _round(m.hip * girth[2] * 0.97, 0.70)
        neck_r = m.neck / (2 * np.pi)
        half = m.shoulders / 2
        # z, half width, half depth, how far back the middle sits
        rings = np.array([
            (crotch + 0.010 * H, hip_ring[0] * 0.80, hip_ring[1] * 0.70, 0.004),
            (hip, *hip_ring, 0.004),
            (hip + (waist - hip) * 0.5, hip_ring[0] * 0.55 + waist_ring[0] * 0.43,
             hip_ring[1] * 0.45 + waist_ring[1] * 0.53, 0.004),
            (waist, *waist_ring, 0.002),
            (waist + (bust - waist) * 0.5, waist_ring[0] * 0.5 + bust_ring[0] * 0.49,
             waist_ring[1] * 0.45 + bust_ring[1] * 0.53, 0.004),
            (bust, *bust_ring, 0.008),
            (bust + (top - bust) * 0.55, half * 0.88, bust_ring[1] * 0.90, 0.014),
            (top - 0.006 * H, half * 0.82, bust_ring[1] * 0.64, 0.022),
            (top + 0.010 * H, half * 0.66, neck_r * 1.20, 0.021),
            (top + 0.024 * H, half * 0.42, neck_r * 1.10, 0.017),
            (top + 0.036 * H, neck_r * 1.06, neck_r * 1.02, 0.012),
        ])
        self.rings = rings
        self.top = top
        self.half = half
        self.neck_r = neck_r
        arm_r = m.upper_arm / (2 * np.pi)
        self.arm_r = arm_r
        turn = np.radians(m.arm_angle)
        ahead = np.radians(m.arm_forward)
        self.arm_way = np.array([np.sin(turn) * np.cos(ahead), -np.sin(ahead), -np.cos(turn) * np.cos(ahead)])
        self.joint = np.array([half - 0.72 * arm_r, 0.016, top - 1.06 * arm_r])
        self.leg_r = m.thigh / (2 * np.pi)

    # -- the shape -------------------------------------------------------

    def torso(self, p):
        m, H, f = self.measures, self.measures.height, self.measures.form
        r = self.rings
        z = p[..., 2]
        width = 0.011 * H
        a, da = _smooth(z, r[:, 0], r[:, 1], width)
        b, db = _smooth(z, r[:, 0], r[:, 2], width)
        c, _dc = _smooth(z, r[:, 0], r[:, 3], width)
        q = np.stack([p[..., 0] / a, (p[..., 1] - c) / b], -1)
        k0 = np.sqrt(_dot(q, q))
        q[..., 0] /= a
        q[..., 1] /= b
        k1 = np.sqrt(_dot(q, q))
        d = np.where(k1 > 1e-9, k0 * (k0 - 1) / np.maximum(k1, 1e-9), -np.minimum(a, b))
        lean = np.abs(p[..., 0]) / a * da
        d = d / np.sqrt(1 + np.minimum(lean ** 2 + (0.5 * db) ** 2, 9))
        over = np.maximum(z - r[-1, 0], r[0, 0] - z)
        d = np.where(over > 0, np.hypot(np.maximum(d, 0), over), np.maximum(d, -0.5))
        # Rounded across the middle, so that both sides are one form
        side = np.stack([np.sqrt(p[..., 0] ** 2 + 0.045 ** 2), p[..., 1], z], -1)
        bust, hip = self.levels["bust"], self.levels["hip"]
        ring_a, ring_b = r[5, 1], r[5, 2]
        if f > 0.02:  # one soft rise, as on a dress form
            size = (0.52 * ring_a, 0.46 * ring_b, 0.050 * H)
            d = _melt(d, _ellipsoid(side, (0.40 * ring_a, 0.010 - 0.70 * ring_b, bust - 0.002 * H), size), 0.10)
        chest = (0.52 * ring_a, 0.42 * ring_b, 0.046 * H)
        if f < 0.98:
            d = _melt(d, _ellipsoid(side, (0.38 * ring_a, 0.012 - 0.60 * ring_b, bust + 0.012 * H), chest), 0.09)
        seat = (0.50 * r[1, 1], 0.55 * r[1, 2], 0.055 * H)
        d = _melt(d, _ellipsoid(side, (0.36 * r[1, 1], 0.60 * r[1, 2], hip + 0.004 * H), seat), 0.08)
        return d

    def leg_joints(self):
        m, H = self.measures, self.measures.height
        low = 0.045 * H
        hip = np.array([max(0.50 * self.rings[1, 1], 0.92 * self.leg_r), 0.006, m.inseam + 0.015 * H])
        ahead = np.tan(np.radians(m.leg_forward)) * (hip[2] - low)
        ankle = np.array([hip[0] + np.tan(np.radians(m.leg_angle)) * (hip[2] - low), 0.022 - ahead, low])
        return hip, hip + (ankle - hip) * 0.475 + (0, -0.010, 0), ankle, ahead

    def arm_joints(self):
        """Elbow, wrist, and which way the forearm points."""
        m, way = self.measures, self.arm_way
        elbow = self.joint + way * m.arm * 0.53
        ahead = np.array([0.0, -1.0, 0.0])
        ahead = ahead - way * (ahead @ way)
        ahead /= np.linalg.norm(ahead)
        turn = np.radians(m.elbow)
        bend = way * np.cos(turn) + ahead * np.sin(turn)
        return elbow, elbow + bend * m.arm * 0.47, bend

    def leg(self, p):
        H = self.measures.height
        side = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)
        r = self.leg_r
        hip, knee, ankle, ahead = self.leg_joints()
        d = _limb(side, hip, knee, (0, 0.12, 0.45, 0.85, 1), (r * 0.98, r, r * 0.87, r * 0.69, r * 0.65))
        shin = _limb(side, knee, ankle, (0, 0.10, 0.30, 0.55, 0.85, 1),
                     (r * 0.65, r * 0.62, r * 0.63, r * 0.54, r * 0.41, r * 0.41))
        calf = _ellipsoid(side, knee + (ankle - knee) * 0.27 + (0, 0.014, 0), (r * 0.56, r * 0.58, 0.085 * H))
        d = np.minimum(d, _melt(shin, calf, 0.03))
        foot = np.array([ankle[0] + 0.004, -ahead, 0.0])
        out = np.array([0.10, -1.0, 0.0]) / np.hypot(0.10, 1.0)
        heel = _ellipsoid(side, foot + (0, 0.030, 0.022 * H), (0.019 * H, 0.024 * H, 0.024 * H))
        mid = _limb(side, foot + (0, 0.020, 0.024 * H), foot + out * 0.070 * H + (0, 0, 0.016 * H),
                    (0, 1), (0.019 * H, 0.0165 * H), 1.35, np.array([1.0, 0, 0]))
        toes = _ellipsoid(side, foot + out * 0.082 * H + (0, 0, 0.011 * H), (0.026 * H, 0.032 * H, 0.0125 * H))
        shape = _melt(_melt(heel, mid, 0.03), toes, 0.03)
        d = _melt(d, shape, 0.035)
        return -_melt(-d, p[..., 2], 0.008)  # flat on the floor

    def arm(self, p):
        H = self.measures.height
        side = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)
        r, start = self.arm_r, self.joint
        elbow, wrist, bend = self.arm_joints()
        d = _limb(side, start, elbow, (0, 0.18, 0.45, 0.8, 1), (r * 1.10, r * 1.10, r, r * 0.87, r * 0.84))
        fore = _limb(side, elbow, wrist, (0, 0.22, 0.6, 0.92, 1), (r * 0.84, r * 0.87, r * 0.70, r * 0.54, r * 0.53))
        d = np.minimum(d, fore)
        across = np.cross(bend, (0.0, 1.0, 0.0))
        across /= np.linalg.norm(across)
        wide = np.cross(across, bend)
        axes = np.stack([bend, wide, across])
        long = MITT * H
        palm = _ellipsoid(side, wrist + bend * 0.36 * long, (0.40 * long, 0.235 * long, 0.105 * long), axes)
        tips = _ellipsoid(side, wrist + bend * 0.66 * long - across * 0.02 * long,
                          (0.36 * long, 0.195 * long, 0.075 * long), axes)
        front = wide * (1 if wide[1] < 0 else -1)
        thumb = _limb(side, wrist + bend * 0.18 * long + front * 0.10 * long,
                      wrist + bend * 0.50 * long + front * 0.30 * long, (0, 1), (0.070 * long, 0.055 * long))
        hand = _melt(_melt(palm, tips, 0.03), thumb, 0.018)
        return _melt(d, hand, 0.035)

    def head(self, p):
        H, r, top = self.measures.height, self.neck_r, self.top
        low, high = np.array([0, 0.018, top + 0.004 * H]), np.array([0, -0.004, H * 0.892])
        neck = _limb(p, low, high, (0, 0.35, 1), (r * 1.10, r, r * 0.98))
        skull = _ellipsoid(p, (0, 0.002, H * 0.945), (0.0455 * H, 0.056 * H, 0.055 * H))
        face = _ellipsoid(p, (0, -0.017 * H, H * 0.912), (0.036 * H, 0.038 * H, 0.043 * H))
        return _melt(neck, _melt(skull, face, 0.05), 0.022)

    def lower(self, p):
        return _melt(self.torso(p), self.leg(p), 0.045)

    def trunk(self, p):
        """Everything but the arms: what a tape goes round."""
        return _melt(self.lower(p), self.head(p), 0.045)

    def distance(self, p):
        """How far points are outside the body; negative inside."""
        p = np.asarray(p, float)
        return _melt(self.trunk(p), self.arm(p), 0.05)

    # -- measuring -------------------------------------------------------

    def tape(self, z, count=96):
        """The girth at a height, pulled straight over hollows as a tape is."""
        turn = np.linspace(0, 2 * np.pi, count, endpoint=False)
        way = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(count)])
        far = np.zeros(count)
        middle = np.array([0, 0.004, z])
        near, off = np.zeros(count), np.full(count, 0.5)
        for _ in range(22):
            far = (near + off) / 2
            out = self.lower(middle + way * far[:, None]) > 0
            off, near = np.where(out, far, off), np.where(out, near, far)
        points = way[:, :2] * far[:, None]
        reach = (points @ way[:, :2].T).max(0)  # the girth of the hull is the mean of its widths
        return float(reach.mean() * 2 * np.pi)


def skeleton(body, back=0.0):
    """The joints of a mannequin that stands ``back`` from the middle."""
    from .deform import HUMANOID_BONES, Skeleton

    H, top = body.measures.height, body.top
    hip, knee, ankle, ahead = body.leg_joints()
    elbow, wrist, way = body.arm_joints()
    low, high = hip[2] + 0.01 * H, top - 0.012 * H
    middle = dict(hip_c=low, spine1=low + (high - low) * 0.28, spine2=low + (high - low) * 0.60, chest=high,
                  neck_base=top + 0.03 * H, head_base=0.872 * H, head_top=H)
    soft = 0.015 * H
    bones = [(name, parent, (0, 0.012 + back, middle[a]), (0, 0.012 + back, middle[b]), 0,
              soft * (1.6 if name in ("spine1", "spine2", "chest") else 1.0)) for name, parent, a, b in HUMANOID_BONES]
    for side, sign in (("L", 1), ("R", -1)):
        def at(p):
            return sign * p[0], p[1] + back, p[2]

        toe = ankle + (0, -0.09 * H, -0.03 * H)
        for name, parent, a, b, width in (
                ("upperarm", "chest", body.joint, elbow, 1.8), ("forearm", "upperarm", elbow, wrist, 1.0),
                ("hand", "forearm", wrist, wrist + way * 0.09 * H, 1.0), ("thigh", "pelvis", hip, knee, 2.0),
                ("shin", "thigh", knee, ankle, 1.4), ("foot", "shin", ankle, toe, 1.0)):
            above = parent if parent in ("chest", "pelvis") else f"{parent}.{side}"
            bones.append((f"{name}.{side}", above, at(a), at(b), sign, soft * width))
    return Skeleton(bones, H)


def make(measures):
    """The body whose tape measurements are the ones asked for."""
    body = Body(measures)
    for _ in range(5):
        girth = [g * getattr(measures, name) / body.tape(body.levels[name]) for g, name in zip(body.girth, GIRTHS)]
        body = Body(measures, np.clip(girth, 0.5, 1.6))
    return body


def surface(body, step=0.009):
    """The skin as quads: (points, quads)."""
    m = body.measures
    reach = body.joint[0] + np.sin(np.radians(m.arm_angle)) * (m.arm + MITT * m.height) + 0.06
    low, high = np.array([-reach, -0.34, -0.03]), np.array([reach, 0.30, m.height + 0.04])
    coarse = 4
    size = (np.ceil((high - low) / (step * coarse)).astype(int) + 1) * coarse + 1
    axes = [low[k] + np.arange(size[k]) * step for k in range(3)]
    rough = np.stack(np.meshgrid(*(a[::coarse] for a in axes), indexing="ij"), -1)
    near = np.abs(body.distance(rough)) < 2.2 * step * coarse
    # Only the cells the skin can pass through are worth a closer look
    blocks = near[:-1, :-1, :-1].copy()
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                blocks |= near[i:near.shape[0] - 1 + i, j:near.shape[1] - 1 + j, k:near.shape[2] - 1 + k]
    wanted = np.zeros(size, bool)
    for i, j, k in np.argwhere(blocks) * coarse:
        wanted[i:i + coarse + 1, j:j + coarse + 1, k:k + coarse + 1] = True
    at = np.argwhere(wanted)
    value = np.full(size, np.nan)
    value[wanted] = body.distance(low + at * step)
    inside = value < 0
    known = ~np.isnan(value)

    corner = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    shape = size - 1
    cut = [tuple(slice(c, c + n) for c, n in zip(o, shape)) for o in corner]
    count = sum(inside[c].astype(np.int8) for c in cut)
    full = np.logical_and.reduce([known[c] for c in cut])
    cells = np.argwhere((count > 0) & (count < 8) & full)
    number = np.full(shape, -1)
    number[tuple(cells.T)] = np.arange(len(cells))
    points = low + (cells + 0.5) * step
    for _ in range(6):  # onto the skin
        points -= _slope(body, points) * body.distance(points)[:, None] * 0.9
        points = np.clip(points, low + cells * step - 0.3 * step, low + (cells + 1.3) * step)
    quads = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        one = [slice(0, None)] * 3
        two = [slice(0, None)] * 3
        one[axis], two[axis] = slice(0, -1), slice(1, None)
        a, b = inside[tuple(one)], inside[tuple(two)]
        both = known[tuple(one)] & known[tuple(two)]
        e = np.argwhere((a != b) & both)
        e = e[(e[:, u] > 0) & (e[:, v] > 0) & (e[:, u] < shape[u]) & (e[:, v] < shape[v])]
        ring = []
        for du, dv in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = e.copy()
            c[:, u] -= du
            c[:, v] -= dv
            ring.append(number[tuple(c.T)])
        ring = np.stack(ring, 1)
        out = a[tuple(e.T)]
        ring[~out] = ring[~out][:, ::-1]
        quads.append(ring[(ring >= 0).all(1)])
    quads = np.concatenate(quads)
    a, b = quads.ravel(), np.roll(quads, -1, 1).ravel()
    many = np.bincount(a, minlength=len(points)) + np.bincount(b, minlength=len(points))
    for _ in range(3):  # iron out what is finer than the grid
        near = np.stack([np.bincount(a, points[b, k], len(points)) + np.bincount(b, points[a, k], len(points))
                         for k in range(3)], 1) / np.maximum(many, 1)[:, None]
        points = np.where(many[:, None] > 0, (points + near) / 2, points)
    return points, quads


def _slope(body, p, h=5e-4):
    g = np.stack([body.distance(p + d) - body.distance(p - d) for d in np.eye(3) * h], -1)
    return g / np.maximum(np.sqrt(_dot(g, g)), 1e-9)[..., None]


# How far each measurement usually strays from the standard, and may at most
_SPREAD = {
    "height": (0.05, 0.18), "bust": (0.07, 0.3), "waist": (0.07, 0.3), "hip": (0.06, 0.3), "neck": (0.02, 0.05),
    "shoulders": (0.025, 0.08), "arm": (0.025, 0.08), "upper_arm": (0.025, 0.08), "inseam": (0.03, 0.1),
    "thigh": (0.04, 0.12), "arm_angle": (10.0, 45.0), "arm_forward": (4.0, 30.0), "elbow": (8.0, 35.0),
    "leg_angle": (2.5, 7.0), "leg_forward": (1.5, 5.0),
}
ROOM = 0.004  # what the cloth keeps from the skin
_TUCK = 0.012, 0.03  # the same for how far back the body stands


def sleeves(body, points):
    """Which way the sleeves run, as (angle from hanging, angle forward), or None."""
    p = np.column_stack([np.abs(points[:, 0]), points[:, 1], points[:, 2]]) - body.joint
    far = np.sqrt(_dot(p, p))
    angle = np.degrees(np.arctan2(p[:, 0], -p[:, 2]))
    clear = body.trunk(points) > 0.015
    for low, high in ((0.30, 0.46), (0.20, 0.30), (0.12, 0.20)):  # long ones, then short ones
        ring = clear & (far > low) & (far < high) & (np.abs(p[:, 1]) < 0.2)
        wide = np.degrees(np.arctan(0.085 / ((low + high) / 2)))
        starts = np.arange(18, 100, 3.0)
        inside = [(ring & (angle > a - wide * 0.4) & (angle < a + 1.6 * wide)).sum() for a in starts]
        k = int(np.argmax(inside))
        if inside[k] < 0.006 * len(points):
            continue
        mid = starts[k] + 0.6 * wide
        for _ in range(4):
            on = ring & (np.abs(angle - mid) < 1.3 * wide)
            mid = (np.percentile(angle[on], 6) + np.percentile(angle[on], 94)) / 2
        y = (np.percentile(p[on, 1], 6) + np.percentile(p[on, 1], 94)) / 2
        return float(np.clip(mid, 5, 100)), float(np.degrees(np.arcsin(np.clip(-y / np.median(far[on]), -0.5, 0.5))))
    return None


def trouser_legs(body, points):
    """Which way trouser legs run, as (angle apart, angle forward), or None for skirts."""
    side, y, z = np.abs(points[:, 0]), points[:, 1], points[:, 2]
    high = body.measures.inseam
    hip = max(0.50 * body.rings[1, 1], 0.92 * body.leg_r)
    found = []
    for low in np.arange(0.08, 0.86, 0.06) * high:
        on = (z > low) & (z < low + 0.06 * high)
        if on.sum() < max(12, 0.002 * len(points)):
            continue
        a, b = np.percentile(side[on], (2, 97))
        # Trousers leave the middle free; the back of a coat or a skirt runs through it
        if (side[on] < 0.02).mean() > 0.01 or b - a > 0.30:
            continue  # cloth right across the middle: a skirt, or the crotch
        front, back = np.percentile(y[on], (3, 97))
        down = high + 0.015 * body.measures.height - low - 0.03 * high
        found.append(((a + b) / 2 - hip, 0.015 - (front + back) / 2, down))
    if len(found) < 3:
        return None
    out, ahead, down = np.array(found).T
    way = [float(np.degrees(np.arctan((v @ down) / (down @ down)))) for v in (out, ahead)]
    return float(np.clip(way[0], -2, 25)), float(np.clip(way[1], -12, 12))


def fit(points, start, count=3500):
    """The measurements and pose of a body that could be wearing the cloth whose
    points these are. Returns (measures, how far back it stands).

    Only the garment is looked at: the body has to be inside the cloth, fills it
    where it can, and stays near ordinary proportions where the cloth says nothing."""
    points = np.asarray(points, float)
    if len(points) > count:
        points = points[np.random.default_rng(0).choice(len(points), count, replace=False)]
    names = list(_SPREAD)
    usual = np.array([getattr(start, n) for n in names] + [0.0])
    sigma, most = np.array([*_SPREAD.values(), _TUCK]).T
    girth = make(start).girth
    n = len(points)

    def body_of(q):
        return Body(replace(start, **dict(zip(names, map(float, usual[:-1] + q[:-1] * sigma[:-1])))), girth)

    def miss(q, arms=True):
        body = body_of(q)
        p = points - (0, q[-1] * sigma[-1], 0)
        d = body.distance(p) if arms else body.trunk(p)
        inside = np.maximum(ROOM - d, 0) / 0.004 * np.sqrt(90 / n)
        loose = np.maximum(d, 0)
        loose = np.sqrt(loose / (loose + 0.03) * 7 / n)
        return np.concatenate([inside, loose, q])

    def settle(q, arms, rounds):
        r, damp = miss(q, arms), 1.0
        for _ in range(rounds):
            J = np.stack([(miss(q + e, arms) - r) / 0.05 for e in np.eye(len(q)) * 0.05], 1)
            step = linalg.solve(J.T @ J + damp * np.eye(len(q)), -J.T @ r)
            new = np.clip(q + np.clip(step, -1, 1), -most / sigma, most / sigma)
            s = miss(new, arms)
            if s @ s < r @ r:
                done = r @ r - s @ s < 1e-3 * (r @ r)
                q, r, damp = new, s, damp * 0.4
                if done:
                    break
            else:
                damp *= 5
        return q

    # The trunk first. Then arms and legs go down sleeves and trouser legs, rather than
    # beside them
    q = settle(np.zeros(len(usual)), False, 8)
    for _ in range(2):
        body, p = body_of(q), points - (0, q[-1] * sigma[-1], 0)
        ways = (("arm_angle", "arm_forward"), sleeves(body, p)), (("leg_angle", "leg_forward"), trouser_legs(body, p))
        for pair, way in ways:
            for name, value in zip(pair, way or ()):
                k = names.index(name)
                usual[k], q[k] = value, 0.0
                sigma[k], most[k] = (3.0, 9.0) if name.startswith("arm") else (1.0, 3.0)
        if not any(way for _pair, way in ways):
            break
        q = settle(q, True, 8)
    return body_of(q).measures, float(q[-1] * sigma[-1])


def make_way(points, body, cloth, wide=0.035, most=0.05):
    """Draw the skin in a little wherever cloth still dips below it. ``points`` are
    on the skin and ``cloth`` on the garment, both where the body stands."""
    deep = ROOM * 0.5 - body.distance(cloth)
    under = np.nonzero((deep > 0) & (deep < most))[0]
    if not len(under):
        return points
    # One spot per centimetre says it all: the deepest there
    cell = np.floor(cloth[under] / 0.01).astype(np.int64)
    order = np.lexsort((-deep[under], *cell.T))
    cell = cell[order]
    first = np.concatenate([[True], (cell[1:] != cell[:-1]).any(1)])
    spots = under[order][first]
    way = _slope(body, points)
    push = np.zeros(len(points))
    facing = _slope(body, cloth[spots])
    for a in range(0, len(points), 2000):
        part = slice(a, a + 2000)
        far = ((points[part, None] - cloth[None, spots]) ** 2).sum(-1)
        same = np.clip(way[part] @ facing.T * 2, 0, 1)  # not the arm's other side
        push[part] = (deep[spots] * 1.15 * np.exp(-far / (2 * wide ** 2)) * same).max(1)
    # Never as far as the middle of a hand or an arm: it would come out the other side
    thick = np.zeros(len(points))
    for share in (0.25, 0.5, 0.75, 1.0):
        thick = np.maximum(thick, -body.distance(points - way * (push * share)[:, None]))
    return points - way * np.minimum(push, 0.7 * thick)[:, None]
