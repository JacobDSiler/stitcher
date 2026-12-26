"""What is under the mouse, for the sewing tools."""

import numpy as np

from . import drawing
from .outline import all_outlines

PICK_RADIUS = 18.0  # pixels
SNAP_RADIUS = 9.0


def view_under_mouse(context, event):
    """(region, region_data, (x, y)) of the 3D view under the mouse, or None.

    Tools are started from the sidebar, so the event's own region cannot be
    trusted. Panels drawn over the view do not count as the view.
    """
    area = context.area
    if area is None or area.type != "VIEW_3D":
        return None
    x, y = event.mouse_x, event.mouse_y
    window = None
    for region in area.regions:
        inside = region.x <= x < region.x + region.width and region.y <= y < region.y + region.height
        if not inside or region.width <= 1:
            continue
        if region.type == "WINDOW":
            window = region
        elif region.type in {"UI", "TOOLS", "HEADER", "TOOL_HEADER"}:
            return None
    if window is None:
        return None
    return window, context.space_data.region_3d, (x - window.x, y - window.y)


def project(matrix, width, height, points):
    """World points to pixels, plus depth. Points behind the view get NaN."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    clip = np.c_[p, np.ones(len(p))] @ np.asarray(matrix, dtype=np.float64).T
    w = np.where(clip[:, 3] > 1e-9, clip[:, 3], np.nan)
    ndc = clip[:, :3] / w[:, None]
    return np.c_[(ndc[:, 0] + 1) * width / 2, (ndc[:, 1] + 1) * height / 2], ndc[:, 2]


def _closest(view, starts, ends):
    """Per edge: distance to the mouse in pixels, share along it, depth."""
    region, rv3d, mouse = view
    m = np.array(mouse, dtype=np.float64)
    sides = []
    matrix = np.asarray(rv3d.perspective_matrix, dtype=np.float64)
    for points in (starts, ends):
        clip = np.c_[points, np.ones(len(points))] @ matrix.T
        w = np.where(clip[:, 3] > 1e-9, clip[:, 3], np.nan)
        px = (clip[:, :2] / w[:, None] + 1) * (region.width / 2, region.height / 2)
        sides.append((px, clip[:, 2] / w, w))
    (a, za, wa), (b, zb, wb) = sides
    ab = b - a
    t = np.clip(((m - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
    dist = np.linalg.norm(a + ab * t[:, None] - m, axis=1)
    depth = za + (zb - za) * t
    # Halfway on screen is not halfway along the edge in perspective.
    t = (t / wb) / ((1 - t) / wa + t / wb)
    return np.where(np.isfinite(dist), dist, np.inf), np.nan_to_num(t), depth


def _front(dist, depth, radius):
    """Index of the nearest edge, the one in front if several are as near."""
    if not len(dist) or dist.min() > radius:
        return None
    close = np.flatnonzero(dist <= dist.min() + 2.0)
    return int(close[np.argmin(depth[close])])


class Picker:
    """Caches stored outlines and segments as arrays."""

    def __init__(self, scene):
        self.scene = scene
        self.key = None

    def refresh(self):
        visible = drawing.visible_objects(self.scene)
        if self.key == (drawing.version(), visible):
            return
        self.key = (drawing.version(), visible)
        props = self.scene.stitcher
        joined = {
            r.segment_id
            for p in self.scene.sew_pairs if p.is_sewn
            for g in (p.group_a, p.group_b) for r in g
        }
        starts, ends, self.owner = [], [], []
        self.arcs = {}
        for seg in props.seam_segments:
            if seg.segment_id in joined or seg.object_name not in visible:
                continue
            pts = np.array([tuple(v.world_co) for v in seg.vertices if v.vertex_index >= 0])
            if len(pts) < 2:
                continue
            starts.append(pts[:-1])
            ends.append(pts[1:])
            self.arcs[seg.segment_id] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            self.owner += [(seg.segment_id, k) for k in range(len(pts) - 1)]
        blank = [np.zeros((0, 3))]
        self.edges = np.concatenate(starts or blank), np.concatenate(ends or blank)

        self.outlines = {k: o for k, o in all_outlines(props).items() if k[0] in visible}
        starts, ends, self.edge_of = [], [], []
        for key, o in self.outlines.items():
            pts = np.array(o.points)
            starts.append(pts if o.closed else pts[:-1])
            ends.append(np.roll(pts, -1, axis=0) if o.closed else pts[1:])
            self.edge_of += [(key, i) for i in range(len(starts[-1]))]
        self.outline_edges = np.concatenate(starts or blank), np.concatenate(ends or blank)

        # Places worth snapping to: segment points and the ends of seams.
        paired = drawing.paired_segments(self.scene)
        snap = {(p.object_name, p.uid) for p in props.seam_points}
        for seg in props.seam_segments:
            if seg.segment_id in paired and len(seg.vertices):
                snap |= {(seg.object_name, seg.vertices[i].uid) for i in (0, -1)}
        self.snaps = {
            key: [i for i, uid in enumerate(o.uids) if (key[0], uid) in snap]
            for key, o in self.outlines.items()
        }

    def segment_at(self, view, radius=PICK_RADIUS):
        """(segment id, share along it) under the mouse, or None."""
        self.refresh()
        dist, t, depth = _closest(view, *self.edges)
        hit = _front(dist, depth, radius)
        if hit is None:
            return None
        seg_id, k = self.owner[hit]
        arc = self.arcs[seg_id]
        return seg_id, float((arc[k] + (arc[k + 1] - arc[k]) * t[hit]) / (arc[-1] or 1.0))

    def segment(self, view, radius=PICK_RADIUS):
        hit = self.segment_at(view, radius)
        return hit[0] if hit else None

    def place(self, view, key=None, radius=PICK_RADIUS, snap=True):
        """(outline, position) under the mouse, anywhere along an edge.

        ``key`` limits the search to one outline.
        """
        self.refresh()
        dist, t, depth = _closest(view, *self.outline_edges)
        if key is not None:
            dist = np.where([k == key for k, _i in self.edge_of], dist, np.inf)
        hit = _front(dist, depth, radius)
        if hit is None:
            return None
        found, i = self.edge_of[hit]
        o = self.outlines[found]
        position = i + min(float(t[hit]), 1 - 1e-9)
        if snap and self.snaps[found]:
            region, rv3d, mouse = view
            px, _z = project(
                rv3d.perspective_matrix, region.width, region.height,
                [o.points[k] for k in self.snaps[found]],
            )
            away = np.nan_to_num(np.linalg.norm(px - np.array(mouse), axis=1), nan=np.inf)
            if away.min() < SNAP_RADIUS:
                position = float(self.snaps[found][int(np.argmin(away))])
        return o, position


def pixels_from(view, point):
    region, rv3d, mouse = view
    px, _z = project(rv3d.perspective_matrix, region.width, region.height, [tuple(point)])
    gap = float(np.linalg.norm(px[0] - np.array(mouse)))
    return gap if np.isfinite(gap) else float("inf")


def find_loop(props, object_name, loop_id):
    for bounds in props.object_boundaries:
        if bounds.object_name == object_name:
            for loop in bounds.loops:
                if loop.loop_id == loop_id:
                    return loop
    return None


def segment_points(props, segment_id):
    from .properties import resolve_segment_ref

    seg = resolve_segment_ref(props, segment_id)
    return [tuple(v.world_co) for v in seg.vertices] if seg else []
