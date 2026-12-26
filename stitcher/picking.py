"""What is under the mouse, for the sewing tools."""

from typing import NamedTuple

import numpy as np

from . import drawing, flat
from .outline import all_outlines

PICK_RADIUS = 18.0  # pixels
SNAP_RADIUS = 9.0


class View(NamedTuple):
    """Where the mouse is: a 3D view, or the 2D pattern sheet."""

    region: object
    rv3d: object  # region data, or a flat.FlatView
    mouse: tuple

    @property
    def flat(self):
        return isinstance(self.rv3d, flat.FlatView)


def view_under_mouse(context, event):
    """The view under the mouse, in any area of the window, or None.

    Tools are started from the sidebar, so the event's own region cannot be
    trusted. Panels drawn over the view do not count as the view.
    """
    x, y = event.mouse_x, event.mouse_y
    screen = context.window.screen if context.window else None
    for area in screen.areas if screen else ():
        if not (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height):
            continue
        sheet = flat.is_window(area)
        if area.type != "VIEW_3D" and not sheet:
            return None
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
        data = flat.FlatView(window) if sheet else area.spaces.active.region_3d
        return View(window, data, (x - window.x, y - window.y))
    return None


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
        sheet = flat.sheet(self.scene) if flat.windows() else {}
        key = (drawing.version(), visible, flat.version() if sheet else None)
        if self.key == key:
            return
        self.key = key
        props = self.scene.stitcher
        joined = {
            r.segment_id
            for p in self.scene.sew_pairs if p.is_sewn
            for g in (p.group_a, p.group_b) for r in g
        }
        starts, ends, self.owner = [], [], []
        flat_starts, flat_ends = [], []
        nowhere = np.full((0, 3), np.nan)

        def on_sheet(name, indices):
            garment = sheet.get(name)
            return garment.line(indices) if garment else np.full((len(indices), 3), np.nan)

        self.arcs = {}
        for seg in props.seam_segments:
            if seg.segment_id in joined or seg.object_name not in visible:
                continue
            refs = [v for v in seg.vertices if v.vertex_index >= 0]
            pts = np.array([tuple(v.world_co) for v in refs])
            if len(pts) < 2:
                continue
            laid = on_sheet(seg.object_name, [v.vertex_index for v in refs])
            flat_starts.append(laid[:-1])
            flat_ends.append(laid[1:])
            starts.append(pts[:-1])
            ends.append(pts[1:])
            self.arcs[seg.segment_id] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            self.owner += [(seg.segment_id, k) for k in range(len(pts) - 1)]
        blank = [np.zeros((0, 3))]
        self.edges = np.concatenate(starts or blank), np.concatenate(ends or blank)
        self.flat_edges = np.concatenate(flat_starts or [nowhere]), np.concatenate(flat_ends or [nowhere])

        self.outlines = {k: o for k, o in all_outlines(props).items() if k[0] in visible}
        starts, ends, self.edge_of = [], [], []
        flat_starts, flat_ends = [], []
        for key, o in self.outlines.items():
            pts = np.array(o.points)
            o.flat = on_sheet(key[0], o.indices)
            flat_starts.append(o.flat if o.closed else o.flat[:-1])
            flat_ends.append(np.roll(o.flat, -1, axis=0) if o.closed else o.flat[1:])
            starts.append(pts if o.closed else pts[:-1])
            ends.append(np.roll(pts, -1, axis=0) if o.closed else pts[1:])
            self.edge_of += [(key, i) for i in range(len(starts[-1]))]
        self.outline_edges = np.concatenate(starts or blank), np.concatenate(ends or blank)
        self.flat_outline_edges = np.concatenate(flat_starts or [nowhere]), np.concatenate(flat_ends or [nowhere])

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
        dist, t, depth = _closest(view, *(self.flat_edges if view.flat else self.edges))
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
        dist, t, depth = _closest(view, *(self.flat_outline_edges if view.flat else self.outline_edges))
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
                [(o.flat if view.flat else o.points)[k] for k in self.snaps[found]],
            )
            away = np.nan_to_num(np.linalg.norm(px - np.array(mouse), axis=1), nan=np.inf)
            if away.min() < SNAP_RADIUS:
                position = float(self.snaps[found][int(np.argmin(away))])
        return o, position


def pixels_from(view, point):
    """Distance on screen from the mouse to a ``flat.Spot`` (or, in 3D, any point)."""
    region, rv3d, mouse = view
    if view.flat:
        point = getattr(point, "flat", None)
        if point is None:
            return float("inf")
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
    if not seg:
        return flat.Line()
    return flat.line_of(seg.object_name, [v.vertex_index for v in seg.vertices],
                        [tuple(v.world_co) for v in seg.vertices])
