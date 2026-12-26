"""What is under the mouse, for the sewing tools."""

import numpy as np

from . import drawing

PICK_RADIUS = 18.0  # pixels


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


class Picker:
    """Caches stored outlines and segments as arrays."""

    def __init__(self, scene):
        self.scene = scene
        self.key = None

    def _refresh(self):
        if self.key == drawing.version():
            return
        self.key = drawing.version()
        props = self.scene.stitcher
        starts, ends, owner = [], [], []
        for seg in props.seam_segments:
            pts = [tuple(v.world_co) for v in seg.vertices if v.vertex_index >= 0]
            starts += pts[:-1]
            ends += pts[1:]
            owner += [seg.segment_id] * max(0, len(pts) - 1)
        self.edges = (np.array(starts).reshape(-1, 3), np.array(ends).reshape(-1, 3))
        self.owner = np.array(owner, dtype=np.int64)
        verts, where = [], []
        for bounds in props.object_boundaries:
            for loop in bounds.loops:
                for i, v in enumerate(loop.vertices):
                    verts.append(tuple(v.world_co))
                    where.append((bounds.object_name, loop.loop_id, i))
        self.verts, self.where = np.array(verts).reshape(-1, 3), where

    def segment(self, view, radius=PICK_RADIUS):
        """Id of the segment under the mouse, the front one if they overlap."""
        self._refresh()
        if not len(self.owner):
            return None
        region, rv3d, mouse = view
        size = (region.width, region.height)
        a, za = project(rv3d.perspective_matrix, *size, self.edges[0])
        b, zb = project(rv3d.perspective_matrix, *size, self.edges[1])
        m = np.array(mouse, dtype=np.float64)
        ab = b - a
        t = np.clip(((m - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
        dist = np.linalg.norm(a + ab * t[:, None] - m, axis=1)
        dist = np.where(np.isfinite(dist), dist, np.inf)
        if dist.min() > radius:
            return None
        close = np.flatnonzero(dist <= dist.min() + 3.0)
        depth = np.fmin(za, zb)[close]
        return int(self.owner[close[np.argmin(depth)]])

    def vertex(self, view, radius=PICK_RADIUS, loop=None):
        """(object name, loop id, position) of the outline vertex under the mouse."""
        self._refresh()
        if not self.where:
            return None
        region, rv3d, mouse = view
        px, depth = project(rv3d.perspective_matrix, region.width, region.height, self.verts)
        dist = np.linalg.norm(px - np.array(mouse, dtype=np.float64), axis=1)
        dist = np.where(np.isfinite(dist), dist, np.inf)
        if loop is not None:
            mine = np.array([w[:2] == loop for w in self.where])
            dist = np.where(mine, dist, np.inf)
        if dist.min() > radius:
            return None
        close = np.flatnonzero(dist <= dist.min() + 3.0)
        return self.where[int(close[np.argmin(depth[close])])]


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
