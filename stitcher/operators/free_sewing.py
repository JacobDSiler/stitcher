"""Free Sewing: sew any stretch of outline, ignoring segment points."""

import bpy

from .. import identity, properties, stitching
from ..detection import loop_path
from ..drawing import sew_indicators
from ..picking import find_loop
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import ViewportTool


def path_length(loop, path):
    from mathutils import Vector

    points = [Vector(loop.vertices[i].world_co) for i in path]
    return sum((b - a).length for a, b in zip(points, points[1:]))


def best_path(loop, start, end, long_way=False):
    """Round the outline from start to end, the short way unless told not to."""
    n = len(loop.vertices)
    paths = [loop_path(n, loop.is_closed, start, end, f) for f in (True, False)]
    paths.sort(key=lambda p: path_length(loop, p))
    return paths[1 if long_way and loop.is_closed else 0]


def add_free_segment(context, object_name, loop_id, path):
    props = context.scene.stitcher
    obj = bpy.data.objects.get(object_name)
    loop = find_loop(props, object_name, loop_id)
    indices = [loop.vertices[i].vertex_index for i in path]
    seg = properties.add_segment(props, obj, indices, identity.read_uids(obj), loop_id)
    return seg.segment_id


class STITCHER_OT_free_sewing(ViewportTool, bpy.types.Operator):
    """Draw a stretch along one outline, then the stretch it is sewn to"""

    bl_idname = "stitcher.free_sewing"
    bl_label = "Free Sewing"
    bl_options = {"REGISTER", "UNDO"}

    def on_start(self, context):
        self.done = []       # finished stretches: (object, loop, path)
        self.start = None    # (object, loop, position)
        self.end = None
        self.long_way = False

    def hint(self, context):
        step = 2 * len(self.done) + (1 if self.start else 0)
        text = (
            "Click where the first stretch starts",
            "Click where the first stretch ends",
            "Click where the second stretch starts (it meets the first start)",
            "Click where the second stretch ends",
        )[step]
        if self.start and self.end:
            loop = find_loop(context.scene.stitcher, *self.start[:2])
            length = path_length(loop, self._path(loop))
            text += f"   |   {length * 100:.1f} cm"
            if self.done:
                other = find_loop(context.scene.stitcher, *self.done[0][:2])
                text += f" of {path_length(other, self.done[0][2]) * 100:.1f} cm"
        return text + "   |   D: Go the other way   |   Backspace: Step back   |   Esc: Done"

    def _path(self, loop):
        return best_path(loop, self.start[2], self.end[2], self.long_way)

    def _show(self, context):
        props = context.scene.stitcher
        shown = [[], []]
        for k, (name, loop_id, path) in enumerate(self.done):
            loop = find_loop(props, name, loop_id)
            shown[k] = [tuple(loop.vertices[i].world_co) for i in path]
        if self.start and self.end:
            loop = find_loop(props, *self.start[:2])
            shown[len(self.done)] = [tuple(loop.vertices[i].world_co) for i in self._path(loop)]
        sew_indicators.live["side_a"][:] = [shown[0]] if shown[0] else []
        sew_indicators.live["side_b"][:] = [shown[1]] if shown[1] else []

    def on_move(self, context, view):
        loop = self.start[:2] if self.start else None
        hit = self.picker.vertex(view, radius=60 if loop else 18, loop=loop)
        if self.start:
            self.end = hit
        props = context.scene.stitcher
        sew_indicators.live["points"][:] = (
            [tuple(find_loop(props, *hit[:2]).vertices[hit[2]].world_co)] if hit else []
        )
        self._show(context)
        self._show_hint(context)

    def on_click(self, context, view):
        self.on_move(context, view)
        if self.start is None:
            self.start = self.picker.vertex(view)
            self.long_way = False
            return "KEEP"
        if self.end is None or self.end[2] == self.start[2]:
            return "KEEP"
        loop = find_loop(context.scene.stitcher, *self.start[:2])
        self.done.append((*self.start[:2], self._path(loop)))
        self.start = self.end = None
        if len(self.done) == 2:
            ids = [add_free_segment(context, *stretch) for stretch in self.done]
            stitching.create_pair(context.scene, [ids[0]], [ids[1]], is_reversed=False)
            self.changed = True
            self.done = []
        self._show(context)
        return "KEEP"

    def on_key(self, context, event):
        if event.type in {"RET", "NUMPAD_ENTER"}:
            return "FINISH"
        if event.type == "D":
            self.long_way = not self.long_way
        elif event.type == "BACK_SPACE":
            if self.start:
                self.start = self.end = None
            elif self.done:
                self.done.pop()
        else:
            return None
        self._show(context)
        return "KEEP"


classes = (STITCHER_OT_free_sewing,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
