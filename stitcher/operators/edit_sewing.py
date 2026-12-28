"""Edit Sewing: click a sewing, then drag its ends, reverse, delete or sew it."""

import bpy

from .. import identity, outline, properties, stitching
from ..drawing import sew_indicators, tag_dirty
from ..flat import Spot
from ..outline import Stretch, stretch_of_segment
from ..picking import pixels_from
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import ViewportTool, over_an_inch, segment_line

HANDLE_RADIUS = 14.0  # pixels


def pairs_using(scene, segment_id):
    return [
        i for i, p in enumerate(scene.sew_pairs)
        if not p.is_sewn
        and any(r.segment_id == segment_id for g in (p.group_a, p.group_b) for r in g)
    ]


def line_end(line, end):
    spot = Spot(line[end])
    spot.flat = line.flat[end] if line.flat is not None else None
    return spot


def resize_segment(context, segment_id, stretch):
    """Move a sewn segment's ends. It keeps its id, so the sewing keeps it."""
    from .. import detection

    props = context.scene.stitcher
    run = outline.materialize(context, [stretch])[0]
    seg = properties.resolve_segment_ref(props, segment_id)
    obj = bpy.data.objects[stretch.outline.object_name]
    index_of = identity.index_map(obj)
    seg.vertices.clear()
    properties.fill_vertices(seg.vertices, obj, [index_of[u] for u in run], identity.read_uids(obj))
    seg.total_length = properties.segment_length(seg)
    detection.rebuild_segments(context.scene)


class STITCHER_OT_edit_sewing(ViewportTool, bpy.types.Operator):
    """Click a sewing to change it. Sewings already joined cannot be edited"""

    bl_idname = "stitcher.edit_sewing"
    bl_label = "Edit Sewing"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(not p.is_sewn for p in context.scene.sew_pairs)

    def on_start(self, context):
        self.index = -1
        self.drag = None  # (segment id, stretch being drawn, dragging its start?)

    def has_work(self, context):
        return self.poll(context)

    def hint(self, context):
        if self.index < 0:
            return "Click a sewing"
        return "Drag an end to change its length   |   Ctrl+B or F: Reverse   |   Delete: Remove   |   S: Sew this one"

    def refs(self, context):
        if self.index < 0:
            return []
        pair = context.scene.sew_pairs[self.index]
        return [
            (name, r.segment_id, (pair.is_directed and r.is_flipped) != (name == "side_b" and pair.is_reversed))
            for name, group in (("side_a", pair.group_a), ("side_b", pair.group_b)) for r in group
        ]

    def show(self, context):
        live = sew_indicators.live
        for name in ("side_a", "side_b", "points", "label"):
            live[name].clear()
        for name, seg_id, flipped in self.refs(context):
            line = segment_line(context, seg_id, flipped)
            if self.drag and self.drag[0] == seg_id:
                line = self.drag[1].polyline()
                line = line.back() if self.drag[2] != flipped else line
            live[name].append(line)
            live["points"] += [line_end(line, 0), line_end(line, -1)]

    def lengths(self, context):
        pair = context.scene.sew_pairs[self.index]
        a, b = stitching.pair_lengths(context.scene.stitcher, pair)
        if self.drag:
            seg = properties.resolve_segment_ref(context.scene.stitcher, self.drag[0])
            change = self.drag[1].length - seg.total_length
            if any(r.segment_id == self.drag[0] for r in pair.group_a):
                a += change
            else:
                b += change
        return a, b

    def on_move(self, context, view, event):
        live = sew_indicators.live
        if self.drag:
            _seg, s, _start = self.drag
            hit = self.picker.place(view, key=s.outline.key, radius=float("inf"), snap=not event.ctrl)
            if hit:
                s.travel = s.outline.follow(s.start, s.travel, hit[1])
            self.show(context)
        else:
            hover = self.picker.segment(view)
            usable = hover is not None and pairs_using(context.scene, hover)
            live["plain"][:] = [segment_line(context, hover)] if usable else []
        if self.index >= 0:
            a, b = self.lengths(context)
            self.show_label(view, f"{a * 100:.1f} cm to {b * 100:.1f} cm", over_an_inch(a - b))

    def on_click(self, context, view, event):
        for _name, seg_id, _flipped in self.refs(context):
            seg = properties.resolve_segment_ref(context.scene.stitcher, seg_id)
            line = segment_line(context, seg_id)
            for at_start, end in ((True, 0), (False, -1)):
                if pixels_from(view, line_end(line, end)) > HANDLE_RADIUS:
                    continue
                self.picker.refresh()
                s = stretch_of_segment(self.picker.outlines, seg)
                if s is None:
                    continue
                if at_start:  # hold the far end still and draw back to the mouse
                    s = Stretch(s.outline, s.end, -s.travel)
                self.drag = (seg_id, s, at_start)
                return "KEEP"
        hit = self.picker.segment(view)
        options = pairs_using(context.scene, hit) if hit is not None else []
        # Clicking again steps through sewings that share a segment.
        if self.index in options:
            self.index = options[(options.index(self.index) + 1) % len(options)]
        else:
            self.index = options[0] if options else -1
        self.show(context)
        return "KEEP"

    def on_release(self, context, view, event):
        if not self.drag:
            return None
        seg_id, s, at_start = self.drag
        self.drag = None
        old = properties.resolve_segment_ref(context.scene.stitcher, seg_id).total_length
        if s.length > 1e-3 * s.outline.total and abs(s.length - old) > 1e-6:
            if at_start:
                s = Stretch(s.outline, s.end, -s.travel)
            resize_segment(context, seg_id, s)
            self.changed = True
        self.show(context)
        return "KEEP"

    def on_escape(self, context):
        if self.drag:
            self.drag = None
        elif self.index >= 0:
            self.index = -1
        else:
            return False
        self.show(context)
        return True

    def on_key(self, context, event):
        if event.type in {"RET", "NUMPAD_ENTER"}:
            return "FINISH"
        if self.index < 0 or self.drag:
            return None
        pairs = context.scene.sew_pairs
        if event.type == "F" or (event.type == "B" and event.ctrl):
            pairs[self.index].is_reversed = not pairs[self.index].is_reversed
            tag_dirty()
        elif event.type in {"X", "DEL", "BACK_SPACE"}:
            stitching.remove_pair(context.scene, self.index)
            self.index = -1
        elif event.type == "S" and not event.ctrl:
            stats = stitching.sew_pairs(context, [pairs[self.index]])
            self.report({"INFO"}, stats.message())
            self.index = -1
        else:
            return None
        self.changed = True
        self.show(context)
        return "KEEP"


classes = (STITCHER_OT_edit_sewing,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
