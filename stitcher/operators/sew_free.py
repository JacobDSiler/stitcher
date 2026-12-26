"""Segment Sewing: whole segments, 1:1 and 1:N. And Sew All."""

import bpy

from .. import properties, stitching
from ..drawing import sew_indicators
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import PairMaker, over_an_inch, segment_line


class SegmentTool(PairMaker):
    """Pieces are (segment id, flipped): sewn from the end you clicked near."""

    def on_start(self, context):
        super().on_start(context)
        self.hover = None

    def hint(self, context):
        return (
            f"Click the {self.side_name()} segment, near the end where sewing should start"
            + self.tail_hint()
        )

    def _length(self, context, pieces):
        props = context.scene.stitcher
        return sum(properties.resolve_segment_ref(props, i).total_length for i, _f in pieces)

    def pick(self, view):
        hit = self.picker.segment_at(view)
        if hit is None:
            return None
        return hit[0], hit[1] > 0.5

    def on_move(self, context, view, event):
        self.hover = self.pick(view)
        live = sew_indicators.live
        live["hover"][:] = [segment_line(context, *self.hover)] if self.hover else []
        live["label"].clear()
        if self.hover:
            length = self._length(context, [self.hover])
            text, warn = f"{length * 100:.1f} cm", False
            if self.side == 1:
                gap = self._length(context, self.sides[1]) + length - self._length(context, self.sides[0])
                text += f"  ({gap * 100:+.1f})"
                warn = over_an_inch(gap)
            self.show_label(view, text, warn)

    def show_sides(self, context):
        for name, pieces in zip(("side_a", "side_b"), self.sides):
            sew_indicators.live[name][:] = [segment_line(context, *p) for p in pieces]

    def on_click(self, context, view, event):
        hit = self.pick(view)
        if hit is None:
            return "KEEP"
        mine, other = self.sides[self.side], self.sides[1 - self.side]
        if any(hit[0] == i for i, _f in other):
            return "KEEP"
        already = [p for p in mine if p[0] == hit[0]]
        if already:
            mine.remove(already[0])
            self.show_sides(context)
        else:
            mine.append(hit)
            self.piece_added(context, event.shift)
        sew_indicators.live["hover"].clear()
        return "KEEP"

    def make_pair(self, context):
        ids = [[i for i, _f in side] for side in self.sides]
        flips = [[f for _i, f in side] for side in self.sides]
        return stitching.create_pair(context.scene, *ids, flips=flips)

    def on_key(self, context, event):
        return self.on_ctrl_b(context, event) or super().on_key(context, event)


class STITCHER_OT_sew_segments(SegmentTool, bpy.types.Operator):
    """Click a segment, then the one it is sewn to. Hold Shift to sew it to several (N)"""

    bl_idname = "stitcher.sew_segments"
    bl_label = "Segment Sewing"
    bl_options = {"REGISTER", "UNDO"}


class STITCHER_OT_sew_all_v2(bpy.types.Operator):
    """Join the mesh along every sewing that is not joined yet"""

    bl_idname = "stitcher.sew_all_v2"
    bl_label = "Sew All"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(not p.is_sewn for p in context.scene.sew_pairs)

    def execute(self, context):
        stats = stitching.sew_pairs(context)
        self.report({"INFO"} if stats.pairs and not stats.failed else {"WARNING"}, stats.message())
        return {"FINISHED"} if stats.pairs else {"CANCELLED"}


classes = (STITCHER_OT_sew_segments, STITCHER_OT_sew_all_v2)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
