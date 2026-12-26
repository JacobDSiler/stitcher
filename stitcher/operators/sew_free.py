"""Sew Segments: click one segment, click its partner. And Sew All."""

import bpy

from .. import stitching
from ..drawing import sew_indicators, tag_dirty
from ..picking import segment_points
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import ViewportTool


class STITCHER_OT_sew_segments(ViewportTool, bpy.types.Operator):
    """Click a segment, then the segment it is sewn to"""

    bl_idname = "stitcher.sew_segments"
    bl_label = "Sew Segments"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.stitcher.seam_segments) > 1

    def on_start(self, context):
        self.first = None
        self.last_pair = -1

    def hint(self, context):
        if self.first is None:
            text = "Click the first segment"
        else:
            text = "Click the segment to sew it to"
        if self.last_pair >= 0:
            text += "   |   F: Flip the last sewing"
        return text + "   |   Enter or Esc: Done"

    def on_move(self, context, view):
        self.highlight_segment(context, view)

    def on_click(self, context, view):
        hit = self.picker.segment(view)
        if hit is None:
            return "KEEP"
        if self.first is None:
            self.first = hit
            sew_indicators.live["side_a"][:] = [segment_points(context.scene.stitcher, hit)]
            return "KEEP"
        if hit != self.first:
            if stitching.create_pair(context.scene, [self.first], [hit]) is not None:
                self.last_pair = len(context.scene.sew_pairs) - 1
                self.changed = True
        self.first = None
        sew_indicators.live["side_a"].clear()
        return "KEEP"

    def on_key(self, context, event):
        if event.type in {"RET", "NUMPAD_ENTER"}:
            return "FINISH"
        if event.type == "F" and 0 <= self.last_pair < len(context.scene.sew_pairs):
            pair = context.scene.sew_pairs[self.last_pair]
            pair.is_reversed = not pair.is_reversed
            tag_dirty()
            return "KEEP"
        return None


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
