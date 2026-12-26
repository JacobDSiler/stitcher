"""Edit Sewing: click a sewing to flip, delete or sew it."""

import bpy

from .. import stitching
from ..drawing import sew_indicators, tag_dirty
from ..picking import segment_points
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import ViewportTool


def pairs_using(scene, segment_id):
    return [
        i for i, p in enumerate(scene.sew_pairs)
        if not p.is_sewn
        and any(r.segment_id == segment_id for g in (p.group_a, p.group_b) for r in g)
    ]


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

    def hint(self, context):
        if self.index < 0:
            return "Click a sewing   |   Esc: Done"
        pair = context.scene.sew_pairs[self.index]
        a, b = stitching.pair_lengths(context.scene.stitcher, pair)
        return (
            f"{a * 100:.1f} cm to {b * 100:.1f} cm   |   F: Flip direction   |   X: Delete"
            "   |   S: Sew this one   |   Enter or Esc: Done"
        )

    def on_move(self, context, view):
        self.highlight_segment(context, view)

    def _show(self, context):
        pair = context.scene.sew_pairs[self.index] if self.index >= 0 else None
        for name, group in (("side_a", "group_a"), ("side_b", "group_b")):
            sew_indicators.live[name][:] = [
                segment_points(context.scene.stitcher, r.segment_id) for r in getattr(pair, group)
            ] if pair else []

    def on_click(self, context, view):
        hit = self.picker.segment(view)
        options = pairs_using(context.scene, hit) if hit is not None else []
        # Clicking again steps through sewings that share a segment.
        if self.index in options:
            self.index = options[(options.index(self.index) + 1) % len(options)]
        else:
            self.index = options[0] if options else -1
        self._show(context)
        return "KEEP"

    def on_key(self, context, event):
        if event.type in {"RET", "NUMPAD_ENTER"}:
            return "FINISH"
        if self.index < 0:
            return None
        pairs = context.scene.sew_pairs
        if event.type == "F":
            pairs[self.index].is_reversed = not pairs[self.index].is_reversed
            tag_dirty()
        elif event.type in {"X", "DEL"}:
            pairs.remove(self.index)
            self.index = -1
            tag_dirty()
        elif event.type == "S":
            stats = stitching.sew_pairs(context, [pairs[self.index]])
            self.report({"INFO"}, stats.message())
            self.index = -1
        else:
            return None
        self.changed = True
        self._show(context)
        return "KEEP"


classes = (STITCHER_OT_edit_sewing,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
