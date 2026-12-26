"""Group Sew: several segments on one side, several on the other."""

import bpy

from .. import stitching
from ..drawing import sew_indicators
from ..picking import segment_points
from ..reg import safe_register_classes, safe_unregister_classes
from .modal_tool import ViewportTool


class STITCHER_OT_sew_group(ViewportTool, bpy.types.Operator):
    """Sew a chain of segments to another chain, matched along their total length"""

    bl_idname = "stitcher.sew_group"
    bl_label = "Group Sew"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.stitcher.seam_segments) > 1

    def on_start(self, context):
        self.sides = [[], []]
        self.side = 0

    def hint(self, context):
        name = "first" if self.side == 0 else "second"
        return (
            f"Click the {name} group's segments in order ({len(self.sides[self.side])} picked)"
            "   |   Click again: Unpick   |   Enter: Next   |   Esc: Done"
        )

    def on_move(self, context, view):
        self.highlight_segment(context, view)

    def _show(self, context):
        props = context.scene.stitcher
        for name, ids in zip(("side_a", "side_b"), self.sides):
            sew_indicators.live[name][:] = [segment_points(props, i) for i in ids]

    def on_click(self, context, view):
        hit = self.picker.segment(view)
        if hit is not None and hit not in self.sides[1 - self.side]:
            picked = self.sides[self.side]
            picked.remove(hit) if hit in picked else picked.append(hit)
            self._show(context)
        return "KEEP"

    def on_key(self, context, event):
        if event.type not in {"RET", "NUMPAD_ENTER"}:
            return None
        if not self.sides[self.side]:
            return "FINISH" if self.side == 0 else "KEEP"
        if self.side == 0:
            self.side = 1
            return "KEEP"
        if stitching.create_pair(context.scene, *self.sides) is not None:
            self.changed = True
        self.sides, self.side = [[], []], 0
        self._show(context)
        return "KEEP"


classes = (STITCHER_OT_sew_group,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
