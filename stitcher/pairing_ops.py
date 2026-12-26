"""Pairing segments from the sidebar, and per-sewing buttons."""

import bpy
from bpy.props import IntProperty

from . import stitching
from .drawing import tag_dirty
from .reg import safe_register_classes, safe_unregister_classes


class STITCHER_OT_begin_pairing(bpy.types.Operator):
    """Pair segments by clicking them in the list below"""

    bl_idname = "stitcher.begin_pairing"
    bl_label = "Panel Pair Mode"

    def execute(self, context):
        props = context.scene.stitcher
        props.pair_select_mode = not props.pair_select_mode
        props.pair_first_segment = -1
        return {"FINISHED"}


class STITCHER_OT_set_pair_segment(bpy.types.Operator):
    """Use this segment for the sewing"""

    bl_idname = "stitcher.set_pair_segment"
    bl_label = "Pick Segment"
    bl_options = {"REGISTER", "UNDO"}

    segment_id: IntProperty()

    def execute(self, context):
        props = context.scene.stitcher
        if props.pair_first_segment in (-1, self.segment_id):
            props.pair_first_segment = self.segment_id
            return {"FINISHED"}
        pair = stitching.create_pair(context.scene, [props.pair_first_segment], [self.segment_id])
        props.pair_first_segment = -1
        return {"FINISHED"} if pair is not None else {"CANCELLED"}


class _PairOperator:
    bl_options = {"REGISTER", "UNDO"}
    pair_index: IntProperty()

    def pair(self, context):
        pairs = context.scene.sew_pairs
        if 0 <= self.pair_index < len(pairs) and not pairs[self.pair_index].is_sewn:
            return pairs[self.pair_index]
        return None


class STITCHER_OT_stitch_pair(_PairOperator, bpy.types.Operator):
    """Join the mesh along this sewing"""

    bl_idname = "stitcher.stitch_pair"
    bl_label = "Sew"

    pair_index: IntProperty()

    def execute(self, context):
        pair = self.pair(context)
        if pair is None:
            return {"CANCELLED"}
        stats = stitching.sew_pairs(context, [pair])
        self.report({"INFO"} if stats.pairs else {"WARNING"}, stats.message())
        return {"FINISHED"} if stats.pairs else {"CANCELLED"}


class STITCHER_OT_flip_pair(_PairOperator, bpy.types.Operator):
    """Sew this pair the other way round"""

    bl_idname = "stitcher.flip_pair"
    bl_label = "Flip"

    pair_index: IntProperty()

    def execute(self, context):
        pair = self.pair(context)
        if pair is None:
            return {"CANCELLED"}
        pair.is_reversed = not pair.is_reversed
        tag_dirty()
        return {"FINISHED"}


class STITCHER_OT_unpair(_PairOperator, bpy.types.Operator):
    """Delete this sewing. The segments stay"""

    bl_idname = "stitcher.unpair"
    bl_label = "Delete Sewing"

    pair_index: IntProperty()

    def execute(self, context):
        if self.pair(context) is None:
            return {"CANCELLED"}
        context.scene.sew_pairs.remove(self.pair_index)
        tag_dirty()
        return {"FINISHED"}


class STITCHER_OT_stitch_all(bpy.types.Operator):
    """Join the mesh along every sewing that is not joined yet"""

    bl_idname = "stitcher.stitch_all"
    bl_label = "Sew All"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not bpy.ops.stitcher.sew_all_v2.poll():
            return {"CANCELLED"}
        return bpy.ops.stitcher.sew_all_v2()


classes = (
    STITCHER_OT_begin_pairing,
    STITCHER_OT_set_pair_segment,
    STITCHER_OT_stitch_pair,
    STITCHER_OT_flip_pair,
    STITCHER_OT_unpair,
    STITCHER_OT_stitch_all,
)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
