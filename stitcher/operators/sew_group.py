"""M:N Segment Sewing: several segments to several others."""

import bpy

from ..reg import safe_register_classes, safe_unregister_classes
from .sew_free import SegmentTool


class STITCHER_OT_sew_group(SegmentTool, bpy.types.Operator):
    """Sew several segments to several others, matched along their total length"""

    bl_idname = "stitcher.sew_group"
    bl_label = "M:N Segment Sewing"
    bl_options = {"REGISTER", "UNDO"}

    many = True


classes = (STITCHER_OT_sew_group,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
