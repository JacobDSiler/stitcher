"""Sewing definitions: which segments are sewn to which."""

import bpy
from bpy.props import BoolProperty, CollectionProperty, IntProperty

from ..reg import safe_register_classes, safe_unregister_classes


class STITCHER_SegmentRef(bpy.types.PropertyGroup):
    segment_id: IntProperty(default=-1)
    # Sew this segment from its last vertex to its first.
    is_flipped: BoolProperty(default=False)


class STITCHER_SewPair(bpy.types.PropertyGroup):
    """Group A is sewn to group B, matched start to end.

    ``is_reversed`` means the start of A meets the END of B, in the order
    the segments store their vertices.
    """

    group_a: CollectionProperty(type=STITCHER_SegmentRef)
    group_b: CollectionProperty(type=STITCHER_SegmentRef)
    is_reversed: BoolProperty(default=False)
    is_sewn: BoolProperty(default=False)
    # The user chose each segment's direction, so never guess it.
    is_directed: BoolProperty(default=False)
    # Read from the MD project: vertices match one to one, and pairs that
    # are not touching in 3D are left alone when sewing.
    is_md: BoolProperty(default=False)


classes = (STITCHER_SegmentRef, STITCHER_SewPair)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
