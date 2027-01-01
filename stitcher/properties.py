"""Scene data: detected boundaries, segments, and settings."""

from math import radians

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import identity
from .reg import safe_register_classes, safe_unregister_classes


def _redraw(_self, _context):
    from . import drawing

    drawing.tag_dirty()


class STITCHER_VertexRef(bpy.types.PropertyGroup):
    """``uid`` is the identity; index and position are caches."""

    uid: IntProperty()
    vertex_index: IntProperty(default=-1)
    world_co: FloatVectorProperty(size=3)
    uv_coord: FloatVectorProperty(size=2)


class STITCHER_BoundaryLoop(bpy.types.PropertyGroup):
    loop_id: IntProperty()
    is_closed: BoolProperty()
    edge_count: IntProperty()
    vertices: CollectionProperty(type=STITCHER_VertexRef)


class STITCHER_ObjectBoundary(bpy.types.PropertyGroup):
    object_name: StringProperty()
    loops: CollectionProperty(type=STITCHER_BoundaryLoop)


class STITCHER_SeamPoint(bpy.types.PropertyGroup):
    """A point where one segment ends and the next begins."""

    object_name: StringProperty()
    loop_id: IntProperty()
    uid: IntProperty()
    vertex_index: IntProperty(default=-1)
    world_co: FloatVectorProperty(size=3)


class STITCHER_SeamSegment(bpy.types.PropertyGroup):
    segment_id: IntProperty()
    object_name: StringProperty()
    loop_id: IntProperty(default=-1)
    color_index: IntProperty()
    total_length: FloatProperty()
    vertices: CollectionProperty(type=STITCHER_VertexRef)


class STITCHER_SeamPair(bpy.types.PropertyGroup):
    """Older pair record, kept so existing files still open.

    Sewing is defined by ``scene.sew_pairs``.
    """

    segment_a_id: IntProperty(default=-1)
    segment_b_id: IntProperty(default=-1)
    is_stitched: BoolProperty()
    length_ratio: FloatProperty()


class STITCHER_SceneProps(bpy.types.PropertyGroup):
    md_project_path: StringProperty(
        name="MD Project",
        description="Used for garments that have no project file of their own",
        subtype="FILE_PATH",
    )
    has_detection_data: BoolProperty()
    object_boundaries: CollectionProperty(type=STITCHER_ObjectBoundary)
    seam_points: CollectionProperty(type=STITCHER_SeamPoint)
    seam_segments: CollectionProperty(type=STITCHER_SeamSegment)
    seam_pairs: CollectionProperty(type=STITCHER_SeamPair)
    next_segment_id: IntProperty(default=0)

    pair_select_mode: BoolProperty()
    pair_first_segment: IntProperty(default=-1)

    corner_angle_threshold: FloatProperty(
        name="Corner Angle",
        description="A boundary that turns more than this at a vertex gets a segment point",
        subtype="ANGLE",
        default=radians(35),
        min=radians(5),
        max=radians(170),
    )
    max_stitch_distance: FloatProperty(
        name="Max Distance",
        description="Without MD sewing data, edges further apart than this are not matched",
        subtype="DISTANCE",
        default=0.005,
        min=0.0,
        soft_max=0.1,
        precision=4,
    )
    position_mode: EnumProperty(
        name="Join At",
        description="Where the two sides meet when sewn",
        items=(
            ("MIDPOINT", "Midpoint", "Halfway between the two sides"),
            ("FIRST", "First Side", "Move the second side onto the first"),
            ("SECOND", "Second Side", "Move the first side onto the second"),
        ),
        default="MIDPOINT",
    )

    show_patterns: BoolProperty(
        name="Patterns in UV Editors",
        description="In Object Mode, UV editors show the garment's flat patterns",
        default=True, update=_redraw,
    )
    draw_mesh: FloatProperty(
        name="Mesh Size", description="How fine the cloth of new patterns is, in mm. Smaller folds finer, and simulates slower",
        default=8.0, min=2.0, max=50.0, precision=1,
    )
    cut_sew: BoolProperty(
        name="Sew Cuts", description="Sew the two sides of a cut together, so the garment stays whole", default=True,
    )
    draw_apart: BoolProperty(
        name="New Garment", description="The next pattern you draw starts a garment of its own",
        default=False, options={"SKIP_SAVE"},
    )
    match_pieces: BoolProperty(
        name="Matching Pieces",
        description="Edit Pattern changes pieces cut the same along with it: the other sleeve, linings, copies",
        default=True,
    )
    show_overlays: BoolProperty(name="Show Overlays", default=True, update=_redraw)
    show_sides: BoolProperty(
        name="Show Wrong Side", default=True, update=_redraw,
        description="Hatch the wrong side of the cloth, in the 3D view and the 2D window. Amber where a pattern "
                    "shows nothing but its wrong side")
    show_boundaries: BoolProperty(name="Boundaries", default=True, update=_redraw)
    show_seams: BoolProperty(name="Segments and Sewing", default=True, update=_redraw)
    show_seam_points: BoolProperty(name="Segment Points", default=True, update=_redraw)
    line_width: FloatProperty(name="Line Width", default=3.0, min=1.0, max=12.0, update=_redraw)
    overlay_opacity: FloatProperty(
        name="Opacity", default=0.9, min=0.05, max=1.0, subtype="FACTOR", update=_redraw
    )


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def resolve_segment_ref(props, segment_id):
    # Ids only grow and segments are added at the end, so they are in order.
    segments = props.seam_segments
    low, high = 0, len(segments) - 1
    while low <= high:
        middle = (low + high) // 2
        seg = segments[middle]
        if seg.segment_id == segment_id:
            return seg
        if seg.segment_id < segment_id:
            low = middle + 1
        else:
            high = middle - 1
    for seg in props.seam_segments:
        if seg.segment_id == segment_id:
            return seg
    return None


def get_seam_points_for_loop(props, object_name, loop_id):
    return [
        p for p in props.seam_points
        if p.object_name == object_name and p.loop_id == loop_id
    ]


# ---------------------------------------------------------------------------
# Filling and refreshing
# ---------------------------------------------------------------------------


def fill_vertices(collection, obj, indices, uids):
    matrix = obj.matrix_world
    verts = obj.data.vertices
    for i in indices:
        ref = collection.add()
        ref.vertex_index = int(i)
        ref.uid = int(uids[i])
        ref.world_co = matrix @ verts[int(i)].co


def segment_length(segment):
    from mathutils import Vector

    points = [Vector(v.world_co) for v in segment.vertices]
    return sum((b - a).length for a, b in zip(points, points[1:]))


def add_segment(props, obj, indices, uids, loop_id=-1, color_index=None):
    seg = props.seam_segments.add()
    seg.segment_id = props.next_segment_id
    props.next_segment_id += 1
    seg.object_name = obj.name
    seg.loop_id = loop_id
    seg.color_index = seg.segment_id if color_index is None else color_index
    fill_vertices(seg.vertices, obj, indices, uids)
    seg.total_length = segment_length(seg)
    return seg


def _refs_for_object(props, name):
    for bounds in props.object_boundaries:
        if bounds.object_name == name:
            for loop in bounds.loops:
                yield from loop.vertices
    for point in props.seam_points:
        if point.object_name == name:
            yield point
    for seg in props.seam_segments:
        if seg.object_name == name:
            yield from seg.vertices


def refresh_object_caches(props, obj, update_indices=True):
    """Re-read positions (and indices, by uid) for one object.

    Only reads the mesh, so it is safe in a depsgraph callback.
    """
    if obj.mode == "EDIT":
        return
    mesh = obj.data
    index_of = identity.index_map(obj) if update_indices else None
    matrix = obj.matrix_world
    count = len(mesh.vertices)
    for ref in _refs_for_object(props, obj.name):
        if index_of is not None:
            ref.vertex_index = index_of.get(ref.uid, -1)
        if 0 <= ref.vertex_index < count:
            ref.world_co = matrix @ mesh.vertices[ref.vertex_index].co
    from . import drawing

    drawing.tag_dirty()


def tracked_names(props):
    return {b.object_name for b in props.object_boundaries}


def follow_renames(scene):
    """Keep seams attached to objects the user has renamed.

    Each tracked object remembers the name its seams are filed under. A
    duplicate remembers it too, but then the original still has the name.
    """
    props = scene.stitcher
    for name in tracked_names(props):
        if scene.objects.get(name) is not None:
            continue
        for obj in scene.objects:
            if obj.get("stitcher_name") == name:
                for group in (props.object_boundaries, props.seam_points, props.seam_segments):
                    for item in group:
                        if item.object_name == name:
                            item.object_name = obj.name
                obj["stitcher_name"] = obj.name
                break


def forget_stale(scene, obj):
    """Drop records filed under this name that belong to another garment, deleted since.

    Else a garment that gets the name of a deleted one would count as sewn already.
    Every point has a number of its own, never given twice, so there is no doubt."""
    from . import identity

    if obj.mode == "EDIT":
        return False
    mine = [s for s in scene.stitcher.seam_segments if s.object_name == obj.name and len(s.vertices)]
    if not mine:
        return False
    uids = identity.read_uids(obj)
    known = set() if uids is None else set(uids.tolist())
    if any(v.uid in known for s in mine for v in s.vertices):
        return False
    clear_objects(scene, [obj.name])
    return True


def clear_objects(scene, names):
    """Forget the outlines, segments and sewings of these objects only."""
    props = scene.stitcher
    names = set(names)
    gone = {s.segment_id for s in props.seam_segments if s.object_name in names}
    for i in reversed(range(len(scene.sew_pairs))):
        pair = scene.sew_pairs[i]
        if any(r.segment_id in gone for g in (pair.group_a, pair.group_b) for r in g):
            scene.sew_pairs.remove(i)
    for group in (props.object_boundaries, props.seam_points, props.seam_segments):
        for i in reversed(range(len(group))):
            if group[i].object_name in names:
                group.remove(i)
    if props.pair_first_segment in gone:
        props.pair_first_segment = -1
    props.has_detection_data = len(props.object_boundaries) > 0
    from . import drawing

    drawing.tag_dirty()


def pairs_of(scene, obj):
    """Sewings that involve this object."""
    mine = {s.segment_id for s in scene.stitcher.seam_segments if s.object_name == obj.name}
    return [
        p for p in scene.sew_pairs
        if any(r.segment_id in mine for g in (p.group_a, p.group_b) for r in g)
    ]


def clear_all(scene):
    props = scene.stitcher
    props.object_boundaries.clear()
    props.seam_points.clear()
    props.seam_segments.clear()
    props.seam_pairs.clear()
    props.has_detection_data = False
    props.pair_select_mode = False
    props.pair_first_segment = -1
    scene.sew_pairs.clear()
    from . import drawing

    drawing.tag_dirty()


classes = (
    STITCHER_VertexRef,
    STITCHER_BoundaryLoop,
    STITCHER_ObjectBoundary,
    STITCHER_SeamPoint,
    STITCHER_SeamSegment,
    STITCHER_SeamPair,
    STITCHER_SceneProps,
)


def register():
    safe_register_classes(classes)
    bpy.types.Scene.stitcher = PointerProperty(type=STITCHER_SceneProps)
    bpy.types.Object.stitcher_md_project = StringProperty(
        name="MD Project",
        description="The .zprj or .zpac file this garment's seams are read from",
        subtype="FILE_PATH",
    )


def unregister():
    if hasattr(bpy.types.Scene, "stitcher"):
        del bpy.types.Scene.stitcher
    if hasattr(bpy.types.Object, "stitcher_md_project"):
        del bpy.types.Object.stitcher_md_project
    safe_unregister_classes(classes)
