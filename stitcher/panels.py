import bpy
from .reg import safe_register_classes, safe_unregister_classes

from .drawing import BOUNDARY_COLORS, SEAM_COLORS, _seam_color_name
from .properties import resolve_segment_ref, get_seam_points_for_loop


class STITCHER_PT_main(bpy.types.Panel):
    """Main Stitcher panel — detection and primary sewing controls."""

    bl_label = "Stitcher"
    bl_idname = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher

        # Import an MD garment (mesh + sewing data in one step)
        row = layout.row()
        row.operator("stitcher.import_md", text="Import MD Garment", icon="IMPORT")

        # THE magic button — whole pattern, one click
        row = layout.row()
        row.scale_y = 1.8
        row.operator("stitcher.one_click_sew", text="Magic Sew", icon="AUTOMERGE_ON")

        # MD Link status — exact sewing data vs geometric inference
        import os as _os
        from . import md_link as _md

        box = layout.box()
        explicit = bpy.path.abspath(props.md_project_path) if props.md_project_path else ""
        if explicit and _os.path.isfile(explicit):
            box.label(text=f"MD: {_os.path.basename(explicit)}", icon="CHECKMARK")
        else:
            auto = _md.find_md_project(bpy.data.filepath)
            if auto:
                box.label(text=f"MD (auto): {_os.path.basename(auto)}", icon="CHECKMARK")
            else:
                box.label(text="No MD project found", icon="ERROR")
                box.label(text="Geometric inference — less accurate")
        box.prop(props, "md_project_path", text="")

        layout.separator()

        # Find pattern edges (manual step-by-step workflow below)
        row = layout.row(align=True)
        row.operator("stitcher.detect_boundaries", text="Find Edges", icon="BORDERMOVE")
        row.operator("stitcher.clear_boundaries", text="", icon="X")

        if props.has_detection_data:
            total_loops = sum(len(ob.loops) for ob in props.object_boundaries)
            total_objects = len(props.object_boundaries)
            layout.label(
                text=f"{total_loops} loop{'s' if total_loops != 1 else ''} "
                f"across {total_objects} object{'s' if total_objects != 1 else ''}",
                icon="INFO",
            )

        # Sewing tools — the PRIMARY workflow
        if len(props.seam_segments) > 0:
            layout.separator()

            # Sew Segments (1-1 quick pairing) — biggest button
            row = layout.row()
            row.scale_y = 1.6
            row.operator("stitcher.sew_segments", text="Sew Segments", icon="MOUSE_LMB")

            # Free Sewing (MD-style edge traversal)
            row = layout.row()
            row.scale_y = 1.4
            row.operator("stitcher.free_sewing", text="Free Sewing", icon="GREASEPENCIL")

            # Group Sew and Edit Sewing side by side
            row = layout.row(align=True)
            row.operator("stitcher.sew_group", text="Group Sew", icon="GROUP")
            row.operator("stitcher.edit_sewing", text="Edit Sewing", icon="MODIFIER")

            # Quick stats from new sew_pairs
            scene = context.scene
            new_pairs = len(scene.sew_pairs)
            new_sewn = sum(1 for p in scene.sew_pairs if p.is_sewn)
            if new_pairs > 0:
                layout.label(
                    text=f"{new_pairs} pair{'s' if new_pairs != 1 else ''}, "
                    f"{new_sewn} sewn",
                    icon="LINKED",
                )

            # Sew All button
            if new_pairs > new_sewn:
                row = layout.row()
                row.operator("stitcher.sew_all_v2", text="Sew All", icon="MOD_SHRINKWRAP")


class STITCHER_PT_seam_points(bpy.types.Panel):
    """Seam point detection and manual adjustment."""

    bl_label = "Segment Points"
    bl_idname = "STITCHER_PT_seam_points"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    @classmethod
    def poll(cls, context):
        return context.scene.stitcher.has_detection_data

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher

        layout.operator(
            "stitcher.auto_detect_seam_points",
            text="Find Corners",
            icon="MOD_EDGESPLIT",
        )
        layout.prop(props, "corner_angle_threshold")

        layout.separator()

        # Edit segment points interactively
        row = layout.row()
        row.scale_y = 1.3
        row.operator(
            "stitcher.click_place_seam_point",
            text="Edit Segment Points",
            icon="MOUSE_LMB",
        )

        # Edit Mode batch add
        row = layout.row(align=True)
        row.operator("stitcher.add_seam_point", text="Add (Edit Mode)", icon="ADD")

        point_count = len(props.seam_points)
        seam_count = len(props.seam_segments)
        if point_count > 0:
            layout.label(
                text=f"{point_count} seam points, {seam_count} seams",
                icon="KEYFRAME_HLT",
            )


class STITCHER_PT_pairs(bpy.types.Panel):
    """Paired seams and per-pair stitching controls."""

    bl_label = "Sewing"
    bl_idname = "STITCHER_PT_pairs"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    @classmethod
    def poll(cls, context):
        return len(context.scene.stitcher.seam_pairs) > 0

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher

        # Batch sew
        row = layout.row(align=True)
        row.operator("stitcher.stitch_all", text="Sew All", icon="MOD_SHRINKWRAP")

        layout.separator()

        # Pair list
        for i, pair in enumerate(props.seam_pairs):
            box = layout.box()

            seg_a = resolve_segment_ref(props, pair.segment_a_id)
            seg_b = resolve_segment_ref(props, pair.segment_b_id)

            if seg_a and seg_b:
                col_a = _seam_color_name(seg_a.color_index)
                col_b = _seam_color_name(seg_b.color_index)
                label = f"S{pair.segment_a_id} ({col_a}) <-> S{pair.segment_b_id} ({col_b})"
            else:
                label = f"S{pair.segment_a_id} <-> S{pair.segment_b_id}"

            status_icon = "CHECKMARK" if pair.is_stitched else "LINK_BLEND"

            row = box.row()
            row.label(text=label, icon=status_icon)

            if not pair.is_stitched:
                row = box.row(align=True)
                row.label(text=f"{pair.length_ratio:.0%} match")
                op = row.operator("stitcher.stitch_pair", text="Sew", icon="MOD_SHRINKWRAP")
                op.pair_index = i
                op = row.operator("stitcher.unpair", text="", icon="X")
                op.pair_index = i


# NOTE: the legacy "Auto Sew (Advanced)" panel (Auto-Pair + legacy Sew All,
# corner-segment 1:1 matching) has been retired from the UI. Its proximity
# matcher produced crossed welds — long edges dragged across the garment —
# on real garments. Magic Sew (MD-exact with geometric fallback) replaces
# it. The operators remain registered for API/keymap compatibility.
class STITCHER_PT_auto_sew_settings(bpy.types.Panel):
    """Settings that tune Magic Sew's geometric fallback."""

    bl_label = "Magic Sew Settings"
    bl_idname = "STITCHER_PT_auto_sew"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher
        layout.prop(props, "max_stitch_distance")
        layout.prop(props, "position_mode")


class STITCHER_PT_seam_list(bpy.types.Panel):
    """Detailed seam list — collapsed by default, for reference."""

    bl_label = "Sewing Lines"
    bl_idname = "STITCHER_PT_seam_list"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.stitcher.seam_segments) > 0

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher

        # Panel-based pairing (alternative to viewport clicking)
        row = layout.row(align=True)
        if props.pair_select_mode:
            row.operator("stitcher.begin_pairing", text="Cancel Pairing", icon="CANCEL")
        else:
            row.operator("stitcher.begin_pairing", text="Panel Pair Mode", icon="LINK_BLEND")

        if props.pair_select_mode:
            box = layout.box()
            if props.pair_first_segment == -1:
                box.label(text="Click a seam below...", icon="FORWARD")
            else:
                seg = resolve_segment_ref(props, props.pair_first_segment)
                name = f"S{props.pair_first_segment}" if seg is None else f"S{seg.segment_id} ({_seam_color_name(seg.color_index)})"
                box.label(text=f"First: {name}", icon="CHECKMARK")
                box.label(text="Now click the second...", icon="FORWARD")

        layout.separator()

        # Group by object
        obj_names = []
        seen = set()
        for seg in props.seam_segments:
            if seg.object_name not in seen:
                obj_names.append(seg.object_name)
                seen.add(seg.object_name)

        for obj_name in obj_names:
            box = layout.box()
            box.label(text=obj_name, icon="OBJECT_DATA")

            for seg in props.seam_segments:
                if seg.object_name != obj_name:
                    continue

                row = box.row(align=True)
                color_name = _seam_color_name(seg.color_index)
                length_cm = seg.total_length * 100
                row.label(text=f"S{seg.segment_id} [{color_name}] {length_cm:.1f}cm")

                if props.pair_select_mode:
                    op = row.operator("stitcher.set_pair_segment", text="", icon="PINNED")
                    op.segment_id = seg.segment_id

                op = row.operator("stitcher.select_seam", text="", icon="RESTRICT_SELECT_OFF")
                op.segment_id = seg.segment_id


class STITCHER_PT_display(bpy.types.Panel):
    """Display/overlay settings."""

    bl_label = "Display"
    bl_idname = "STITCHER_PT_display"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher
        layout.prop(props, "show_boundaries")
        layout.prop(props, "show_seams")
        layout.prop(props, "show_seam_points")
        layout.prop(props, "line_width")
        layout.prop(props, "overlay_opacity")


class STITCHER_PT_loops(bpy.types.Panel):
    """Boundary loops reference — collapsed by default."""

    bl_label = "Boundary Loops"
    bl_idname = "STITCHER_PT_loops"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return context.scene.stitcher.has_detection_data

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher

        for obj_bounds in props.object_boundaries:
            obj = bpy.data.objects.get(obj_bounds.object_name)
            box = layout.box()
            box.label(text=obj_bounds.object_name, icon="OBJECT_DATA" if obj else "ERROR")
            for loop in obj_bounds.loops:
                row = box.row(align=True)
                points = get_seam_points_for_loop(props, obj_bounds.object_name, loop.loop_id)
                status = "closed" if loop.is_closed else "open"
                row.label(text=f"L{loop.loop_id} — {status}, {loop.edge_count}e, {len(points)} pts")
                op = row.operator("stitcher.select_boundary_loop", text="", icon="RESTRICT_SELECT_OFF")
                op.object_name = obj_bounds.object_name
                op.loop_index = loop.loop_id


class STITCHER_PT_retopo(bpy.types.Panel):
    """Seam-aware quad retopology from UV pattern islands."""

    bl_label = "Retopo"
    bl_idname = "STITCHER_PT_retopo"
    bl_parent_id = "STITCHER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object

        has_uvs = obj is not None and len(obj.data.uv_layers) > 0
        has_md = obj is not None and "md_pattern" in obj.data.attributes

        box = layout.box()
        if has_md:
            pat_names = obj.get("md_pattern_names", [])
            box.label(
                text=f"MD: {len(pat_names)} pattern piece(s)",
                icon="CHECKMARK",
            )
        elif has_uvs:
            box.label(
                text=f"UV: {len(obj.data.uv_layers)} layer(s) — will auto-detect islands",
                icon="UV",
            )
        else:
            box.label(text="No UV map found — add UVs first", icon="ERROR")

        layout.separator()

        row = layout.row()
        row.scale_y = 1.5
        row.enabled = has_uvs
        row.operator(
            "stitcher.retopo_from_seams",
            text="Build Retopo Mesh",
            icon="OUTLINER_OB_MESH",
        )

        if not has_uvs:
            layout.label(text="Object needs a UV map to retopo", icon="INFO")


classes = (
    STITCHER_PT_main,
    STITCHER_PT_seam_points,
    STITCHER_PT_auto_sew_settings,
    STITCHER_PT_seam_list,
    STITCHER_PT_display,
    STITCHER_PT_loops,
    STITCHER_PT_retopo,
)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
