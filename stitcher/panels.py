import bpy
from .reg import safe_register_classes, safe_unregister_classes

from . import flat
from .drawing import _seam_color_name, paired_segments
from .properties import resolve_segment_ref, get_seam_points_for_loop
from .operators import clearance, flip_sides, guide, production, wear_test
from .stitching import length_ratio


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

        text, icon = guide.next_step(context)
        col = layout.column(align=True)
        for i, line in enumerate(text):
            col.label(text=line, icon=icon if i == 0 else "BLANK1")

        # Import an MD garment (mesh + sewing data in one step)
        row = layout.row(align=True)
        row.operator("stitcher.import_md", text="Import MD Garment", icon="IMPORT")
        row.operator("stitcher.guide", text="", icon="HELP")
        production.draw_settings(layout, context)

        row = layout.row(align=True)
        row.operator("stitcher.start_drawing", icon="GREASEPENCIL")
        row.operator("stitcher.pattern_window", icon="UV", depress=bool(flat.windows()))
        clearance.draw_button(layout, context)

        # Imports still being read
        from .operators.import_md import draw_jobs

        draw_jobs(self, context)


class STITCHER_PT_sew(bpy.types.Panel):
    """Joining the patterns. Of no use on quads, so it makes room there."""

    bl_label = "Sewing"
    bl_idname = "STITCHER_PT_sew"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is None or not ("stitcher_source" in obj or "stitcher_finished" in obj)

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher

        # MD Link status — exact sewing data vs geometric inference
        import os as _os
        from . import md_link as _md

        obj = context.active_object
        if obj is not None and obj.type == "MESH":
            box = layout.box()
            box.label(text=obj.name, icon="MOD_CLOTH")
            own = obj.stitcher_md_project
            path = own or props.md_project_path or _md.find_md_project(bpy.data.filepath) or ""
            name = _os.path.basename(bpy.path.abspath(path)) if path else ""
            if not path:
                box.label(text="No MD project linked", icon="INFO")
            elif _os.path.isfile(bpy.path.abspath(path)):
                box.label(text=name if own else f"{name} (shared)", icon="CHECKMARK")
            else:
                box.label(text=f"Missing: {name}", icon="ERROR")
            box.prop(obj, "stitcher_md_project", text="")

        # Two ways to get sewing: exact from MD, or worked out from the mesh
        row = layout.row(align=True)
        row.operator("stitcher.import_sewing")
        row.operator("stitcher.auto_sew")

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
        if context.active_object is not None:
            layout.separator()

            # Same names, order and keys as Marvelous Designer
            col = layout.column(align=True)
            col.scale_y = 1.3
            col.operator("stitcher.edit_sewing", text="Edit Sewing (B)")
            col.operator("stitcher.sew_segments", text="Segment Sewing (N)")
            col.operator("stitcher.free_sewing", text="Free Sewing (M)")
            row = layout.row(align=True)
            row.operator("stitcher.sew_group", text="M:N Seg.")
            row.operator("stitcher.free_sewing_many", text="M:N Free")

            pairs = context.scene.sew_pairs
            waiting = sum(1 for p in pairs if not p.is_sewn)
            if len(pairs):
                layout.label(
                    text=f"{waiting} to sew, {len(pairs) - waiting} sewn", icon="LINKED"
                )
            row = layout.row()
            row.scale_y = 1.8
            row.operator("stitcher.one_click_sew", icon="AUTOMERGE_ON")
            if waiting:
                layout.operator("stitcher.sew_all_v2", text="Sew All Garments")


def _is_garment(obj):
    return obj is not None and obj.type == "MESH" and "md_pattern" in obj.data.attributes


class STITCHER_PT_retopo(bpy.types.Panel):
    """Quads from the patterns, and one finished asset from the quads."""

    bl_label = "Retopo & Finish"
    bl_idname = "STITCHER_PT_retopo"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    def draw(self, context):
        layout = self.layout
        scene, obj = context.scene, context.active_object
        if obj is not None and "stitcher_finished" in obj:
            baked = guide.has_look(obj)
            layout.label(text="Final mesh" if baked else "White until it is baked",
                         icon="CHECKMARK" if baked else "INFO")
            col = layout.column()
            col.scale_y = 1.4
            col.operator("stitcher.make_game_ready", text="Bake Again" if baked else "Bake and Texture",
                         icon="RENDER_RESULT")
            layout.operator("stitcher.back_to_quads", icon="LOOP_BACK")
            return
        if not _is_garment(obj):
            layout.label(text="Click a garment first", icon="RESTRICT_SELECT_OFF")
            return
        flip_sides.draw_buttons(layout, context)
        col = layout.column()
        col.scale_y = 1.4
        if "stitcher_source" not in obj:
            col.operator("stitcher.retopo_native", text="Retopo", icon="MOD_REMESH")
            col = layout.column(align=True)
            col.label(text="More quads where needed (before Retopo):")
            row = col.row(align=True)
            row.operator("stitcher.retopo_density_group", text="Paint Density", icon="BRUSH_DATA")
            row.operator("stitcher.retopo_auto_density", text="Auto Density", icon="LIGHT_AREA")
            layout.prop(scene, "stitcher_body", text="Avatar")
            if scene.stitcher_body is not None and wear_test.rigs(scene):
                layout.prop(scene.stitcher_sim, "motion")
                if scene.stitcher_sim.motion != "POSES":
                    row = layout.row(align=True)
                    row.prop(scene, "frame_start", text="Start")
                    row.prop(scene, "frame_end", text="End")
            row = layout.row(align=True)
            row.operator("stitcher.simulate_poses", text="Simulate Poses", icon="ARMATURE_DATA")
            row.operator("stitcher.retopo_deform_density", text="Quick Estimate")
            return
        col.operator("stitcher.make_game_ready", text="Make Game-Ready", icon="CHECKMARK")
        row = layout.row(align=True)
        row.operator("stitcher.retopo_relax", text="Relax & Snap", icon="SNAP_ON")
        row.operator("stitcher.reduce_poly", text="Reduce", icon="MOD_DECIM")


class STITCHER_PT_bake(bpy.types.Panel):
    """UVs, textures and material of the retopo, one step at a time"""

    bl_label = "UVs, Bake & Material"
    bl_idname = "STITCHER_PT_bake"
    bl_parent_id = "STITCHER_PT_retopo"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_order = 2

    @classmethod
    def poll(cls, context):
        return _is_garment(context.active_object) and "stitcher_source" in context.active_object

    def draw(self, context):
        layout, obj = self.layout, context.active_object
        if not guide.has_look(obj):
            layout.label(text="White until it is baked", icon="INFO")
        col = layout.column()
        col.scale_y = 1.4
        col.operator("stitcher.bake_maps", icon="RENDER_RESULT")
        col = layout.column(align=True)
        col.operator("stitcher.pack_uvs", text="Pack UVs / UDIMs", icon="UV")
        col.operator("stitcher.relax_uvs", text="Relax UV Stretch", icon="MOD_SMOOTH")
        col.operator("stitcher.rebuild_materials", text="Material from Baked Maps", icon="MATERIAL")
        layout.prop(context.scene, "stitcher_bake_dir", text="Folder")


class STITCHER_PT_findings(bpy.types.Panel):
    """Buttons and other findings: place game-ready trims on the garment."""

    bl_label = "Buttons & Trims"
    bl_idname = "STITCHER_PT_findings"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        from .operators import findings
        layout = self.layout
        sc = context.scene
        layout.label(text=f"{len(findings._all_findings())} in the scene", icon="DOT")
        layout.operator("stitcher.finding_from_md", text="Buttons from MD Project", icon="IMPORT")
        col = layout.column(align=True)
        col.prop(sc, "stitcher_f_kind", text="")
        row = col.row(align=True)
        row.prop(sc, "stitcher_f_tier", text="")
        row.prop(sc, "stitcher_f_color", text="")
        col.prop(sc, "stitcher_f_dia")
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("stitcher.finding_place", text="Place", icon="MOUSE_LMB").row = False
        row.operator("stitcher.finding_place", text="Place Row", icon="ALIGN_JUSTIFY").row = True
        layout.prop(sc, "stitcher_f_count")
        layout.operator("stitcher.finding_add_custom", text="Add Selected Mesh as Custom", icon="ADD")
        row = layout.row(align=True)
        row.operator("stitcher.finding_snap", text="Snap to Garment", icon="SNAP_ON")
        row.operator("stitcher.finding_merge", text="Merge", icon="AUTOMERGE_ON")
        layout.operator("stitcher.finding_clear", text="Remove All", icon="TRASH")


class STITCHER_PT_garments(bpy.types.Panel):
    """Which patterns belong to which garment."""

    bl_label = "Garments in This Mesh"
    bl_idname = "STITCHER_PT_garments"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return _is_garment(obj) and "stitcher_source" not in obj and "stitcher_finished" not in obj

    def draw(self, context):
        from .operators.garments import garment_summary
        layout = self.layout
        for g, patterns in garment_summary(context.active_object).items():
            layout.label(text=f"Garment {g + 1}: {len(patterns)} patterns")
        row = layout.row(align=True)
        row.operator("stitcher.garment_detect", text="Detect", icon="VIEWZOOM")
        row.operator("stitcher.garment_split", text="Split", icon="MOD_BUILD")
        row = layout.row(align=True)
        row.operator("stitcher.garment_select", text="Select", icon="RESTRICT_SELECT_OFF")
        row.operator("stitcher.garment_assign", text="Assign Selected", icon="ADD")


class STITCHER_PT_seam_points(bpy.types.Panel):
    """Seam point detection and manual adjustment."""

    bl_label = "Segment Points"
    bl_idname = "STITCHER_PT_seam_points"
    bl_parent_id = "STITCHER_PT_sew"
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
    """Every sewing, with buttons for one at a time."""

    bl_label = "Sewing List"
    bl_idname = "STITCHER_PT_pairs"
    bl_parent_id = "STITCHER_PT_sew"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    MAX_ROWS = 30

    @classmethod
    def poll(cls, context):
        return len(context.scene.sew_pairs) > 0

    def draw(self, context):
        layout = self.layout
        props = context.scene.stitcher
        waiting = [(i, p) for i, p in enumerate(context.scene.sew_pairs) if not p.is_sewn]
        if not waiting:
            layout.label(text="All sewn", icon="CHECKMARK")
        for i, pair in waiting[: self.MAX_ROWS]:
            first = resolve_segment_ref(props, pair.group_a[0].segment_id)
            color = _seam_color_name(first.color_index) if first else "?"
            row = layout.row(align=True)
            row.label(text=f"{i + 1}. {color}, {length_ratio(props, pair):.0%} match")
            row.operator("stitcher.stitch_pair", text="Sew").pair_index = i
            row.operator("stitcher.flip_pair", text="", icon="ARROW_LEFTRIGHT").pair_index = i
            row.operator("stitcher.unpair", text="", icon="X").pair_index = i
        if len(waiting) > self.MAX_ROWS:
            layout.label(text=f"And {len(waiting) - self.MAX_ROWS} more")


# NOTE: the legacy "Auto Sew (Advanced)" panel (Auto-Pair + legacy Sew All,
# corner-segment 1:1 matching) has been retired from the UI. Its proximity
# matcher produced crossed welds — long edges dragged across the garment —
# on real garments. Import Sewing and Auto Sew replace it. The operators remain registered for API/keymap compatibility.
class STITCHER_PT_auto_sew_settings(bpy.types.Panel):
    """Settings for Auto Sew and for joining."""

    bl_label = "Sewing Settings"
    bl_idname = "STITCHER_PT_auto_sew"
    bl_parent_id = "STITCHER_PT_sew"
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
    bl_parent_id = "STITCHER_PT_sew"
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
                name = f"S{props.pair_first_segment}" if seg is None else f"S{seg.segment_id}"
                box.label(text=f"First: {name}", icon="CHECKMARK")
                box.label(text="Now click the second...", icon="FORWARD")

        layout.separator()

        paired = paired_segments(context.scene)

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
                color_name = _seam_color_name(seg.color_index) if seg.segment_id in paired else "not sewn"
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
        layout.prop(props, "show_overlays")
        layout.prop(props, "show_sides")
        layout.prop(props, "show_boundaries")
        layout.prop(props, "show_seams")
        layout.prop(props, "show_seam_points")
        layout.prop(props, "line_width")
        layout.prop(props, "overlay_opacity")


class STITCHER_PT_loops(bpy.types.Panel):
    """Boundary loops reference — collapsed by default."""

    bl_label = "Boundary Loops"
    bl_idname = "STITCHER_PT_loops"
    bl_parent_id = "STITCHER_PT_sew"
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


class STITCHER_PT_island_retopo(bpy.types.Panel):
    """Seam-aware quad retopology from UV pattern islands."""

    bl_label = "Retopo from UV Islands"
    bl_idname = "STITCHER_PT_island_retopo"
    bl_parent_id = "STITCHER_PT_sew"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and not _is_garment(obj)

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
    STITCHER_PT_sew,
    STITCHER_PT_retopo,
    STITCHER_PT_bake,
    STITCHER_PT_findings,
    STITCHER_PT_garments,
    STITCHER_PT_seam_points,
    STITCHER_PT_pairs,
    STITCHER_PT_auto_sew_settings,
    STITCHER_PT_seam_list,
    STITCHER_PT_display,
    STITCHER_PT_loops,
    STITCHER_PT_island_retopo,
)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
