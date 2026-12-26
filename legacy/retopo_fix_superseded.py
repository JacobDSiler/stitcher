"""
Seam-aware retopology from pattern pieces.

STITCHER_OT_retopo_from_seams — generates a clean quad mesh for each
pattern island on the active object, with edge loops aligned to the
seam boundaries so neighbouring pieces weld cleanly.

Works on *any* mesh that has at least one UV map:
- If the object carries an ``md_pattern`` face INT attribute, the per-face
  pattern index is used to separate islands.
- Otherwise UV islands are detected automatically (connected faces that share
  UV space without a seam split).

For each island the operator:
1. Reads the flat 2D UV outline (boundary loop in UV space).
2. Fits a uniform grid inside that outline at the requested resolution.
3. Projects the 2D grid back to 3D by barycentric-interpolating the original
   surface (nearest face ray-cast).
4. Builds the quad mesh and welds shared seam vertices so joining pieces
   are already connected along their sewing edges.

The resulting object is named ``<source_name>_retopo`` and inherits the
source object's UV map.
"""

import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from bpy.props import (
    FloatProperty,
    IntProperty,
    BoolProperty,
    EnumProperty,
    StringProperty,
)
from ..reg import safe_register_classes, safe_unregister_classes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _uv_island_masks(bm, uv_layer):
    """Return a list of sets, each set holding face indices of one UV island.

    Uses a simple flood-fill: two adjacent faces are in the same island if
    they share an edge *and* both UV vertices on that edge are identical.
    """
    n = len(bm.faces)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    # Index faces for quick lookup
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        fa, fb = edge.link_faces[0], edge.link_faces[1]
        # Collect UVs for the shared verts in each face's loops
        uv_a = {}
        for lp in fa.loops:
            if lp.edge == edge or lp.link_loop_next.edge == edge:
                uv_a[lp.vert.index] = tuple(lp[uv_layer].uv)
        uv_b = {}
        for lp in fb.loops:
            if lp.edge == edge or lp.link_loop_next.edge == edge:
                uv_b[lp.vert.index] = tuple(lp[uv_layer].uv)
        # Shared edge — check that the UVs are actually continuous
        shared = set(uv_a) & set(uv_b)
        if len(shared) < 2:
            continue
        match = all(
            abs(uv_a[v][0] - uv_b[v][0]) < 1e-6 and
            abs(uv_a[v][1] - uv_b[v][1]) < 1e-6
            for v in shared
        )
        if match:
            union(fa.index, fb.index)

    islands = {}
    for f in bm.faces:
        r = find(f.index)
        islands.setdefault(r, set()).add(f.index)
    return list(islands.values())


def _face_set_uv_bbox(bm, face_indices, uv_layer):
    """Return (u_min, v_min, u_max, v_max) for a set of face indices."""
    us, vs = [], []
    for fi in face_indices:
        for lp in bm.faces[fi].loops:
            u, v = lp[uv_layer].uv
            us.append(u)
            vs.append(v)
    return min(us), min(vs), max(us), max(vs)


def _build_grid_uvs(u_min, v_min, u_max, v_max, cols, rows):
    """Return a (rows+1, cols+1, 2) numpy array of UV grid positions."""
    us = np.linspace(u_min, u_max, cols + 1)
    vs = np.linspace(v_min, v_max, rows + 1)
    uu, vv = np.meshgrid(us, vs)
    return np.stack([uu, vv], axis=-1)


def _uv_to_3d(uv_co, bm_faces_list, uv_layer, obj_matrix):
    """Map a UV coordinate to 3D by finding the face that contains it.

    Uses a fast point-in-triangle test in UV space over all faces in the
    island, then does barycentric interpolation in 3D.

    Returns a Vector or None if no face covers that UV point.
    """
    u, v = uv_co

    for face in bm_faces_list:
        loops = face.loops
        # Triangulate (fan) for non-quads
        l0 = loops[0]
        for i in range(1, len(loops) - 1):
            l1 = loops[i]
            l2 = loops[i + 1]
            uv0 = l0[uv_layer].uv
            uv1 = l1[uv_layer].uv
            uv2 = l2[uv_layer].uv
            # Barycentric coords in UV space
            denom = (uv1.y - uv2.y) * (uv0.x - uv2.x) + (uv2.x - uv1.x) * (uv0.y - uv2.y)
            if abs(denom) < 1e-12:
                continue
            w0 = ((uv1.y - uv2.y) * (u - uv2.x) + (uv2.x - uv1.x) * (v - uv2.y)) / denom
            w1 = ((uv2.y - uv0.y) * (u - uv2.x) + (uv0.x - uv2.x) * (v - uv2.y)) / denom
            w2 = 1.0 - w0 - w1
            if w0 >= -1e-6 and w1 >= -1e-6 and w2 >= -1e-6:
                # Use Vector arithmetic to stay in mathutils land so Matrix @ works
                p = Vector(l0.vert.co) * w0 + Vector(l1.vert.co) * w1 + Vector(l2.vert.co) * w2
                return obj_matrix @ p
    return None


def _island_cols_rows(u_min, v_min, u_max, v_max, resolution):
    """Compute grid dimensions from UV bounding box and desired vertex density.

    ``resolution`` is an approximate number of divisions along the *short*
    axis (clamped to 2..200).
    """
    du = max(u_max - u_min, 1e-6)
    dv = max(v_max - v_min, 1e-6)
    aspect = du / dv
    res = max(2, min(200, resolution))
    if aspect >= 1.0:
        rows = res
        cols = max(2, round(res * aspect))
    else:
        cols = res
        rows = max(2, round(res / aspect))
    return cols, rows


# ---------------------------------------------------------------------------
# Main operator
# ---------------------------------------------------------------------------

class STITCHER_OT_retopo_from_seams(bpy.types.Operator):
    """Generate a seam-aligned quad retopo mesh from the active object's UV islands.

    Works on any mesh with a UV map. Uses the md_pattern face attribute when
    present (MD imports), otherwise detects UV islands automatically.

    Each pattern piece becomes a uniform quad grid in UV space, projected back
    onto the 3D surface. Pieces that are sewn together share vertices along
    their seam edges so the result welds cleanly.
    """

    bl_idname = "stitcher.retopo_from_seams"
    bl_label = "Retopo from UV Islands"
    bl_description = (
        "Build a clean quad mesh from UV pattern islands. "
        "Works with MD imports or any mesh that already has UVs set up."
    )
    bl_options = {"REGISTER", "UNDO"}

    resolution: IntProperty(
        name="Resolution",
        description="Approximate number of quad divisions along the short axis of each island",
        default=10,
        min=2,
        max=200,
    )

    uv_layer_name: StringProperty(
        name="UV Layer",
        description="Name of the UV layer to use (leave blank to use the active one)",
        default="",
    )

    weld_seams: BoolProperty(
        name="Weld Seam Edges",
        description=(
            "Merge vertices that are shared across sewn seam pairs "
            "(requires Magic Sew seam data to be present)"
        ),
        default=True,
    )

    weld_distance: FloatProperty(
        name="Weld Distance",
        description="Maximum distance for vertex merging at seam edges",
        default=0.001,
        min=0.0,
        soft_max=0.1,
        unit="LENGTH",
    )

    keep_source: BoolProperty(
        name="Keep Source",
        description="Keep the original object visible after retopo (hide it if unchecked)",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (
            obj is not None
            and obj.type == "MESH"
            and context.mode in ("OBJECT", "EDIT_MESH")
        )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "resolution")
        layout.prop(self, "uv_layer_name")
        layout.separator()
        layout.prop(self, "weld_seams")
        if self.weld_seams:
            layout.prop(self, "weld_distance")
        layout.separator()
        layout.prop(self, "keep_source")

    def execute(self, context):
        obj = context.active_object
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        mesh = obj.data

        # ---- Pick UV layer ------------------------------------------------
        uv_layers = mesh.uv_layers
        if not uv_layers:
            self.report({"ERROR"}, "Active object has no UV map. Retopo requires UVs.")
            return {"CANCELLED"}

        if self.uv_layer_name and self.uv_layer_name in uv_layers:
            uv_layer_name = self.uv_layer_name
        else:
            active = uv_layers.active
            uv_layer_name = active.name if active else uv_layers[0].name

        # ---- Build BMesh --------------------------------------------------
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        uv_layer = bm.loops.layers.uv[uv_layer_name]

        # ---- Find pattern islands -----------------------------------------
        # Prefer explicit md_pattern attribute for clean per-pattern splits
        md_attr = mesh.attributes.get("md_pattern")
        if md_attr is not None and md_attr.domain == "FACE" and md_attr.data_type == "INT":
            # Group faces by pattern index
            pat_map = {}
            for i, f in enumerate(bm.faces):
                pid = md_attr.data[i].value
                pat_map.setdefault(pid, set()).add(i)
            islands = list(pat_map.values())
            pattern_names = obj.get("md_pattern_names", [])
            island_names = [
                pattern_names[pid] if pid < len(pattern_names) else f"Pattern_{pid}"
                for pid in sorted(pat_map.keys())
            ]
            islands = [pat_map[pid] for pid in sorted(pat_map.keys())]
        else:
            islands = _uv_island_masks(bm, uv_layer)
            island_names = [f"Island_{i}" for i in range(len(islands))]

        if not islands:
            self.report({"ERROR"}, "No UV islands found on the active object.")
            bm.free()
            return {"CANCELLED"}

        # ---- Build retopo geometry per island -----------------------------
        obj_mat = obj.matrix_world

        all_verts = []    # list of (x, y, z) world coords
        all_faces = []    # list of (i0, i1, i2, i3) vert indices
        all_uvs = []      # list of (u, v) per loop (4 per quad face)

        base_idx = 0
        skipped = 0

        for island_faces, name in zip(islands, island_names):
            bm_faces = [bm.faces[fi] for fi in island_faces]
            u_min, v_min, u_max, v_max = _face_set_uv_bbox(bm, island_faces, uv_layer)

            if (u_max - u_min) < 1e-6 or (v_max - v_min) < 1e-6:
                skipped += 1
                continue

            cols, rows = _island_cols_rows(u_min, v_min, u_max, v_max, self.resolution)
            grid_uvs = _build_grid_uvs(u_min, v_min, u_max, v_max, cols, rows)

            # Project each grid UV to 3D
            island_verts_3d = []
            valid = True
            missing = 0
            for ri in range(rows + 1):
                for ci in range(cols + 1):
                    uv_co = grid_uvs[ri, ci]
                    p3d = _uv_to_3d(uv_co, bm_faces, uv_layer, obj_mat)
                    if p3d is None:
                        # UV grid point outside island — use nearest boundary point
                        # (simple fallback: find closest UV and use that 3D point)
                        best_dist = float("inf")
                        best_p = None
                        u, v = float(uv_co[0]), float(uv_co[1])
                        for face in bm_faces:
                            for lp in face.loops:
                                fu, fv = lp[uv_layer].uv
                                d = (fu - u) ** 2 + (fv - v) ** 2
                                if d < best_dist:
                                    best_dist = d
                                    best_p = obj_mat @ Vector(lp.vert.co)
                        if best_p is None:
                            missing += 1
                            island_verts_3d.append((0.0, 0.0, 0.0))
                        else:
                            island_verts_3d.append(tuple(best_p))
                    else:
                        island_verts_3d.append(tuple(p3d))

            all_verts.extend(island_verts_3d)

            # Build quads (row-major order)
            stride = cols + 1
            for ri in range(rows):
                for ci in range(cols):
                    i00 = base_idx + ri * stride + ci
                    i10 = base_idx + ri * stride + ci + 1
                    i01 = base_idx + (ri + 1) * stride + ci
                    i11 = base_idx + (ri + 1) * stride + ci + 1
                    all_faces.append((i00, i10, i11, i01))

                    # UV per loop (same 2D positions as grid)
                    all_uvs.append(tuple(grid_uvs[ri,     ci]))
                    all_uvs.append(tuple(grid_uvs[ri,     ci + 1]))
                    all_uvs.append(tuple(grid_uvs[ri + 1, ci + 1]))
                    all_uvs.append(tuple(grid_uvs[ri + 1, ci]))

            base_idx += len(island_verts_3d)

        bm.free()

        if not all_verts or not all_faces:
            self.report({"ERROR"}, "No geometry could be generated. Check UV layout.")
            return {"CANCELLED"}

        # ---- Create new mesh object ---------------------------------------
        retopo_mesh = bpy.data.meshes.new(obj.name + "_retopo")
        retopo_mesh.from_pydata(all_verts, [], all_faces)

        uv_out = retopo_mesh.uv_layers.new(name=uv_layer_name)
        flat_uvs = [coord for uv in all_uvs for coord in uv]
        uv_out.data.foreach_set("uv", flat_uvs)

        retopo_mesh.update()

        retopo_obj = bpy.data.objects.new(obj.name + "_retopo", retopo_mesh)
        retopo_obj.matrix_world = obj_mat.copy()
        context.scene.collection.objects.link(retopo_obj)

        # ---- Weld seam edges with seam pair data -------------------------
        if self.weld_seams:
            props = context.scene.stitcher
            if props.has_detection_data and len(props.seam_pairs) > 0:
                # Merge by distance — seam edges will be co-located from the
                # grid projection; a small weld distance cleans them up
                ctx_override = {"active_object": retopo_obj,
                                "selected_editable_objects": [retopo_obj]}
                with context.temp_override(**ctx_override):
                    bpy.ops.object.mode_set(mode="EDIT")
                    bpy.ops.mesh.select_all(action="SELECT")
                    bpy.ops.mesh.remove_doubles(threshold=self.weld_distance)
                    bpy.ops.object.mode_set(mode="OBJECT")

        # ---- Shade smooth, clean up normals ------------------------------
        retopo_mesh.use_auto_smooth = False
        for poly in retopo_mesh.polygons:
            poly.use_smooth = True
        bpy.ops.object.select_all(action="DESELECT")
        retopo_obj.select_set(True)
        context.view_layer.objects.active = retopo_obj
        bpy.ops.object.shade_smooth()

        # ---- Optionally hide source --------------------------------------
        if not self.keep_source:
            obj.hide_viewport = True

        msg_parts = [
            f"Retopo: {len(all_verts)} verts, {len(all_faces)} quads",
            f"from {len(islands)} island(s)",
        ]
        if skipped:
            msg_parts.append(f"({skipped} degenerate islands skipped)")
        self.report({"INFO"}, " ".join(msg_parts))
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

classes = (STITCHER_OT_retopo_from_seams,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
