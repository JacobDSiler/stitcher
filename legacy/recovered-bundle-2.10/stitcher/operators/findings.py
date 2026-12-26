"""Findings (buttons, snaps, rivets, custom trims): a low-poly library, a
placement tool, and import of the button placements stored in MD projects.

Everything here is native code. MD stores each button as a full-res mesh
(hundreds of faces); this module places clean game-ready replacements at the
same spots instead, or lets the user place their own.
"""

import math

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty
from mathutils import Matrix, Vector

LIB_COLLECTION = "Stitcher Findings Library"

# (id, label, description, default thickness / diameter)
BUILTIN = [
    ("BUTTON_4HOLE", "Button - 4 hole", "Flat dished button with four holes", 0.14),
    ("BUTTON_2HOLE", "Button - 2 hole", "Flat dished button with two holes", 0.14),
    ("BUTTON_SHANK", "Button - domed shank", "Solid domed button (waistcoat / coat style)", 0.30),
    ("BUTTON_FLAT", "Button - flat solid", "Plain flat disc button, cheapest", 0.12),
    ("SNAP", "Snap / press stud", "Low domed press stud", 0.25),
    ("RIVET", "Rivet", "Jeans-style rivet", 0.35),
]
TIERS = [
    ("LOW", "Low (~50-140 tris)", "Mobile / crowds / background characters"),
    ("MEDIUM", "Medium (~110-230 tris)", "Normal game characters"),
    ("HIGH", "High (~260-420 tris)", "Hero close-ups"),
]
# segments around the rim, segments around a hole, profile subdivision
_TIER = {"LOW": (8, 4, 0), "MEDIUM": (14, 6, 1), "HIGH": (24, 10, 3)}

_items_cache = []


def kind_items(self=None, context=None):
    items = [(k, l, d) for k, l, d, _ in BUILTIN]
    lib = bpy.data.collections.get(LIB_COLLECTION)
    if lib is not None:
        for o in lib.objects:
            items.append(("LIB:" + o.name, "Custom - " + o.get("stitcher_lib_label", o.name),
                          "Your own finding"))
    _items_cache[:] = items
    return _items_cache


# ---------------------------------------------------------------------------
# Procedural meshes (local frame: base on z = 0, up = +Z, size in metres)
# ---------------------------------------------------------------------------


def _revolve(bm, profile, seg):
    """Revolve [(r, z)] around Z. A point at r == 0 collapses to one vertex."""
    rows = []
    for r, z in profile:
        if r <= 1e-9:
            rows.append([bm.verts.new((0.0, 0.0, z))])
        else:
            rows.append([bm.verts.new((r * math.cos(2 * math.pi * i / seg),
                                       r * math.sin(2 * math.pi * i / seg), z))
                         for i in range(seg)])
    faces = []
    for a, b in zip(rows[:-1], rows[1:]):
        if len(a) == 1 and len(b) == 1:
            continue
        for i in range(seg):
            j = (i + 1) % seg
            if len(a) == 1:
                faces.append((a[0], b[j], b[i]))
            elif len(b) == 1:
                faces.append((a[i], a[j], b[0]))
            else:
                faces.append((a[i], a[j], b[j], b[i]))
    for f in faces:
        try:
            bm.faces.new(f)
        except ValueError:
            pass
    return rows


def _fill_with_holes(bm, outer, holes_xy, hole_r, hole_seg, z, depth):
    """Flat face at height *z* with round recessed holes, sunk by *depth*."""
    edges = []
    for i in range(len(outer)):
        e = bm.edges.get((outer[i], outer[(i + 1) % len(outer)])) or \
            bm.edges.new((outer[i], outer[(i + 1) % len(outer)]))
        edges.append(e)
    rings = []
    for cx, cy in holes_xy:
        vs = [bm.verts.new((cx + hole_r * math.cos(2 * math.pi * i / hole_seg),
                            cy + hole_r * math.sin(2 * math.pi * i / hole_seg), z))
              for i in range(hole_seg)]
        for i in range(hole_seg):
            edges.append(bm.edges.new((vs[i], vs[(i + 1) % hole_seg])))
        rings.append(vs)
    bmesh.ops.triangle_fill(bm, edges=edges, use_beauty=True, use_dissolve=False)
    for vs in rings:
        low = [bm.verts.new((v.co.x, v.co.y, z - depth)) for v in vs]
        n = len(vs)
        for i in range(n):
            j = (i + 1) % n
            try:
                bm.faces.new((vs[j], vs[i], low[i], low[j]))
            except ValueError:
                pass
        try:
            bm.faces.new(list(reversed(low)))
        except ValueError:
            pass


def build_finding_mesh(kind, tier, D, T, name):
    """Return a new mesh datablock for a built-in finding.
    D = diameter, T = height (metres)."""
    seg, hseg, sub = _TIER[tier]
    R = D / 2.0
    bm = bmesh.new()
    if kind in ("BUTTON_4HOLE", "BUTTON_2HOLE", "BUTTON_FLAT"):
        floor = T * 0.78
        rim_in = R * 0.66
        prof = [(0.0, 0.0), (R, 0.0), (R, T * 0.55), (R * 0.9, T), (rim_in, T), (rim_in * 0.96, floor)]
        rows = _revolve(bm, prof, seg)
        if kind == "BUTTON_FLAT":
            # close the dish with a fan
            c = bm.verts.new((0, 0, floor))
            ring = rows[-1]
            for i in range(seg):
                bm.faces.new((ring[i], ring[(i + 1) % seg], c)) if False else \
                    bm.faces.new((ring[(i + 1) % seg], ring[i], c))
        else:
            if kind == "BUTTON_4HOLE":
                d = R * 0.2
                pts = [(d, d), (-d, d), (-d, -d), (d, -d)]
            else:
                pts = [(R * 0.2, 0.0), (-R * 0.2, 0.0)]
            _fill_with_holes(bm, rows[-1], pts, R * 0.11, hseg, floor, floor * 0.7)
    elif kind in ("BUTTON_SHANK", "SNAP", "RIVET"):
        prof = [(0.0, 0.0), (R, 0.0)]
        if kind == "BUTTON_SHANK":
            prof.append((R, T * 0.12))
            steps = 2 + sub
            for k in range(1, steps + 1):
                a = (k / steps) * (math.pi / 2)
                prof.append((R * math.cos(a), T * 0.12 + (T - T * 0.12) * math.sin(a)))
        elif kind == "SNAP":
            prof += [(R, T * 0.45), (R * 0.9, T * 0.8), (R * 0.62, T), (R * 0.3, T * 0.96), (0.0, T * 0.96)]
        else:
            prof += [(R, T * 0.2), (R * 0.58, T * 0.3), (R * 0.58, T * 0.72), (R * 0.4, T), (0.0, T)]
        _revolve(bm, prof, seg)
    else:
        raise ValueError(kind)
    # base cap
    base = [v for v in bm.verts if abs(v.co.z) < 1e-9 and v.co.xy.length > 1e-9]
    if base and tier == "HIGH":   # the underside is never seen on a garment
        base.sort(key=lambda v: math.atan2(v.co.y, v.co.x))
        try:
            bm.faces.new(list(reversed(base)))
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # UVs: planar from above
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for l in f.loops:
            l[uv].uv = (l.vert.co.x / D + 0.5, l.vert.co.y / D + 0.5)
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0.0) < math.radians(38)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def finding_material(color):
    key = "STF_%02x%02x%02x" % tuple(int(max(0, min(1, c)) * 255) for c in color[:3])
    mat = bpy.data.materials.get(key)
    if mat is None:
        mat = bpy.data.materials.new(key)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
            bsdf.inputs["Roughness"].default_value = 0.45
        mat.diffuse_color = (color[0], color[1], color[2], 1.0)
    return mat


def _lib_collection():
    col = bpy.data.collections.get(LIB_COLLECTION)
    if col is None:
        col = bpy.data.collections.new(LIB_COLLECTION)
        bpy.context.scene.collection.children.link(col)
    col.hide_viewport = True
    col.hide_render = True
    return col


def _finding_data(kind, tier, D_mm, T_mm, color):
    """Shared mesh data (all findings of the same look share one mesh)."""
    mat = finding_material(color)
    if kind.startswith("LIB:"):
        src = bpy.data.objects.get(kind[4:])
        if src is None:
            raise RuntimeError("Custom finding was deleted: " + kind[4:])
        size = float(src.get("stitcher_lib_size", 0.0)) or max(src.dimensions) or 1.0
        key = "STF_%s_%.1f" % (src.name, D_mm)
        me = bpy.data.meshes.get(key)
        if me is None:
            me = src.data.copy()
            me.name = key
            s = (D_mm / 1000.0) / size
            me.transform(Matrix.Scale(s, 4))
        return me, None
    key = "STF_%s_%s_%.1f_%.1f_%s" % (kind, tier, D_mm, T_mm, mat.name)
    me = bpy.data.meshes.get(key)
    if me is None:
        me = build_finding_mesh(kind, tier, D_mm / 1000.0, T_mm / 1000.0, key)
        me.materials.append(mat)
    return me, mat


def default_height_mm(kind, D_mm):
    for k, _l, _d, r in BUILTIN:
        if k == kind:
            return D_mm * r
    return D_mm * 0.2


def make_finding(context, kind, tier, D_mm, color, matrix_world, parent=None, T_mm=None,
                 from_md=False, label=None):
    if T_mm is None:
        T_mm = default_height_mm(kind, D_mm)
    me, _mat = _finding_data(kind, tier, D_mm, T_mm, color)
    nm = (label or kind.replace("LIB:", "")).split("_")[0].title() if not label else label
    ob = bpy.data.objects.new(nm, me)
    (parent.users_collection[0] if parent is not None and parent.users_collection
     else context.scene.collection).objects.link(ob)
    ob.matrix_world = matrix_world
    if parent is not None:
        ob.parent = parent
        ob.matrix_parent_inverse = parent.matrix_world.inverted()
    ob["stitcher_finding"] = kind
    ob["stitcher_finding_d_mm"] = D_mm
    if from_md:
        ob["stitcher_finding_md"] = True
    return ob


def frame_matrix(loc, up, top_hint=None):
    """World matrix: +Z = up, +Y toward *top_hint* (default world +Z)."""
    z = Vector(up).normalized()
    hint = Vector(top_hint) if top_hint is not None else Vector((0, 0, 1))
    y = hint - z * hint.dot(z)
    if y.length < 1e-4:
        y = Vector((0, 1, 0)) - z * z.y
    y.normalize()
    x = y.cross(z).normalized()
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2] = x[i], y[i], z[i]
    m.translation = Vector(loc)
    return m


def md_matrix_to_blender(mat, unit):
    """MD row-vector matrix (Y-up, mm) -> Blender world matrix (Z-up, scene units)
    plus (diameter scale, height scale)."""
    import numpy as np

    def conv(v):
        return Vector((v[0], -v[2], v[1]))
    ex, ey, ez = mat[0, :3], mat[1, :3], mat[2, :3]
    sx, sy = float(np.linalg.norm(ex)), float(np.linalg.norm(ey))
    exn, eyn, ezn = conv(ex / (sx or 1)), conv(ey / (sy or 1)), conv(ez / (np.linalg.norm(ez) or 1))
    m = Matrix.Identity(4)
    cols = (exn, -ezn, eyn)
    for c, v in enumerate(cols):
        for r in range(3):
            m[r][c] = v[r]
    m.translation = conv(mat[3, :3]) * unit
    return m, sx, sy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def is_finding(ob):
    return ob is not None and "stitcher_finding" in ob


def _all_findings(context=None):
    return [o for o in bpy.data.objects if is_finding(o)]


def _garment_target(context):
    """The garment findings should sit on: active non-finding mesh, else the
    first selected one."""
    cands = [context.active_object] + list(context.selected_objects)
    for o in cands:
        if o is not None and o.type == "MESH" and not is_finding(o):
            return o
    return None


def _scene_color(context):
    return tuple(context.scene.stitcher_f_color)


def _snap_to(target, ob):
    """Move *ob* to the closest surface point of *target*, +Z along the normal,
    keeping its rotation about the normal."""
    inv = target.matrix_world.inverted()
    p_local = inv @ ob.matrix_world.translation
    ok, loc, nrm, _idx = target.closest_point_on_mesh(p_local)
    if not ok:
        return False
    wloc = target.matrix_world @ loc
    wn = (target.matrix_world.to_3x3() @ nrm).normalized()
    # keep the button facing the way it already faces (outwards): the nearest surface of
    # a thickened garment can be its inner shell or rim, whose normal points the other way
    old_n = ob.matrix_world.to_3x3() @ Vector((0, 0, 1))
    if old_n.length > 1e-9 and wn.dot(old_n.normalized()) < 0.0:
        wn = -wn
    old_y = ob.matrix_world.to_3x3() @ Vector((0, 1, 0))
    m = frame_matrix(wloc, wn, old_y)
    s = ob.matrix_world.to_scale()
    ob.matrix_world = m @ Matrix.Diagonal((s.x, s.y, s.z, 1.0))
    return True


# ---------------------------------------------------------------------------
# Import from MD
# ---------------------------------------------------------------------------


def import_md_buttons(context, project_path, target=None, unit_scale=0.001, kind=None,
                      tier="MEDIUM", color=None, clear=True):
    """Create findings at the button positions stored in an MD project.
    Returns (created objects, MD button count)."""
    from .. import md_link
    import os

    info = md_link.read_pac_buttons(project_path)
    buttons = info["buttons"]
    if not buttons:
        return [], 0
    if clear:
        for o in [o for o in _all_findings() if o.get("stitcher_finding_md")]:
            bpy.data.objects.remove(o, do_unlink=True)
    color = color or (0.86, 0.82, 0.72)
    made = []
    mesh_cache = {}
    for b in buttons:
        sidx = b["style"]
        sname = info["styles"][sidx] if 0 <= sidx < len(info["styles"]) else None
        if sname not in mesh_cache:
            try:
                mesh_cache[sname] = md_link.read_button_mesh(project_path, sname)
            except Exception:
                mesh_cache[sname] = None
        bm_ = mesh_cache[sname]
        if bm_ is not None:
            v = bm_[0]
            dia_mm = float(max(v[:, 0].max() - v[:, 0].min(), v[:, 2].max() - v[:, 2].min()))
            hgt_mm = float(v[:, 1].max() - v[:, 1].min())
        else:
            dia_mm, hgt_mm = 20.0, 4.0
        m, sx, sy = md_matrix_to_blender(b["matrix"], unit_scale)
        if b.get("pos") is not None:
            pos = Vector((b["pos"][0], -b["pos"][2], b["pos"][1])) * unit_scale
            nrm = Vector((b["normal"][0], -b["normal"][2], b["normal"][1]))
            # the matrix is a world transform in some files and only a size
            # scale in others: trust its rotation only when it lands on the spot
            if (m.translation - pos).length > 6.0 * unit_scale:
                m = frame_matrix(pos, nrm)
            else:
                m.translation = pos
        sx = max(sx, 0.05)
        D = dia_mm * sx
        T = min(max(hgt_mm * sy, D * 0.08), D * 0.5)
        k = kind
        if k is None:
            objname = (bm_[2].lower() if bm_ is not None and len(bm_) > 2 else "")
            k = "BUTTON_SHANK" if "shank" in objname else "BUTTON_4HOLE"
        ob = make_finding(context, k, tier, D, color, m, parent=target, T_mm=T,
                          from_md=True, label="Button")
        if target is not None:
            _snap_to(target, ob)
        made.append(ob)
    return made, len(buttons)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


class STITCHER_OT_finding_from_md(bpy.types.Operator):
    """Place a game-ready finding at every button position stored in the MD project"""

    bl_idname = "stitcher.finding_from_md"
    bl_label = "Buttons from MD Project"
    bl_options = {"REGISTER", "UNDO"}

    kind: EnumProperty(name="Style", items=[("AUTO", "Match MD", "Pick from the MD button style")] +
                       [(k, l, d) for k, l, d, _ in BUILTIN], default="AUTO")
    tier: EnumProperty(name="Polycount", items=TIERS, default="MEDIUM")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        from .. import md_link
        import os
        path = bpy.path.abspath(context.scene.stitcher.md_project_path or "")
        if not path or not os.path.isfile(path):
            path = md_link.find_md_project(bpy.data.filepath) or ""
        if not path:
            self.report({"ERROR"}, "No MD project linked. Import the .zprj/.zpac first.")
            return {"CANCELLED"}
        tgt = _garment_target(context)
        made, n = import_md_buttons(context, path, tgt, 0.001,
                                    None if self.kind == "AUTO" else self.kind, self.tier,
                                    _scene_color(context))
        if not n:
            self.report({"INFO"}, "This MD project has no buttons.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Placed {len(made)} button(s) from the MD project")
        return {"FINISHED"}


class STITCHER_OT_finding_snap(bpy.types.Operator):
    """Re-seat every finding on the active garment (use after retopo or edits)"""

    bl_idname = "stitcher.finding_snap"
    bl_label = "Snap Findings to Garment"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_all_findings())

    def execute(self, context):
        tgt = _garment_target(context)
        if tgt is None:
            self.report({"ERROR"}, "Select the garment mesh first")
            return {"CANCELLED"}
        n = 0
        for ob in _all_findings():
            if _snap_to(tgt, ob):
                if ob.parent != tgt:
                    mw = ob.matrix_world.copy()
                    ob.parent = tgt
                    ob.matrix_parent_inverse = tgt.matrix_world.inverted()
                    ob.matrix_world = mw
                n += 1
        self.report({"INFO"}, f"Snapped {n} finding(s) onto {tgt.name}")
        return {"FINISHED"}


class STITCHER_OT_finding_add_custom(bpy.types.Operator):
    """Add the selected mesh to the findings list so it can be placed like the built-ins"""

    bl_idname = "stitcher.finding_add_custom"
    bl_label = "Add Selected as Custom Finding"
    bl_options = {"REGISTER", "UNDO"}

    label: bpy.props.StringProperty(name="Name", default="")

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH" and not is_finding(o)

    def invoke(self, context, event):
        self.label = context.active_object.name
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        src = context.active_object
        col = _lib_collection()
        me = src.data.copy()
        # origin at the bottom centre of the bounding box, up = +Z
        pts = [Vector(c) for c in src.bound_box]
        cx = sum(p.x for p in pts) / 8
        cy = sum(p.y for p in pts) / 8
        zmin = min(p.z for p in pts)
        me.transform(Matrix.Translation((-cx, -cy, -zmin)))
        ob = bpy.data.objects.new("LIB_" + (self.label or src.name), me)
        ob["stitcher_lib_label"] = self.label or src.name
        dims = src.dimensions
        ob["stitcher_lib_size"] = float(max(dims.x, dims.y)) or 1.0
        col.objects.link(ob)
        context.scene.stitcher_f_kind = "LIB:" + ob.name
        self.report({"INFO"}, f"Added custom finding '{ob['stitcher_lib_label']}'. "
                              "Origin = bottom centre, +Z = up.")
        return {"FINISHED"}


class STITCHER_OT_finding_clear(bpy.types.Operator):
    """Delete every finding in the scene"""

    bl_idname = "stitcher.finding_clear"
    bl_label = "Remove All Findings"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_all_findings())

    def execute(self, context):
        n = 0
        for o in _all_findings():
            bpy.data.objects.remove(o, do_unlink=True)
            n += 1
        self.report({"INFO"}, f"Removed {n} finding(s)")
        return {"FINISHED"}


def merge_findings(context, name="Findings", obs=None):
    """One combined mesh object of all findings (world space), for export."""
    obs = _all_findings() if obs is None else obs
    if not obs:
        return None
    bm = bmesh.new()
    mats = []
    for o in obs:
        me = o.data
        mi = {}
        for i, m in enumerate(me.materials):
            if m not in mats:
                mats.append(m)
            mi[i] = mats.index(m)
        tmp = bmesh.new()
        tmp.from_mesh(me)
        bmesh.ops.transform(tmp, matrix=o.matrix_world, verts=tmp.verts)
        for f in tmp.faces:
            f.material_index = mi.get(f.material_index, 0)
        t = bpy.data.meshes.new("_tmp")
        tmp.to_mesh(t)
        tmp.free()
        bm.from_mesh(t)
        bpy.data.meshes.remove(t)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    ob["stitcher_findings_merged"] = True
    context.scene.collection.objects.link(ob)
    return ob


class STITCHER_OT_finding_merge(bpy.types.Operator):
    """Combine all findings into one mesh object for export"""

    bl_idname = "stitcher.finding_merge"
    bl_label = "Merge Findings for Export"
    bl_options = {"REGISTER", "UNDO"}

    keep: BoolProperty(name="Keep Originals", default=True)

    @classmethod
    def poll(cls, context):
        return bool(_all_findings())

    def execute(self, context):
        old = bpy.data.objects.get("Findings")
        if old is not None and old.get("stitcher_findings_merged"):
            bpy.data.objects.remove(old, do_unlink=True)
        ob = merge_findings(context)
        if ob is None:
            return {"CANCELLED"}
        if not self.keep:
            for o in _all_findings():
                bpy.data.objects.remove(o, do_unlink=True)
        self.report({"INFO"}, f"Merged into '{ob.name}' ({len(ob.data.polygons)} faces)")
        return {"FINISHED"}


def _surface_hit(context, event, exclude_findings=True):
    from bpy_extras import view3d_utils
    region, rv3d = context.region, context.region_data
    co = (event.mouse_region_x, event.mouse_region_y)
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, co)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, co)
    dg = context.evaluated_depsgraph_get()
    for _ in range(6):
        ok, loc, nrm, _i, obj, _m = context.scene.ray_cast(dg, origin, direction)
        if not ok:
            return None
        if exclude_findings and is_finding(obj):
            origin = loc + direction * 1e-4
            continue
        return obj, loc, nrm
    return None


class STITCHER_OT_finding_place(bpy.types.Operator):
    """Click on the garment to place findings. Left-click places, right-click or Esc
    finishes. In Row mode, click the first and last position of the row"""

    bl_idname = "stitcher.finding_place"
    bl_label = "Place Findings"
    bl_options = {"REGISTER", "UNDO"}

    row: BoolProperty(name="Row", default=False)

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        self._start = None
        self._target = _garment_target(context)
        msg = "Click first and last position of the row" if self.row else "Click to place findings"
        context.workspace.status_text_set(msg + "  |  RMB/Esc: finish")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _place(self, context, obj, loc, nrm):
        sc = context.scene
        tgt = self._target or obj
        wn = (obj.matrix_world.to_3x3().inverted().transposed() @ nrm).normalized()
        m = frame_matrix(loc, wn)
        return make_finding(context, sc.stitcher_f_kind, sc.stitcher_f_tier,
                            sc.stitcher_f_dia, _scene_color(context), m, parent=tgt)

    def modal(self, context, event):
        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            context.workspace.status_text_set(None)
            return {"FINISHED"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            hit = _surface_hit(context, event)
            if hit is None:
                return {"RUNNING_MODAL"}
            obj, loc, nrm = hit
            if not self.row:
                self._place(context, obj, loc, nrm)
            elif self._start is None:
                self._start = (obj, loc.copy())
            else:
                o0, p0 = self._start
                p1 = loc
                n = max(2, context.scene.stitcher_f_count)
                tgt = self._target or obj
                for i in range(n):
                    p = p0.lerp(p1, i / (n - 1))
                    inv = tgt.matrix_world.inverted()
                    ok, cl, cn, _ = tgt.closest_point_on_mesh(inv @ p)
                    if not ok:
                        continue
                    wl = tgt.matrix_world @ cl
                    wn = (tgt.matrix_world.to_3x3() @ cn).normalized()
                    sc = context.scene
                    make_finding(context, sc.stitcher_f_kind, sc.stitcher_f_tier,
                                 sc.stitcher_f_dia, _scene_color(context),
                                 frame_matrix(wl, wn), parent=tgt)
                self._start = None
            return {"RUNNING_MODAL"}
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} or event.type.startswith("NUMPAD"):
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"} if event.type == "MOUSEMOVE" else {"PASS_THROUGH"}


classes = (
    STITCHER_OT_finding_from_md,
    STITCHER_OT_finding_snap,
    STITCHER_OT_finding_add_custom,
    STITCHER_OT_finding_clear,
    STITCHER_OT_finding_merge,
    STITCHER_OT_finding_place,
)


def register():
    sc = bpy.types.Scene
    sc.stitcher_f_kind = EnumProperty(name="Finding", items=kind_items)
    sc.stitcher_f_tier = EnumProperty(name="Polycount", items=TIERS, default="MEDIUM")
    sc.stitcher_f_dia = FloatProperty(name="Size (mm)", default=18.0, min=2.0, max=80.0,
                                      description="Diameter of the finding in millimetres")
    sc.stitcher_f_count = IntProperty(name="Count", default=5, min=2, max=40,
                                      description="Number of findings in a row")
    sc.stitcher_f_color = FloatVectorProperty(name="Colour", subtype="COLOR", size=3,
                                              default=(0.86, 0.82, 0.72), min=0.0, max=1.0)
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    sc = bpy.types.Scene
    for p in ("stitcher_f_kind", "stitcher_f_tier", "stitcher_f_dia", "stitcher_f_count",
              "stitcher_f_color"):
        try:
            delattr(sc, p)
        except Exception:
            pass
