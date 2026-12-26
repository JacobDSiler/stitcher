"""
Import a Marvelous Designer garment — File > Import > Marvelous Designer.

Accepts either side of an MD export pair:

- Pick the mesh export (.obj/.fbx): it is imported, and a sibling project
  file (.zprj/.zpac — same name first, else newest in the folder) is
  linked automatically so Magic Sew uses exact MD sewing data.
- Pick the project file (.zprj/.zpac): the draped garment mesh is read
  straight out of the project (no OBJ/FBX needed) and the project is
  linked. Also works by dragging the file into the 3D viewport. If a
  project has no readable mesh, a sibling OBJ/FBX is used as a fallback.

Either way the user ends up with the garment in the scene and
``scene.stitcher.md_project_path`` pointing at the sewing truth.
"""

import os

import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..reg import safe_register_classes, safe_unregister_classes

MESH_EXTS = (".obj", ".fbx")
PROJECT_EXTS = (".zprj", ".zpac")


def use_material_view(context=None):
    """Switch every 3D viewport to Material Preview (if the 'Switch to Material view'
    option is on) so imported / baked fabrics are visible straight away."""
    ctx = context or bpy.context
    if not getattr(ctx.scene, "stitcher_material_view", True):
        return
    try:
        for win in ctx.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    for sp in area.spaces:
                        if sp.type == "VIEW_3D" and sp.shading.type in ("SOLID", "WIREFRAME"):
                            sp.shading.type = "MATERIAL"
    except Exception:
        pass


def _fabric_material(name, tex_path, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.85
    if tex_path:
        img = bpy.data.images.load(tex_path)
        img.pack()
        img.colorspace_settings.name = "sRGB"
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "MD_Fabric"
        uvn.location = (-700, 200)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.extension = "REPEAT"
        tex.location = (-450, 200)
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        c = color or (0.5, 0.5, 0.5)
        bsdf.inputs["Base Color"].default_value = (c[0], c[1], c[2], 1.0)
    return mat


def apply_fabrics(project, obj, patterns, face_pattern):
    """Give the imported garment the MD fabrics: one material per fabric (embedded
    albedo texture tiled at its real-world size, or the fabric colour), assigned per
    pattern, plus an 'MD_Fabric' UV map (flat layout / texture size)."""
    import json
    import tempfile
    import numpy as np
    from .. import md_link

    mesh = obj.data
    need = max([p.get("fabric", -1) for p in patterns] + [0]) + 1
    fabrics = md_link.read_pac_fabrics(project)
    while len(fabrics) < need:
        fabrics.append({"texture": None, "size_mm": 300.0, "color": None})
    texs = md_link.read_textures(project, [f["texture"] for f in fabrics if f["texture"]])
    tmp = tempfile.mkdtemp(prefix="stitcher_fabrics_")
    stem = obj.name
    mats, used = {}, sorted({p.get("fabric", -1) for p in patterns})
    for k in used:
        f = fabrics[k] if 0 <= k < len(fabrics) else {"texture": None, "size_mm": 300.0, "color": None}
        path = None
        if f["texture"] and f["texture"] in texs:
            path = os.path.join(tmp, f["texture"])
            with open(path, "wb") as fh:
                fh.write(texs[f["texture"]])
        mats[k] = _fabric_material(f"{stem}_Fabric{k}" if k >= 0 else f"{stem}_NoFabric", path,
                                   f["color"] if not path else None)
    slot = {}
    for k in used:
        mesh.materials.append(mats[k])
        slot[k] = len(mesh.materials) - 1
    # face material per pattern
    pf = np.array([slot[p.get("fabric", -1)] for p in patterns], np.int32)
    mesh.polygons.foreach_set("material_index", pf[face_pattern])
    # fabric UVs: flat layout in mm / tile size in mm  ->  tile units
    uvl = mesh.uv_layers.new(name="MD_Fabric")
    uv = []
    for p in patterns:
        k = p.get("fabric", -1)
        size = fabrics[k]["size_mm"] if 0 <= k < len(fabrics) else 300.0
        uv.append(p["layout"].astype(np.float64) / size)
    UVF = np.concatenate(uv)
    lv = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", lv)
    uvl.data.foreach_set("uv", UVF[lv].reshape(-1))
    mesh.uv_layers.active = mesh.uv_layers["UVMap"]
    mesh.update()
    info = [dict(index=k, texture=fabrics[k]["texture"] if k < len(fabrics) else None,
                 size_mm=fabrics[k]["size_mm"] if k < len(fabrics) else 300.0) for k in used if k >= 0]
    obj["md_fabrics"] = json.dumps(info)
    obj["md_pattern_fabric"] = [int(p.get("fabric", -1)) for p in patterns]
    return info


def build_garment_from_project(context, project, unit_scale,
                               include_unarranged=False, fix_normals=True):
    """Create one mesh object from the draped patterns in a .zprj/.zpac.

    Patterns are concatenated in file order as contiguous vertex blocks
    (unwelded islands) — the same shape an MD OBJ export has, so Magic Sew
    maps seams exactly. MD is millimetres / Y-up; Blender gets
    ``unit_scale`` and Z-up.
    Patterns that were never arranged in 3D (MD leaves them flat in the 2D
    window) are skipped unless ``include_unarranged``. With ``fix_normals``
    each pattern whose faces point inward (e.g. collars draped "reversed")
    is flipped outward.

    Returns (object, info) — object is None if the project holds no
    readable mesh; info has "skipped" and "flipped" pattern-name lists.
    """
    import numpy as np
    from .. import md_link

    patterns = md_link.read_pac_meshes(project)
    info = {"skipped": [], "flipped": []}
    if not patterns:
        return None, info

    # --- drop patterns still lying flat in the 2D window -----------------
    flat = [float(np.ptp(p["verts"][:, 2])) < 1e-3 for p in patterns]
    if not include_unarranged and not all(flat):
        info["skipped"] = [p["name"] for p, f in zip(patterns, flat) if f]
        patterns = [p for p, f in zip(patterns, flat) if not f]

    # --- make every pattern face outward ---------------------------------
    if fix_normals:
        allv = np.concatenate([p["verts"] for p in patterns]).astype(np.float64)
        cx, cz = float(allv[:, 0].mean()), float(allv[:, 2].mean())
        radius_floor = 0.05 * float(
            np.hypot(allv[:, 0] - cx, allv[:, 2] - cz).max() or 1.0
        )
        for p in patterns:
            v = p["verts"].astype(np.float64)
            t = p["tris"].astype(np.int64)
            a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
            nrm = np.cross(b - a, c - a)
            area = np.linalg.norm(nrm, axis=1) + 1e-12
            cen = (a + b + c) / 3.0
            out = np.stack([cen[:, 0] - cx, np.zeros(len(cen)), cen[:, 2] - cz], 1)
            rad = np.linalg.norm(out, axis=1)
            use = rad > radius_floor
            if not use.any():
                continue
            sc = np.einsum("ij,ij->i", nrm, out)[use] / area[use] / rad[use]
            if float(np.average(sc, weights=area[use])) < -0.2:
                p["tris"] = p["tris"][:, [0, 2, 1]]
                info["flipped"].append(p["name"])

    verts, tris, uvs, face_pat, names, origins = [], [], [], [], [], []
    base = 0
    all_layout = np.concatenate([p["layout"] for p in patterns])
    lmin = all_layout.min(axis=0)
    lext = float((all_layout.max(axis=0) - lmin).max()) or 1.0

    for k, p in enumerate(patterns):
        v = p["verts"].astype(np.float64)
        # Y-up (x, y, z) -> Z-up (x, -z, y), mm -> scene units
        co = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1) * unit_scale
        verts.append(co)
        tris.append(p["tris"].astype(np.int64) + base)
        uvs.append((p["layout"].astype(np.float64) - lmin) / lext)
        face_pat.append(np.full(len(p["tris"]), k, dtype=np.int32))
        names.append(p["name"])
        origins.append(base)
        base += len(co)

    V = np.concatenate(verts)
    F = np.concatenate(tris)
    UV = np.concatenate(uvs)
    FP = np.concatenate(face_pat)

    stem = os.path.splitext(os.path.basename(project))[0]
    mesh = bpy.data.meshes.new(stem)
    mesh.from_pydata(V.tolist(), [], F.tolist())

    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", UV[F.reshape(-1)].reshape(-1))

    # True-size flat pattern layout (scene units, z = 0) per vertex — the
    # exact 2D geometry retopo-from-patterns tools otherwise have to guess.
    LAY = np.concatenate([p["layout"].astype(np.float64) for p in patterns]) * unit_scale
    lay_attr = mesh.attributes.new("md_layout", "FLOAT_VECTOR", "POINT")
    lay_attr.data.foreach_set(
        "vector", np.column_stack([LAY, np.zeros(len(LAY))]).reshape(-1).astype(np.float32)
    )

    attr = mesh.attributes.new("md_pattern", "INT", "FACE")
    attr.data.foreach_set("value", FP)
    mesh.update()

    obj = bpy.data.objects.new(stem, mesh)
    context.scene.collection.objects.link(obj)
    obj["md_pattern_names"] = names
    obj["md_pattern_origins"] = origins
    try:
        info["fabrics"] = apply_fabrics(project, obj, patterns, FP)
    except Exception as e:           # fabrics are a bonus; never block the import
        info["fabrics"] = []
        info["fabric_error"] = str(e)
    if info["skipped"]:
        obj["md_skipped_patterns"] = info["skipped"]
    if info["flipped"]:
        obj["md_flipped_patterns"] = info["flipped"]
    return obj, info


def _sibling(path, extensions):
    """Best sibling file with one of the extensions: same stem, else newest."""
    folder = os.path.dirname(path)
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    try:
        names = os.listdir(folder)
    except OSError:
        return None

    same_stem = []
    others = []
    for name in names:
        low = name.lower()
        if not low.endswith(extensions):
            continue
        full = os.path.join(folder, name)
        if os.path.splitext(low)[0] == stem:
            same_stem.append(full)
        else:
            others.append(full)

    if same_stem:
        return sorted(same_stem)[0]
    if others:
        others.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return others[0]
    return None


class STITCHER_OT_import_md(bpy.types.Operator, ImportHelper):
    """Import a Marvelous Designer garment (mesh export + sewing data)"""

    bl_idname = "stitcher.import_md"
    bl_label = "Marvelous Designer Garment"
    bl_description = (
        "Import an MD garment: pick the OBJ/FBX export or the .zprj "
        "project file — the matching partner in the same folder is found "
        "automatically, so Magic Sew can use the exact MD sewing data"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        # Always allow — FileHandler needs this to return True for drag-and-drop
        # to work.  ImportHelper's default poll can silently reject when there
        # is no active object, which blocks the drop even in an empty scene.
        return True

    filename_ext = ""
    filter_glob: StringProperty(
        default="*.zprj;*.zpac;*.obj;*.fbx",
        options={"HIDDEN"},
    )

    unit_scale: FloatProperty(
        name="Unit Scale",
        description="Scale applied when reading a .zprj directly "
        "(MD stores millimetres; 0.001 gives metres)",
        default=0.001,
        min=1e-6,
        soft_max=1.0,
    )

    include_unarranged: BoolProperty(
        name="Include Unarranged Patterns",
        description="Also import patterns that were never arranged in 3D "
        "(left flat in MD's 2D window)",
        default=False,
    )
    fix_normals: BoolProperty(
        name="Fix Normals",
        description="Flip patterns whose faces point into the garment "
        "(e.g. collars) so every face points outward",
        default=True,
    )

    def invoke(self, context, event):
        # Drag-and-drop (FileHandler) arrives with filepath already set —
        # import straight away instead of opening the file browser.
        if self.filepath and os.path.isfile(self.filepath):
            return self.execute(context)
        return super().invoke(context, event)

    def execute(self, context):
        from .. import md_link

        path = self.filepath
        low = path.lower()

        native = None
        if low.endswith(PROJECT_EXTS):
            project = path
            try:
                native, info = build_garment_from_project(
                    context,
                    project,
                    self.unit_scale,
                    self.include_unarranged,
                    self.fix_normals,
                )
                if info["skipped"]:
                    self.report(
                        {"INFO"},
                        "Skipped patterns not arranged in 3D: "
                        + ", ".join(info["skipped"]),
                    )
                if info.get("fabrics"):
                    nt = sum(1 for f in info["fabrics"] if f["texture"])
                    use_material_view(context)
                    self.report({"INFO"}, f"Imported {len(info['fabrics'])} MD fabric(s), "
                                          f"{nt} with textures (Material Preview to see them)")
                if info.get("fabric_error"):
                    self.report({"WARNING"}, "Fabrics not imported: " + info["fabric_error"])
                if info["flipped"]:
                    self.report(
                        {"INFO"},
                        "Flipped inward-facing patterns: "
                        + ", ".join(info["flipped"]),
                    )
            except Exception as e:
                self.report({"WARNING"}, f"Direct .zprj read failed ({e})")
                native = None
            mesh = None
            if native is None:
                mesh = _sibling(path, MESH_EXTS)
                if mesh is None:
                    self.report(
                        {"ERROR"},
                        "No garment mesh could be read from this project, "
                        "and no OBJ/FBX export sits next to it.",
                    )
                    return {"CANCELLED"}
        elif low.endswith(MESH_EXTS):
            mesh = path
            project = _sibling(path, PROJECT_EXTS)
        else:
            self.report({"ERROR"}, "Pick a .zprj, .zpac, .obj, or .fbx file")
            return {"CANCELLED"}

        # --- import the mesh ---
        before = set(context.scene.objects)
        if native is not None:
            before.discard(native)
            mesh = project
        else:
            try:
                if mesh.lower().endswith(".obj"):
                    bpy.ops.wm.obj_import(filepath=mesh)
                else:
                    bpy.ops.import_scene.fbx(filepath=mesh)
            except Exception as e:
                self.report({"ERROR"}, f"Import failed: {e}")
                return {"CANCELLED"}

        new_objs = [o for o in context.scene.objects if o not in before]
        # Only the new garment may stay selected: Magic Sew treats every
        # selected mesh as one garment and would join an earlier import
        # into it (swallowing the new object).
        for o in list(context.selected_objects):
            o.select_set(False)
        for o in new_objs:
            o.select_set(True)
        meshes = [o for o in new_objs if o.type == "MESH"]
        if meshes:
            context.view_layer.objects.active = meshes[0]

        # --- link the sewing truth ---
        props = context.scene.stitcher
        seam_count = 0
        if project:
            try:
                seam_count = len(md_link.parse_seam_pairs(project))
            except Exception:
                seam_count = 0

        if native is not None and project and seam_count > 0:
            # store seam welds + garment grouping on the mesh so later steps
            # (retopo, garment split) never depend on vertex order
            try:
                from . import retopo_prep
                rep = retopo_prep.tag_garment(native, project)
                native["md_weak_links"] = [int(v) for t in rep["weak"] for v in t]
                if rep["garments"] > 1:
                    self.report(
                        {"INFO"},
                        f"{rep['garments']} separate garments detected in this project "
                        "(check the Garments tools if that looks wrong).",
                    )
            except Exception as e:
                self.report({"WARNING"}, f"Could not analyse garments ({e})")

        if project and seam_count > 0:
            props.md_project_path = project
            self.report(
                {"INFO"},
                f"Imported {os.path.basename(mesh)} — MD sewing linked: "
                f"{os.path.basename(project)} ({seam_count} seams). "
                "Magic Sew will use exact MD data.",
            )
            # Show the MD seams immediately (async preview: colored seam
            # overlays + sew pairs, no welding — Sew All commits them)
            try:
                if getattr(context, "window", None) is not None:
                    bpy.ops.stitcher.magic_sew_run("INVOKE_DEFAULT", mode="PREVIEW")
            except Exception:
                pass
        else:
            props.md_project_path = ""
            self.report(
                {"WARNING"},
                f"Imported {os.path.basename(mesh)} — no MD project found "
                "next to it. Magic Sew will fall back to geometric "
                "inference (less accurate).",
            )

        return {"FINISHED"}


# Drag-and-drop needs Blender 4.1+ (bpy.types.FileHandler). On older
# versions (including 4.0) the base class doesn't exist, so we guard the
# class definition itself.  bl_file_extensions must use commas (not
# semicolons) per the Blender 4.1 FileHandler docs.
STITCHER_FH_md_project = None
if hasattr(bpy.types, "FileHandler"):

    class STITCHER_FH_md_project(bpy.types.FileHandler):
        """Drag a .zprj/.zpac from the file explorer into the 3D viewport"""

        bl_idname = "STITCHER_FH_md_project"
        bl_label = "Marvelous Designer Project"
        bl_import_operator = "stitcher.import_md"
        bl_file_extensions = ".zprj,.zpac"

        @classmethod
        def poll_drop(cls, context):
            return context.area is not None and context.area.type == "VIEW_3D"


def _menu_func(self, context):
    self.layout.operator(
        STITCHER_OT_import_md.bl_idname,
        text="Marvelous Designer Garment (.zprj/.obj)",
        icon="MOD_CLOTH",
    )


classes = (STITCHER_OT_import_md,)


def register():
    safe_register_classes(classes)
    # FileHandler only on Blender 4.1+; STITCHER_FH_md_project is None on 4.0.
    if STITCHER_FH_md_project is not None:
        try:
            bpy.utils.register_class(STITCHER_FH_md_project)
        except Exception:
            pass
    bpy.types.TOPBAR_MT_file_import.append(_menu_func)


def unregister():
    if STITCHER_FH_md_project is not None:
        try:
            bpy.utils.unregister_class(STITCHER_FH_md_project)
        except Exception:
            pass
    try:
        bpy.types.TOPBAR_MT_file_import.remove(_menu_func)
    except Exception:
        pass
    safe_unregister_classes(classes)
