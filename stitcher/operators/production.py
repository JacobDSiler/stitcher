"""From a draped garment to a finished game asset.

``game_ready_steps`` takes retopo garments through layers, UVs, baking,
material, thickness, buttons and export. The one-button operator puts import,
retopo and sewing in front of it.
"""

import json
import os
import time

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .. import fabrics, jobs, sides
from ..reg import safe_register_classes, safe_unregister_classes
from . import add_finish, bake_maps, clearance as clearance_op, reduce as reduce_op, retopo_native, thickness, uv_pack, uv_relax

QUALITY = [
    ("PREVIEW", "Preview (1K)", "Quick look: 1024 px"),
    ("GAME", "Game (2K)", "2048 px"),
    ("HERO", "Hero (4K)", "4096 px"),
    ("CINEMA", "Cinematic (8K)", "8192 px"),
]
_RES = {"PREVIEW": 1024, "GAME": 2048, "HERO": 4096, "CINEMA": 8192}
MAPS = {"NORMAL", "AO", "BASECOLOR", "ROUGHNESS", "METALLIC", "OPACITY"}
THICKNESS = [("MD", "From MD", "The thickness set on the garment's own fabrics in MD")] + [
    i for i in thickness.FABRIC_PRESETS if i[0] != "CUSTOM"]


def _garments(context):
    return sorted((o for o in context.selected_objects
                   if o.type == "MESH" and "stitcher_source" in o), key=lambda o: o.name)


def _source(ob):
    return bpy.data.objects.get(ob.get("stitcher_source", ""))


# ---------------------------------------------------------------------------
# material + export prep
# ---------------------------------------------------------------------------

def _load_map(path, tiles, colorspace):
    """Load a baked map; one image (UDIM-tiled when there is more than one tile)."""
    import os
    img = None
    if len(tiles) > 1:
        try:
            bpy.ops.image.open(filepath=path, use_udim_detecting=True)
            img = bpy.data.images[-1]
        except Exception:
            img = None
        if img is None or img.source != "TILED":
            img = bpy.data.images.load(path, check_existing=True)
            img.source = "TILED"
            have = {t.number for t in img.tiles}
            for t in tiles:
                if t not in have:
                    img.tiles.new(tile_number=t)
    else:
        img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "Non-Color"
    return img


def build_material(ob, outdir, since=None):
    """Create '<object>_Mat' from the baked maps in `outdir` and put it on `ob`.
    Returns (material, list of maps found)."""
    tiles = [int(t) for t in ob.get("stitcher_udim_tiles", [1001])]
    found = {}
    for kind, nice in bake_maps.NICE.items():
        path = os.path.join(outdir, f"{ob.name}_{nice}.{tiles[0]}.png")
        if os.path.exists(path) and (since is None or os.path.getmtime(path) >= since):
            found[kind] = _load_map(path, tiles, "Non-Color")
            found[kind].reload()
            if kind in ("BASECOLOR", "ID"):
                found[kind].colorspace_settings.name = "sRGB"
    if not found:
        return None, []
    ob["stitcher_maps"] = sorted(found)
    name = ob.name + "_Mat"
    old = bpy.data.materials.get(name)
    if old is not None:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = 0.8
    textures = {}
    for kind in bake_maps.NICE:
        if kind in found:
            node = textures[kind] = nodes.new("ShaderNodeTexImage")
            node.image, node.label = found[kind], bake_maps.NICE[kind]
            node.location = (-800, 500 - 290 * (len(textures) - 1))
    if "BASECOLOR" in textures:
        color = textures["BASECOLOR"].outputs["Color"]
        if "AO" in textures:
            mix = nodes.new("ShaderNodeMix")
            mix.data_type, mix.blend_type, mix.location = "RGBA", "MULTIPLY", (-320, 400)
            mix.label = "Color x AO (Factor = AO strength)"
            mix.inputs[0].default_value = 0.6
            links.new(color, mix.inputs[6])
            links.new(textures["AO"].outputs["Color"], mix.inputs[7])
            color = mix.outputs[2]
        links.new(color, shader.inputs["Base Color"])
    same = bake_maps.even_values(_source(ob))
    for kind, socket in (("ROUGHNESS", "Roughness"), ("METALLIC", "Metallic"), ("OPACITY", "Alpha")):
        if kind in same and kind not in textures:
            shader.inputs[socket].default_value = same[kind]
        if kind in textures:
            links.new(textures[kind].outputs["Color"], shader.inputs[socket])
    if "OPACITY" in textures:
        fabrics.set_see_through(mat)
    if "NORMAL" in textures:
        bump = nodes.new("ShaderNodeNormalMap")
        bump.location = (-320, -200)
        links.new(textures["NORMAL"].outputs["Color"], bump.inputs["Color"])
        links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    return mat, sorted(found)


def prepare_for_export(ob):
    """Smooth shading, applied transforms, one clean UV map, sensible names."""
    import numpy as np
    me = ob.data
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    if me.uv_layers and me.uv_layers.active is not None:
        me.uv_layers.active.name = "UVMap"
        for extra in [l for l in me.uv_layers if l.name != "UVMap"]:
            me.uv_layers.remove(extra)
    me.update()
    try:
        prev = bpy.context.view_layer.objects.active
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        bpy.context.view_layer.objects.active = prev
    except Exception:
        pass
    me.name = ob.name


def fabric_thickness(ob, default=1.0):
    """The usual thickness in mm of the MD fabrics this garment is made of."""
    source = _source(ob)
    if source is None:
        return default
    area = {}
    for poly in source.data.polygons:
        area[poly.material_index] = area.get(poly.material_index, 0.0) + poly.area
    values = []
    for index, size in area.items():
        mat = source.data.materials[index] if index < len(source.data.materials) else None
        try:
            values.append((json.loads(mat["md_physics"])["thickness"], size))
        except (KeyError, TypeError, ValueError):
            continue
    if not values:
        return default
    values.sort()
    half, seen = sum(size for _t, size in values) / 2, 0.0
    for value, size in values:
        seen += size
        if seen >= half:
            return min(max(value, 0.2), 10.0)


# ---------------------------------------------------------------------------
# the job
# ---------------------------------------------------------------------------


class Settings:
    """What the operators below ask for, as plain values."""

    names = ("quality", "udim", "bake", "grain", "add_thick", "fabric", "edge", "relax_uv", "findings",
             "findings_mode", "clearance", "reduce", "export")

    def __init__(self, op):
        for name in self.names:
            setattr(self, name, getattr(op, name))


def _nearest(garments, point):
    best = None
    for g in garments:
        ok, loc, _n, _i = g.closest_point_on_mesh(g.matrix_world.inverted() @ point)
        if ok:
            d = (g.matrix_world @ loc - point).length
            if best is None or d < best[0]:
                best = (d, g)
    return best[1] if best else None


def _hold(child, parent):
    world = child.matrix_world.copy()
    child.parent = parent
    child.matrix_parent_inverse = parent.matrix_world.inverted()
    child.matrix_world = world


def game_ready_steps(objs, S, low=0.0, high=1.0):
    """A job that finishes retopo garments. Returns the message to show."""
    from . import findings as fd

    context = bpy.context
    notes, problems = [], []
    res = _RES[S.quality]

    def at(share):
        return low + (high - low) * share

    wrong = {p for o in objs for p in sides.check(sides.family(o)[0])}
    if wrong:
        problems.append(f"{len(wrong)} patterns show the wrong side of their cloth. Turn them over in the "
                        "Retopo & Finish panel, then do this again")

    # Each button's garment, before anything moves
    trims = []
    if S.findings:
        sources = {o.get("stitcher_source") for o in objs}
        for f in fd._all_findings():
            if f.parent is None or f.parent.name in sources or f.parent in objs:
                trims.append((f, _nearest(objs, f.matrix_world.translation)))
        for f, g in trims:
            f["stitcher_garment"] = g.name if g else ""

    if S.reduce != "OFF":
        yield jobs.Note("Reducing", at(0.0))
        a = b = 0
        for o in objs:
            x, y = reduce_op.reduce_object(o, reduce_op.PRESET_RATIO[S.reduce])
            a, b = a + x, b + y
        notes.append(f"{a:,} to {b:,} faces")

    thick = {o.name: fabric_thickness(o) if S.fabric == "MD" else thickness.PRESET_MM[S.fabric] for o in objs}
    if S.clearance and len(objs) > 1:
        yield jobs.Note("Separating layers", at(0.02))
        gap = (max(thick.values()) if S.add_thick else 0.5) + 1.0
        unit = 0.001 / max(context.scene.unit_settings.scale_length, 1e-9)
        try:
            clearance_op.separate_layers(objs, gap, unit=unit, findings=[f for f, _g in trims] or None)
        except Exception as error:
            problems.append(f"layers not separated ({error})")

    # The finish comes first: the UVs need room for its edges and its inside
    if S.add_thick:
        yield jobs.Note("Finishing the edges", at(0.04))
        for o in objs:
            if add_finish.modifier_of(o) is None:
                add_finish.add_finish(o, thick[o.name], S.edge)
            else:
                add_finish.refresh(o)

    # Every garment has its own textures, so each may fill its own square
    rotation = "FLIP" if S.grain else "R90"
    mode = "PER_GARMENT" if S.udim else "SINGLE"
    groups = [objs] if S.udim else [[o] for o in objs]
    for i, group in enumerate(groups):
        if S.relax_uv:
            for o in group:
                uv_relax.relax_object_uvs(o, 20, 1.0)
        islands = uv_pack.read_islands(group)
        plan = yield jobs.Work(
            "Laying out UVs", at(0.05 + 0.05 * i / len(groups)), at(0.05 + 0.05 * (i + 1) / len(groups)),
            lambda progress, islands=islands: uv_pack.plan_layout(islands, mode, res, rotation=rotation))
        uv_pack.write_layout(group, islands, plan, res)
        for o in group:
            o["stitcher_pack_cfg"] = json.dumps(dict(
                mode=mode, res=res, density_cm=10.0, detail_boost=1.5, rotate=False, padding=8,
                uniform=True, fill="TIGHT", rotation=rotation))

    materials = 0
    outdir = bake_maps.resolve_output_dir(context.scene.stitcher_bake_dir)
    if S.bake:
        os.makedirs(outdir, exist_ok=True)
        began = time.time() - 2.0
        settings = bake_maps.default_settings(MAPS, res)
        level, text = yield from bake_maps.bake_steps(settings, objs, outdir, low=at(0.1), high=at(0.9))
        if "WARNING" in level:
            problems.append(text)
        yield jobs.Note("Building materials", at(0.9))
        for o in objs:
            made, _maps = build_material(o, outdir, began)
            if made is None:
                problems.append(f"no maps were baked for {o.name}")
            materials += made is not None

    final = list(objs)
    if S.add_thick:
        for i, o in enumerate(objs):
            yield jobs.Note("Making the final mesh", at(0.92 + 0.04 * i / len(objs)))
            add_finish.refresh(o)  # it has a new material
            final[i] = add_finish.realise(o)
            o.hide_set(True)
            o.hide_render = True
    yield jobs.Note("Finishing", at(0.97))
    for o in final:
        prepare_for_export(o)
        o.hide_set(False)
        o.hide_viewport = False

    extra = []
    if trims:
        shown = dict(zip((o.name for o in objs), final))
        for f, _g in trims:
            g = shown.get(f.get("stitcher_garment", "")) or final[0]
            fd._snap_to(g, f)
            _hold(f, g)
            f["stitcher_garment"] = g.name
            f.hide_set(False)
            f.hide_viewport = f.hide_render = False
        if S.findings_mode == "MERGED":
            for g in final:
                mine = [f for f, _g in trims if f.get("stitcher_garment") == g.name]
                name = g.name + "_Findings"
                old = bpy.data.objects.get(name)
                if old is not None:
                    bpy.data.objects.remove(old, do_unlink=True)
                merged = fd.merge_findings(bpy.context, name=name, obs=mine) if mine else None
                if merged is not None:
                    _hold(merged, g)
                    extra.append(merged)
                    for f in mine:
                        f.hide_set(True)
                        f.hide_render = True
        else:
            extra = [f for f, _g in trims]

    bpy.ops.object.select_all(action="DESELECT")
    for o in final + extra:
        o.select_set(True)
    bpy.context.view_layer.objects.active = final[0]
    if S.export != "NONE":
        yield jobs.Note("Exporting", at(0.98))
        os.makedirs(outdir, exist_ok=True)
        base = os.path.join(outdir, final[0].name)
        if S.export == "FBX":
            bpy.ops.export_scene.fbx(filepath=base + ".fbx", use_selection=True, path_mode="COPY",
                                     embed_textures=False, add_leaf_bones=False, mesh_smooth_type="FACE")
        else:
            bpy.ops.export_scene.gltf(filepath=base + ".glb", use_selection=True, export_format="GLB")
        notes.append(f"exported to {outdir}")
    if materials:
        fabrics.show(bpy.context)
    tris = 0
    for o in final + extra:
        o.data.calc_loop_triangles()
        tris += len(o.data.loop_triangles)
    text = ". ".join([f"Game-ready: {', '.join(o.name for o in final)}, {tris:,} triangles", *notes])
    if problems:
        return {"WARNING"}, text + ". Problems: " + "; ".join(problems)
    return {"INFO"}, text


class GameReadyOptions:
    quality: EnumProperty(name="Texture Size", items=QUALITY, default="GAME")
    udim: BoolProperty(name="Use UDIM Tiles if Needed", default=False,
                       description="Off: everything on one 0-1 texture. On: one tile per garment")
    bake: BoolProperty(name="Bake Maps", default=True)
    grain: BoolProperty(name="Keep Fabric Grain Upright", default=True,
                        description="Off packs tighter by turning pieces sideways")
    add_thick: BoolProperty(name="Finish", default=True,
                            description="Real cloth thickness, sewn edges and an inside. A garment that has a "
                                        "Finish already keeps its settings")
    fabric: EnumProperty(name="Thickness", items=THICKNESS, default="MD")
    edge: EnumProperty(name="Edges", items=add_finish.EDGES, default="SOFT")
    relax_uv: BoolProperty(name="Relax UV Stretch", default=False,
                           description="Remove draping stretch from the UVs before packing. "
                                       "Off keeps the UVs identical to the MD pattern")
    findings: BoolProperty(name="Include Buttons / Findings", default=True,
                           description="Seat the findings on the finished garment and add them to the export")
    findings_mode: EnumProperty(
        name="Findings Export", default="SHARED",
        items=[("SHARED", "Shared Meshes", "Each button is its own object sharing one mesh, parented to its "
                                          "garment. Smallest export"),
               ("MERGED", "One Mesh Per Garment", "Merge each garment's findings into one object parented to it")])
    clearance: BoolProperty(name="Separate Layers", default=True,
                            description="Push outer garments away from the ones underneath so layers do not "
                                        "poke through each other. Inner layers never move")
    reduce: EnumProperty(name="Reduce Afterwards", default="OFF", items=reduce_op.PRESETS,
                         description="Reduce the retopo before UVs and bake, keeping borders and seams")
    export: EnumProperty(
        name="Export File", default="NONE",
        items=[("NONE", "None", "Just prepare the mesh and material"),
               ("FBX", "FBX", "Write an .fbx (Unreal / Unity) into the maps folder"),
               ("GLB", "glTF (.glb)", "Write a .glb into the maps folder")])

    def draw_options(self, context, layout):
        col = layout.column()
        col.prop(self, "quality")
        col.prop(self, "reduce")
        col.prop(self, "clearance")
        col.prop(self, "findings")
        if self.findings:
            col.prop(self, "findings_mode", text="")
        col.prop(self, "bake")
        col.prop(self, "add_thick")
        if self.add_thick:
            col.prop(self, "fabric")
            col.prop(self, "edge")
        col.prop(context.scene, "stitcher_bake_dir", text="Folder")
        col.prop(self, "export")
        col.separator()
        col.prop(self, "udim")
        col.prop(self, "grain")
        col.prop(self, "relax_uv")


class STITCHER_OT_make_game_ready(GameReadyOptions, bpy.types.Operator):
    """Finish the edges, lay out the UVs, bake the maps and make the final mesh, in one go"""

    bl_idname = "stitcher.make_game_ready"
    bl_label = "Make Game-Ready"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return bool(_garments(context))

    def invoke(self, context, event):
        for o in _garments(context):
            sides.check(sides.family(o)[0])
        return context.window_manager.invoke_props_dialog(self, width=330)

    def draw(self, context):
        wrong = {p for o in _garments(context) for p in sides.known(o)}
        if wrong:
            col = self.layout.column(align=True)
            col.alert = True
            col.label(text=f"{len(wrong)} patterns show the wrong side of their cloth", icon="ERROR")
            col.label(text="Close this and press Turn Them Over first", icon="BLANK1")
        self.draw_options(context, self.layout)

    def execute(self, context):
        bake_maps._leave_edit_mode(context)
        return jobs.start(context, "Game-ready", game_ready_steps(_garments(context), Settings(self)), self.report)


def whole_steps(project, polycount, S):
    """Import, retopo, sew and finish one MD file."""
    from . import import_md, magic_run

    def read(progress):
        return import_md.prepare_garment(project, 0.001, progress=lambda _label, share: progress(share))

    data = yield jobs.Work("Reading the project", 0.0, 0.05, read)
    if data is None:
        raise RuntimeError("there is no garment in this file")
    yield jobs.Note("Building garment", 0.06)
    obj, notes = import_md.add_garment(bpy.context, project, data)
    preset = retopo_native.QUALITY_PRESETS[polycount]
    made = yield from retopo_native.retopo_steps(
        obj, edge_length=preset["edge_length"] * retopo_native.size_factor(obj), relax=preset["relax"],
        snap_iterations=preset["snap_iterations"], low=0.08, high=0.3)
    yield jobs.Note("Sewing", 0.31)
    if data["runs"]:
        magic_run.run(bpy.context, obj, "SEW")
    retopo_native.finish_retopo(obj, made)
    level, text = yield from game_ready_steps(made, S, 0.33, 1.0)
    return level, ". ".join([text, *notes])


class STITCHER_OT_whole_garment(GameReadyOptions, bpy.types.Operator, ImportHelper):
    """Pick an MD project and get a finished game asset: import, sew, retopo, finish, UVs and bake"""

    bl_idname = "stitcher.whole_garment"
    bl_label = "MD File to Game Asset"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    filename_ext = ""
    filter_glob: StringProperty(default="*.zprj;*.zpac", options={"HIDDEN"})
    polycount: EnumProperty(
        name="Polycount", default="GAME",
        items=[("MOBILE", "Mobile / Crowd", "5 cm quads"), ("GAME", "Game", "2.5 cm quads"),
               ("HERO", "Hero / Close-up", "1.5 cm quads"), ("CINEMATIC", "Cinematic / Film", "9 mm quads")])

    def draw(self, context):
        self.layout.prop(self, "polycount")
        self.draw_options(context, self.layout)

    def execute(self, context):
        if not os.path.isfile(self.filepath) or not self.filepath.lower().endswith((".zprj", ".zpac")):
            self.report({"ERROR"}, "Pick a .zprj or .zpac file")
            return {"CANCELLED"}
        bake_maps._leave_edit_mode(context)
        return jobs.start(context, os.path.basename(self.filepath),
                          whole_steps(self.filepath, self.polycount, Settings(self)), self.report)


class STITCHER_OT_rebuild_materials(bpy.types.Operator):
    """Build the material for each selected retopo garment from the maps already baked
    in the maps folder"""

    bl_idname = "stitcher.rebuild_materials"
    bl_label = "Rebuild Materials from Baked Maps"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_garments(context))

    def execute(self, context):
        outdir = bake_maps.resolve_output_dir(context.scene.stitcher_bake_dir)
        made, missing = 0, []
        for o in _garments(context):
            material, _maps = build_material(o, outdir)
            if material is None:
                missing.append(o.name)
                continue
            made += 1
            add_finish.refresh(o)
            copy = bpy.data.objects.get(o.name + "_Finished")
            if copy is not None:
                copy.data.materials.clear()
                copy.data.materials.append(material)
        if made:
            fabrics.show(context)
        self.report({"INFO"} if made else {"WARNING"}, f"Built {made} materials"
                    + (f"; no baked maps for {', '.join(missing)}" if missing else ""))
        return {"FINISHED"} if made else {"CANCELLED"}


classes = (STITCHER_OT_make_game_ready, STITCHER_OT_whole_garment, STITCHER_OT_rebuild_materials)


def register():
    bpy.types.Scene.stitcher_show_advanced = BoolProperty(
        name="Single Steps", default=False,
        description="Show the individual UV, bake and thickness tools")
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
    del bpy.types.Scene.stitcher_show_advanced
