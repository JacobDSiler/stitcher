"""From a draped garment to a finished game asset.

``game_ready_steps`` takes retopo garments through layers, UVs, baking,
material, thickness, buttons and export. The one-button operator puts import,
retopo and sewing in front of it.
"""

import json
import os
import time

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .. import drape, fabrics, jobs, recipe, sides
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
    i for i in thickness.FABRIC_PRESETS if i[0] != "CUSTOM"] + [("CUSTOM", "My Own", "A thickness of your choice")]
DENSITY = [
    ("NONE", "Even", "Quads of one size everywhere"),
    ("AUTO", "Auto Density", "More quads at collars, folds and gathers"),
    ("QUICK", "Quick Estimate", "More quads where a moving body would bend the cloth. A guess, without simulating"),
    ("POSES", "Simulate Poses", "More quads where the cloth really bends and bunches, found by simulating fourteen "
                                "poses. Takes minutes")]


def _garments(context):
    """The selected retopos. A final mesh stands for the one it was made of."""
    found = {}
    for o in context.selected_objects:
        o = context.view_layer.objects.get(o.get("stitcher_finished", ""), o)
        if o.type == "MESH" and "stitcher_source" in o:
            found[o.name] = o
    return [found[name] for name in sorted(found)]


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

    def __init__(self, op):
        for name in GameReadyOptions.NAMES:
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


def pack_steps(objs, res, udim=False, grain=True, relax=False, low=0.0, high=1.0):
    """Lay out the UVs. Every garment has its own textures, so each may fill its own square."""
    rotation = "FLIP" if grain else "R90"
    mode = "PER_GARMENT" if udim else "SINGLE"
    groups = [objs] if udim else [[o] for o in objs]
    each = (high - low) / len(groups)
    for i, group in enumerate(groups):
        if relax:
            for o in group:
                uv_relax.relax_object_uvs(o, 20, 1.0)
        islands = uv_pack.read_islands(group)
        plan = yield jobs.Work(
            "Laying out UVs", low + each * i, low + each * (i + 1),
            lambda progress, islands=islands: uv_pack.plan_layout(islands, mode, res, rotation=rotation))
        uv_pack.write_layout(group, islands, plan, res)
        for o in group:
            o["stitcher_pack_cfg"] = json.dumps(dict(
                mode=mode, res=res, density_cm=10.0, detail_boost=1.5, rotate=False, padding=8,
                uniform=True, fill="TIGHT", rotation=rotation))


def bake_and_show(P, objs, outdir, restore_edit=False):
    """Bake Maps: also lays out UVs that never were, and puts the result on the garment."""
    plain = [o for o in objs if "stitcher_pack_cfg" not in o]
    if plain:
        yield from pack_steps(plain, int(P.resolution), low=0.0, high=0.08)
    began = time.time() - 2.0
    level, text = yield from bake_maps.bake_steps(P, objs, outdir, restore_edit, low=0.08, high=0.97)
    shown = [o for o in objs if build_material(o, outdir, began)[0] is not None]
    for o in shown:
        add_finish.refresh(o)
        _dress_final(o)
    if shown:
        fabrics.show(bpy.context)
        text += ", and put on the garment"
    return level, text


def _dress_final(o):
    """The final mesh wears what its retopo wears."""
    copy = bpy.data.objects.get(o.name + "_Finished")
    if copy is not None and len(o.data.materials):
        copy.data.materials.clear()
        copy.data.materials.append(o.data.materials[0])


def game_ready_steps(objs, S, low=0.0, high=1.0):
    """A job that finishes retopo garments. Returns the message to show."""
    from . import findings as fd

    context = bpy.context
    notes, problems = [], []
    res = _RES[S.quality]

    def at(share):
        return low + (high - low) * share

    for o in objs:  # hidden behind their final mesh, perhaps
        o.hide_set(False)
        o.hide_viewport = o.hide_render = False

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

    thick = {o.name: S.thickness_mm if S.fabric == "CUSTOM" else fabric_thickness(o) if S.fabric == "MD"
             else thickness.PRESET_MM[S.fabric] for o in objs}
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
                if o.stitcher_finish.inside != S.inside:
                    o.stitcher_finish.inside = S.inside
                    add_finish.refresh(o)
            else:
                add_finish.refresh(o)

    yield from pack_steps(objs, res, S.udim, S.grain, S.relax_uv, at(0.05), at(0.1))

    materials = 0
    if S.folder:
        context.scene.stitcher_bake_dir = S.folder
    outdir = bake_maps.resolve_output_dir(context.scene.stitcher_bake_dir)
    if S.bake and S.maps:
        os.makedirs(outdir, exist_ok=True)
        began = time.time() - 2.0
        settings = bake_maps.default_settings(S.maps, res)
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
    for o in objs:  # the original lies a millimetre beneath, and would show through
        source = _source(o)
        if source is not None and bpy.context.view_layer.objects.get(source.name) is not None:
            source.hide_set(True)
            source.hide_render = True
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


def _keep(self, context):
    if isinstance(self, STITCHER_Recipe):
        recipe.keep()


def _folder_changed(self, context):
    # Relative paths mean another place in every file
    if self.folder and not self.folder.startswith("//"):
        whole = os.path.abspath(self.folder)
        if whole != self.folder:
            self["folder"] = whole
    _keep(self, context)


class GameReadyOptions:
    NAMES = ("polycount", "edge_mm", "density", "density_boost", "figure", "quality", "udim", "bake", "maps", "grain",
             "add_thick", "fabric", "thickness_mm", "edge", "inside", "relax_uv", "findings", "findings_mode",
             "clearance", "reduce", "export", "folder")

    polycount: EnumProperty(
        name="Quads", default="GAME", update=_keep,
        items=[("MOBILE", "Mobile / Crowd", "5 cm quads"), ("GAME", "Game", "2.5 cm quads"),
               ("HERO", "Hero / Close-up", "1.5 cm quads"), ("CINEMATIC", "Cinematic / Film", "9 mm quads"),
               ("CUSTOM", "My Own Size", "Quads of the size you type")])
    edge_mm: FloatProperty(name="Quad Size (mm)", default=25, min=3, max=200, precision=0, update=_keep)
    density: EnumProperty(name="Density", items=DENSITY, default="NONE", update=_keep,
                          description="Where the retopo puts more quads")
    density_boost: FloatProperty(
        name="Density Boost", default=2.0, min=1.0, max=6.0, precision=1, update=_keep,
        description="How many times finer the quads get where the density is highest")
    figure: EnumProperty(
        name="If No Avatar", default="WOMAN", update=_keep,
        items=[("WOMAN", "Woman", "Fit a woman mannequin"), ("MAN", "Man", "Fit a man mannequin")],
        description="Poses need a body. The avatar in the MD file is used; without one, this mannequin is fitted")
    maps: EnumProperty(name="Maps", options={"ENUM_FLAG"}, items=bake_maps.MAP_ITEMS, default=MAPS, update=_keep)
    thickness_mm: FloatProperty(name="Thickness (mm)", default=1.0, min=0.05, max=50, soft_max=10, precision=2,
                                update=_keep)
    inside: EnumProperty(
        name="Inside", default="FULL", update=_keep,
        items=[("FULL", "Everywhere", "A closed garment"),
               ("BAND", "Near Openings", "Only as far in as one can see. Saves faces and texture"),
               ("NONE", "None", "The edges only")])
    folder: StringProperty(
        name="Folder", subtype="DIR_PATH", default="", update=_folder_changed,
        description="Where textures and exports go. Empty: the Folder of this Blender file, by default a folder "
                    "stitcher_bake next to it")
    quality: EnumProperty(name="Texture Size", items=QUALITY, default="GAME", update=_keep)
    udim: BoolProperty(name="Use UDIM Tiles if Needed", default=False, update=_keep,
                       description="Off: everything on one 0-1 texture. On: one tile per garment")
    bake: BoolProperty(name="Bake Maps", default=True, update=_keep)
    grain: BoolProperty(name="Keep Fabric Grain Upright", default=True, update=_keep,
                        description="Off packs tighter by turning pieces sideways")
    add_thick: BoolProperty(name="Finish", default=True, update=_keep,
                            description="Real cloth thickness, sewn edges and an inside. A garment that has a "
                                        "Finish already keeps its settings")
    fabric: EnumProperty(name="Thickness", items=THICKNESS, default="MD", update=_keep)
    edge: EnumProperty(name="Edges", items=add_finish.EDGES, default="SOFT", update=_keep)
    relax_uv: BoolProperty(name="Relax UV Stretch", default=False, update=_keep,
                           description="Remove draping stretch from the UVs before packing. "
                                       "Off keeps the UVs identical to the MD pattern")
    findings: BoolProperty(name="Include Buttons / Findings", default=True, update=_keep,
                           description="Seat the findings on the finished garment and add them to the export")
    findings_mode: EnumProperty(
        name="Findings Export", default="SHARED", update=_keep,
        items=[("SHARED", "Shared Meshes", "Each button is its own object sharing one mesh, parented to its "
                                          "garment. Smallest export"),
               ("MERGED", "One Mesh Per Garment", "Merge each garment's findings into one object parented to it")])
    clearance: BoolProperty(name="Separate Layers", default=True, update=_keep,
                            description="Push outer garments away from the ones underneath so layers do not "
                                        "poke through each other. Inner layers never move")
    reduce: EnumProperty(name="Reduce Afterwards", default="OFF", items=reduce_op.PRESETS, update=_keep,
                         description="Reduce the retopo before UVs and bake, keeping borders and seams")
    export: EnumProperty(
        name="Export File", default="NONE", update=_keep,
        items=[("NONE", "None", "Just prepare the mesh and material"),
               ("FBX", "FBX", "Write an .fbx (Unreal / Unity) into the maps folder"),
               ("GLB", "glTF (.glb)", "Write a .glb into the maps folder")])

    def draw_options(self, _context, layout, retopo=True):
        """The same rows in the panel, the file browser and the dialog."""
        layout.use_property_split = True
        layout.use_property_decorate = False

        def tick(col, name, **kw):
            row = col.row()
            row.use_property_split = False  # else there is no room for the words
            row.prop(self, name, **kw)

        def section(title, icon):
            col = layout.column(align=True)
            col.label(text=title, icon=icon)
            return col

        if retopo:
            col = section("Retopo", "MOD_REMESH")
            col.prop(self, "polycount")
            if self.polycount == "CUSTOM":
                col.prop(self, "edge_mm")
            col.prop(self, "density")
            if self.density != "NONE":
                col.prop(self, "density_boost")
            if self.density in {"QUICK", "POSES"}:
                col.prop(self, "figure")
        col = section("Finish", "MOD_SOLIDIFY")
        tick(col, "add_thick", text="Thickness and Edges")
        if self.add_thick:
            col.prop(self, "fabric")
            if self.fabric == "CUSTOM":
                col.prop(self, "thickness_mm")
            col.prop(self, "edge")
            col.prop(self, "inside")
        tick(col, "clearance")
        tick(col, "findings", text="Buttons")
        if self.findings:
            col.prop(self, "findings_mode", text="")
        col.prop(self, "reduce")
        col = section("Bake and Material", "MATERIAL")
        tick(col, "bake")
        col.prop(self, "quality")
        if self.bake:
            row = col.split(factor=0.4, align=True)
            row.label(text="")
            row.prop_menu_enum(self, "maps", text=f"{len(self.maps)} Maps")
        tick(col, "udim", text="UDIM Tiles")
        tick(col, "grain")
        tick(col, "relax_uv")
        col = section("Files", "FILE_FOLDER")
        col.prop(self, "export")
        col.prop(self, "folder")

    def from_recipe(self):
        """Start with the user's own settings."""
        for name, value in recipe.values(recipe.current()).items():
            setattr(self, name, set(value) if isinstance(value, list) else value)
        self.asked = True

    def to_recipe(self):
        """What was changed in a dialog counts as the user's setting too."""
        if self.asked:
            recipe.put(recipe.current(), {name: getattr(self, name) for name in self.NAMES})
            recipe.keep()


class STITCHER_Recipe(GameReadyOptions, bpy.types.PropertyGroup):
    """How garments are made with one button"""


def in_short(s):
    """One line that says what the button will do."""
    def title(name):
        return s.bl_rna.properties[name].enum_items[getattr(s, name)].name

    return ", ".join([
        f"{s.edge_mm:.0f} mm quads" if s.polycount == "CUSTOM" else title("polycount") + " quads",
        title("density").lower() if s.density != "NONE" else "even",
        title("edge").lower() if s.add_thick else "no finish",
        title("quality") + " maps" if s.bake and s.maps else "no bake",
        *([title("export")] if s.export != "NONE" else [])])


def draw_settings(layout, context):
    """The one button with its settings, in the panel."""
    wm = context.window_manager
    s = wm.stitcher_recipe
    box = layout.box()
    row = box.row(align=True)
    row.scale_y = 1.4
    row.operator("stitcher.whole_garment", icon="CHECKMARK")
    row.prop(wm, "stitcher_show_recipe", text="", icon="PREFERENCES")
    if not wm.stitcher_show_recipe:
        col = box.column(align=True)
        col.enabled = False
        words = in_short(s).split(", ")
        for i in range(0, len(words), 2):
            col.label(text=", ".join(words[i:i + 2]))
        return
    row = box.row(align=True)
    row.menu("STITCHER_MT_recipes", text="Saved Settings", icon="PRESET")
    row.operator("stitcher.save_recipe", text="", icon="ADD")
    s.draw_options(context, box.column())
    box.label(text="Kept for next time", icon="CHECKMARK")


class STITCHER_MT_recipes(bpy.types.Menu):
    """Use settings that were saved under a name"""

    bl_idname = "STITCHER_MT_recipes"
    bl_label = "Saved Settings"

    def draw(self, _context):
        layout = self.layout
        found = recipe.saved()
        for name in found:
            layout.operator("stitcher.use_recipe", text=name).name = name
        own = [n for n in found if n not in recipe.BUILT_IN]
        if own:
            layout.separator()
            for name in own:
                layout.operator("stitcher.forget_recipe", text=f"Delete {name}", icon="TRASH").name = name


class STITCHER_OT_use_recipe(bpy.types.Operator):
    """Make garments this way from now on"""

    bl_idname = "stitcher.use_recipe"
    bl_label = "Use Settings"
    bl_options = {"INTERNAL"}

    name: StringProperty()

    def execute(self, context):
        found = recipe.saved().get(self.name)
        if found is None:
            return {"CANCELLED"}
        recipe.put(recipe.current(), found)
        recipe.keep()
        self.report({"INFO"}, f"{self.name}: {in_short(recipe.current())}")
        return {"FINISHED"}


class STITCHER_OT_save_recipe(bpy.types.Operator):
    """Save these settings under a name"""

    bl_idname = "stitcher.save_recipe"
    bl_label = "Save Settings As"
    bl_options = {"INTERNAL"}

    name: StringProperty(name="Name", default="My Settings")

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self, width=260)

    def execute(self, context):
        name = self.name.strip()
        if not name or name in recipe.BUILT_IN:
            self.report({"ERROR"}, "Give it a name of its own")
            return {"CANCELLED"}
        recipe.save_as(name)
        self.report({"INFO"}, f"Saved as {name}")
        return {"FINISHED"}


class STITCHER_OT_forget_recipe(bpy.types.Operator):
    """Delete these saved settings"""

    bl_idname = "stitcher.forget_recipe"
    bl_label = "Delete Settings"
    bl_options = {"INTERNAL"}

    name: StringProperty()

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, _context):
        return {"FINISHED"} if recipe.forget(self.name) else {"CANCELLED"}


class STITCHER_OT_make_game_ready(GameReadyOptions, bpy.types.Operator):
    """Finish the edges, lay out the UVs, bake the maps and make the final mesh, in one go"""

    bl_idname = "stitcher.make_game_ready"
    bl_label = "Make Game-Ready"
    bl_options = {"REGISTER"}

    asked: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return bool(_garments(context))

    def invoke(self, context, event):
        self.from_recipe()
        for o in _garments(context):
            sides.check(sides.family(o)[0])
        return context.window_manager.invoke_props_dialog(self, width=380)

    def draw(self, context):
        wrong = {p for o in _garments(context) for p in sides.known(o)}
        if wrong:
            col = self.layout.column(align=True)
            col.alert = True
            col.label(text=f"{len(wrong)} patterns show the wrong side of their cloth", icon="ERROR")
            col.label(text="Close this and press Turn Over first", icon="BLANK1")
        self.draw_options(context, self.layout.column(), retopo=False)

    def execute(self, context):
        self.to_recipe()
        bake_maps._leave_edit_mode(context)
        return jobs.start(context, "Game-ready", game_ready_steps(_garments(context), Settings(self)), self.report)


def _within(steps, low, high):
    """A job as a part of another: its progress runs from low to high."""
    result = None

    def at(share):
        return low + (high - low) * share

    while True:
        try:
            step = steps.send(result)
        except StopIteration as end:
            return end.value
        if isinstance(step, jobs.Work):
            step = jobs.Work(step.label, at(step.low), at(step.high), step.function)
        elif isinstance(step, jobs.Note):
            step = jobs.Note(step.label, at(step.share))
        result = yield step


def _body_for(obj, figure):
    """The avatar from the garment's own MD file, or a mannequin fitted to it."""
    context = bpy.context
    scene, before = context.scene, context.scene.stitcher_body
    context.view_layer.objects.active = obj
    try:
        if bpy.ops.stitcher.load_avatar() == {"FINISHED"}:
            return scene.stitcher_body
    except RuntimeError:  # there is none in the file
        pass
    scene.stitcher_body = before
    bpy.ops.stitcher.add_mannequin(figure=figure)
    context.view_layer.objects.active = obj
    return scene.stitcher_body


def density_steps(obj, S, low, high):
    """Find out where the retopo needs more quads. Returns a problem, or None."""
    from . import deform_density, simulate, wear_test

    if S.density == "AUTO":
        yield jobs.Note("Looking for detail", low)
        retopo_native.write_density_group(obj, retopo_native.compute_auto_density(obj))
        return None
    yield jobs.Note("Finding a body for the poses", low)
    name, motion = obj.name, bpy.context.scene.stitcher_sim.motion
    try:
        body = _body_for(obj, S.figure)
        if S.density == "QUICK":
            need, _info = deform_density.compute_deform_need(obj, body)
            deform_density.write_need(obj, need, combine="REPLACE")
            return None
        settings = bpy.context.scene.stitcher_sim
        settings.motion, kept = "POSES", settings.distance
        settings["distance"] = 25.0
        try:
            session = simulate.Session(bpy.context, obj)
        finally:
            settings.distance = kept
        level, text = yield from _within(
            wear_test.STITCHER_OT_simulate_poses._steps(session, 0.5, "REPLACE", 120), low, high)
        return None if "INFO" in level else text
    except (ValueError, RuntimeError, ArithmeticError) as error:
        return str(error)
    finally:
        bpy.context.scene.stitcher_sim.motion = motion
        drape.running.discard(name)
        body = bpy.context.scene.stitcher_body
        if body is not None and bpy.context.view_layer.objects.get(body.name) is not None:
            body.hide_set(True)
            body.hide_render = True


def whole_steps(project, S):
    """Import, retopo, sew and finish one MD file."""
    from . import import_md, magic_run

    def read(progress):
        return import_md.prepare_garment(project, 0.001, progress=lambda _label, share: progress(share))

    data = yield jobs.Work("Reading the project", 0.0, 0.05, read)
    if data is None:
        raise RuntimeError("there is no garment in this file")
    yield jobs.Note("Building garment", 0.06)
    obj, notes = import_md.add_garment(bpy.context, project, data)
    if data["runs"]:  # before all else: it has to hang together when it moves
        yield jobs.Note("Sewing", 0.07)
        stats, *_rest = magic_run.run(bpy.context, obj, "SEW")
        if stats is None or not stats.pairs:
            raise RuntimeError("the seams from MD could not be sewn. Use Import MD Garment and Sew Garment to see why")
        if stats.failed:
            notes.append(f"{stats.failed} of {stats.failed + stats.pairs} seams could not be sewn")
    start = 0.08
    if S.density != "NONE":
        start = 0.3 if S.density == "POSES" else 0.12
        problem = yield from density_steps(obj, S, 0.08, start)
        if problem:
            notes.append(f"Even quads instead of {dict((d[0], d[1]) for d in DENSITY)[S.density]}: {problem}")
    if S.polycount == "CUSTOM":
        edge, near = S.edge_mm / 1000 / max(bpy.context.scene.unit_settings.scale_length, 1e-9), min(
            retopo_native.QUALITY_PRESETS.values(), key=lambda p: abs(p["edge_length"] * 1000 - S.edge_mm))
    else:
        near = retopo_native.QUALITY_PRESETS[S.polycount]
        edge = near["edge_length"] * retopo_native.size_factor(obj)
    made = yield from retopo_native.retopo_steps(
        obj, edge_length=edge, relax=near["relax"], snap_iterations=near["snap_iterations"],
        density_boost=S.density_boost, low=start, high=start + 0.2)
    retopo_native.finish_retopo(obj, made)
    level, text = yield from game_ready_steps(made, S, start + 0.22, 1.0)
    return level, ". ".join([text, *notes])


class STITCHER_OT_whole_garment(GameReadyOptions, bpy.types.Operator, ImportHelper):
    """Pick an MD project and get a finished game asset: import, sew, retopo, finish, UVs and bake"""

    bl_idname = "stitcher.whole_garment"
    bl_label = "MD to Game Asset"
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    filename_ext = ""
    filter_glob: StringProperty(default="*.zprj;*.zpac", options={"HIDDEN"})
    asked: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        self.from_recipe()
        return ImportHelper.invoke(self, context, event)

    def draw(self, context):
        self.draw_options(context, self.layout.column())

    def execute(self, context):
        if not os.path.isfile(self.filepath) or not self.filepath.lower().endswith((".zprj", ".zpac")):
            self.report({"ERROR"}, "Pick a .zprj or .zpac file")
            return {"CANCELLED"}
        self.to_recipe()
        bake_maps._leave_edit_mode(context)
        return jobs.start(context, os.path.basename(self.filepath),
                          whole_steps(self.filepath, Settings(self)), self.report)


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
            _dress_final(o)
        if made:
            fabrics.show(context)
        self.report({"INFO"} if made else {"WARNING"}, f"Built {made} materials"
                    + (f"; no baked maps for {', '.join(missing)}" if missing else ""))
        return {"FINISHED"} if made else {"CANCELLED"}


classes = (STITCHER_Recipe, STITCHER_OT_make_game_ready, STITCHER_OT_whole_garment, STITCHER_OT_rebuild_materials,
           STITCHER_MT_recipes, STITCHER_OT_use_recipe, STITCHER_OT_save_recipe, STITCHER_OT_forget_recipe)


def register():
    safe_register_classes(classes)
    bpy.types.WindowManager.stitcher_recipe = bpy.props.PointerProperty(type=STITCHER_Recipe)
    bpy.types.WindowManager.stitcher_show_recipe = BoolProperty(
        name="Settings", default=False, description="Choose what MD to Game Asset makes. Kept for next time")
    recipe.register()


def unregister():
    recipe.unregister()
    for name in ("stitcher_recipe", "stitcher_show_recipe"):
        if hasattr(bpy.types.WindowManager, name):
            delattr(bpy.types.WindowManager, name)
    safe_unregister_classes(classes)
