"""One-button production flow: relax UV stretch -> tight pack -> bake -> (optional) thickness."""
import bpy
from . import reduce as reduce_op
from bpy.props import BoolProperty, EnumProperty

from . import thickness, uv_pack, uv_relax, bake_maps, clearance as clearance_op

QUALITY = [
    ("PREVIEW", "Preview (1K)", "Quick look: 1024 px, normal + AO"),
    ("GAME", "Game (2K)", "2048 px, all maps"),
    ("HERO", "Hero (4K)", "4096 px, all maps"),
    ("CINEMA", "Cinematic (8K)", "8192 px, all maps"),
]
_RES = {"PREVIEW": 1024, "GAME": 2048, "HERO": 4096, "CINEMA": 8192}
_MAPS = {"PREVIEW": {"NORMAL", "AO", "BASECOLOR"},
         "GAME": {"NORMAL", "AO", "CURVATURE", "THICKNESS", "ID", "BASECOLOR"}}
_MAPS["HERO"] = _MAPS["CINEMA"] = _MAPS["GAME"]


def _garments(context):
    return sorted((o for o in context.selected_objects
                   if o.type == "MESH" and "stitcher_source" in o), key=lambda o: o.name)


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
    import os
    tiles = [int(t) for t in ob.get("stitcher_udim_tiles", [1001])]
    found = {}
    for kind, nice in bake_maps.NICE.items():
        p = os.path.join(outdir, f"{ob.name}_{nice}.{tiles[0]}.png")
        if os.path.exists(p) and (since is None or os.path.getmtime(p) >= since):
            found[kind] = _load_map(p, tiles, "Non-Color")
            if kind in ("BASECOLOR", "ID"):
                found[kind].colorspace_settings.name = "sRGB"
    if not found:
        return None, []
    name = ob.name + "_Mat"
    old = bpy.data.materials.get(name)
    if old is not None:
        bpy.data.materials.remove(old)
    src = bpy.data.objects.get(ob.get("stitcher_source", ""))
    src_mats = [m for m in (src.data.materials if src else []) if m is not None and m.use_nodes]
    md_nodes = []
    if src_mats:
        # start from the material made at import (it holds the embedded MD fabric textures)
        mat = src_mats[0].copy()
        mat.name = name
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if bsdf is None or out is None:
            nt.nodes.clear()
            bsdf = out = None
            src_mats = []
    if src_mats:
        for l in list(nt.links):
            if l.to_node == bsdf and l.to_socket.name in ("Base Color", "Normal"):
                nt.links.remove(l)
        md_nodes = [n for n in nt.nodes if n not in (bsdf, out)]
        have = {n.image.name for n in md_nodes if n.type == "TEX_IMAGE" and n.image}
        for m in src_mats[1:]:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image and n.image.name not in have:
                    c = nt.nodes.new("ShaderNodeTexImage")
                    c.image = n.image
                    c.label = n.image.name
                    md_nodes.append(c)
                    have.add(n.image.name)
        # reference nodes live in a frame below the baked setup
        fr = nt.nodes.new("NodeFrame")
        fr.label = "MD embedded fabric (reference - not connected)"
        yy = -900
        for n in md_nodes:
            n.parent = fr
            n.location = (-1100 + 300 * (md_nodes.index(n) % 3), yy - 280 * (md_nodes.index(n) // 3))
        out.location = (700, 0)
        bsdf.location = (420, 0)
    else:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (700, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (420, 0)
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        bsdf.inputs["Roughness"].default_value = 0.85
        for k in ("Sheen Weight", "Sheen"):
            if k in bsdf.inputs:
                bsdf.inputs[k].default_value = 0.3
                break
    base = nt.nodes.new("ShaderNodeRGB")
    base.label = "Fabric colour (change me)"
    base.outputs[0].default_value = (0.55, 0.55, 0.55, 1.0)
    base.location = (-200, 300)
    y = 300
    node_for = {}
    for kind, img in found.items():
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img
        n.label = bake_maps.NICE[kind]
        n.interpolation = "Linear"
        n.location = (-700, y)
        y -= 280
        node_for[kind] = n
    if "NORMAL" in node_for:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (180, -250)
        nt.links.new(node_for["NORMAL"].outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if "BASECOLOR" in node_for:
        base = node_for["BASECOLOR"]
        base_out = base.outputs["Color"]
    else:
        base_out = base.outputs[0]
    if "AO" in node_for:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.6
        mix.location = (180, 250)
        mix.label = "Colour x AO (Factor = AO strength)"
        nt.links.new(base_out, mix.inputs["A"])
        nt.links.new(node_for["AO"].outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(base_out, bsdf.inputs["Base Color"])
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


class STITCHER_OT_make_game_ready(bpy.types.Operator):
    """Relax UV stretch, pack the UVs as tightly as possible, bake the maps and
    (optionally) add fabric thickness, in one go"""

    bl_idname = "stitcher.make_game_ready"
    bl_label = "Make Game-Ready"
    bl_options = {"REGISTER"}

    quality: EnumProperty(name="Quality", items=QUALITY, default="GAME")
    udim: BoolProperty(name="Use UDIM Tiles if Needed", default=False,
                       description="Off: everything on one 0-1 texture. On: one tile per garment")
    bake: BoolProperty(name="Bake Maps", default=True)
    grain: BoolProperty(name="Keep Fabric Grain Upright", default=True,
                        description="Off packs tighter by turning pieces sideways")
    add_thick: BoolProperty(name="Add Fabric Thickness", default=True,
                            description="Creates a <name>_Thick copy with real cloth thickness")
    fabric: EnumProperty(name="Fabric", items=thickness.FABRIC_PRESETS, default="WOOL")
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
    reduce: EnumProperty(name="Polycount", default="OFF", items=reduce_op.PRESETS,
                         description="Reduce the retopo before UVs and bake, keeping borders and seams")
    export: EnumProperty(
        name="Export File", default="NONE",
        items=[("NONE", "None", "Just prepare the mesh and material"),
               ("FBX", "FBX", "Write an .fbx (Unreal / Unity) into the maps folder"),
               ("GLB", "glTF (.glb)", "Write a .glb into the maps folder")])

    @classmethod
    def poll(cls, context):
        return bool(_garments(context))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=330)

    def draw(self, context):
        col = self.layout.column()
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
        col.prop(context.scene, "stitcher_material_view")
        if self.bake:
            col.prop(context.scene, "stitcher_bake_dir", text="Maps Folder")
            col.prop(self, "export")
        col.separator()
        col.prop(self, "udim")
        col.prop(self, "grain")
        col.prop(self, "relax_uv")

    def execute(self, context):
        objs = _garments(context)
        was_edit = bake_maps._leave_edit_mode(context)
        res = _RES[self.quality]
        if self.bake:
            nofab = [o.name for o in objs
                     if (bpy.data.objects.get(o.get("stitcher_source", "")) is None
                         or not len(bpy.data.objects[o["stitcher_source"]].data.materials))]
            if nofab:
                self.report({"WARNING"}, "No MD fabric on the source garment, so no Base Color map will "
                                         "be baked (the material stays grey). Re-import the .zprj/.zpac "
                                         "with this version of Stitcher to get the fabrics.")
        fl0 = []
        if self.findings:
            # remember which garment each finding is sewn on, before layers move around
            from . import findings as _fd0
            fl0 = _fd0._all_findings()
            for f in fl0:
                best = None
                for g in objs:
                    ok, loc, _n, _i = g.closest_point_on_mesh(
                        g.matrix_world.inverted() @ f.matrix_world.translation)
                    if ok:
                        d = (g.matrix_world @ loc - f.matrix_world.translation).length
                        if best is None or d < best[0]:
                            best = (d, g)
                if best is not None:
                    f["stitcher_garment"] = best[1].name
        if self.reduce != "OFF":
            a = b = 0
            for o in objs:
                x, y = reduce_op.reduce_object(o, reduce_op.PRESET_RATIO[self.reduce])
                a += x
                b += y
            self.report({"INFO"}, f"Reduced {a:,} -> {b:,} faces")
        if self.clearance and len(objs) > 1:
            try:
                gap = (thickness.PRESET_MM.get(self.fabric, 2.0) if self.add_thick else 0.5) + 1.0
                unit = 0.001 / max(context.scene.unit_settings.scale_length, 1e-9)
                reps = clearance_op.separate_layers(objs, gap, unit=unit, findings=fl0 or None)
                mv = [r for r in reps if r["moved"]]
                left = sum(r["after"] for r in reps)
                self.report({"INFO"}, "Layers separated: " + (", ".join(
                    f"{r['name'].split('_')[-2] if '_' in r['name'] else r['name']} up to {r['max_mm']:.1f} mm"
                    for r in mv) or "already clear")
                    + (f" ({left} vertices still touch)" if left else ""))
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.report({"WARNING"}, f"Layer separation skipped: {e}")
        # 1+2: relax + tight pack (the pack operator relaxes first)
        rep = uv_pack.pack_objects_with_relax(
            objs, "PER_GARMENT" if self.udim else "SINGLE", res,
            rotation="FLIP" if self.grain else "R90", relax=self.relax_uv)
        import json
        cfg = json.dumps(rep["cfg"])
        for o in objs:
            o["stitcher_pack_cfg"] = cfg
        msg = f"Packed {len(objs)} garment(s), {rep['coverage'] * 100:.0f}% of the tile used"
        self.report({"INFO"}, msg)

        t_start = [None]

        def thicken(ctx, job=None):
            import traceback
            final = [o for o in objs if o.name in bpy.data.objects]
            problems = []
            mats = []

            def step(label, fn):
                try:
                    return fn()
                except Exception as e:
                    traceback.print_exc()
                    problems.append(f"{label}: {e}")
                    return None

            try:
                # 1) a material for EVERY garment, before anything else can go wrong
                if self.bake:
                    outdir = bake_maps.resolve_output_dir(ctx.scene.stitcher_bake_dir)
                    for o in final:
                        r = step(f"material {o.name}", lambda o=o: build_material(o, outdir, t_start[0]))
                        if r and r[0] is not None:
                            mats.append(r[0].name)
                        elif r is not None:
                            problems.append(f"no NEW baked maps for {o.name} in {outdir} (the bake did not finish; "
                                            "check the system console for 'Bake failed')")
                # 2) thickness, one garment at a time (the tool works on the active object)
                if self.add_thick and final:
                    done = []
                    for o in final:
                        def thick(o=o):
                            bpy.ops.object.select_all(action="DESELECT")
                            o.select_set(True)
                            ctx.view_layer.objects.active = o
                            bpy.ops.stitcher.add_thickness("EXEC_DEFAULT", fabric=self.fabric,
                                                           inner_uv="SHARED")
                            t = bpy.data.objects.get(o.name + "_Thick")
                            if t is not None and not len(t.data.materials) and len(o.data.materials):
                                t.data.materials.append(o.data.materials[0])
                            return t
                        t = step(f"thickness {o.name}", thick)
                        done.append(t if t is not None else o)
                    final = done
                for o in final:
                    step(f"export prep {o.name}", lambda o=o: prepare_for_export(o))
                    o.hide_set(False)
                    o.hide_viewport = False
                if self.findings and final:
                    def seat():
                        from . import findings as _fd
                        fl = _fd._all_findings()
                        if not fl:
                            return None
                        for f in fl:
                            # sit each finding on the garment it belongs to (thick copy if made)
                            owner = f.get("stitcher_garment", "")
                            tgt = None
                            for nm in (owner + "_Thick", owner):
                                o = bpy.data.objects.get(nm)
                                if o is not None and o in final:
                                    tgt = o
                                    break
                            if tgt is None:
                                best = None
                                for g in final:
                                    ok, loc, _n, _i = g.closest_point_on_mesh(
                                        g.matrix_world.inverted() @ f.matrix_world.translation)
                                    if ok:
                                        d = (g.matrix_world @ loc - f.matrix_world.translation).length
                                        if best is None or d < best[0]:
                                            best = (d, g)
                                tgt = best[1] if best is not None else None
                            if tgt is not None:
                                _fd._snap_to(tgt, f)
                                f["stitcher_garment"] = tgt.name
                        for old in [o for o in bpy.data.objects if o.get("stitcher_findings_merged")]:
                            bpy.data.objects.remove(old, do_unlink=True)

                        def parent(ob, g):
                            mw = ob.matrix_world.copy()
                            ob.parent = g
                            ob.matrix_parent_inverse = g.matrix_world.inverted()
                            ob.matrix_world = mw
                        out = []
                        if self.findings_mode == "MERGED":
                            for g in final:
                                mine = [f for f in fl if f.get("stitcher_garment") == g.name]
                                m = _fd.merge_findings(ctx, name=g.name + "_Findings", obs=mine)
                                if m is not None:
                                    parent(m, g)
                                    out.append(m)
                        else:
                            for f in fl:
                                g = bpy.data.objects.get(f.get("stitcher_garment", ""))
                                if g is not None:
                                    parent(f, g)
                                f.hide_set(False)
                                f.hide_viewport = False
                                out.append(f)
                        return out
                    merged = step("findings", seat)
                    if merged:
                        final = final + list(merged)
                bpy.ops.object.select_all(action="DESELECT")
                for o in final:
                    o.select_set(True)
                if final:
                    ctx.view_layer.objects.active = final[0]
                if self.export != "NONE" and final:
                    def export():
                        import os
                        d = bake_maps.resolve_output_dir(ctx.scene.stitcher_bake_dir)
                        base = os.path.join(d, final[0].name)
                        if self.export == "FBX":
                            bpy.ops.export_scene.fbx(filepath=base + ".fbx", use_selection=True,
                                                     path_mode="COPY", embed_textures=False,
                                                     add_leaf_bones=False, mesh_smooth_type="FACE")
                        else:
                            bpy.ops.export_scene.gltf(filepath=base + ".glb", use_selection=True,
                                                      export_format="GLB")
                    step("export", export)
                if mats:
                    from .import_md import use_material_view
                    step("viewport", lambda: use_material_view(ctx))
                self.report({"INFO"}, "Game-ready: " + ", ".join(o.name for o in final)
                            + (f" ({len(mats)} material(s))" if mats else ""))
                if problems:
                    self.report({"WARNING"}, "Some steps failed: " + " | ".join(problems[:4])
                                + " (details in the system console)")
            finally:
                if was_edit:
                    try:
                        bpy.ops.object.mode_set(mode="EDIT")
                    except Exception:
                        pass

        if not self.bake:
            thicken(context)
            return {"FINISHED"}
        import time as _time
        t_start[0] = _time.time() - 2.0
        windowed = not bpy.app.background and context.window is not None
        if windowed:
            bake_maps._AFTER[0] = thicken
        kw = dict(maps=_MAPS[self.quality], resolution=str(res))
        r = bpy.ops.stitcher.bake_maps("EXEC_DEFAULT", **kw)
        if not windowed:
            thicken(context)
        return {"FINISHED"}


class STITCHER_OT_rebuild_materials(bpy.types.Operator):
    """Build the material for each selected retopo garment from the maps already baked
    in the maps folder (use this if a Game-Ready run ended without materials)"""

    bl_idname = "stitcher.rebuild_materials"
    bl_label = "Rebuild Materials from Baked Maps"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_garments(context))

    def execute(self, context):
        outdir = bake_maps.resolve_output_dir(context.scene.stitcher_bake_dir)
        made, missing = [], []
        for o in _garments(context):
            targets = [o] + [t for t in (bpy.data.objects.get(o.name + "_Thick"),) if t is not None]
            m, got = build_material(o, outdir)
            if m is None:
                missing.append(o.name)
                continue
            for t in targets[1:]:
                t.data.materials.clear()
                t.data.materials.append(m)
            made.append(m.name)
        if made:
            from .import_md import use_material_view
            use_material_view(context)
        self.report({"INFO"} if made else {"WARNING"},
                    f"Built {len(made)} material(s)" + (f"; no baked maps for: {', '.join(missing)}" if missing else ""))
        return {"FINISHED"} if made else {"CANCELLED"}


def register():
    bpy.types.Scene.stitcher_material_view = BoolProperty(
        name="Switch to Material view", default=True,
        description="Switch the 3D viewport to Material Preview when fabrics are imported "
                    "or the game-ready material is built")
    bpy.types.Scene.stitcher_show_advanced = BoolProperty(
        name="Advanced Tools", default=False,
        description="Show the individual relax / thickness / pack / bake tools")
    bpy.utils.register_class(STITCHER_OT_make_game_ready)
    bpy.utils.register_class(STITCHER_OT_rebuild_materials)


def unregister():
    del bpy.types.Scene.stitcher_material_view
    del bpy.types.Scene.stitcher_show_advanced
    bpy.utils.unregister_class(STITCHER_OT_rebuild_materials)
    bpy.utils.unregister_class(STITCHER_OT_make_game_ready)
