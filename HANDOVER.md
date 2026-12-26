# Stitcher Handover

Blender add-on that brings Marvelous Designer-style sewing to native Blender tools.
Author: Jacob Siler (Siler Technology Ltd). Version in source: 2.5.0. Written 26 Dec 2026.

## 1. Read this first: what this document can and cannot restore

The C drive copy is gone. Everything below comes from files that were attached or written during one long Claude session. That session contained the **latest retopo operator, the MD project reader, the MD importer, the UI panels, the add-on `__init__` and the manifest**. It did **not** contain roughly 20 other modules the add-on imports. Without them the package cannot load.

| State | Files |
|---|---|
| Recovered, complete source (Appendix A) | `__init__.py`, `blender_manifest.toml`, `panels.py`, `md_link.py`, `operators/import_md.py`, `operators/retopo.py` (latest, 1264 lines, includes the post-audit fixes: face dedup, loose-vertex delete, normal recalculation) |
| Recovered, superseded | `retopo_fix.py` (450 lines, older ray-cast retopo; kept under `legacy/`) |
| **Missing, must be restored or rewritten** | see section 4 |

Where the missing source might still exist (check these before rewriting anything):
1. **OneDrive / Windows backup.** If Documents was synced, look at onedrive.live.com (including its Recycle Bin), File History, and the Windows `Previous Versions` tab.
2. **Blender's installed copy.** Any other PC or old Blender profile with the add-on enabled holds a full copy under `...\Blender\<version>\scripts\addons\stitcher` or `extensions\user_default\stitcher`.
3. **`stitcher.zip`** (129,735 bytes in the project root on the old drive). Check email sent-items, downloads, other machines, USB sticks.
4. **Gumroad.** The $6 listing may still hold an uploaded zip of an earlier version. Even an old build restores most missing modules.
5. **Drive/GitHub/Gmail search by Claude** found nothing for "stitcher" in Google Drive. GitHub `JacobDSiler/stitcher` is empty (verified 26 Dec).

## 2. Product summary

- Imports Marvelous Designer projects (`.zprj`, `.zpac`) directly: the draped mesh, pattern names and flat 2D layout are read from inside the file. No OBJ/FBX is needed (OBJ/FBX are still accepted, with the project found next to them).
- Reads the TRUE sewing data from the MD project instead of guessing from geometry, maps it onto the Blender mesh, and welds ("Magic Sew").
- Manual workflow: boundary-loop detection, corner/segment-point detection, pairing, Sew Segments, Free Sewing, Group Sew, Edit Sewing, PDF export.
- Seam-aware quad retopology per pattern piece (the main work of this session, section 6).
- Status at last note: version 2.5.0, segment and manual sewing working, edit sewing not fully fleshed out, not yet ready for public release. A $6 Gumroad listing existed by accident; one customer was refunded (Oct 2026).

## 3. Architecture

```
stitcher/                      (Blender add-on package)
  __init__.py                  bl_info, register/unregister, depsgraph cache handler
  blender_manifest.toml        extension manifest (id "stitcher", 2.5.0, min Blender 4.2.0)
  reg.py                       MISSING  safe_register_classes / safe_unregister_classes
  properties.py                MISSING  scene.stitcher PropertyGroup + helpers
  detection.py                 MISSING  boundary-loop detection
  identity.py                  MISSING  stable UID model (stitcher_uid mesh attribute)
  matching.py                  MISSING  geometric pairing (fallback)
  stitching.py                 MISSING  welding
  pairing_ops.py               MISSING  pairing operators
  drawing/ (+ sew_indicators)  MISSING  GPU overlay drawing, colour tables
  data/sew_pairs.py            MISSING  STITCHER_SewPair PropertyGroups
  md_link.py                   present  MD file reading + seam mapping
  panels.py                    present  all UI panels
  operators/
    __init__.py                MISSING
    sew_free.py sew_group.py edit_sewing.py free_sewing.py export_pdf.py   MISSING
    magic_run.py               MISSING  Magic Sew operator (PREVIEW / SEW modes)
    import_md.py               present
    retopo.py                  present
```

Registration order (from `__init__.py`): `data.sew_pairs`, `properties`, `Scene.sew_pairs` collection, `operators`, `pairing_ops`, `sew_free`, `sew_group`, `edit_sewing`, `free_sewing`, `panels`, `export_pdf`, `import_md`, `magic_run`, `retopo`, then both draw handlers and the depsgraph handler. `unregister` runs every step inside its own try so a partial failure never blocks cleanup. Each module's `register` is self-healing via `reg.safe_register_classes`.

Depsgraph handler: identity lives in the `stitcher_uid` mesh attribute, so the handler only refreshes display caches (`vertex_index`, `world_co`) through `properties.refresh_object_caches(props, obj, update_indices=geometry_changed)`. It is read-only on meshes. Transform-only updates skip the uid-map rebuild.

## 4. Missing modules and the interface the recovered code expects

Anything rewritten must satisfy these usages (taken from the recovered code).

**`reg.py`**: `safe_register_classes(classes)`, `safe_unregister_classes(classes)`; register tolerant of an already-registered class, unregister tolerant of a missing one.

**`scene.stitcher` (PropertyGroup in `properties.py`)** fields referenced:
`md_project_path` (string, file path), `has_detection_data` (bool), `object_boundaries` (collection: `object_name`, `loops` each with `loop_id`, `is_closed`, `edge_count`), `seam_points`, `seam_segments` (collection: `segment_id`, `object_name`, `color_index`, `total_length`, `vertices` each with `vertex_index`, `uid`, `world_co`, optionally `uv_coord`), `seam_pairs` (collection: `segment_a_id`, `segment_b_id`, `is_stitched`, `length_ratio`), `pair_select_mode`, `pair_first_segment` (-1 when none), `corner_angle_threshold`, `max_stitch_distance`, `position_mode`, `show_boundaries`, `show_seams`, `show_seam_points`, `line_width`, `overlay_opacity`.
Helpers used: `resolve_segment_ref(props, segment_id)`, `get_seam_points_for_loop(props, object_name, loop_id)`, `refresh_object_caches(props, obj, update_indices)`.

**`scene.sew_pairs`** (CollectionProperty of `STITCHER_SewPair`): `group_a` and `group_b` (each a collection whose entries have `segment_id`), `is_reversed`, `is_sewn`.

**`drawing`**: `BOUNDARY_COLORS`, `SEAM_COLORS`, `_seam_color_name(index)`, `register_draw_handler()`, `unregister_draw_handler()`; `drawing.sew_indicators` has its own register/unregister draw handler.

**Operator idnames referenced by the UI** (panels.py): `stitcher.import_md`, `stitcher.one_click_sew` (Magic Sew button), `stitcher.detect_boundaries`, `stitcher.clear_boundaries`, `stitcher.sew_segments`, `stitcher.free_sewing`, `stitcher.sew_group`, `stitcher.edit_sewing`, `stitcher.sew_all_v2`, `stitcher.stitch_all`, `stitcher.stitch_pair`, `stitcher.unpair`, `stitcher.auto_detect_seam_points`, `stitcher.click_place_seam_point`, `stitcher.add_seam_point`, `stitcher.begin_pairing`, `stitcher.set_pair_segment`, `stitcher.select_seam`, `stitcher.select_boundary_loop`, `stitcher.retopo_from_seams`, and from import_md: `stitcher.magic_sew_run` with `mode="PREVIEW"` or `"SEW"`.

**Mesh data written/read by the add-on**
- Mesh attribute `stitcher_uid` (stable vertex identity), face INT attribute `md_pattern` (pattern index per face).
- Object custom properties: `md_pattern_names`, `md_pattern_origins`, `md_skipped_patterns`, `md_flipped_patterns`.
- Blender `edge.seam` flags (see 6.2: seam edges survive vertex welding, UV continuity does not).

**`magic_run.py` behaviour that was changed this session** (source lost; reimplement):
- Function `_preview_pairs` was renamed `_record_seam_topology`.
- It runs in BOTH modes (PREVIEW and SEW) and records `props.seam_segments` and `scene.sew_pairs` (with `is_reversed`), plus the `edge.seam` flags on the mesh.
- In SEW mode it is called before AND after `detect_boundaries()`, because detection clears `seam_segments`. This is what makes seam data persist through the whole Magic Sew workflow with no extra user step.
- Magic Sew welds vertices at seam boundaries. After that weld, UV islands touching across a sewn seam look continuous, which is why retopo must split islands on `edge.seam` (6.2).

## 5. MD file format and the MD Link reader (`md_link.py`)

Container: `.zprj` is a zip containing a `.zpac` (also a zip) containing a `.pac`, a tagged binary serialisation. MD Personal 9 `.zpac` files carry a proprietary header before the ZIP data; the reader scans forward to the first `PK\x03\x04` signature.

- **Sewing**: `SeamLinePair` records. Each side (`mapSeamLine0`, `mapSeamLine1`) has `fRatioStart`, `fRatioEnd` (float32) and `arrMeshPointIndex` (u32 count, one tag byte 4 or 5, then count x u32 pattern-local indices).
- **Mesh**: one `mapMesh2D` block per pattern: `uiVertexCount2D` N, `baRest` N x (f32 x,y) flat layout in mm, `uiTriangleCount` T, `baTri` T x 3 u32; plus a separate `baPosition3D` array (N x f32 x,y,z draped position, mm, Y-up). Different CLO/MD versions order these differently, so the reader is layout-independent: it reads every block by counts, collects `baPosition3D` candidates that end where a field name starts, and pairs them by vertex count AND a geometric check (draped edge lengths vs flat rest edge lengths, median ratio between 0.55 and 1.8).
- **Pattern names**: next to `mapFabricShape2D`, after it in older files (`qsName<n>qsTrimTypeUTF8None`), before it in newer ones (`qsName<n>qsNameUTF8<n>uiID`).
- **Coordinates**: MD is millimetres, Y-up. Blender import uses `(x, -z, y) * unit_scale`, default scale 0.001.

Seam mapping onto the imported mesh (self-validating, falls back to geometric discovery on failure):
1. `group_seam_pairs`: MD stores symmetric sewings as duplicate records with identical indices (one per mirrored instance); group them with a multiplicity.
2. `split_wrapped`: closed boundaries can wrap the index origin; split at any non-+-1 step so each sub-run maps with one linear offset.
3. `map_seams_to_mesh`: consensus mapping. Every candidate offset implies a pattern block origin (offset minus base index); true origins are supported by many seam sides, aliased fits are not. Origins are locked by vote, then each seam maps against that small set. This cured shape aliasing (two equal-length straight seams fitting each other's locations).
4. `map_seam_group`: anchored on seam endpoints (sewing pins the ends even when the interior is eased), both endpoints within `cap_factor` median edge lengths, ranked by interior mean distance, accepted up to `eased_factor`.
5. `assign_globally`: best score first; MD records each sewing twice (second maps to same weld, usually side-swapped), so those collapse; a genuine extra instance is accepted only if nearly as good as the best; corner sharing allowed, substantial run overlap rejected (the crossed-weld failure mode).
6. `prep_mesh(obj)`: positions, boundary mask, scale.

## 6. Seam-aware retopology (`operators/retopo.py`), the main work of this session

Operator `stitcher.retopo_from_seams` ("Retopo from UV Islands"). Panel button: Stitcher > Retopo > "Build Retopo Mesh". Output object is `<source>_retopo`, all quads, smooth shaded, with a UV layer of the same name as the chosen source layer.

### 6.1 Properties
`resolution` (int 2..50, default 6; divisions along the short axis of an average island), `uv_layer_name` (dynamic EnumProperty listing the object's real UV layers, active one tagged; replaces the old free-text field), `stitch_seams` (bool, default True), `keep_source` (bool, default True).

### 6.2 Algorithm
1. **Island detection.** If the mesh has the `md_pattern` face attribute, group faces by it. Else if ANY edge has `edge.seam`, use `_mesh_connected_components` (union-find over face adjacency, never crossing seam edges). Else fall back to `_uv_island_masks` (UV-edge continuity). *Why:* after Magic Sew welds vertices, the welded seam edge has identical UVs on both sides, so UV-based detection merged all pieces into one giant island and the output fragmented. `edge.seam` survives welding. (The long docstring on `_mesh_connected_components` still contains a rambling working-out; harmless, worth tidying.)
2. **Seam index** (`_build_seam_index`): for each `props.seam_segments` entry, look up UV candidates for every segment vertex from the active UV layer, and choose per vertex the candidate consistent with its neighbours (greedy forward pass, first vertex chosen by distance to next vertex's candidates), because a seam vertex has a different UV in each adjacent island. Also flattens `scene.sew_pairs` into `(segment_a, segment_b, is_reversed)` triples. `uv_coord` is NOT used because Magic Sew does not populate it.
3. **Grid plan** (`_plan_island_grids`): global cell size = sqrt(average island UV bbox area) / resolution so every island shares one scale; cols/rows from bbox size, capped so cols x rows <= 4000. Sewn pairs coordinate their divisions: same-axis seams get the averaged count, different-axis seams transfer UV arc-length density from A to B.
4. **Per island**: build the (rows+1) x (cols+1) UV grid; project to 3D by vectorised barycentric interpolation over the island's triangle fan (`_project_points_to_3d` returns `(pts3d, hit)`; misses fall back to the nearest vertex but `hit` stays False).
5. **Quad filter**: keep a quad if its CENTRE UV is inside the island triangles AND the centre hit a triangle. If that empties the island, fall back to centre-in-only; if still empty, skip the island. (Requiring all four corners was too strict and skipped legitimate islands; emitting all quads on failure caused the exploded "wings".)
6. **Topological seam stitching** (`_stitch_seam_pair`): for each unique sewn pair, find the island for each seam by distance to island bbox, pick the bbox edge nearest the seam centroid, sort boundary vertices along the seam, pair them in order (reversed if `is_reversed`), average positions and remap B indices to A. No merge-by-distance.
7. **Sanitise**: drop faces with out-of-range or repeated vertex indices.
8. **Deduplicate faces** (new): drop any face whose vertex set matches an earlier face (removes the 3-face edges produced when stitching re-emits a quad).
9. **Build mesh**, then via bmesh: delete loose vertices (no linked faces) and `recalc_face_normals`; then smooth shading.
10. Report: "Retopo: V verts, Q quads across N island(s), S seam(s) stitched (K island(s) skipped)".

### 6.3 Results seen
Vest: 546 verts, 390 quads, 10 islands, 25 seams stitched. Full costume (coat, vest, shirt, trousers): 1737 verts, 1172 quads, 42 islands, 108 seams stitched.

### 6.4 Production-readiness audit of the exported OBJs (the findings that drove step 8-9)
| Check | Waistcoat retopo | Trousers retopo (file named JacketShirtAndVest) |
|---|---|---|
| Topology | 389 quads, 0 tris, 0 n-gons | 1,171 quads, 0 tris, 0 n-gons |
| Degenerate / duplicate faces | none | none |
| UVs and normals in range | pass | pass |
| Non-manifold edges (3+ faces) | **4** | **29** |
| Winding consistency | ~30% faces flipped | ~43% faces flipped |
| Isolated vertices (file level) | 68 | 247 |

Notes: the source meshes also showed 43-45% flipped faces by the same test, which is partly an artefact of how the test measures closed or double-sided cloth and not a proven defect. The OBJ named JacketShirtAndVest actually held trousers groups (naming or export mistake on the user's side). The non-manifold, winding and loose-vertex fixes above were deployed but **not re-verified**: the user had not yet re-exported to confirm. First thing to do after restoring: retopo the waistcoat, run Select All by Trait > Non-manifold (expect empty), Overlays > Face Orientation (expect uniform blue), re-export and re-run the audit.

### 6.5 Known gaps and next steps
- Verify the three audit fixes on real exports (above).
- Remove the diagnostic `[Retopo]` print statements (around lines 1036-1058 and the per-pair logging) once stable.
- Face dedup uses the vertex set only; a true T-junction that is not a duplicate is not repaired.
- Stitching pairs boundary vertices by order after bbox-edge selection; seams that do not lie on a bbox edge of a curved island are the weakest case.
- The poll/UI promise "MD: N pattern piece(s)" but retopo on MD imports still grids each pattern as a UV bbox.
- Manifest says Blender 4.2 minimum but `bl_info` says 4.0; `import_md.py` is written to survive 4.0 (guards `FileHandler`). Decide and align.
- Edit Sewing is not fully fleshed out. Not release-ready; also decide the Gumroad listing (it is live by mistake history).

## 7. GitHub

- `JacobDSiler/stitcher` is empty (verified, no commits).
- `JacobDSiler/retopo-bake` holds the full Retopo & Bake source (last commit 25 Dec 2026, "full source as of 25 Nov 2026").
- **Private repos work.** Claude can list and attach private repositories you own (it already sees several of your private repos) and read and push once attached with push access. Making these private does not block that. Because Stitcher is a paid product, make it private before the first push.
- Suggested layout is the `stitcher-repo/` folder delivered with this document: `stitcher/` (the add-on package), `legacy/`, `README.md`, and this file as `HANDOVER.md`.

### Overlap with retopo-bake
Checked on 26 Dec: **nothing from this session is in retopo-bake.** It has no copy of the seam-edge island detection, the centre-hit quad filter, the seam-stitching code, the face dedup, or `md_pattern`. Its only Stitcher references are comments (`core/config.py` says Stitcher would call `configure(source_key="stitcher_source")`; `PLAN.md` lists "extraction of Stitcher's bake into the shared core" as an open item). retopo-bake's retopo is QuadWild/Quadriflow based and is a different technique. The two things in this session that could be ported later if wanted: post-build cleanup (loose-vertex delete plus normal recalculation, which retopo-bake already does in its own way in `core/heal.py`/`qwengine.py`) and the seam-edge component split for garments.

---

# Appendix A: complete recovered source


## A1. `stitcher/__init__.py`

````python
bl_info = {
    "name": "Stitcher",
    "author": "Serpe",
    "version": (2, 5, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Stitcher",
    "description": "Detect and visualize boundary seams for mesh stitching (Marvelous Designer workflow). Stable UID identity model.",
    "category": "Mesh",
}

import bpy
from . import properties, detection, identity, matching, stitching, operators, pairing_ops, panels, drawing
from .data import sew_pairs as data_sew_pairs
from .operators import sew_free, sew_group, edit_sewing, free_sewing, export_pdf, import_md, magic_run, retopo
from .drawing import sew_indicators


def _depsgraph_update_handler(scene, depsgraph):
    """Refresh cached data when objects with boundary data change.

    Identity lives in the ``stitcher_uid`` mesh attribute, so this handler
    only refreshes DISPLAY CACHES (vertex_index / world_co). It is
    read-only on meshes — safe inside a depsgraph callback. Transform-only
    updates skip the uid-map rebuild for speed.
    """
    props = scene.stitcher

    if not props.has_detection_data:
        return

    tracked_names = {ob.object_name for ob in props.object_boundaries}
    if not tracked_names:
        return

    # Collect which tracked objects changed, and how
    to_refresh = {}  # name -> geometry_changed (bool)
    for update in depsgraph.updates:
        uid_data = update.id
        name = getattr(uid_data, "name", None)
        if name not in tracked_names:
            continue
        geometry = bool(getattr(update, "is_updated_geometry", True))
        transform = bool(getattr(update, "is_updated_transform", True))
        if not (geometry or transform):
            continue
        to_refresh[name] = to_refresh.get(name, False) or geometry

    for obj_name, geometry_changed in to_refresh.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH":
            continue
        properties.refresh_object_caches(
            props, obj, update_indices=geometry_changed
        )


def register():
    # Clean up any leftover state from a previous failed register attempt.
    # unregister() is step-resilient, so this always cleans everything it
    # can, and each module's register is itself self-healing (see reg.py) —
    # enabling works regardless of what state a previous session left.
    try:
        unregister()
    except Exception:
        pass

    # Register data types first (SewPair needs to exist before SceneProps)
    data_sew_pairs.register()
    properties.register()

    # Add sew_pairs collection to SceneProps now that both types are registered
    bpy.types.Scene.sew_pairs = bpy.props.CollectionProperty(
        type=data_sew_pairs.STITCHER_SewPair
    )

    operators.register()
    pairing_ops.register()
    sew_free.register()
    sew_group.register()
    edit_sewing.register()
    free_sewing.register()
    panels.register()
    export_pdf.register()
    import_md.register()
    magic_run.register()
    retopo.register()
    drawing.register_draw_handler()
    sew_indicators.register_draw_handler()
    if _depsgraph_update_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_depsgraph_update_handler)


def unregister():
    # Every step runs independently — one failure (e.g. after a partial
    # register) must never block the cleanup of the remaining state, or
    # the addon becomes un-enableable until Blender restarts.
    def _try(fn):
        try:
            fn()
        except Exception:
            pass

    _try(lambda: bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_update_handler))
    _try(sew_indicators.unregister_draw_handler)
    _try(drawing.unregister_draw_handler)
    _try(retopo.unregister)
    _try(magic_run.unregister)
    _try(import_md.unregister)
    _try(export_pdf.unregister)
    _try(panels.unregister)
    _try(free_sewing.unregister)
    _try(edit_sewing.unregister)
    _try(sew_group.unregister)
    _try(sew_free.unregister)
    _try(pairing_ops.unregister)
    _try(operators.unregister)

    def _del_scene_props():
        if hasattr(bpy.types.Scene, "sew_pairs"):
            del bpy.types.Scene.sew_pairs

    _try(_del_scene_props)
    _try(properties.unregister)
    _try(data_sew_pairs.unregister)


if __name__ == "__main__":
    register()
````

## A2. `stitcher/blender_manifest.toml`

````toml
schema_version = "1.0.0"

id = "stitcher"
version = "2.5.0"
name = "Stitcher"
tagline = "Marvelous Designer-style sewing and boundary detection for Blender"
maintainer = "Jacob Siler (Siler Technology Ltd)"
type = "add-on"

blender_version_min = "4.2.0"

license = ["SPDX:GPL-2.0-or-later"]

tags = ["Mesh", "Import-Export"]

[permissions]
files = "Stitcher reads .zprj and .zpac project files from disk"
````

## A3. `stitcher/panels.py`

````python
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
````

## A4. `stitcher/md_link.py`

````python
"""
MD Link — read TRUE sewing intent from Marvelous Designer project files.

MD's .zprj is a zip containing a .zpac (also a zip) containing a .pac —
CLO's tagged binary serialization. Sewing is stored as SeamLinePair
records; each side carries an ``arrMeshPointIndex`` array: the exact,
ordered mesh point indices of that seam line. No geometric inference
needed — this is what the artist actually sewed.

The only unknown is the index offset: seam indices are pattern-local,
while the exported OBJ concatenates patterns into one vertex stream. The
bridge below brute-forces each seam line's offset against the imported
mesh and SELF-VALIDATES geometrically: a correct offset produces a
connected boundary polyline whose partner line lies within a few edge
lengths. If validation fails (different export than the project, edited
mesh, wrong file), the caller falls back to geometric discovery.
"""

import io
import os
import re
import struct
import zipfile

from mathutils import Vector


# ---------------------------------------------------------------------------
# Locating the project file
# ---------------------------------------------------------------------------


def find_md_project(blend_filepath, extra_dirs=()):
    """Find a .zprj/.zpac next to the .blend (and any extra directories).

    Returns the newest matching path, or None.
    """
    candidates = []
    dirs = []
    if blend_filepath:
        dirs.append(os.path.dirname(blend_filepath))
    dirs.extend(d for d in extra_dirs if d)

    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        try:
            for name in os.listdir(d):
                if name.lower().endswith((".zprj", ".zpac")):
                    p = os.path.join(d, name)
                    candidates.append((os.path.getmtime(p), p))
        except OSError:
            continue

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


# ---------------------------------------------------------------------------
# Parsing the pac serialization (targeted, not a full parser)
# ---------------------------------------------------------------------------


def _read_pac_bytes(path):
    """Extract the .pac payload from a .zprj or .zpac (or raw .pac)."""
    low = path.lower()
    data = open(path, "rb").read()

    def _inner_pac(zip_bytes):
        # CLO/MD .zpac files from some versions (e.g. MD Personal 9) have a
        # proprietary header before the ZIP data begins.  Scan forward to the
        # first PK local-file signature so zipfile can open it correctly.
        pk = zip_bytes.find(b"PK\x03\x04")
        if pk > 0:
            zip_bytes = zip_bytes[pk:]
        z = zipfile.ZipFile(io.BytesIO(zip_bytes))
        pacs = [n for n in z.namelist() if n.lower().endswith(".pac")]
        zpacs = [n for n in z.namelist() if n.lower().endswith(".zpac")]
        if pacs:
            return z.read(pacs[0])
        if zpacs:
            return _inner_pac(z.read(zpacs[0]))
        return None

    if low.endswith(".pac"):
        return data
    return _inner_pac(data)


def parse_seam_pairs(path):
    """Extract sewing definitions from an MD project/garment file.

    Returns a list of seam pair dicts:
        {"side0": {"indices": [...], "ratio_start": f, "ratio_end": f},
         "side1": {...}}
    where indices are ORDERED pattern-local mesh point indices.
    """
    pac = _read_pac_bytes(path)
    if not pac:
        return []

    pairs = []
    # Each listSeamLinePair entry contains mapSeamLine0 ... mapSeamLine1 ...
    # and each seam line contains one arrMeshPointIndex array.
    # Walk mapSeamLine0/1 markers in order and take the first
    # arrMeshPointIndex + fRatio values after each marker.
    markers = sorted(
        [(m.start(), 0) for m in re.finditer(rb"mapSeamLine0", pac)]
        + [(m.start(), 1) for m in re.finditer(rb"mapSeamLine1", pac)]
    )

    def _read_side(start, end):
        chunk = pac[start:end]
        side = {"indices": [], "ratio_start": 0.0, "ratio_end": 1.0}

        m = re.search(rb"fRatioStart", chunk)
        if m:
            side["ratio_start"] = struct.unpack_from("<f", chunk, m.end())[0]
        m = re.search(rb"fRatioEnd", chunk)
        if m:
            side["ratio_end"] = struct.unpack_from("<f", chunk, m.end())[0]

        m = re.search(rb"arrMeshPointIndex", chunk)
        if m:
            off = m.end()
            count = struct.unpack_from("<I", chunk, off)[0]
            off += 4
            # one type/size tag byte observed after the count
            tag = chunk[off]
            off += 1
            if 0 < count < 2_000_000 and tag in (4, 5):
                if off + 4 * count <= len(chunk):
                    side["indices"] = list(
                        struct.unpack_from(f"<{count}I", chunk, off)
                    )
        return side

    current = {}
    for k, (pos, which) in enumerate(markers):
        end = markers[k + 1][0] if k + 1 < len(markers) else min(len(pac), pos + 200000)
        side = _read_side(pos, end)
        current[which] = side
        if which == 1 and 0 in current:
            if current[0]["indices"] and current[1]["indices"]:
                pairs.append({"side0": current[0], "side1": current[1]})
            current = {}

    return pairs


# ---------------------------------------------------------------------------
# Reading the garment MESH straight out of the pac (no OBJ/FBX needed)
# ---------------------------------------------------------------------------
#
# CLO/MD write one ``mapMesh2D`` block per simulated pattern, holding
#     uiVertexCount2D u32 N    baRest N*8 bytes (f32 x,y layout position, mm)
#     uiTriangleCount u32 T    baTri  T*12 bytes (u32 x3, pattern-local)
# and a separate ``baPosition3D`` array of N*12 bytes (f32 x,y,z draped
# position, mm, Y-up). Different CLO/MD versions order these differently
# (counts before OR after the arrays; the 3D array inside the block or
# ~1 MB earlier), so the reader is layout-independent:
#   1. read every mapMesh2D block by its counts,
#   2. collect baPosition3D candidates (array must end where a field name
#      starts),
#   3. pair them by vertex count AND a geometric check — draped edge
#      lengths must agree with the flat rest-state edge lengths.

_PAC_MM_LIMIT = 1.0e6
_RE_TRI = re.compile(rb"(?<!Base)baTri(?!Index)")


def _read_mesh2d_block(pac, s, e):
    """Parse one mapMesh2D block -> dict or None."""
    import numpy as np

    vc = pac.find(b"uiVertexCount2D", s, e)
    tc = pac.find(b"uiTriangleCount", s, e)
    if vc < 0 or tc < 0:
        return None
    try:
        n = struct.unpack_from("<I", pac, vc + 15)[0]
        t = struct.unpack_from("<I", pac, tc + 15)[0]
    except struct.error:
        return None
    if not (3 <= n < 2_000_000) or not (1 <= t < 4_000_000):
        return None

    r = pac.find(b"baRest", s, e)
    mt = _RE_TRI.search(pac, s, e)
    if r < 0 or mt is None:
        return None
    r += 6
    bt = mt.end()
    if r + n * 8 > e or bt + t * 12 > e:
        return None

    layout = np.frombuffer(pac, dtype="<f4", count=n * 2, offset=r).reshape(-1, 2)
    tris = np.frombuffer(pac, dtype="<u4", count=t * 3, offset=bt).reshape(-1, 3)
    if not np.isfinite(layout).all() or tris.max() >= n:
        return None
    return {"pos": s, "end": e, "n": n, "layout": layout, "tris": tris}


def _pattern_name(pac, s, fallback):
    """Name of the pattern that owns the mapMesh2D at ``s``.

    The pattern's name element is next to its ``mapFabricShape2D`` marker
    (the nearest one before the mesh block): AFTER it in older files
    (``qsName<n>qsTrimTypeUTF8None``), BEFORE it in newer ones
    (``qsName<n>qsNameUTF8<n>uiID``).
    """
    seg = pac[max(0, s - 12000):s]
    cut = seg.rfind(b"mapFabricShape2D")
    if cut >= 0:
        m = re.search(rb"qsName(.{0,60}?)qsTrimTypeUTF8None", seg[cut:], re.S)
        if m and m.group(1):
            return m.group(1).decode("latin1")
        best = None
        for m in re.finditer(rb"qsName(.{1,60}?)qsNameUTF8\1uiID", seg[max(0, cut - 3000):cut], re.S):
            best = m
        if best is not None:
            return best.group(1).decode("latin1")
    return fallback


def _edge_ratio_ok(verts, rec):
    """Draped edges must match flat rest edges (fabric barely stretches)."""
    import numpy as np

    tris = rec["tris"]
    step = max(1, len(tris) // 400)
    t = tris[::step]
    l2 = rec["layout"].astype(np.float64)
    a, b = t[:, 0], t[:, 1]
    d2 = np.linalg.norm(l2[a] - l2[b], axis=1)
    d3 = np.linalg.norm(verts[a].astype(np.float64) - verts[b].astype(np.float64), axis=1)
    keep = d2 > 1e-6
    if keep.sum() < 3:
        return False
    ratio = float(np.median(d3[keep] / d2[keep]))
    return 0.55 < ratio < 1.8


def read_pac_meshes(path):
    """Extract the draped garment meshes from a .zprj / .zpac / .pac.

    Returns a list (file order == MD pattern order) of dicts:
        {"name": str, "verts": (N,3) float32 mm Y-up, "tris": (T,3) uint32,
         "layout": (N,2) float32 mm}
    Anything that fails validation (trims, logos, stray hits) is skipped.
    """
    import numpy as np

    pac = _read_pac_bytes(path)
    if not pac:
        return []

    map_positions = [m.start() for m in re.finditer(rb"mapMesh2D", pac)]
    recs = []
    for k, s in enumerate(map_positions):
        e = map_positions[k + 1] if k + 1 < len(map_positions) else len(pac)
        rec = _read_mesh2d_block(pac, s, e)
        if rec:
            recs.append(rec)
    if not recs:
        return []

    sizes = {r["n"] for r in recs}
    p3_all = [m.start() for m in re.finditer(rb"baPosition3D", pac)]

    # candidate 3D arrays per vertex count: must end at a field name
    cands = {n: [] for n in sizes}
    for x in p3_all:
        a = x + 12
        for n in sizes:
            end = a + n * 12
            if end + 8 > len(pac) or not pac[end:end + 8].isalpha():
                continue
            cands[n].append(x)

    used = set()
    results = []
    for rec in recs:
        n, s, e = rec["n"], rec["pos"], rec["end"]
        options = [x for x in cands[n] if x not in used]

        def _rank(x):
            if s <= x < e:
                return (0, x - s)
            if x < s:
                return (1, s - x)
            return (2, x - s)

        options.sort(key=_rank)
        chosen = None
        for x in options:
            verts = np.frombuffer(pac, dtype="<f4", count=n * 3, offset=x + 12)
            verts = verts.reshape(-1, 3)
            if not np.isfinite(verts).all() or np.abs(verts).max() > _PAC_MM_LIMIT:
                continue
            if not _edge_ratio_ok(verts, rec):
                continue
            chosen = (x, verts)
            break
        if chosen is None:
            continue
        used.add(chosen[0])
        results.append({
            "name": _pattern_name(pac, s, f"Pattern_{len(results) + 1}"),
            "verts": chosen[1].copy(),
            "tris": rec["tris"].copy(),
            "layout": rec["layout"].copy(),
        })

    return results


# ---------------------------------------------------------------------------
# Bridging pattern-local indices to the imported mesh (self-validating)
# ---------------------------------------------------------------------------


def prep_mesh(obj):
    """Precompute arrays the bridge needs: positions, boundary mask, scale.

    Returns a dict or None if the mesh is unusable.
    """
    import bmesh
    import numpy as np

    mesh = obj.data
    n = len(mesh.vertices)
    if n == 0:
        return None
    coords = np.empty(n * 3)
    mesh.vertices.foreach_get("co", coords)
    P = coords.reshape(-1, 3)

    # Seam lines live on boundary vertices — restricting candidate offsets
    # to boundary verts cuts the search by 1-2 orders of magnitude.
    bmask = np.zeros(n, dtype=bool)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for e in bm.edges:
        if e.is_boundary:
            bmask[e.verts[0].index] = True
            bmask[e.verts[1].index] = True
    bm.free()

    diffs = np.linalg.norm(np.diff(P[: min(n, 8000)], axis=0), axis=1)
    diffs = diffs[diffs > 1e-12]
    med = float(np.median(diffs)) if len(diffs) else 0.0
    if med <= 0:
        return None

    # Island minimum indices = pattern block ORIGINS. MD exports patterns
    # as contiguous vertex blocks, so in an unwelded import each connected
    # island is a pattern and its first vertex index is the origin of its
    # pattern-local index space. This grounds seam mapping deterministically.
    parent = list(range(n))

    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    bm2 = bmesh.new()
    bm2.from_mesh(mesh)
    for e in bm2.edges:
        a, b = _find(e.verts[0].index), _find(e.verts[1].index)
        if a != b:
            parent[a] = b
    bm2.free()
    mins = {}
    for i in range(n):
        r = _find(i)
        if r not in mins or i < mins[r]:
            mins[r] = i
    island_origins = sorted(mins.values())

    return {"P": P, "n": n, "bmask": bmask, "med": med,
            "island_origins": island_origins}


def group_seam_pairs(seam_pairs):
    """Group seam pairs by identical index signatures.

    MD stores SYMMETRIC sewings as duplicate records with identical
    pattern-local indices — one per mirrored instance (left arm / right
    arm). Each duplicate must map to a DISTINCT location on the mesh, so
    the bridge needs to know the multiplicity.

    Returns list of (representative_pair, multiplicity).
    """
    groups = {}
    order = []
    for sp in seam_pairs:
        sig = (tuple(sp["side0"]["indices"]), tuple(sp["side1"]["indices"]))
        if sig not in groups:
            groups[sig] = [sp, 0]
            order.append(sig)
        groups[sig][1] += 1
    return [(groups[sig][0], groups[sig][1]) for sig in order]


def map_seam_group(prep, sp, multiplicity=1, cap_factor=2.0, samples=8,
                   eased_factor=8.0):
    """Map one seam signature onto the mesh, returning up to
    ``multiplicity`` DISTINCT locations (symmetric instances).

    Candidates are anchored on the seam ENDPOINTS: sewing pins the ends
    together even when the interior is eased (gathered sleeve caps have
    pointwise slack mid-seam). Both endpoints must land within
    ``cap_factor`` median-edge-lengths; candidates are then ranked by
    interior mean distance, accepted up to ``eased_factor`` (eased seams
    are still true seams — welding pulls the gathers together, which is
    what sewing means).

    Returns list of (v0_indices, v1_indices, score).
    """
    import numpy as np
    from mathutils.kdtree import KDTree as _KD

    P = prep["P"]
    n = prep["n"]
    bmask = prep["bmask"]
    med = prep["med"]
    cap = cap_factor * med
    eased_cap = eased_factor * med

    i0 = sp["side0"]["indices"]
    i1 = sp["side1"]["indices"]
    if len(i0) < 2 or len(i1) < 2:
        return []

    base0, base1 = min(i0), min(i1)
    rel0 = np.array([i - base0 for i in i0])
    rel1 = np.array([i - base1 for i in i1])
    span0, span1 = int(rel0.max()), int(rel1.max())
    if span0 >= n or span1 >= n:
        return []

    m = min(len(rel0), len(rel1))
    ks = np.unique(np.linspace(0, m - 1, min(samples, m)).astype(int))
    s0 = rel0[ks]
    s1 = rel1[(ks * (len(rel1) - 1) // max(1, m - 1)) if m != len(rel1) else ks]

    offs0 = np.arange(0, n - span0)
    offs1 = np.arange(0, n - span1)
    offs0 = offs0[bmask[offs0 + int(s0[0])] & bmask[offs0 + int(s0[-1])]]
    offs1 = offs1[bmask[offs1 + int(s1[0])] & bmask[offs1 + int(s1[-1])]]
    if len(offs0) == 0 or len(offs1) == 0:
        return []

    # KD prefilter on the FIRST endpoint, then require the LAST endpoint
    # to also coincide (endpoint anchoring), rank by interior mean.
    first1 = P[offs1 + int(s1[0])]
    kd = _KD(len(offs1))
    for bi in range(len(offs1)):
        kd.insert(Vector(first1[bi]), bi)
    kd.balance()

    first0 = P[offs0 + int(s0[0])]

    def _collect(cap_ep, cap_int):
        """Acceptance: at least ONE endpoint pinned (≤ cap_ep), the other
        within the eased band, interior tight. Sewing pins ends together
        but drape can let one end gape; along-seam SHIFTS (the crossed-weld
        failure mode) move BOTH endpoints, so the min-endpoint rule
        separates the two cases."""
        found = []  # (interior_score, endpoint_score, o0, o1)
        search_r = max(cap_ep, cap_int)
        for ai in range(len(offs0)):
            for (_co, bi, d_first) in kd.find_range(Vector(first0[ai]), search_r):
                o0 = int(offs0[ai])
                o1 = int(offs1[bi])

                # SELF-MAP guard: when a seam's two sides are exactly
                # coincident in the export, mapping both sides onto the
                # SAME vertex run scores a perfect 0 and ties the true
                # location — then masquerades as "already welded" and the
                # seam is silently skipped (unattached sleeves). A sewing
                # never joins a run to itself: reject overlapping o0/o1
                # UNLESS the mid-run is interior geometry, which is the
                # genuinely-welded-export case (the verify feature).
                if not (o0 + span0 < o1 or o1 + span1 < o0):
                    mid = o0 + int(s0[len(s0) // 2])
                    if 0 <= mid < len(bmask) and bmask[mid]:
                        continue  # boundary mid-run: unwelded seam, spurious self-map

                d_last = float(np.linalg.norm(P[o0 + int(s0[-1])] - P[o1 + int(s1[-1])]))
                if min(d_first, d_last) > cap_ep:
                    continue
                if max(d_first, d_last) > cap_int:
                    continue
                pa = P[o0 + s0]
                pb = P[o1 + s1]
                interior = float(np.linalg.norm(pa - pb, axis=1).mean())
                if interior > cap_int:
                    continue
                found.append((interior, max(d_first, d_last), o0, o1))
        return found

    candidates = _collect(cap, eased_cap)
    if not candidates:
        return []
    candidates.sort()

    # Return a WIDE candidate list: consensus voting needs the true
    # (possibly eased) locations even when shape-aliased perfect fits
    # crowd the top ranks.
    out = []
    for interior, _ep, o0, o1 in candidates[:200]:
        out.append({
            "interior": interior,
            "o0": o0, "o1": o1,
            "rel0": rel0, "rel1": rel1,
            "span0": span0, "span1": span1,
            "med": med,
        })
    return out


def _interval_conflict(o, span, claimed):
    """True if [o, o+span] overlaps any claimed interval beyond corner
    sharing. Adjacent seams legitimately share their 2-3 corner vertices;
    a mis-located run overlaps by dozens — so the test is ABSOLUTE:
    more than a few shared vertices is a conflict."""
    a0, a1 = o, o + span
    allowed = max(2, min(3, span // 2))
    for c0, c1 in claimed:
        lo = max(a0, c0)
        hi = min(a1, c1)
        if hi <= lo:
            continue
        if (hi - lo) > allowed:
            return True
    return False


def _same_weld(a, b, tol=4):
    """Two candidates describe the same physical weld — either directly
    (same location both sides) or SIDE-SWAPPED: MD stores each sewing
    twice, and the swapped record maps as (B, A) instead of (A, B).
    Tolerance is a few vertices — same weld means same LOCATION, and a
    loose tolerance would collapse genuinely distinct nearby seams."""
    direct = abs(a["o0"] - b["o0"]) <= tol and abs(a["o1"] - b["o1"]) <= tol
    swapped = abs(a["o0"] - b["o1"]) <= tol and abs(a["o1"] - b["o0"]) <= tol
    return direct or swapped


def assign_globally(group_candidates):
    """Assign candidate locations to seams, best score first, globally.

    Duplicate handling learned from real garments: MD records each sewing
    TWICE (the second maps to the same weld, usually side-swapped) — those
    collapse to one. A genuine extra instance (same seam type at another
    spot) is accepted only when its score is nearly as good as the best.
    Cross-signature conflicts allow corner sharing (a few vertices) but
    reject substantial run overlap — the crossed-weld failure mode.

    Returns list of (v0_indices, v1_indices, score).
    """
    # Per-group: dedupe same-weld candidates, keep up to `mult` genuinely
    # distinct locations whose quality is close to the group's best.
    kept = []  # (interior, group_idx, cand)
    for gi, (cands, mult) in enumerate(group_candidates):
        if not cands:
            continue
        best = cands[0]["interior"]
        med = cands[0]["med"]
        quality_gate = max(best * 3.0, 0.15 * med)
        group_kept = []
        for c in cands:
            if any(_same_weld(c, k) for k in group_kept):
                continue
            if group_kept and c["interior"] > quality_gate:
                break  # further locations are quality-degraded guesses
            group_kept.append(c)
            if len(group_kept) >= mult:
                break
        for c in group_kept:
            kept.append((c["interior"], gi, c))

    kept.sort(key=lambda x: x[0])

    # NOTE: no cross-signature interval conflicts here. MD legitimately
    # stores OVERLAPPING coverage (full-line sewings alongside sub-range
    # group-stitch records) — overlapping welds of the same seam are
    # harmless subsets. The crossed-weld disaster came solely from FORCED
    # extra instances, which the quality gate above prevents.
    accepted = []  # accepted candidate dicts (for same-weld collapse)
    out = []

    for interior, gi, c in kept:
        # The same weld may arrive via another group (duplicate records
        # split across containers) — collapse silently.
        if any(_same_weld(c, a) for a in accepted):
            continue
        accepted.append(c)
        v0 = [c["o0"] + int(r) for r in c["rel0"]]
        v1 = [c["o1"] + int(r) for r in c["rel1"]]
        out.append((v0, v1, interior))

    return out


def split_wrapped(sp, min_len=4):
    """Split a seam pair at index discontinuities into contiguous sub-runs.

    Seam lines on CLOSED pattern boundaries can WRAP the boundary's index
    origin: [20, 19, ..., 0, N-1, N-2, ...]. A single linear offset cannot
    represent a wrapped run — mapping it produces garbage correspondence
    mid-run (the 50-unit crossed welds). Splitting at any non-±1 step on
    EITHER side yields sub-runs that each map cleanly on their own.
    """
    i0 = sp["side0"]["indices"]
    i1 = sp["side1"]["indices"]
    m = min(len(i0), len(i1))
    if m < 2:
        return [sp]

    cuts = [0]
    for k in range(1, m):
        if abs(i0[k] - i0[k - 1]) != 1 or abs(i1[k] - i1[k - 1]) != 1:
            cuts.append(k)
    cuts.append(m)

    if len(cuts) == 2:
        return [sp]

    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < min_len:
            continue
        out.append({
            "side0": {**sp["side0"], "indices": i0[a:b]},
            "side1": {**sp["side1"], "indices": i1[a:b]},
        })
    return out


def map_seams_to_mesh(obj, seam_pairs, cap_factor=2.0, samples=8,
                      eased_factor=8.0):
    """Resolve all seam pairs onto obj's vertices — CONSENSUS mapping.

    Per-seam independent mapping suffers SHAPE ALIASING: two straight
    seams of equal length fit perfectly at each other's locations, and a
    seam can beat its own true (eased) location with a spurious perfect
    fit elsewhere. The cure is global consistency:

    1. Every candidate offset implies a PATTERN BLOCK ORIGIN
       (offset - base_index). True origins are supported by MANY seam
       sides; aliased fits imply origins nothing else supports.
    2. Origins are locked by consensus vote, then every seam maps
       deterministically against the small set of real origins —
       enumerating origin pairs instead of brute-forcing offsets.

    Symmetric (mirrored) pattern instances appear as separate voted
    origins, so a symmetric seam legitimately maps at two origin pairs.

    Returns (mapped, total): mapped entries are
    (vertex_indices_side0, vertex_indices_side1, score).
    """
    import numpy as np

    prep = prep_mesh(obj)
    if prep is None:
        return [], len(seam_pairs)
    P, n, bmask, med = prep["P"], prep["n"], prep["bmask"], prep["med"]
    cap = cap_factor * med
    eased_cap = eased_factor * med

    split_pairs = []
    for sp in seam_pairs:
        split_pairs.extend(split_wrapped(sp))
    groups = group_seam_pairs(split_pairs)

    # Cheap per-signature data (no candidate search yet)
    per_sig = [(sp, mult, sp["side0"]["indices"], sp["side1"]["indices"], None)
               for sp, mult in groups]

    # ---- Phase C: deterministic mapping against known origins -----------
    def _phase_c(origins):
        mapped_c = []  # candidate dicts for same-weld dedup
        out = []
        for sp, mult, i0, i1, _cands in per_sig:
            a0 = np.asarray(i0)
            a1 = np.asarray(i1)
            m = min(len(a0), len(a1))
            ks = np.unique(np.linspace(0, m - 1, min(samples, m)).astype(int))
            span0 = int(a0.max() - a0.min())
            span1 = int(a1.max() - a1.min())

            combos = []
            for bs0 in origins:
                v0 = a0 + bs0
                if v0.min() < 0 or v0.max() >= n:
                    continue
                if not (bmask[int(v0[0])] and bmask[int(v0[-1])]):
                    continue
                for bs1 in origins:
                    v1 = a1 + bs1
                    if v1.min() < 0 or v1.max() >= n:
                        continue
                    if not (bmask[int(v1[0])] and bmask[int(v1[-1])]):
                        continue

                    o0, o1 = int(v0.min()), int(v1.min())
                    # self-map guard
                    if not (o0 + span0 < o1 or o1 + span1 < o0):
                        midv = int(v0[len(v0) // 2])
                        if 0 <= midv < n and bmask[midv]:
                            continue

                    pa = P[v0[ks]]
                    pb = P[v1[ks]]
                    d = np.linalg.norm(pa - pb, axis=1)
                    d_first, d_last = float(d[0]), float(d[-1])
                    if min(d_first, d_last) > cap:
                        continue
                    if max(d_first, d_last) > eased_cap:
                        continue
                    interior = float(d.mean())
                    if interior > eased_cap:
                        continue
                    combos.append((interior, o0, o1, v0, v1))

            if not combos:
                continue
            combos.sort(key=lambda t: t[0])
            best = combos[0][0]
            # Extra (symmetric) instances must be essentially as good as
            # the best — a degraded second fit is an alias.
            quality_gate = max(best * 1.5, 0.05 * med)

            taken = 0
            for interior, o0, o1, v0, v1 in combos:
                if taken and interior > quality_gate:
                    break
                cd = {"o0": o0, "o1": o1, "span0": span0, "span1": span1}
                if any(_same_weld(cd, a, tol=8) for a in mapped_c):
                    continue
                mapped_c.append(cd)
                out.append(([int(x) for x in v0], [int(x) for x in v1], interior))
                taken += 1
                if taken >= 2:
                    break
        return out

    # FAST PATH: island minima are exact pattern origins for unwelded
    # imports — map against them directly, no brute-force search at all.
    island_origins = list(prep.get("island_origins", []))
    if island_origins:
        out = _phase_c(island_origins)
        if len(out) >= max(1, len(groups) // 2):
            return out, len(groups)

    # FALLBACK (welded exports / unusual layouts): brute-force candidates,
    # vote origins, merge with minima, retry.
    # candidate collection (for origin votes)
    per_sig = []
    for sp, mult in groups:
        cands = map_seam_group(prep, sp, mult, cap_factor=cap_factor,
                               samples=samples, eased_factor=eased_factor)
        per_sig.append((sp, mult, sp["side0"]["indices"], sp["side1"]["indices"], cands))

    # ---- Phase B: consensus vote on pattern block origins ---------------
    votes = {}  # origin -> set of (sig_idx, side) supporters with good fit
    for si, (sp, mult, i0, i1, cands) in enumerate(per_sig):
        b0, b1 = min(i0), min(i1)
        for c in cands:
            if c["interior"] > med:
                continue
            for side, (o, base) in enumerate(((c["o0"], b0), (c["o1"], b1))):
                bs = o - base
                # cluster into an existing origin within +-3
                key = None
                for k in votes:
                    if abs(k - bs) <= 3:
                        key = k
                        break
                if key is None:
                    key = bs
                    votes[key] = set()
                votes[key].add((si, side))

    # Ground truth: island minima ARE the pattern origins in an unwelded
    # import — exact, no statistics. Voted origins are only a FALLBACK
    # for welded exports (fused islands hide interior block starts);
    # mixing them in otherwise adds shifted near-duplicates whose welds
    # overlap real ones (non-manifold damage).
    island_origins = list(prep.get("island_origins", []))
    strong = sorted(votes.items(), key=lambda kv: -len(kv[1]))
    voted = [k for k, sup in strong[:20] if len(sup) >= 3]
    origin_sets = [island_origins] if island_origins else []
    merged = list(island_origins)
    for k in voted:
        if all(abs(k - o) > 3 for o in merged):
            merged.append(k)
    origin_sets.append(sorted(merged))
    if not origin_sets or not origin_sets[-1]:
        return [], len(groups)


    strong = sorted(votes.items(), key=lambda kv: -len(kv[1]))
    voted = [k for k, sup in strong[:20] if len(sup) >= 3]
    merged = list(island_origins)
    for k in voted:
        if all(abs(k - o) > 3 for o in merged):
            merged.append(k)
    merged.sort()
    if not merged:
        return [], len(groups)
    out = _phase_c(merged)
    return out, len(groups)
````

## A5. `stitcher/operators/import_md.py`

````python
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

    attr = mesh.attributes.new("md_pattern", "INT", "FACE")
    attr.data.foreach_set("value", FP)
    mesh.update()

    obj = bpy.data.objects.new(stem, mesh)
    context.scene.collection.objects.link(obj)
    obj["md_pattern_names"] = names
    obj["md_pattern_origins"] = origins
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
        # Always allow — FileHandler needs this to return True for drag-and-drop.
        # ImportHelper's default poll can silently reject with no active object.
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


# ---------------------------------------------------------------------------
# Drag-and-drop handler — Blender 4.1+ only.
#
# The class MUST be defined inside the hasattr guard: on Blender 4.0 the base
# class bpy.types.FileHandler does not exist, so an unconditional class body
# raises AttributeError at import time and the whole addon fails to load.
#
# We set STITCHER_FH_md_project = None first so register/unregister can check
# it safely with `if STITCHER_FH_md_project is not None` on any Blender version.
#
# bl_file_extensions uses commas (not semicolons) — that is what the
# FileHandler API requires.
# ---------------------------------------------------------------------------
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
````

## A6. `stitcher/operators/retopo.py`

````python
"""
Seam-aware retopology from pattern pieces.

STITCHER_OT_retopo_from_seams — generates a clean quad mesh for each
UV island (pattern piece) on the active object, then stitches across
sewn seam boundaries using exact topological vertex merging.

Key properties:
  - Global UV scale: all islands share one UV-units-per-division constant.
  - Seam-coordinated grids: sewn pairs get matching division counts along
    their shared axis, derived from global scale and sew_pairs data.
  - Island masking: quads are only emitted where all four corners lie inside
    the UV island shape, so open boundaries terminate cleanly.
  - Topological seam stitching: after grid generation, each sewn pair's
    boundary edge loops are sorted by seam arc-position and merged in order.
    No merge-by-distance — vertex correspondence is exact and seam-driven.
  - Fast vectorised barycentric UV→3D via numpy.
"""

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from bpy.props import (
    EnumProperty,
    FloatProperty,
    IntProperty,
    BoolProperty,
    StringProperty,
)
from ..reg import safe_register_classes, safe_unregister_classes


# ---------------------------------------------------------------------------
# UV island detection
# ---------------------------------------------------------------------------

def _uv_island_masks(bm, uv_layer):
    """Return list of sets of face indices, one per UV island.

    Uses UV-edge continuity (shared UV coords across a mesh edge).  This is
    correct for un-welded meshes.  After Magic Sew welds seam vertices the
    shared-vertex edges have identical UVs on both sides, which incorrectly
    merges formerly separate pattern pieces into one giant island.  Callers
    should prefer _mesh_connected_components() for post-weld meshes.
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

    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        fa, fb = edge.link_faces[0], edge.link_faces[1]
        uv_a = {}
        uv_b = {}
        for lp in fa.loops:
            if lp.edge == edge or lp.link_loop_next.edge == edge:
                uv_a[lp.vert.index] = tuple(lp[uv_layer].uv)
        for lp in fb.loops:
            if lp.edge == edge or lp.link_loop_next.edge == edge:
                uv_b[lp.vert.index] = tuple(lp[uv_layer].uv)
        shared = set(uv_a) & set(uv_b)
        if len(shared) < 2:
            continue
        if all(abs(uv_a[v][0] - uv_b[v][0]) < 1e-6 and
               abs(uv_a[v][1] - uv_b[v][1]) < 1e-6
               for v in shared):
            union(fa.index, fb.index)

    islands = {}
    for f in bm.faces:
        r = find(f.index)
        islands.setdefault(r, set()).add(f.index)
    return list(islands.values())


def _mesh_connected_components(bm):
    """Return list of face-index sets by mesh face-adjacency (shared edges).

    Unlike UV-island detection this is purely topological — it does not look
    at UV coordinates at all, so it correctly separates pattern pieces even
    after Magic Sew has welded seam vertices together.  Welded seam edges
    connect two faces that belong to different pattern pieces, so those edges
    would union them in a UV-based approach; here we deliberately include ALL
    shared-edge adjacency, which means the result is the same as UV islands
    only when the mesh is already one connected component per piece.

    Wait — that's still wrong after welding: a welded seam edge connects faces
    from *two different* pattern pieces, so union-find on mesh adjacency would
    also merge them.

    Correct approach: use UV-*discontinuity* as the split criterion.  Two
    adjacent faces belong to different UV islands if their shared edge has
    *different* UV coordinates on each side (a UV seam).  After welding the
    seam edge vertex positions are merged but the UV coordinates on each side
    remain distinct (each side still maps to its own pattern piece's UV space).
    So union faces across a shared edge ONLY when the shared-edge UVs are
    continuous — identical to _uv_island_masks — but we must also handle the
    case where welded vertices appear to share UVs.

    The real fix: detect UV seams by checking whether the two UV-loop coords
    differ significantly across a shared edge, using a *looser* tolerance that
    accounts for seam-edge UVs landing very close but on different islands.
    Instead, we split on whether a shared mesh edge is a 'seam' edge in
    Blender's sense (edge.seam), which Marvelous Designer exports preserve.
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

    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    for edge in bm.edges:
        # Do NOT cross seam edges — they are the boundaries between pattern pieces
        if edge.seam:
            continue
        if len(edge.link_faces) != 2:
            continue
        union(edge.link_faces[0].index, edge.link_faces[1].index)

    islands = {}
    for f in bm.faces:
        r = find(f.index)
        islands.setdefault(r, set()).add(f.index)
    return list(islands.values())


# ---------------------------------------------------------------------------
# Fast vectorised UV→3D projection
# ---------------------------------------------------------------------------

def _build_triangle_arrays(bm_faces, uv_layer, obj_mat):
    """Pre-extract triangle fan data for an island into flat numpy arrays."""
    uv0_list, uv1_list, uv2_list = [], [], []
    co0_list, co1_list, co2_list = [], [], []

    mat = np.array(obj_mat, dtype=np.float64)

    def xform(co):
        v = np.array([co.x, co.y, co.z, 1.0], dtype=np.float64)
        return (mat @ v)[:3]

    for face in bm_faces:
        loops = face.loops
        l0 = loops[0]
        uv_base = np.array(l0[uv_layer].uv, dtype=np.float64)
        co_base = xform(l0.vert.co)
        for i in range(1, len(loops) - 1):
            l1, l2 = loops[i], loops[i + 1]
            uv0_list.append(uv_base)
            uv1_list.append(np.array(l1[uv_layer].uv, dtype=np.float64))
            uv2_list.append(np.array(l2[uv_layer].uv, dtype=np.float64))
            co0_list.append(co_base)
            co1_list.append(xform(l1.vert.co))
            co2_list.append(xform(l2.vert.co))

    if not uv0_list:
        return None
    return (
        np.stack(uv0_list), np.stack(uv1_list), np.stack(uv2_list),
        np.stack(co0_list), np.stack(co1_list), np.stack(co2_list),
    )


def _project_points_to_3d(query_uvs, tri_arrays):
    """Vectorised barycentric UV→3D for a batch of UV points.

    Returns (pts3d, hit) where hit[i] is True when point i landed inside a
    triangle via barycentric interpolation.  Points that missed every triangle
    fall back to the nearest UV vertex, but their hit flag remains False so
    callers can exclude them from the final mesh.
    """
    uv0, uv1, uv2, co0, co1, co2 = tri_arrays
    M = len(query_uvs)

    UV0 = uv0[np.newaxis]
    UV1 = uv1[np.newaxis]
    UV2 = uv2[np.newaxis]
    Q   = query_uvs[:, np.newaxis, :]

    denom = ((UV1[..., 1] - UV2[..., 1]) * (UV0[..., 0] - UV2[..., 0]) +
             (UV2[..., 0] - UV1[..., 0]) * (UV0[..., 1] - UV2[..., 1]))
    safe = np.abs(denom) > 1e-12

    w0 = np.where(safe,
                  ((UV1[..., 1] - UV2[..., 1]) * (Q[..., 0] - UV2[..., 0]) +
                   (UV2[..., 0] - UV1[..., 0]) * (Q[..., 1] - UV2[..., 1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w1 = np.where(safe,
                  ((UV2[..., 1] - UV0[..., 1]) * (Q[..., 0] - UV2[..., 0]) +
                   (UV0[..., 0] - UV2[..., 0]) * (Q[..., 1] - UV2[..., 1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)

    first_tri = np.argmax(inside, axis=1)
    hit = inside[np.arange(M), first_tri]

    w0g = w0[np.arange(M), first_tri]
    w1g = w1[np.arange(M), first_tri]
    w2g = w2[np.arange(M), first_tri]
    CO0, CO1, CO2 = co0[first_tri], co1[first_tri], co2[first_tri]
    pts = w0g[:, None]*CO0 + w1g[:, None]*CO1 + w2g[:, None]*CO2

    miss_idx = np.where(~hit)[0]
    if len(miss_idx):
        # Snap misses to nearest UV vertex so the array stays the right shape,
        # but these positions are unreliable — callers must honour hit[].
        all_uvs = np.concatenate([uv0, uv1, uv2], axis=0)
        all_cos = np.concatenate([co0, co1, co2], axis=0)
        dists = np.sum((all_uvs[None] - query_uvs[miss_idx, None]) ** 2, axis=-1)
        nearest = np.argmin(dists, axis=1)
        pts[miss_idx] = all_cos[nearest]
    return pts, hit


# ---------------------------------------------------------------------------
# Island masking
# ---------------------------------------------------------------------------

def _island_uv_triangles(bm_faces, uv_layer):
    """Return (N,3,2) UV triangle array for an island."""
    tris = []
    for face in bm_faces:
        loops = face.loops
        uv0 = np.array(loops[0][uv_layer].uv, dtype=np.float64)
        for i in range(1, len(loops) - 1):
            tris.append([uv0,
                         np.array(loops[i][uv_layer].uv, dtype=np.float64),
                         np.array(loops[i+1][uv_layer].uv, dtype=np.float64)])
    return np.array(tris, dtype=np.float64) if tris else None


def _points_in_island(query_uvs, island_tris):
    """Bool mask: True where query_uvs[i] is inside any island triangle."""
    uv0 = island_tris[:, 0]
    uv1 = island_tris[:, 1]
    uv2 = island_tris[:, 2]

    UV0 = uv0[None]; UV1 = uv1[None]; UV2 = uv2[None]
    Q   = query_uvs[:, None, :]

    denom = ((UV1[...,1]-UV2[...,1])*(UV0[...,0]-UV2[...,0]) +
             (UV2[...,0]-UV1[...,0])*(UV0[...,1]-UV2[...,1]))
    safe = np.abs(denom) > 1e-12

    w0 = np.where(safe,
                  ((UV1[...,1]-UV2[...,1])*(Q[...,0]-UV2[...,0]) +
                   (UV2[...,0]-UV1[...,0])*(Q[...,1]-UV2[...,1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w1 = np.where(safe,
                  ((UV2[...,1]-UV0[...,1])*(Q[...,0]-UV2[...,0]) +
                   (UV0[...,0]-UV2[...,0])*(Q[...,1]-UV2[...,1])) / np.where(safe, denom, 1.0),
                  -1.0)
    w2 = 1.0 - w0 - w1
    return np.any((w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6), axis=1)


# ---------------------------------------------------------------------------
# UV bounding box helper
# ---------------------------------------------------------------------------

def _face_set_uv_bbox(bm, face_indices, uv_layer):
    us, vs = [], []
    for fi in face_indices:
        for lp in bm.faces[fi].loops:
            u, v = lp[uv_layer].uv
            us.append(u); vs.append(v)
    return min(us), min(vs), max(us), max(vs)


# ---------------------------------------------------------------------------
# Seam data extraction
# ---------------------------------------------------------------------------

def _build_seam_index(context, obj):
    """
    Return:
        sew_pairs_full: list of (seg_id_a, seg_id_b, is_reversed) from sew_pairs
        seg_uv_coords:  dict {segment_id: list of (u,v) in seam order}

    UV coordinates are looked up from the mesh's active UV layer using
    vertex_index stored on each seam segment vertex.  uv_coord is NOT used
    because Magic Sew does not populate it.

    CRITICAL: seam vertices sit on UV island boundaries where the same mesh
    vertex has DIFFERENT UV coords in each adjacent island.  We must pick the
    UV that belongs to the island on the correct side of the seam — not the
    average of all loops for that vertex, which would land between islands.

    Strategy: for each segment we collect ALL candidate UVs for every vertex
    index (one per loop), then choose the candidate that is most consistent
    with its neighbours in the segment (minimum total distance to adjacent
    candidates in the same segment).  This reliably selects the UV island
    side the seam belongs to rather than the across-seam side.
    """
    props = context.scene.stitcher

    # Build vert_index → list of (u,v) for every loop at that vertex
    def _make_vert_uv_candidates(mesh_obj):
        mesh = mesh_obj.data
        uv_layers = mesh.uv_layers
        if not uv_layers:
            return {}
        uv_layer = uv_layers.active or uv_layers[0]
        candidates = {}  # vert_index → list of (u,v)
        for poly in mesh.polygons:
            for li, vi in zip(poly.loop_indices, poly.vertices):
                uv = uv_layer.data[li].uv
                entry = (float(uv[0]), float(uv[1]))
                lst = candidates.setdefault(vi, [])
                # De-duplicate identical UVs to save work
                if entry not in lst:
                    lst.append(entry)
        return candidates

    # Lazy cache keyed by object name
    obj_candidate_maps = {}

    seg_uv_coords = {}
    for seg in props.seam_segments:
        seg_obj_name = getattr(seg, 'object_name', '')
        seg_obj = bpy.data.objects.get(seg_obj_name) if seg_obj_name else obj
        if seg_obj is None:
            seg_obj = obj

        if seg_obj.name not in obj_candidate_maps:
            obj_candidate_maps[seg_obj.name] = _make_vert_uv_candidates(seg_obj)
        cand_map = obj_candidate_maps[seg_obj.name]

        # Collect candidate UV lists for each segment vertex in order
        vert_candidates = []
        for sv in seg.vertices:
            vi = getattr(sv, 'vertex_index', -1)
            if vi >= 0 and vi in cand_map:
                vert_candidates.append(cand_map[vi])
            else:
                # Fallback to stored uv_coord
                fb = tuple(getattr(sv, 'uv_coord', (0.0, 0.0)))
                vert_candidates.append([fb])

        if not vert_candidates:
            continue

        # If every vertex has exactly one candidate UV, just use it directly
        if all(len(c) == 1 for c in vert_candidates):
            coords = [c[0] for c in vert_candidates]
        else:
            # Multiple candidates exist (seam boundary vertex).
            # Use greedy forward-pass: for each vertex pick the candidate
            # closest to the previous chosen UV, starting from the first
            # vertex where we pick the candidate with the smallest distance
            # to all other candidates at the same position (most "central"
            # in UV space — avoids picking the across-seam UV).
            coords = []
            prev_uv = None
            for i, cands in enumerate(vert_candidates):
                if len(cands) == 1:
                    chosen = cands[0]
                elif prev_uv is None:
                    # First vertex: pick the candidate whose mean distance to
                    # all other candidates at the NEXT vertex is smallest,
                    # to start on the right island side.
                    if i + 1 < len(vert_candidates) and len(vert_candidates[i+1]) > 0:
                        next_cands = vert_candidates[i + 1]
                        best, best_d = cands[0], float('inf')
                        for c in cands:
                            d = min(
                                (c[0]-n[0])**2 + (c[1]-n[1])**2
                                for n in next_cands
                            )
                            if d < best_d:
                                best_d, best = d, c
                        chosen = best
                    else:
                        chosen = cands[0]
                else:
                    # Subsequent vertices: pick closest to previous
                    best, best_d = cands[0], float('inf')
                    for c in cands:
                        d = (c[0]-prev_uv[0])**2 + (c[1]-prev_uv[1])**2
                        if d < best_d:
                            best_d, best = d, c
                    chosen = best
                coords.append(chosen)
                prev_uv = chosen

        if coords:
            seg_uv_coords[seg.segment_id] = coords

    sew_pairs_full = []
    for pair in context.scene.sew_pairs:
        reversed_flag = getattr(pair, 'is_reversed', False)
        for ea in pair.group_a:
            for eb in pair.group_b:
                sew_pairs_full.append((ea.segment_id, eb.segment_id, reversed_flag))

    return sew_pairs_full, seg_uv_coords


# ---------------------------------------------------------------------------
# Grid planning with coordinated density
# ---------------------------------------------------------------------------

def _plan_island_grids(islands, bm, uv_layer, resolution,
                       sew_pairs_full, seg_uv_coords):
    """
    Compute per-island grid parameters with globally consistent cell size
    and seam-pair-coordinated division counts.

    Returns list of dicts with keys:
        cols, rows, us, vs, u_min, u_max, v_min, v_max, face_set
    """
    # Global cell size from average island UV area
    total_uv_area = 0.0
    island_bboxes = []
    for face_set in islands:
        u_min, v_min, u_max, v_max = _face_set_uv_bbox(bm, face_set, uv_layer)
        du = max(u_max - u_min, 1e-8)
        dv = max(v_max - v_min, 1e-8)
        total_uv_area += du * dv
        island_bboxes.append((u_min, v_min, u_max, v_max))

    avg_area = total_uv_area / max(len(islands), 1)
    cell_size = max(avg_area ** 0.5 / max(resolution, 2), 1e-6)

    # Initial division counts from global scale
    plans = []
    for face_set, (u_min, v_min, u_max, v_max) in zip(islands, island_bboxes):
        du = max(u_max - u_min, 1e-8)
        dv = max(v_max - v_min, 1e-8)
        cols = max(2, round(du / cell_size))
        rows = max(2, round(dv / cell_size))
        while cols * rows > 4000:
            if cols >= rows:
                cols = max(2, cols - 1)
            else:
                rows = max(2, rows - 1)
        plans.append({
            'cols': cols, 'rows': rows,
            'u_min': u_min, 'u_max': u_max,
            'v_min': v_min, 'v_max': v_max,
            'face_set': face_set,
        })

    # Seam-pair division coordination
    def _find_plan_for_seam(seam_uvs):
        """Find which plan (island) this seam belongs to.

        Uses mean squared distance from seam UV points to each island bbox,
        so it works correctly even when seam coords sit exactly on a bbox edge
        rather than inside it.
        """
        arr = np.array(seam_uvs, dtype=np.float64)  # (S, 2)
        best, best_score = None, 1e18
        for plan in plans:
            du = np.maximum(0.0, np.maximum(
                plan['u_min'] - arr[:, 0], arr[:, 0] - plan['u_max']))
            dv = np.maximum(0.0, np.maximum(
                plan['v_min'] - arr[:, 1], arr[:, 1] - plan['v_max']))
            score = float(np.mean(du**2 + dv**2))
            if score < best_score:
                best_score, best = score, plan
        return best

    def _seam_constrains_axis(seam_uvs, plan):
        """
        Return which division axis ('cols' or 'rows') this seam constrains
        on the given island, and the current count for that axis.
        The seam runs *along* one axis, so it constrains the *other*.
        A vertical seam (tall in V) → constrains rows.
        A horizontal seam (wide in U) → constrains cols.
        """
        arr = np.array(seam_uvs, dtype=np.float64)
        seam_du = float(arr[:,0].max() - arr[:,0].min())
        seam_dv = float(arr[:,1].max() - arr[:,1].min())
        if seam_dv >= seam_du:
            # seam runs vertically → constrains row count
            return ('rows', plan['rows'])
        else:
            # seam runs horizontally → constrains col count
            return ('cols', plan['cols'])

    for sid_a, sid_b, _rev in sew_pairs_full:
        uvs_a = seg_uv_coords.get(sid_a)
        uvs_b = seg_uv_coords.get(sid_b)
        if not uvs_a or not uvs_b:
            continue
        plan_a = _find_plan_for_seam(uvs_a)
        plan_b = _find_plan_for_seam(uvs_b)
        if plan_a is None or plan_b is None or plan_a is plan_b:
            continue
        axis_a, count_a = _seam_constrains_axis(uvs_a, plan_a)
        axis_b, count_b = _seam_constrains_axis(uvs_b, plan_b)

        if axis_a == axis_b:
            matched = max(2, round((count_a + count_b) / 2))
            plan_a[axis_a] = matched
            plan_b[axis_b] = matched
        else:
            # Axes differ — use UV arc-length density from A to set B
            arr_a = np.array(uvs_a, dtype=np.float64)
            arr_b = np.array(uvs_b, dtype=np.float64)
            len_a = float(np.sum(np.sqrt(np.sum(np.diff(arr_a, axis=0)**2, axis=1))))
            len_b = float(np.sum(np.sqrt(np.sum(np.diff(arr_b, axis=0)**2, axis=1))))
            if len_a > 1e-8:
                density = count_a / len_a
                plan_b[axis_b] = max(2, round(density * len_b))

    # Build final linspace arrays
    result = []
    for plan in plans:
        cols, rows = plan['cols'], plan['rows']
        us = np.linspace(plan['u_min'], plan['u_max'], cols + 1, dtype=np.float64)
        vs = np.linspace(plan['v_min'], plan['v_max'], rows + 1, dtype=np.float64)
        result.append({
            'cols': cols, 'rows': rows,
            'us': us, 'vs': vs,
            'u_min': plan['u_min'], 'u_max': plan['u_max'],
            'v_min': plan['v_min'], 'v_max': plan['v_max'],
            'face_set': plan['face_set'],
        })
    return result, cell_size


# ---------------------------------------------------------------------------
# Seam boundary vertex extraction
# ---------------------------------------------------------------------------

def _extract_seam_boundary_verts(plan, vert_map, valid_flat_indices):
    """
    For a grid island, identify which output vertex indices lie on each of
    the four bbox edges.  Returns a dict:
        {'u_min': [...], 'u_max': [...], 'v_min': [...], 'v_max': [...]}
    where each value is a list of (sort_key, global_vert_idx) sorted along
    the seam direction.

    valid_flat_indices: set of flat grid indices that were actually emitted.
    """
    cols = plan['cols']
    rows = plan['rows']
    stride = cols + 1
    us = plan['us']
    vs = plan['vs']
    tol_u = (plan['u_max'] - plan['u_min']) / (cols * 10 + 1)
    tol_v = (plan['v_max'] - plan['v_min']) / (rows * 10 + 1)

    edges = {'u_min': [], 'u_max': [], 'v_min': [], 'v_max': []}

    for flat_i in valid_flat_indices:
        vi = vert_map[flat_i]
        if vi < 0:
            continue
        ri = flat_i // stride
        ci = flat_i % stride
        u = us[ci]
        v = vs[ri]
        if abs(u - plan['u_min']) < tol_u:
            edges['u_min'].append((v, vi))
        if abs(u - plan['u_max']) < tol_u:
            edges['u_max'].append((v, vi))
        if abs(v - plan['v_min']) < tol_v:
            edges['v_min'].append((u, vi))
        if abs(v - plan['v_max']) < tol_v:
            edges['v_max'].append((u, vi))

    for k in edges:
        edges[k].sort(key=lambda x: x[0])
    return edges


# ---------------------------------------------------------------------------
# Topological seam stitching
# ---------------------------------------------------------------------------

def _arc_sort_key(uv_coords):
    """
    Return a list of arc-length positions (0..1) along the seam polyline
    for each vertex in uv_coords, for sorting boundary verts by seam position.
    """
    arr = np.array(uv_coords, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.sqrt(np.sum(diffs**2, axis=1))
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cumlen[-1]
    if total < 1e-12:
        return np.linspace(0.0, 1.0, len(uv_coords))
    return cumlen / total


def _seam_uv_primary_axis(uv_coords):
    """Return 'u' if seam runs mainly horizontally, 'v' if mainly vertically."""
    arr = np.array(uv_coords, dtype=np.float64)
    du = float(arr[:,0].max() - arr[:,0].min())
    dv = float(arr[:,1].max() - arr[:,1].min())
    return 'u' if du >= dv else 'v'


def _best_boundary_edge_for_seam(seam_uvs, plan, boundary_edges):
    """
    Given a seam's UV coords and the four boundary edge lists for an island,
    choose which boundary edge (u_min/u_max/v_min/v_max) the seam lives on.

    Strategy: find the bbox edge of the island that the seam centroid is
    closest to, in UV space.
    """
    arr = np.array(seam_uvs, dtype=np.float64)
    u_c = float(arr[:,0].mean())
    v_c = float(arr[:,1].mean())

    dists = {
        'u_min': abs(u_c - plan['u_min']),
        'u_max': abs(u_c - plan['u_max']),
        'v_min': abs(v_c - plan['v_min']),
        'v_max': abs(v_c - plan['v_max']),
    }
    best_key = min(dists, key=dists.get)
    return best_key


def _stitch_seam_pair(sid_a, sid_b, reversed_flag,
                      seg_uv_coords,
                      plan_a, boundary_a,
                      plan_b, boundary_b,
                      all_verts, all_faces):
    """
    Merge the boundary vertices of two sewn islands in seam order.

    For each sewn pair we:
    1. Find which boundary edge of each island the seam lives on.
    2. Sort those boundary verts by their position along the seam polyline
       by projecting their arc parameter onto the seam's UV arc.
    3. Pair verts in order (respecting is_reversed), averaging their 3D positions.
    4. Rewrite all_faces so every reference to the 'B' vertex is replaced with
       the 'A' vertex index, and update all_verts with the averaged position.

    Modifies all_verts and all_faces in place.
    Returns number of stitched vertex pairs.
    """
    uvs_a = seg_uv_coords.get(sid_a)
    uvs_b = seg_uv_coords.get(sid_b)
    if not uvs_a or not uvs_b:
        return 0

    # Which boundary edge does each seam live on?
    edge_key_a = _best_boundary_edge_for_seam(uvs_a, plan_a, boundary_a)
    edge_key_b = _best_boundary_edge_for_seam(uvs_b, plan_b, boundary_b)

    verts_a = boundary_a.get(edge_key_a, [])  # [(sort_key, global_idx), ...]
    verts_b = boundary_b.get(edge_key_b, [])

    if not verts_a or not verts_b:
        return 0

    # Extract the sorted global indices
    idx_a = [vi for _, vi in verts_a]  # already sorted by _extract_seam_boundary_verts
    idx_b = [vi for _, vi in verts_b]

    # Respect the is_reversed flag from the sew pair
    if reversed_flag:
        idx_b = list(reversed(idx_b))

    # Trim to the shorter side (they should match from the density step, but
    # rounding can leave off-by-one; we just zip and leave any extra unmerged)
    n = min(len(idx_a), len(idx_b))
    if n == 0:
        return 0

    # Build a remapping table: B indices → corresponding A index
    # Average the 3D positions and store in A's slot
    remap = {}
    for i in range(n):
        va_idx = idx_a[i]
        vb_idx = idx_b[i]
        if va_idx == vb_idx:
            continue
        # Average position (the seam edge should be nearly coincident in 3D
        # for well-sewn patterns, but averaging handles any small gap cleanly)
        co_a = np.array(all_verts[va_idx], dtype=np.float64)
        co_b = np.array(all_verts[vb_idx], dtype=np.float64)
        merged = ((co_a + co_b) * 0.5).tolist()
        all_verts[va_idx] = tuple(merged)
        remap[vb_idx] = va_idx

    if not remap:
        return 0

    # Rewrite face indices
    for fi, face in enumerate(all_faces):
        all_faces[fi] = tuple(remap.get(vi, vi) for vi in face)

    return n


# ---------------------------------------------------------------------------
# Main operator
# ---------------------------------------------------------------------------

class STITCHER_OT_retopo_from_seams(bpy.types.Operator):
    """Generate a seam-aligned quad retopo mesh from the active object's UV islands.

    Works on any mesh with a UV map. Uses sew_pairs data (when available)
    to coordinate quad density and stitch seam edges topologically.
    """

    bl_idname = "stitcher.retopo_from_seams"
    bl_label = "Retopo from UV Islands"
    bl_description = (
        "Build a clean quad mesh from UV pattern islands, stitched at seams "
        "using exact topological vertex merging via sew_pairs data."
    )
    bl_options = {"REGISTER", "UNDO"}

    resolution: IntProperty(
        name="Resolution",
        description=(
            "Target quad divisions along the short axis of an average island. "
            "All islands share a global UV scale derived from this value"
        ),
        default=6,
        min=2,
        max=50,
    )

    def _uv_layer_items(self, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            return [("", "None", "")]
        layers = obj.data.uv_layers
        if not layers:
            return [("", "None", "")]
        items = []
        for i, layer in enumerate(layers):
            active_tag = " (active)" if layer == layers.active else ""
            items.append((layer.name, layer.name + active_tag, f"UV layer: {layer.name}"))
        return items

    uv_layer_name: EnumProperty(
        name="UV Layer",
        description="UV layer to use for island detection and retopology",
        items=_uv_layer_items,
    )

    stitch_seams: BoolProperty(
        name="Stitch Seams",
        description=(
            "Merge boundary vertices across sewn seam pairs using exact "
            "seam-order correspondence rather than merge-by-distance"
        ),
        default=True,
    )

    keep_source: BoolProperty(
        name="Keep Source",
        description="Keep the original object visible after retopo",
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
        layout.prop(self, "stitch_seams")
        layout.separator()
        layout.prop(self, "keep_source")

    def execute(self, context):
        obj = context.active_object
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        mesh = obj.data

        # ---- UV layer -------------------------------------------------------
        uv_layers = mesh.uv_layers
        if not uv_layers:
            self.report({"ERROR"}, "Active object has no UV map.")
            return {"CANCELLED"}
        # uv_layer_name is an EnumProperty that lists actual layer names;
        # fall back to active/first if somehow the stored value is stale.
        if self.uv_layer_name and self.uv_layer_name in uv_layers:
            uv_layer_name = self.uv_layer_name
        else:
            active = uv_layers.active
            uv_layer_name = active.name if active else uv_layers[0].name

        # ---- BMesh ----------------------------------------------------------
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv[uv_layer_name]

        # ---- Pattern islands ------------------------------------------------
        md_attr = mesh.attributes.get("md_pattern")
        if md_attr is not None and md_attr.domain == "FACE" and md_attr.data_type == "INT":
            pat_map = {}
            for i, f in enumerate(bm.faces):
                pid = md_attr.data[i].value
                pat_map.setdefault(pid, set()).add(i)
            sorted_keys = sorted(pat_map.keys())
            pattern_names = obj.get("md_pattern_names", [])
            islands = [pat_map[pid] for pid in sorted_keys]
            island_names = [
                pattern_names[pid] if pid < len(pattern_names) else f"Pattern_{pid}"
                for pid in sorted_keys
            ]
        else:
            # Prefer seam-edge topology over UV-edge continuity.
            # After Magic Sew welds vertices, UV-continuity-based island
            # detection merges formerly separate pattern pieces (the welded
            # seam edge has matching UVs on both sides, falsely unioning them).
            # Blender seam edges mark the boundaries between pattern pieces and
            # survive vertex welding, so splitting on them gives correct islands.
            # Fall back to UV continuity only when no seam edges exist at all.
            has_seams = any(e.seam for e in bm.edges)
            if has_seams:
                islands = _mesh_connected_components(bm)
            else:
                islands = _uv_island_masks(bm, uv_layer)
            island_names = [f"Island_{i}" for i in range(len(islands))]

        if not islands:
            self.report({"ERROR"}, "No UV islands found.")
            bm.free()
            return {"CANCELLED"}

        # ---- Seam data ------------------------------------------------------
        sew_pairs_full, seg_uv_coords = _build_seam_index(context, obj)

        # ---- Plan grids with coordinated density ----------------------------
        grid_plans, cell_size = _plan_island_grids(
            islands, bm, uv_layer,
            self.resolution, sew_pairs_full, seg_uv_coords,
        )

        # ---- Build retopo geometry per island --------------------------------
        obj_mat = obj.matrix_world

        all_verts = []
        all_faces = []
        all_uvs   = []

        # Per-island state for seam stitching
        island_plans    = []   # parallel to grid_plans (only non-skipped)
        island_vert_maps = []  # flat vert_map arrays
        island_used_sets = []  # sets of used flat indices

        base_idx = 0
        skipped  = 0
        total_quads = 0

        for plan, name in zip(grid_plans, island_names):
            face_set = plan['face_set']
            bm_faces = [bm.faces[fi] for fi in face_set]
            cols = plan['cols']
            rows = plan['rows']
            us   = plan['us']
            vs   = plan['vs']

            if (plan['u_max'] - plan['u_min']) < 1e-6 or \
               (plan['v_max'] - plan['v_min']) < 1e-6:
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            # Build the full (rows+1, cols+1, 2) UV grid
            uu, vv = np.meshgrid(us, vs)
            grid_uvs = np.stack([uu, vv], axis=-1)
            M_total = (rows + 1) * (cols + 1)
            flat_uvs = grid_uvs.reshape(M_total, 2)

            # Island masking
            island_tris = _island_uv_triangles(bm_faces, uv_layer)
            if island_tris is None:
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            in_island = _points_in_island(flat_uvs, island_tris)
            in_grid = in_island.reshape(rows + 1, cols + 1)

            # Project all points to 3D
            tri_arrays = _build_triangle_arrays(bm_faces, uv_layer, obj_mat)
            if tri_arrays is None:
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            pts3d_all, pts3d_hit = _project_points_to_3d(flat_uvs, tri_arrays)

            # Emit valid quads using centre-point masking:
            # A quad is kept if its centre UV lies inside the island.
            # This is more permissive than requiring all 4 corners (which
            # aggressively rejects quads along curved boundaries) while still
            # preventing quads from floating outside the island shape.
            # Additionally, all four corners must have hit a triangle in the
            # barycentric projection — any corner that only got a nearest-vertex
            # fallback would project to a random surface position.
            stride = cols + 1

            # Build centre UV array for all quads in one vectorised pass
            quad_centres = []
            quad_indices = []
            for ri in range(rows):
                for ci in range(cols):
                    i00 = ri * stride + ci
                    i10 = ri * stride + ci + 1
                    i01 = (ri + 1) * stride + ci
                    i11 = (ri + 1) * stride + ci + 1
                    cu = (us[ci] + us[ci + 1]) * 0.5
                    cv = (vs[ri] + vs[ri + 1]) * 0.5
                    quad_centres.append([cu, cv])
                    quad_indices.append((i00, i10, i11, i01))

            centre_arr = np.array(quad_centres, dtype=np.float64)
            centre_in = _points_in_island(centre_arr, island_tris)

            # Project the quad centres too, so we can test whether the centre
            # itself hits a triangle (a much less strict test than all 4 corners).
            centre_pts, centre_hit = _project_points_to_3d(centre_arr, tri_arrays)

            # A quad is kept when:
            #   1. Its centre UV is inside the island (prevents out-of-bounds quads)
            #   2. Its centre UV hit a triangle via barycentric projection
            #      (prevents the nearest-vertex-snapped explosion for quads whose
            #      centre lands in the gap between UV islands)
            # We do NOT require all 4 corners to hit — that's too strict and skips
            # legitimate edge quads where a corner grid point just misses the boundary.
            valid_quads = [
                q for q, ok, ch in zip(quad_indices, centre_in, centre_hit)
                if ok and ch
            ]

            # If the island mask + centre-hit filter still rejects everything,
            # fall back to centre-in-only (the island may have a UV layout where
            # the centre grid points land very close to triangle edges and miss
            # due to floating-point tolerance).
            if not valid_quads:
                centre_only = [q for q, ok in zip(quad_indices, centre_in) if ok]
                if centre_only:
                    valid_quads = centre_only
                    print(f"[Retopo] {name}: centre-hit filter emptied island, "
                          f"using centre-in-only fallback ({len(valid_quads)} quads)")

            vert_map = np.full(M_total, -1, dtype=np.int64)
            if not valid_quads:
                print(f"[Retopo] {name}: skipped — no valid quads "
                      f"(grid {cols}×{rows}, {len(quad_indices)} candidates, "
                      f"{int(centre_in.sum())} centre-in)")
                skipped += 1
                island_plans.append(None)
                island_vert_maps.append(None)
                island_used_sets.append(None)
                continue

            used = set()
            for q in valid_quads:
                used.update(q)

            for flat_i in sorted(used):
                vert_map[flat_i] = base_idx
                base_idx += 1
                all_verts.append(tuple(pts3d_all[flat_i]))

            for q in valid_quads:
                i00, i10, i11, i01 = q
                all_faces.append((vert_map[i00], vert_map[i10],
                                  vert_map[i11], vert_map[i01]))
                ri = i00 // stride
                ci = i00 % stride
                all_uvs.append(tuple(grid_uvs[ri,   ci]))
                all_uvs.append(tuple(grid_uvs[ri,   ci+1]))
                all_uvs.append(tuple(grid_uvs[ri+1, ci+1]))
                all_uvs.append(tuple(grid_uvs[ri+1, ci]))

            total_quads += len(valid_quads)
            island_plans.append(plan)
            island_vert_maps.append(vert_map)
            island_used_sets.append(used)

        bm.free()

        if not all_verts or not all_faces:
            self.report({"ERROR"}, "No geometry generated. Check UV layout.")
            return {"CANCELLED"}

        # ---- Topological seam stitching -------------------------------------
        # Diagnostic: always print key counts to system console
        print(f"[Retopo] sew_pairs_full count: {len(sew_pairs_full)}")
        print(f"[Retopo] seg_uv_coords keys: {list(seg_uv_coords.keys())[:10]}")
        print(f"[Retopo] island_plans: {len(island_plans)} total, "
              f"{sum(1 for p in island_plans if p is not None)} non-None")
        # Print seam_segments info from scene
        try:
            props = context.scene.stitcher
            print(f"[Retopo] seam_segments count: {len(props.seam_segments)}")
            for i, seg in enumerate(props.seam_segments[:5]):
                print(f"[Retopo]   seg[{i}] id={seg.segment_id!r} "
                      f"obj={seg.object_name!r} verts={len(seg.vertices)}")
        except Exception as e:
            print(f"[Retopo] seam_segments error: {e}")
        try:
            print(f"[Retopo] scene.sew_pairs count: {len(context.scene.sew_pairs)}")
            for i, pair in enumerate(context.scene.sew_pairs[:5]):
                ga = list(pair.group_a)
                gb = list(pair.group_b)
                print(f"[Retopo]   pair[{i}] rev={pair.is_reversed} "
                      f"group_a={[e.segment_id for e in ga]} "
                      f"group_b={[e.segment_id for e in gb]}")
        except Exception as e:
            print(f"[Retopo] sew_pairs error: {e}")

        stitched_pairs = 0
        if self.stitch_seams and sew_pairs_full:
            # Build boundary edge lists for every non-skipped island
            boundary_edges_list = []
            for plan, vert_map, used in zip(island_plans,
                                             island_vert_maps,
                                             island_used_sets):
                if plan is None:
                    boundary_edges_list.append(None)
                    continue
                boundary_edges_list.append(
                    _extract_seam_boundary_verts(plan, vert_map, used)
                )

            # Map from island plan identity → (plan, boundary_edges)
            valid_plan_be = [
                (plan, be)
                for plan, be in zip(island_plans, boundary_edges_list)
                if plan is not None and be is not None
            ]

            # For each sew pair, find the two islands and stitch them
            def _find_island_for_seam(seam_uvs):
                """Return (plan, boundary_edges) for the island whose boundary
                is closest to this seam's UV coordinates.

                Strategy: for each seam UV point, find the nearest island bbox
                edge in UV space. The island with the minimum aggregate distance
                to the seam points wins. This works even when the seam UV coords
                sit exactly on one island's boundary (outside its bbox in the
                strict sense) because we measure distance-to-edge, not
                containment.
                """
                arr = np.array(seam_uvs, dtype=np.float64)  # (S, 2)

                best_plan, best_be, best_score = None, None, 1e18
                for plan, be in valid_plan_be:
                    # Distance from each seam point to the nearest bbox edge
                    # = max(0, distance to closest boundary in each axis)
                    # i.e. clamped Chebyshev distance to bbox
                    du = np.maximum(0.0, np.maximum(
                        plan['u_min'] - arr[:, 0],
                        arr[:, 0] - plan['u_max']))
                    dv = np.maximum(0.0, np.maximum(
                        plan['v_min'] - arr[:, 1],
                        arr[:, 1] - plan['v_max']))
                    # Mean squared distance to bbox
                    score = float(np.mean(du**2 + dv**2))
                    if score < best_score:
                        best_score, best_plan, best_be = score, plan, be
                return best_plan, best_be

            seen_pairs = set()
            for sid_a, sid_b, rev in sew_pairs_full:
                pair_key = (min(sid_a, sid_b), max(sid_a, sid_b))
                if pair_key in seen_pairs:
                    print(f"[Retopo] skip dup pair ({sid_a},{sid_b})")
                    continue
                seen_pairs.add(pair_key)

                uvs_a = seg_uv_coords.get(sid_a)
                uvs_b = seg_uv_coords.get(sid_b)
                if not uvs_a or not uvs_b:
                    print(f"[Retopo] pair ({sid_a},{sid_b}): "
                          f"missing uvs_a={uvs_a is None} uvs_b={uvs_b is None}")
                    continue

                plan_a, be_a = _find_island_for_seam(uvs_a)
                plan_b, be_b = _find_island_for_seam(uvs_b)

                print(f"[Retopo] pair ({sid_a},{sid_b}): "
                      f"plan_a={'None' if plan_a is None else id(plan_a)} "
                      f"plan_b={'None' if plan_b is None else id(plan_b)} "
                      f"same={plan_a is plan_b}")

                if plan_a is None or plan_b is None or plan_a is plan_b:
                    continue
                if be_a is None or be_b is None:
                    print(f"[Retopo] pair ({sid_a},{sid_b}): missing boundary edges")
                    continue

                # Log boundary edge counts
                for key in ('u_min', 'u_max', 'v_min', 'v_max'):
                    print(f"[Retopo]   be_a[{key}]={len(be_a.get(key,[]))} "
                          f"be_b[{key}]={len(be_b.get(key,[]))}")

                n = _stitch_seam_pair(
                    sid_a, sid_b, rev,
                    seg_uv_coords,
                    plan_a, be_a,
                    plan_b, be_b,
                    all_verts, all_faces,
                )
                print(f"[Retopo] pair ({sid_a},{sid_b}): stitched {n} verts")
                stitched_pairs += (1 if n > 0 else 0)

        # ---- Sanitise faces before mesh creation ----------------------------
        # Remove any faces that reference a vertex index that doesn't exist,
        # or that have duplicate vertex indices (degenerate from stitching).
        n_verts = len(all_verts)
        clean_faces = []
        clean_uvs   = []
        uv_per_face = 4  # all quads
        for fi, face in enumerate(all_faces):
            if any(vi < 0 or vi >= n_verts for vi in face):
                continue
            if len(set(face)) < len(face):
                continue  # degenerate — duplicate verts in face
            clean_faces.append(face)
            clean_uvs.extend(all_uvs[fi * uv_per_face : fi * uv_per_face + uv_per_face])

        if not clean_faces:
            self.report({"ERROR"}, "No valid geometry generated. Check UV layout.")
            return {"CANCELLED"}

        # ---- Deduplicate faces (removes non-manifold T-junctions) -----------
        # Two quads are identical when their vertex sets are the same regardless
        # of winding order.  Stitching can occasionally emit a quad that duplicates
        # an existing grid quad, producing a 3-face edge (non-manifold).
        seen_face_keys = set()
        dedup_faces = []
        dedup_uvs   = []
        for fi, face in enumerate(clean_faces):
            key = frozenset(face)
            if key in seen_face_keys:
                continue
            seen_face_keys.add(key)
            dedup_faces.append(face)
            dedup_uvs.extend(clean_uvs[fi * 4 : fi * 4 + 4])
        clean_faces = dedup_faces
        clean_uvs   = dedup_uvs

        if not clean_faces:
            self.report({"ERROR"}, "No valid geometry after deduplication.")
            return {"CANCELLED"}

        # ---- Create output mesh ---------------------------------------------
        retopo_mesh = bpy.data.meshes.new(obj.name + "_retopo")
        retopo_mesh.from_pydata(all_verts, [], clean_faces)

        uv_out = retopo_mesh.uv_layers.new(name=uv_layer_name)
        uv_out.data.foreach_set("uv", [c for uv in clean_uvs for c in uv])

        retopo_mesh.update()
        retopo_mesh.validate(verbose=False)

        # ---- Post-build cleanup via bmesh ------------------------------------
        # 1. Delete isolated (unreferenced) vertices
        # 2. Recalculate face normals so all quads face outward consistently
        bm_out = bmesh.new()
        bm_out.from_mesh(retopo_mesh)

        # Delete loose (isolated) vertices
        loose_verts = [v for v in bm_out.verts if not v.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm_out, geom=loose_verts, context='VERTS')

        # Recalculate normals outward
        bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)

        bm_out.to_mesh(retopo_mesh)
        bm_out.free()

        # Shade smooth directly on polygons — no operator context needed
        for poly in retopo_mesh.polygons:
            poly.use_smooth = True

        retopo_mesh.update()

        retopo_obj = bpy.data.objects.new(obj.name + "_retopo", retopo_mesh)
        retopo_obj.matrix_world = obj_mat.copy()
        context.scene.collection.objects.link(retopo_obj)

        try:
            context.view_layer.objects.active = retopo_obj
            retopo_obj.select_set(True)
        except Exception:
            pass

        if not self.keep_source:
            obj.hide_viewport = True

        msg = (f"Retopo: {len(all_verts)} verts, {total_quads} quads "
               f"across {len(islands) - skipped} island(s)")
        if stitched_pairs:
            msg += f", {stitched_pairs} seam(s) stitched"
        if skipped:
            msg += f" ({skipped} island(s) skipped)"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

classes = (STITCHER_OT_retopo_from_seams,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
````

## A7. `legacy/retopo_fix_superseded.py`

````python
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
````
