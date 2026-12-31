"""Finding a garment's sewing, and joining it.

Import Sewing reads the exact seams stored in the MD project. Auto Sew works
without one: it pairs open edges that lie on top of each other. Both only
show the seams. Sew Garment then joins the mesh along everything shown.
"""

import os
import traceback

import bpy
import numpy as np
from bpy.props import EnumProperty

from .. import detection, flat, identity, matching, md_link, md_project, nearby, properties, stitching
from ..drawing import SEAM_COLORS
from ..reg import safe_register_classes, safe_unregister_classes
from . import leave_edit_mode, target_meshes


def project_path(context, obj):
    """The MD project this garment came from.

    An object that has its own project never borrows another garment's, even
    if the file has since been moved.
    """
    own = obj.stitcher_md_project
    for stored in (own,) if own else (context.scene.stitcher.md_project_path,):
        if stored:
            path = bpy.path.abspath(stored)
            return path if os.path.isfile(path) else None
    return md_link.find_md_project(bpy.data.filepath)


def _pattern_origins(obj):
    """First vertex of each pattern piece in a mesh that is not sewn yet."""
    stored = list(obj.get("md_pattern_origins", []))
    if stored:
        return set(stored)
    prep = md_link.prep_mesh(obj)
    return set(prep["island_origins"]) if prep else set()


def _exact_prep(obj):
    """Arrays for seam matching if we imported this mesh ourselves, else None."""
    origins = list(obj.get("md_pattern_origins", []))
    mesh = obj.data
    if not origins or any(len(p.vertices) != 3 for p in mesh.polygons[:1]):
        return None
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    if len(corners) != 3 * len(mesh.polygons):
        return None
    return md_link.prep_arrays(co.reshape(-1, 3).astype(np.float64), corners.reshape(-1, 3), origins)


def place_seams(seams, indices, origins):
    """Turn a project's own seams into vertex runs of the imported mesh.

    ``indices`` are the imported patterns' positions in the project, and
    ``origins`` their first vertices. Seams of patterns that were not
    imported are left out, and so are repeats. Does not use ``bpy``.
    """
    first = dict(zip(indices, origins))
    runs, covered = [], set()
    for a, run_a, b, run_b in sorted(seams, key=lambda s: -len(s[1])):
        if a not in first or b not in first:
            continue
        run_a, run_b = run_a + first[a], run_b + first[b]
        # A point listed twice in a row on either side adds nothing
        keep = np.ones(len(run_a), dtype=bool)
        keep[1:] = (run_a[1:] != run_a[:-1]) & (run_b[1:] != run_b[:-1])
        run_a, run_b = run_a[keep].tolist(), run_b[keep].tolist()
        joins = {(min(p), max(p)) for p in zip(run_a, run_b)}
        if len(run_a) > 1 and not joins <= covered:
            runs.append((run_a, run_b))
            covered |= joins
    return runs


def complete_runs(origins, count, pairs, mapped):
    """Give seams back the points the reader drops.

    The reader cuts a seam where the outline's numbering wraps round, and
    throws away very short leftovers, which leaves a hole at the corner. Each
    mapped part tells us which pattern pieces the seam joins, and that is
    enough to place the whole seam. ``origins`` are the pieces' first
    vertices and ``count`` the number of vertices. Does not use ``bpy``.
    """
    whole = {}
    for pair in pairs:
        full = (pair["side0"]["indices"], pair["side1"]["indices"])
        if len(full[0]) != len(full[1]):
            continue
        for part in md_link.split_wrapped(pair):
            sides = (part["side0"]["indices"], part["side1"]["indices"])
            shape = tuple(tuple(i - side[0] for i in side) for side in sides)
            whole.setdefault(shape, []).append((sides[0][0], sides[1][0], full))

    out = []
    for a, b, _score in mapped:
        shape = tuple(tuple(i - side[0] for i in side) for side in (a, b))
        best = (a, b)
        for first_a, first_b, (full_a, full_b) in whole.get(shape, ()):
            shift_a, shift_b = a[0] - first_a, b[0] - first_b
            if shift_a not in origins or shift_b not in origins or len(full_a) <= len(best[0]):
                continue
            candidate = [i + shift_a for i in full_a], [i + shift_b for i in full_b]
            if max(map(max, candidate)) < count:
                best = candidate
        out.append(best)

    # Two parts of one seam now give the same seam twice, and MD also stores
    # seams a second time with the sides swapped.
    out.sort(key=lambda run: -len(run[0]))
    kept, covered = [], set()
    for a, b in out:
        joins = {(min(p), max(p)) for p in zip(a, b)}
        if not joins <= covered:
            kept.append((a, b))
            covered |= joins
    return kept


def find_seams(context, obj, source="AUTO"):
    """Returns (runs, source, note); runs are (indices_a, indices_b)."""
    note = ""
    if source != "GEOMETRY":
        path = project_path(context, obj)
        if path is None:
            missing = obj.stitcher_md_project
            note = f"{os.path.basename(missing)} was not found. " if missing else "No MD project is linked. "
        else:
            name = os.path.basename(path)
            indices = list(obj.get("md_pattern_indices", []))
            if indices:
                try:
                    seams = md_project.read(path).seams
                    runs = place_seams(seams, indices, list(obj["md_pattern_origins"]))
                    if runs:
                        return runs, "MD", f"{len(runs)} seams read from MD"
                except Exception:
                    traceback.print_exc()
            try:
                pairs = md_link.parse_seam_pairs(path)
                note = f"{name} has no sewing in it. "
            except Exception as error:
                pairs, note = [], f"Could not read {name} ({error}). "
            if pairs:
                mapped, _total = md_link.map_seams_to_mesh(obj, pairs, prep=_exact_prep(obj))
                if mapped:
                    runs = complete_runs(_pattern_origins(obj), len(obj.data.vertices), pairs, mapped)
                    return runs, "MD", f"{len(runs)} seams read from MD"
                note = f"The seams in {name} do not fit this mesh. "
        if source == "MD":
            return [], "MD", note
    g = flat.sheet(context.scene).get(obj.name)
    runs = nearby.find(context.scene, obj, g) if g is not None else []
    if runs:  # pieces drawn here and put on the body
        return runs, "NEAR", f"{len(runs)} seam{'s' * (len(runs) != 1)} found between pieces that face each other"
    runs = matching.find_touching_seams(obj, context.scene.stitcher.max_stitch_distance)
    return [(a, b) for a, b, _d in runs], "GEOMETRY", note + f"{len(runs)} seams found by touching edges"


def fill_split_edges(obj, run):
    """Add the vertices Free Sewing put between a seam's own points."""
    where = {v: (loop, i) for loop in detection.boundary_loops(obj) for i, v in enumerate(loop["verts"])}
    out = run[:1]
    for a, b in zip(run, run[1:]):
        if a in where and b in where and where[a][0] is where[b][0]:
            loop, i = where[a]
            j, n = where[b][1], len(loop["verts"])
            ahead, back = (j - i) % n, (i - j) % n
            if loop["closed"]:
                step, count = (1, ahead) if ahead <= back else (-1, back)
            else:
                step, count = (1, j - i) if j > i else (-1, i - j)
            out += [loop["verts"][(i + step * k) % n] for k in range(1, count)]
        out.append(b)
    return out


def _record_seam_topology(context, obj, seam_uids, is_md):
    """Store the seams as segments and sewings, and mark the mesh edges.

    Existing sewings stay, and a seam that repeats one is left out.
    """
    scene, props = context.scene, context.scene.stitcher
    index_of = identity.index_map(obj)
    uids = identity.read_uids(obj)
    taken = set()
    for pair in properties.pairs_of(scene, obj):
        for ref in (*pair.group_a, *pair.group_b):
            seg = properties.resolve_segment_ref(props, ref.segment_id)
            run = [v.uid for v in seg.vertices] if seg else []
            taken.update(frozenset(e) for e in zip(run, run[1:]))
    marked, added = [], 0
    color = stitching.next_color(scene)
    for sides in seam_uids:
        if any(all(frozenset(e) in taken for e in zip(side, side[1:])) for side in sides):
            continue
        runs = [[index_of[u] for u in side if u in index_of] for side in sides]
        if min(map(len, runs)) < 2:
            continue
        ids = []
        for run in runs:
            marked += zip(run, run[1:])
            ids.append(properties.add_segment(props, obj, run, uids).segment_id)
        stitching.create_pair(scene, [ids[0]], [ids[1]], is_reversed=False, is_md=is_md,
                             color=(color + added) % len(SEAM_COLORS))
        added += 1
    if marked:
        mesh, n = obj.data, len(obj.data.vertices)
        ends = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        seams = np.zeros(len(mesh.edges), dtype=bool)
        mesh.edges.foreach_get("use_seam", seams)

        def keys(pairs):
            pairs = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)
            return pairs[:, 0] * n + pairs[:, 1]

        seams |= np.isin(keys(ends), keys(marked))
        mesh.edges.foreach_set("use_seam", seams)
    return added


def run(context, obj, mode, source="AUTO", found=None):
    """Returns (stats or None, seam count, source, note).

    PREVIEW finds seams and adds them to what is there. SEW joins whatever is
    shown, and looks for seams first only if there are none. ``found`` skips
    the search, when the importer has already done it.
    """
    scene = context.scene
    properties.follow_renames(scene)
    properties.forget_stale(scene, obj)
    existing = properties.pairs_of(scene, obj)
    waiting = [p for p in existing if not p.is_sewn]
    if mode == "SEW" and waiting:
        return stitching.sew_pairs(context, waiting), len(waiting), "SHOWN", ""
    if source != "GEOMETRY" and any(p.is_md and p.is_sewn for p in existing):
        return None, 0, "MD", "The sewing from MD is already joined"

    if obj.name not in properties.tracked_names(scene.stitcher):
        detection.detect_boundaries(context, [obj])
    identity.ensure_uids(scene, [obj])
    runs, source, note = found or find_seams(context, obj, source)
    if not runs:
        return None, 0, source, note
    if source == "MD":  # read them afresh; seams made by hand stay
        for i in reversed(range(len(scene.sew_pairs))):
            pair = scene.sew_pairs[i]
            if pair.is_md and not pair.is_sewn and pair in waiting:
                scene.sew_pairs.remove(i)
        detection.rebuild_segments(scene)
    if obj.get("stitcher_split"):
        runs = [(fill_split_edges(obj, a), fill_split_edges(obj, b)) for a, b in runs]
    uids = identity.read_uids(obj)
    seams = [([int(uids[i]) for i in a], [int(uids[i]) for i in b]) for a, b in runs]
    _record_seam_topology(context, obj, seams, source == "MD")
    detection.rebuild_segments(scene)  # the edges left open
    if mode == "PREVIEW":
        return None, len(runs), source, note

    stats = stitching.sew_pairs(context, [p for p in properties.pairs_of(scene, obj) if not p.is_sewn])
    return stats, len(runs), source, note


def garment(context):
    active = context.active_object
    if active is not None and active.type == "MESH":
        return active
    return target_meshes(context)[0]


class _GarmentOperator:
    """Find or join the sewing of the active garment."""

    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(target_meshes(context))

    def go(self, context, mode, source):
        leave_edit_mode(context)
        window = context.window
        if window:
            window.cursor_set("WAIT")
        try:
            stats, count, source, note = run(context, garment(context), mode, source)
        finally:
            if window:
                window.cursor_set("DEFAULT")
        if not count:
            self.report({"WARNING"}, note or "No seams found")
            return {"CANCELLED"}
        if stats is None:
            self.report({"INFO"}, f"{note}. Press Sew Garment to join them")
            return {"FINISHED"}
        clean = not (stats.failed or stats.refused or stats.too_far)
        self.report({"INFO"} if clean else {"WARNING"}, ". ".join(t for t in (stats.message(), note) if t))
        return {"FINISHED"} if stats.pairs else {"CANCELLED"}


class STITCHER_OT_import_sewing(_GarmentOperator, bpy.types.Operator):
    """Read the exact seams from this garment's MD project and show them. Seams you made by hand are kept"""

    bl_idname = "stitcher.import_sewing"
    bl_label = "Import Sewing"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH" or project_path(context, obj) is None:
            cls.poll_message_set("Link an MD project to this garment first, or use Auto Sew")
            return False
        return True

    def execute(self, context):
        return self.go(context, "PREVIEW", "MD")


class STITCHER_OT_auto_sew(_GarmentOperator, bpy.types.Operator):
    """No MD project needed: pair up open edges that lie on top of each other, and show them"""

    bl_idname = "stitcher.auto_sew"
    bl_label = "Auto Sew"

    def execute(self, context):
        return self.go(context, "PREVIEW", "GEOMETRY")


class STITCHER_OT_one_click_sew(_GarmentOperator, bpy.types.Operator):
    """Join this garment's mesh along every seam shown. With no seams yet, find them first"""

    bl_idname = "stitcher.one_click_sew"
    bl_label = "Sew Garment"

    def execute(self, context):
        return self.go(context, "SEW", "AUTO")


class STITCHER_OT_magic_sew_run(_GarmentOperator, bpy.types.Operator):
    """Find or join seams (kept for scripts)"""

    bl_idname = "stitcher.magic_sew_run"
    bl_label = "Find Sewing"

    mode: EnumProperty(
        name="Mode",
        items=(
            ("PREVIEW", "Preview", "Show the seams without joining the mesh"),
            ("SEW", "Sew", "Join the mesh along the seams"),
        ),
        default="SEW",
        options={"SKIP_SAVE"},
    )

    def execute(self, context):
        return self.go(context, self.mode, "AUTO")


classes = (
    STITCHER_OT_import_sewing,
    STITCHER_OT_auto_sew,
    STITCHER_OT_one_click_sew,
    STITCHER_OT_magic_sew_run,
)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
