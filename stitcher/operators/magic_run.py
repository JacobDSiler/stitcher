"""Magic Sew: sew the whole garment from the MD project's own seam lines.

PREVIEW records and draws the seams. SEW also joins the mesh. With no MD
project, open edges that lie on top of each other are sewn instead.
"""

import os

import bpy
from bpy.props import EnumProperty

from .. import detection, identity, matching, md_link, properties, stitching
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


def complete_runs(obj, pairs, mapped):
    """Give seams back the points the reader drops.

    The reader cuts a seam where the outline's numbering wraps round, and
    throws away very short leftovers, which leaves a hole at the corner. Each
    mapped part tells us which pattern pieces the seam joins, and that is
    enough to place the whole seam.
    """
    origins = _pattern_origins(obj)
    count = len(obj.data.vertices)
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


def find_seams(context, obj):
    """Returns (runs, source, note); runs are (indices_a, indices_b)."""
    note = ""
    path = project_path(context, obj)
    if path is None and obj.stitcher_md_project:
        note = f"{os.path.basename(obj.stitcher_md_project)} was not found. "
    if path:
        name = os.path.basename(path)
        try:
            pairs = md_link.parse_seam_pairs(path)
        except Exception as error:
            pairs, note = [], f"Could not read {name} ({error}). "
        if pairs:
            mapped, total = md_link.map_seams_to_mesh(obj, pairs)
            if mapped:
                return complete_runs(obj, pairs, mapped), "MD", f"{len(mapped)} of {total} MD seams found"
            note = f"The seams in {name} do not fit this mesh. "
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


def _record_seam_topology(context, obj, seam_uids, is_md, sewn=False):
    """Store the seams as segments and sewings, and mark the mesh edges.

    Seams are given by uid, so this works before and after welding.
    """
    scene, props = context.scene, context.scene.stitcher
    for i in reversed(range(len(props.seam_segments))):
        if props.seam_segments[i].object_name == obj.name:
            props.seam_segments.remove(i)
    index_of = identity.index_map(obj)
    uids = identity.read_uids(obj)
    edges = set()
    for k, sides in enumerate(seam_uids):
        ids = []
        for side in sides:
            indices = [index_of[u] for u in side if u in index_of]
            if len(indices) < 2:
                break
            edges.update((min(p), max(p)) for p in zip(indices, indices[1:]))
            ids.append(properties.add_segment(props, obj, indices, uids, color_index=k).segment_id)
        if len(ids) == 2:
            pair = stitching.create_pair(scene, [ids[0]], [ids[1]], is_reversed=False, is_md=is_md)
            pair.is_sewn = sewn
    for edge in obj.data.edges:
        a, b = edge.vertices
        if (min(a, b), max(a, b)) in edges:
            edge.use_seam = True


def run(context, obj, mode):
    """Returns (stats or None, seam count, source, note)."""
    scene = context.scene
    properties.follow_renames(scene)
    waiting = [p for p in properties.pairs_of(scene, obj) if not p.is_sewn]
    if mode == "SEW" and any(p.is_md for p in waiting):
        # Already previewed: sew what is on screen, including any seams the
        # user has added, reversed or deleted since.
        return stitching.sew_pairs(context, waiting), len(waiting), "MD", f"{len(waiting)} seams"

    identity.ensure_uids(scene, [obj])
    runs, source, note = find_seams(context, obj)
    if not runs:
        return None, 0, source, note
    if obj.get("stitcher_split"):
        runs = [(fill_split_edges(obj, a), fill_split_edges(obj, b)) for a, b in runs]
    uids = identity.read_uids(obj)
    seams = [([int(uids[i]) for i in a], [int(uids[i]) for i in b]) for a, b in runs]
    is_md = source == "MD"

    detection.detect_boundaries(context, [obj])
    _record_seam_topology(context, obj, seams, is_md)
    detection.rebuild_segments(scene)  # the edges MD leaves open
    if mode == "PREVIEW":
        return None, len(runs), source, note

    stats = stitching.sew_pairs(context, [p for p in properties.pairs_of(scene, obj) if not p.is_sewn])
    return stats, len(runs), source, note


class STITCHER_OT_magic_sew_run(bpy.types.Operator):
    """Sew the garment using the seams stored in its MD project"""

    bl_idname = "stitcher.magic_sew_run"
    bl_label = "Magic Sew"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(
        name="Mode",
        items=(
            ("PREVIEW", "Preview", "Show the seams without joining the mesh"),
            ("SEW", "Sew", "Join the mesh along the seams"),
        ),
        default="SEW",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        return bool(target_meshes(context))

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        leave_edit_mode(context)
        active = context.active_object
        obj = active if active is not None and active.type == "MESH" else target_meshes(context)[0]
        window = context.window
        if window:
            window.cursor_set("WAIT")
        try:
            stats, count, source, note = run(context, obj, self.mode)
        finally:
            if window:
                window.cursor_set("DEFAULT")
        if not count:
            self.report({"WARNING"}, f"Nothing to sew. {note}")
            return {"CANCELLED"}
        if stats is None:
            self.report({"INFO"}, f"{note}. Press Magic Sew to join them")
            return {"FINISHED"}
        good = source == "MD" and not (stats.failed or stats.refused or stats.too_far)
        self.report({"INFO"} if good else {"WARNING"}, f"{stats.message()}. {note}")
        return {"FINISHED"}


class STITCHER_OT_one_click_sew(bpy.types.Operator):
    """Sew the whole garment in one click"""

    bl_idname = "stitcher.one_click_sew"
    bl_label = "Magic Sew"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(target_meshes(context))

    def execute(self, context):
        return bpy.ops.stitcher.magic_sew_run(mode="SEW")


classes = (STITCHER_OT_magic_sew_run, STITCHER_OT_one_click_sew)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
