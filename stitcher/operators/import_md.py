"""
Import a Marvelous Designer garment — File > Import > Marvelous Designer.

Accepts either side of an MD export pair:

- Pick the mesh export (.obj/.fbx): it is imported, and a sibling project
  file (.zprj/.zpac — same name first, else newest in the folder) is
  linked automatically so its exact seams are used.
- Pick the project file (.zprj/.zpac): the draped garment mesh is read
  straight out of the project (no OBJ/FBX needed) and the project is
  linked. Also works by dragging the file into the 3D viewport. If a
  project has no readable mesh, a sibling OBJ/FBX is used as a fallback.

Either way the user ends up with the garment in the scene and
the object's ``stitcher_md_project`` pointing at the sewing truth. Every
import makes a new object with its own project and seams.
"""

import os
import threading
import traceback

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .. import drawing, fabrics, jobs, properties, sides
from ..reg import safe_register_classes, safe_unregister_classes

MESH_EXTS = (".obj", ".fbx")
PROJECT_EXTS = (".zprj", ".zpac")


Cancelled = jobs.Cancelled


def prepare_garment(project, unit_scale, include_unarranged=False,
                    fix_normals=False, progress=None):
    """Everything that can be done without touching Blender's data.

    Runs in a background thread, so it must not use ``bpy``. ``progress`` is
    called with (label, share done) and may raise ``Cancelled``.

    Patterns are concatenated in file order as contiguous vertex blocks
    (unwelded islands), the same shape an MD OBJ export has, so seams map
    exactly. MD is millimetres and Y-up; Blender gets ``unit_scale`` and
    Z-up. Patterns never arranged in 3D are skipped unless
    ``include_unarranged``. MD's own right and wrong sides are kept.
    ``fix_normals`` makes all patterns face outwards instead, against what MD says.

    Returns a dict, or None if the project holds no readable mesh.
    """
    import numpy as np
    from .. import md_link, md_project

    def step(label, low, high):
        def report(share):
            if progress:
                progress(label, low + (high - low) * min(max(share, 0.0), 1.0))
        report(0.0)
        return report

    source = None
    try:
        source = md_project.read(project, progress=step("Reading patterns", 0.0, 0.5))
    except Cancelled:
        raise
    except Exception:
        traceback.print_exc()  # an unknown file version: search it instead
    if source is not None and source.pieces:
        patterns = [
            {"name": p.name, "verts": p.verts, "tris": p.tris, "layout": p.layout,
             "texture": p.texture, "fabric": p.fabric, "index": p.index}
            for p in source.pieces
        ]
    else:
        source = None
        patterns = md_link.read_pac_meshes(project, progress=step("Searching for patterns", 0.0, 0.5))
    if not patterns:
        return None
    skipped, flipped = [], []

    flat = [float(np.ptp(p["verts"][:, 2])) < 1e-3 for p in patterns]
    if not include_unarranged and not all(flat):
        skipped = [p["name"] for p, f in zip(patterns, flat) if f]
        patterns = [p for p, f in zip(patterns, flat) if not f]

    report = step("Arranging patterns", 0.5, 0.65)
    if source is None or (fix_normals and not source.seams):  # else MD says which side is which
        allv = np.concatenate([p["verts"] for p in patterns]).astype(np.float64)
        cx, cz = float(allv[:, 0].mean()), float(allv[:, 2].mean())
        radius_floor = 0.05 * float(
            np.hypot(allv[:, 0] - cx, allv[:, 2] - cz).max() or 1.0
        )
        for k, p in enumerate(patterns):
            report(k / len(patterns))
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
                flipped.append(p["name"])

    all_layout = np.concatenate([p["layout"] for p in patterns])
    lmin = all_layout.min(axis=0)
    lext = float((all_layout.max(axis=0) - lmin).max()) or 1.0
    verts, tris, uvs, fabric_uvs, face_pat, origins, base = [], [], [], [], [], [], 0
    for k, p in enumerate(patterns):
        v = p["verts"].astype(np.float64)
        # Y-up (x, y, z) -> Z-up (x, -z, y), mm -> scene units
        verts.append(np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1) * unit_scale)
        tris.append(p["tris"].astype(np.int64) + base)
        uvs.append((p["layout"].astype(np.float64) - lmin) / lext)
        fabric_uvs.append(p.get("texture", p["layout"]).astype(np.float64) / 1000.0)
        face_pat.append(np.full(len(p["tris"]), k, dtype=np.int32))
        origins.append(base)
        base += len(v)
    tris, face_pat = np.concatenate(tris), np.concatenate(face_pat)
    # Blender cannot hold collapsed or repeated triangles
    corners = np.sort(tris, axis=1)
    good = (corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2])
    order = np.lexsort(corners.T)
    repeat = np.zeros(len(tris), dtype=bool)
    repeat[order[1:]] = (corners[order[1:]] == corners[order[:-1]]).all(axis=1)
    good &= ~repeat
    tris, face_pat = tris[good], face_pat[good]
    data = {
        "name": os.path.splitext(os.path.basename(project))[0],
        "verts": np.concatenate(verts),
        "tris": tris,
        "uvs": np.concatenate(uvs),
        "face_pattern": face_pat,
        "pattern_names": [p["name"] for p in patterns],
        "origins": origins,
        "skipped": skipped,
        "flipped": flipped,
        "seam_count": 0,
        "runs": [],
        "seam_note": "",
        "indices": [p["index"] for p in patterns] if source else [],
        "layout": np.concatenate([p["layout"] for p in patterns]).astype(np.float64) * unit_scale,
        "unit": unit_scale,
        "layout_scale": lext * unit_scale,
        "buttons": [],
        "fabrics": source.fabrics if source else [],
        "files": source.files if source else {},
        "fabric_uvs": np.concatenate(fabric_uvs),
        "face_fabric": np.array([p.get("fabric", -1) for p in patterns], dtype=np.int32)[face_pat],
    }

    # A garment is still useful if only its sewing cannot be read.
    from .magic_run import complete_runs, place_seams

    if source:
        step("Placing seams", 0.65, 0.85)
        data["seam_count"] = len(source.seams)
        data["runs"] = place_seams(source.seams, data["indices"], origins)
        data["buttons"] = source.buttons
        if fix_normals:
            step("Turning patterns the same way", 0.86, 0.9)
            face_same_way(data)
        if source.seams:
            count = len(data["runs"])
            data["seam_note"] = (
                f"{count} seams read from MD" if count else "none of its seams fit these patterns"
            )
        add_groups(data)
        return look_at_sides(data, unit_scale)
    try:
        pairs = md_link.parse_seam_pairs(project, progress=step("Reading sewing", 0.65, 0.7))
        data["seam_count"] = len(pairs)
        if pairs:
            mapped, _total = md_link.map_seams_to_mesh(
                None, pairs, prep=md_link.prep_arrays(data["verts"], data["tris"], origins), progress=step("Matching seams", 0.7, 0.85)
            )
            data["runs"] = complete_runs(set(origins), len(data["verts"]), pairs, mapped)
            count = len(data["runs"])
            data["seam_note"] = (
                f"{count} seams read from MD" if count else "none of its seams fit these patterns"
            )
    except Cancelled:
        raise
    except Exception as error:
        traceback.print_exc()
        data["seam_note"] = f"The sewing could not be read ({error})"
    add_groups(data)
    return look_at_sides(data, unit_scale)


def look_at_sides(data, unit_scale):
    """Note which patterns show the wrong side of their cloth."""
    points = data["verts"] * (0.001 / unit_scale)
    data["wrong_side"] = sides.showing_wrong(points, data["tris"], data["face_pattern"])
    return data


def face_same_way(data):
    """Turn patterns so faces agree across every seam, and garments face out.

    Two pieces of one surface run along their shared seam in opposite
    directions. If they run the same way, one of them is inside out, which
    would show as dark seams and break baked normals."""
    tris, piece = data["tris"], data["face_pattern"]
    count = len(data["origins"])
    n = len(data["verts"])
    from . import retopo_prep

    weld = retopo_prep.weld_ids(n, [(np.array(a), np.array(b)) for a, b in data["runs"]]).astype(np.int64)
    a = tris[:, [0, 1, 2]].reshape(-1)
    b = tris[:, [1, 2, 0]].reshape(-1)
    owner = np.repeat(piece, 3)
    border = ~np.isin(b * n + a, a * n + b)
    a, b, owner = weld[a[border]], weld[b[border]], owner[border]
    forward = a < b
    key = np.minimum(a, b) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    key, owner, forward = key[order], owner[order], forward[order]
    votes = {}
    start = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1, [len(key)]])
    for i, j in zip(start[:-1].tolist(), start[1:].tolist()):
        if j - i != 2 or owner[i] == owner[i + 1]:
            continue  # open edge, a dart, or three layers in one seam
        pair = (min(owner[i], owner[i + 1]), max(owner[i], owner[i + 1]))
        votes[pair] = votes.get(pair, 0) + (-1 if forward[i] == forward[i + 1] else 1)

    parent, turned = list(range(count)), [False] * count

    def find(p):
        flip = False
        while parent[p] != p:
            flip ^= turned[p]
            p = parent[p]
        return p, flip

    for (p, q), vote in sorted(votes.items(), key=lambda v: -abs(v[1])):
        (rp, fp), (rq, fq) = find(p), find(q)
        if vote and rp != rq:
            parent[rq] = rp
            turned[rq] = fp ^ fq ^ (vote < 0)

    # Then each sewn-together surface as a whole should face away from the body
    P = data["verts"]
    A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    normal = np.cross(B - A, C - A)
    centre = (A + B + C) / 3
    axis = (P.min(0) + P.max(0)) / 2
    out = (centre - axis) * (1, 1, 0)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    score = np.bincount(piece, (normal * out).sum(1), count)
    size = np.bincount(piece, np.linalg.norm(normal, axis=1), count)
    roots = [find(p) for p in range(count)]
    total, area = np.zeros(count), np.zeros(count)
    for p, (root, flip) in enumerate(roots):
        total[root] += -score[p] if flip else score[p]
        area[root] += size[p]
    flips = np.array([flip ^ bool(total[root] < -0.02 * area[root]) for root, flip in roots])
    turn = flips[piece]
    tris[turn] = tris[turn][:, [0, 2, 1]]
    data["flipped"] = [name for name, f in zip(data["pattern_names"], flips) if f]


def add_groups(data):
    """Which points are sewn together, and which patterns form one garment.

    Retopo works from these, so it never depends on the sewing being joined.
    """
    from . import retopo_prep

    count = len(data["origins"])
    sizes = np.diff(data["origins"] + [len(data["verts"])])
    piece = np.repeat(np.arange(count), sizes)
    pairs = [(np.array(a), np.array(b)) for a, b in data["runs"]]
    weld = retopo_prep.weld_ids(len(data["verts"]), pairs)
    links = retopo_prep.pattern_links(piece, weld, count)
    garment = retopo_prep.connected_garments(links, count)
    if pairs:
        garment = retopo_prep.merge_fragments(garment, links, piece, data["verts"])
    else:
        garment = [0] * count
    data["weld"], data["garment"] = weld, np.array(garment, dtype=np.int32)


def create_garment(context, data):
    """Turn prepared arrays into a mesh object in the scene."""
    import numpy as np

    verts, tris = data["verts"], data["tris"]
    corners = tris.reshape(-1).astype(np.int32)
    mesh = bpy.data.meshes.new(data["name"])
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).reshape(-1))
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners)
    mesh.polygons.add(len(tris))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(corners), 3, dtype=np.int32))
    try:
        mesh.polygons.foreach_set("loop_total", np.full(len(tris), 3, dtype=np.int32))
    except (AttributeError, TypeError, RuntimeError):
        pass  # worked out from loop_start in newer versions
    mesh.update(calc_edges=True)

    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", data["uvs"][corners].astype(np.float32).reshape(-1))
    fabric_layer = mesh.uv_layers.new(name=fabrics.UV_NAME)
    fabric_layer.data.foreach_set("uv", data["fabric_uvs"][corners].astype(np.float32).reshape(-1))
    mesh.uv_layers.active_index = 0
    attr = mesh.attributes.new("md_pattern", "INT", "FACE")
    attr.data.foreach_set("value", data["face_pattern"])
    attr = mesh.attributes.new("md_garment", "INT", "FACE")
    attr.data.foreach_set("value", data["garment"][data["face_pattern"]])
    attr = mesh.attributes.new("md_weld", "INT", "POINT")
    attr.data.foreach_set("value", data["weld"].astype(np.int32))
    attr = mesh.attributes.new("md_layout", "FLOAT_VECTOR", "POINT")
    flat = np.column_stack([data["layout"], np.zeros(len(verts))])
    attr.data.foreach_set("vector", flat.astype(np.float32).reshape(-1))
    obj = bpy.data.objects.new(data["name"], mesh)
    context.scene.collection.objects.link(obj)
    obj["md_pattern_names"] = data["pattern_names"]
    obj["md_pattern_origins"] = data["origins"]
    obj["md_pattern_indices"] = data["indices"]
    # The first UV map times this is the pattern at its real size
    obj["md_layout_scale"] = data["layout_scale"]
    data["missing_textures"] = fabrics.add_materials(obj, data)
    clear = {i for i, f in enumerate(data["fabrics"]) if f.color[3] < 0.01}
    hidden = np.unique(data["face_pattern"][np.isin(data["face_fabric"], list(clear))]).tolist() if clear else []
    if hidden and len(hidden) < len(data["pattern_names"]):
        obj["md_hidden_patterns"] = hidden  # helper cloth nobody should see
    if data["skipped"]:
        obj["md_skipped_patterns"] = data["skipped"]
    if data["flipped"]:
        obj["md_flipped_patterns"] = data["flipped"]
    obj["stitcher_sides"] = "MD"  # the sides are MD's own; before 2.21 they were not
    sides.remember(obj, [p for p in data["wrong_side"] if p not in hidden])
    return obj


def make_current(context, objects):
    """Select the new garment, unless the user is busy editing something."""
    if context.mode != "OBJECT":
        return
    for o in list(context.selected_objects):
        o.select_set(False)
    for o in objects:
        o.select_set(True)
    context.view_layer.objects.active = objects[0]


def add_garment(context, project, data):
    """Put a prepared garment in the scene, with its sewing and buttons.

    Returns (object, notes for the user)."""
    from . import findings, magic_run

    properties.follow_renames(context.scene)  # before the new garment takes a name that has become free
    obj = create_garment(context, data)
    if data["seam_count"]:
        obj.stitcher_md_project = project
    make_current(context, [obj])
    notes = []
    if data["buttons"]:
        findings.place_md_buttons(context, obj, data["buttons"], data["unit"])
        notes.append(f"{len(data['buttons'])} buttons placed")
    if data["missing_textures"]:
        notes.append("textures that could not be read: " + ", ".join(data["missing_textures"]))
    if data["skipped"]:
        notes.append("skipped patterns not arranged in 3D: " + ", ".join(data["skipped"]))
    if data["flipped"]:
        notes.append(f"{len(data['flipped'])} patterns turned to face outwards")
    if sides.known(obj):
        notes.append(f"{len(sides.known(obj))} patterns show the wrong side of their cloth")
    if data["runs"]:
        magic_run.run(context, obj, "PREVIEW", found=(data["runs"], "MD", data["seam_note"]))
    return obj, notes


LOG_NAME = "Stitcher Import Log"


def write_log(project, problem):
    """Describe a file that would not import, without including its contents."""
    import datetime
    import io
    import zipfile

    from .. import md_link

    lines = [
        f"Stitcher import log, {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"Blender {bpy.app.version_string}",
        f"File: {os.path.basename(project)}", "", "Problem:", problem.strip(), "",
    ]
    try:
        raw = open(project, "rb").read()
        lines.append(f"Size: {len(raw):,} bytes, starts with {raw[:16]!r}")

        def listing(blob, indent):
            at = blob.find(b"PK\x03\x04")
            if at < 0:
                lines.append(f"{indent}(not a zip)")
                return
            if at:
                lines.append(f"{indent}(zip starts at byte {at})")
            with zipfile.ZipFile(io.BytesIO(blob[at:])) as z:
                for info in z.infolist()[:60]:
                    lines.append(f"{indent}{info.filename}  {info.file_size:,}")
                    if info.filename.lower().endswith(".zpac"):
                        listing(z.read(info), indent + "    ")

        listing(raw, "  ")
        pac = md_link._read_pac_bytes(project) or b""
        lines += ["", f"Garment data: {len(pac):,} bytes"]
        for tag in ("mapMesh2D", "uiVertexCount2D", "uiTriangleCount", "baRest", "baTri",
                    "baPosition3D", "mapFabricShape2D", "mapSeamLine0", "arrMeshPointIndex"):
            lines.append(f"  {tag}: {pac.count(tag.encode())}")
        lines.append(f"  readable patterns: {len(md_link.read_pac_meshes(project))}")
    except Exception as error:
        lines.append(f"Could not look inside the file: {error}")
    text = bpy.data.texts.get(LOG_NAME) or bpy.data.texts.new(LOG_NAME)
    text.clear()
    text.write("\n".join(lines) + "\n")
    return text


# ---------------------------------------------------------------------------
# Background jobs and the bar in the status bar
# ---------------------------------------------------------------------------


class ImportJob:
    """Reads one project in a thread. Blender stays usable meanwhile."""

    running = jobs.running  # shared with every other Stitcher job

    def __init__(self, project, **options):
        self.project = project
        self.label, self.share = "Opening file", 0.0
        self.cancelled = False
        self.data = self.error = None
        self.finished = False
        self.thread = threading.Thread(target=self._work, kwargs=options, daemon=True)
        ImportJob.running.append(self)
        self.thread.start()

    def _progress(self, label, share):
        if self.cancelled:
            raise Cancelled
        self.label, self.share = label, share

    def _work(self, **options):
        try:
            self.data = prepare_garment(self.project, progress=self._progress, **options)
        except Cancelled:
            pass
        except Exception:
            self.error = traceback.format_exc()
        self.finished = True

    def close(self):
        self.cancelled = True
        if self in ImportJob.running:
            ImportJob.running.remove(self)

    @property
    def text(self):
        return f"{os.path.basename(self.project)}: {self.label}"


class STITCHER_OT_cancel_import(bpy.types.Operator):
    """Stop this job"""

    bl_idname = "stitcher.cancel_import"
    bl_label = "Cancel"
    bl_options = {"INTERNAL"}

    index: IntProperty()

    def execute(self, context):
        if 0 <= self.index < len(jobs.running):
            jobs.running[self.index].cancelled = True
        return {"FINISHED"}


def draw_jobs(self, _context):
    """Used by the status bar and by the Stitcher panel."""
    for i, job in enumerate(jobs.running):
        row = self.layout.row(align=True)
        bar = row.row(align=True)
        bar.ui_units_x = 16
        endless = job.share >= 1  # nothing to count down to
        bar.progress(factor=job.share, text=job.text if endless else f"{job.text} {job.share:.0%}", type="BAR")
        row.operator("stitcher.cancel_import", text="", icon="X").index = i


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
        "automatically, and its exact seams are read"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        # Always allow — FileHandler needs this to return True for drag-and-drop.
        # ImportHelper's default poll can silently reject with no active object.
        return True

    # SKIP_SAVE: without it Blender fills in the last file imported, and
    # invoke() below would import that again instead of asking.
    filepath: StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})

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
        name="Turn All Faces Outwards",
        description="Make faces agree across every seam, instead of keeping the right and wrong side "
        "of the cloth as they are in MD. A lapel then shows its wrong side",
        default=False,
    )

    show_fabrics: BoolProperty(
        name="Show Fabrics",
        description="Switch solid 3D views to Material Preview, so the "
        "garment's colors and textures are visible",
        default=True,
    )

    # Set while running from the file browser or a drop; a redo or a script
    # call wants the result straight away.
    _interactive = False

    def invoke(self, context, event):
        self._interactive = True
        # A dropped file arrives with its path: no need to ask.
        if self.filepath and os.path.isfile(self.filepath):
            return self.execute(context)
        return super().invoke(context, event)

    def execute(self, context):
        interactive, self._interactive = self._interactive, False
        path = self.filepath
        low = path.lower()
        if not os.path.isfile(path):
            self.report({"ERROR"}, "Pick a .zprj, .zpac, .obj, or .fbx file")
            return {"CANCELLED"}
        if low.endswith(MESH_EXTS):
            return self.import_export(context, path, _sibling(path, PROJECT_EXTS))
        if not low.endswith(PROJECT_EXTS):
            self.report({"ERROR"}, "Pick a .zprj, .zpac, .obj, or .fbx file")
            return {"CANCELLED"}

        options = {
            "unit_scale": self.unit_scale,
            "include_unarranged": self.include_unarranged,
            "fix_normals": self.fix_normals,
        }
        if interactive and not bpy.app.background and context.window is not None:
            self.job = ImportJob(path, **options)
            self.timer = context.window_manager.event_timer_add(0.1, window=context.window)
            context.window_manager.modal_handler_add(self)
            drawing.refresh_status()
            return {"RUNNING_MODAL"}

        try:
            data, error = prepare_garment(path, **options), None
        except Exception:
            data, error = None, traceback.format_exc()
        return self.finish(context, path, data, error)

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        job = self.job
        drawing.refresh_status()
        if job.cancelled:
            self.stop(context)
            self.report({"INFO"}, f"Cancelled importing {os.path.basename(job.project)}")
            return {"CANCELLED"}
        if not job.finished:
            return {"PASS_THROUGH"}
        if job.label != "Building garment":
            job.label, job.share = "Building garment", 0.9
            return {"PASS_THROUGH"}  # let the bar show it first
        self.stop(context)
        return self.finish(context, job.project, job.data, job.error)

    def stop(self, context):
        self.job.close()
        context.window_manager.event_timer_remove(self.timer)
        drawing.refresh_status()

    def cancel(self, context):
        self.stop(context)

    def finish(self, context, project, data, error):
        """Main thread: add the prepared garment to the scene."""
        name = os.path.basename(project)
        if data is None:
            if error:
                print(error)
            mesh = _sibling(project, MESH_EXTS)
            same_name = mesh and os.path.splitext(mesh)[0].lower() == os.path.splitext(project)[0].lower()
            if same_name:
                return self.import_export(context, mesh, project)
            write_log(project, error or "No garment mesh was found in the file.")
            reason = error.strip().splitlines()[-1] if error else "no garment mesh found in it"
            self.report(
                {"ERROR"},
                f"Could not import {name}: {reason}. Details are in the Text Editor, "
                f"under \"{LOG_NAME}\"",
            )
            return {"CANCELLED"}

        obj, extras = add_garment(context, project, data)
        if self.show_fabrics and obj.data.materials:
            fabrics.show(context)
        level = {"INFO"} if data["runs"] else {"WARNING"}
        note = data["seam_note"] or "there is no sewing in it. Auto Sew may find some"
        self.report(level, ". ".join([f"Imported {name}: {note}", *extras]))
        return {"FINISHED"}

    def import_export(self, context, mesh, project):
        """Import an OBJ or FBX exported from MD, with its project if found."""
        from .. import md_link
        from . import magic_run

        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        before = set(context.scene.objects)
        try:
            if mesh.lower().endswith(".obj"):
                bpy.ops.wm.obj_import(filepath=mesh)
            else:
                bpy.ops.import_scene.fbx(filepath=mesh)
        except Exception as error:
            self.report({"ERROR"}, f"Import failed: {error}")
            return {"CANCELLED"}
        meshes = [o for o in context.scene.objects if o not in before and o.type == "MESH"]
        if not meshes:
            self.report({"WARNING"}, f"{os.path.basename(mesh)} has no mesh in it")
            return {"FINISHED"}
        make_current(context, meshes)
        try:
            seams = len(md_link.parse_seam_pairs(project)) if project else 0
        except Exception:
            seams = 0
        if not seams:
            self.report({"WARNING"}, f"Imported {os.path.basename(mesh)}, with no MD project next to it. Try Auto Sew")
            return {"FINISHED"}
        for o in meshes:
            o.stitcher_md_project = project
        _stats, _count, _source, note = magic_run.run(context, meshes[0], "PREVIEW")
        self.report({"INFO"}, f"Imported {os.path.basename(mesh)} with {os.path.basename(project)}. {note}")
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


classes = (STITCHER_OT_import_md, STITCHER_OT_cancel_import)


def register():
    safe_register_classes(classes)
    # FileHandler only on Blender 4.1+; STITCHER_FH_md_project is None on 4.0.
    if STITCHER_FH_md_project is not None:
        try:
            bpy.utils.register_class(STITCHER_FH_md_project)
        except Exception:
            pass
    bpy.types.TOPBAR_MT_file_import.append(_menu_func)
    bpy.types.STATUSBAR_HT_header.append(draw_jobs)


def unregister():
    for job in list(ImportJob.running):
        job.close()
    try:
        bpy.types.STATUSBAR_HT_header.remove(draw_jobs)
    except Exception:
        pass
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
