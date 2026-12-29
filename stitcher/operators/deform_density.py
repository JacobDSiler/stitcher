"""Deformation-aware density: plan the retopology around how the character moves.

The garment is skinned to an auto-fitted humanoid skeleton (fitted to the avatar the garment was
made on), a library of poses is applied, and the cloth strain / bending per triangle says where
the topology has to be dense (shoulders, armpits, elbows, hips, knees) and where it can stay coarse.
The result goes into the same 'Density' weight group that Retopo already reads, so the quad
structure follows the character's animation instead of only the garment's shape.
"""
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

from ..reg import safe_register_classes, safe_unregister_classes
from .. import deform as dfm

FRONTS = {"-Y": (0.0, -1.0, 0.0), "+Y": (0.0, 1.0, 0.0), "+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0)}


def is_garment(o):
    """Patterns, or the retopo of some: nothing for cloth to rest on."""
    return "stitcher_avatar" not in o and (
        "md_layout_scale" in o or "stitcher_source" in o or bool(o.stitcher_md_project))


def _world_mesh(ob, depsgraph, max_faces=0):
    """World-space vertices and triangles of an object, optionally decimated to ~max_faces."""
    tmp = None
    target = ob
    if max_faces and len(ob.data.polygons) > max_faces:
        tmp = ob.copy()
        tmp.data = ob.data.copy()
        bpy.context.scene.collection.objects.link(tmp)
        m = tmp.modifiers.new("_dd", "DECIMATE")
        m.ratio = max_faces / max(len(ob.data.polygons), 1)
        bpy.context.view_layer.update()
        target = tmp
    dg = bpy.context.evaluated_depsgraph_get()
    from . import add_finish

    # A garment without its finish, which is a mesh of its own
    ev = target if add_finish.modifier_of(target) is not None else target.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    V = np.empty(n * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    M = np.array(target.matrix_world)
    V = V @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    F = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", F)
    F = F.reshape(-1, 3)
    ev.to_mesh_clear()
    if tmp is not None:
        mesh = tmp.data
        bpy.data.objects.remove(tmp)
        bpy.data.meshes.remove(mesh)
    return V, F


def body_vertices(body):
    """Vertices of the avatar: the picked mesh plus its siblings (boots, hands...) under one parent."""
    obs = [body]
    if body.parent is not None:
        obs += [o for o in body.parent.children_recursive
                if o.type == "MESH" and o is not body and "stitcher_source" not in o
                and "md_layout" not in o.data.attributes]
    out = []
    for o in obs:
        V, _F = _world_mesh(o, None)
        out.append(V)
    return np.vstack(out)


def compute_deform_need(src, body, front=(0.0, -1.0, 0.0), proxy_faces=40000, log=None):
    """Per-vertex 0..1 deformation need of `src` (garment source mesh) given the avatar `body`.
    Returns (need, info)."""
    B = body_vertices(body)
    V, F = _world_mesh(src, None, proxy_faces)
    Rc = dfm.to_canonical(front)
    Bc = B @ Rc.T
    Gc = V @ Rc.T
    skel = dfm.fit_humanoid_body(Bc, Gc)
    res = dfm.analyse(V, F, front=front, fit=lambda Vc: skel, log=log)
    need_f = res["need"]
    # faces -> proxy vertices
    nv = len(V)
    s = np.zeros(nv)
    c = np.zeros(nv)
    for k in range(3):
        s += np.bincount(F[:, k], need_f, nv)
        c += np.bincount(F[:, k], minlength=nv)
    need_v = s / np.maximum(c, 1)
    # proxy vertices -> source vertices (nearest)
    from mathutils import kdtree
    kd = kdtree.KDTree(nv)
    for i in range(nv):
        kd.insert(V[i], i)
    kd.balance()
    me = src.data
    n = len(me.vertices)
    P = np.empty(n * 3)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    M = np.array(src.matrix_world)
    Pw = P @ M[:3, :3].T + M[:3, 3]
    out = np.empty(n)
    for i in range(n):
        out[i] = need_v[kd.find(Pw[i])[1]]
    info = dict(height=float(skel.scale), bridge=int(res["bridge"].sum()), poses=res["poses"],
                seconds=res["seconds_weights"] + res["seconds_strain"])
    return out, info


def _smooth(me, w, iters):
    n = len(me.vertices)
    ne = len(me.edges)
    E = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    a, b = E[:, 0], E[:, 1]
    deg = np.maximum(np.bincount(a, minlength=n) + np.bincount(b, minlength=n), 1)
    for _ in range(iters):
        w = 0.5 * w + 0.5 * (np.bincount(a, w[b], n) + np.bincount(b, w[a], n)) / deg
    return w


def _weld_average(me, w):
    wa = me.attributes.get("md_weld")
    if wa is None:
        return w
    wid = np.empty(len(w), np.int32)
    wa.data.foreach_get("value", wid)
    _, inv = np.unique(wid, return_inverse=True)
    mean = np.bincount(inv, w) / np.maximum(np.bincount(inv), 1)
    return mean[inv]


def _read_group(src, name):
    vg = src.vertex_groups.get(name)
    w = np.zeros(len(src.data.vertices))
    if vg is None:
        return w
    for v in src.data.vertices:
        for g in v.groups:
            if g.group == vg.index:
                w[v.index] = g.weight
    return w


def write_need(src, need, blend=8, sensitivity=0.5, weight=1.0, combine="MAX"):
    """Turn a deformation map into the Density group that Retopo reads. Returns the 0..1 map."""
    from .retopo_native import write_density_group

    me = src.data
    need = _smooth(me, need, blend)
    lo, hi = np.percentile(need, 40), np.percentile(need, 98)
    thr = 1.0 - sensitivity
    nrm = np.clip((need - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    nrm = np.clip((nrm - 0.5 * thr) / max(1.0 - 0.5 * thr, 1e-6), 0.0, 1.0)
    nrm = _weld_average(me, nrm) * weight
    # keep the raw map on the mesh so it can be inspected (Spreadsheet / attribute view)
    att = me.attributes.get("deform_need")
    if att is None:
        att = me.attributes.new("deform_need", "FLOAT", "POINT")
    att.data.foreach_set("value", nrm.astype(np.float32))
    write_density_group(src, np.maximum(nrm, _read_group(src, "Density")) if combine == "MAX" else nrm)
    return nrm


class STITCHER_OT_retopo_deform_density(bpy.types.Operator):
    """A quick estimate of Simulate Poses, without simulating: bend the garment with the avatar as if it
were skin, and put more quads where that bends and stretches it"""

    bl_idname = "stitcher.retopo_deform_density"
    bl_label = "Deformation Density"
    bl_options = {"REGISTER", "UNDO"}

    weight: FloatProperty(
        name="Strength", default=1.0, min=0.0, max=1.0,
        description="How strongly the deformation map drives the Density weights")
    sensitivity: FloatProperty(
        name="Sensitivity", default=0.5, min=0.05, max=1.0,
        description="Higher = more of the garment counts as high-deformation")
    blend: IntProperty(
        name="Blend", default=8, min=0, max=60,
        description="Smooth the map over the mesh (removes noise from the pose test)")
    combine: EnumProperty(
        name="With existing", default="MAX",
        items=[("MAX", "Combine (max)", "Keep painted / Auto Density weights and add the deformation need"),
               ("REPLACE", "Replace", "Overwrite the Density group")])
    front: EnumProperty(
        name="Character faces", default="-Y",
        items=[(k, k, "") for k in FRONTS])
    proxy_faces: IntProperty(
        name="Test mesh faces", default=40000, min=5000, max=150000,
        description="The pose test runs on a decimated copy of the garment (faster)")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (ob is not None and ob.type == "MESH"
                and getattr(context.scene, "stitcher_body", None) is not None)

    def execute(self, context):
        ob = context.active_object
        src = bpy.data.objects.get(ob.get("stitcher_source", "")) or ob
        body = context.scene.stitcher_body
        if src.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if body is src:
            self.report({"ERROR"}, "Pick the avatar (body) mesh, not the garment")
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            need, info = compute_deform_need(src, body, FRONTS[self.front], self.proxy_faces)
        finally:
            wm.progress_end()
        nrm = write_need(src, need, self.blend, self.sensitivity, self.weight, self.combine)
        self.report({"INFO"}, f"Deformation Density: {int((nrm > 0.5).sum())} of {len(nrm)} vertices flagged "
                    f"({info['poses']} poses, avatar height {info['height']:.2f}) — run Retopo")
        return {"FINISHED"}


classes = (STITCHER_OT_retopo_deform_density,)


def register():
    safe_register_classes(classes)
    bpy.types.Scene.stitcher_body = bpy.props.PointerProperty(
        name="Avatar", type=bpy.types.Object,
        description="The body / avatar the garments were made on (any humanoid mesh, T- or A-pose)",
        poll=lambda self, o: o.type == "MESH" and not is_garment(o))


def unregister():
    try:
        del bpy.types.Scene.stitcher_body
    except Exception:
        pass
    safe_unregister_classes(classes)
