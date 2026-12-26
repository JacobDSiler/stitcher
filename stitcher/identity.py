"""Stable vertex identity.

Every vertex carries an integer in the ``stitcher_uid`` point attribute.
Indices change when a mesh is edited or welded; uids do not. 0 means "not
assigned yet". Uids are unique across all objects in the scene, so objects
can be joined without clashes, and a retired uid is never handed out again.
"""

import bpy
import numpy as np

UID_ATTR = "stitcher_uid"
_COUNTER = "stitcher_next_uid"


def _attribute(mesh, create=False):
    attr = mesh.attributes.get(UID_ATTR)
    if attr is not None and (attr.domain != "POINT" or attr.data_type != "INT"):
        mesh.attributes.remove(attr)
        attr = None
    if attr is None and create:
        attr = mesh.attributes.new(UID_ATTR, "INT", "POINT")
    return attr


def read_uids(obj):
    """Array of uids by vertex index, or None if the object has none.

    Not available while the object is in Edit Mode.
    """
    mesh = obj.data
    attr = _attribute(mesh)
    if attr is None or len(attr.data) != len(mesh.vertices):
        return None
    out = np.zeros(len(mesh.vertices), dtype=np.int32)
    attr.data.foreach_get("value", out)
    return out


def _highest_uid():
    top = 0
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.mode != "EDIT":
            uids = read_uids(obj)
            if uids is not None and len(uids):
                top = max(top, int(uids.max()))
    return top


def reserve(scene, count):
    """Reserve ``count`` new uids and return the first."""
    first = max(int(scene.get(_COUNTER, 1)), 1)
    scene[_COUNTER] = first + count
    return first


def ensure_uids(scene, objects):
    """Give every vertex a unique uid, leaving existing good ones alone."""
    scene[_COUNTER] = max(int(scene.get(_COUNTER, 1)), _highest_uid() + 1)
    # A duplicated garment starts with the original's uids and needs its own.
    names = {o.name for o in objects}
    others = [
        read_uids(bpy.data.objects[b.object_name])
        for b in scene.stitcher.object_boundaries
        if b.object_name not in names and b.object_name in bpy.data.objects
    ]
    seen = np.concatenate([np.zeros(0, dtype=np.int32), *(u for u in others if u is not None)])
    done = {bpy.data.objects[b.object_name].data.name
            for b in scene.stitcher.object_boundaries
            if b.object_name not in names and b.object_name in bpy.data.objects}
    for obj in objects:
        mesh = obj.data
        if mesh.name in done:
            continue  # linked duplicate: same mesh, same identity
        done.add(mesh.name)
        n = len(mesh.vertices)
        if n == 0:
            continue
        uids = read_uids(obj)
        if uids is None:
            uids = np.zeros(n, dtype=np.int32)
        first = np.zeros(n, dtype=bool)
        first[np.unique(uids, return_index=True)[1]] = True
        bad = (uids <= 0) | ~first | np.isin(uids, seen)
        count = int(bad.sum())
        if count:
            start = reserve(scene, count)
            uids[bad] = np.arange(start, start + count, dtype=np.int32)
            _attribute(mesh, create=True).data.foreach_set("value", uids)
            mesh.update()
        seen = np.concatenate([seen, uids])


def index_map(obj):
    """{uid: vertex index}"""
    uids = read_uids(obj)
    if uids is None:
        return {}
    return {int(u): i for i, u in enumerate(uids.tolist())}
