"""The avatar inside an MD project (.zprj): the body a garment was made on.

The project holds an ``.avt``: some preview pictures, then a zip whose ``.dan``
is the same kind of tree as a garment's ``.pac``. Does not use ``bpy``: this
runs in a background thread.
"""

import io
import zipfile
from dataclasses import dataclass

import numpy as np

from . import pac


@dataclass
class Part:
    name: str
    verts: np.ndarray  # as posed, mm, Y up
    tris: np.ndarray
    solid: bool        # cloth collides with it
    friction: float


def _archive(data):
    """The zip in an .avt, past the pictures in front of it."""
    at = data.find(b"PK\x03\x04")
    while at >= 0:
        try:
            return zipfile.ZipFile(io.BytesIO(data[at:]))
        except zipfile.BadZipFile:
            at = data.find(b"PK\x03\x04", at + 4)
    raise ValueError("no archive in the avatar")


def parts(data):
    """The meshes of an .avt file."""
    archive = _archive(data)
    out = []
    for name in archive.namelist():
        if not name.lower().endswith(".dan"):
            continue
        root = pac.Map(archive.read(name), 0)
        for skin in root.get("listSkinController") or ():
            mesh = skin.get("mapMesh")
            if mesh is None or "baPosition" not in mesh:
                continue
            at, size = mesh.raw("baPosition")
            verts = np.frombuffer(mesh.data, "<f4", size // 4, at).reshape(-1, 3)
            at, size = mesh.raw("baIndex")
            tris = np.frombuffer(mesh.data, "<u4", size // 4, at).reshape(-1, 3).astype(np.int64)
            tris = tris[(tris < len(verts)).all(1)]
            if len(tris) and np.isfinite(verts).all():
                out.append(Part(
                    skin["mapElement"].text("qsName"), verts, tris, bool(mesh.get("bCollidable", True)),
                    float(mesh.get("fStaticFrictionCoefficient", 0.03)),
                ))
    return out


def read(path):
    """Every avatar mesh in a project; empty when it has none, as with .zpac files."""
    try:
        with zipfile.ZipFile(path) as project:
            names = [n for n in project.namelist() if n.lower().endswith(".avt")]
            return [part for name in names for part in parts(project.read(name))]
    except zipfile.BadZipFile:
        return []
