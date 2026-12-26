"""MD fabrics as Blender materials.

A garment gets a second UV map, "Fabric", measured in metres along the cloth,
so every texture repeats at its real size. The fabric's physical values are
kept on the material as ``md_physics``.
"""

import hashlib
import json
import math
import os
import tempfile

import bpy

UV_NAME = "Fabric"


def _linear(value):
    value = min(max(value, 0.0), 1.0)
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _image(texture, files):
    """The texture as a packed image, shared by everything that uses it."""
    data = files.get(texture.file.lower())
    if data is None:
        return None
    digest = hashlib.sha1(data).hexdigest()
    for image in bpy.data.images:
        if image.get("stitcher_sha1") == digest:
            return image
    stem, extension = os.path.splitext(texture.file)
    if extension.lower() == ".jfif":
        extension = ".jpg"
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "texture" + extension)
        with open(path, "wb") as out:
            out.write(data)
        try:
            image = bpy.data.images.load(path)
        except RuntimeError:
            return None
        image.pack(data=data, data_len=len(data))
        if not image.has_data and image.size[0] == 0:
            bpy.data.images.remove(image)
            return None
    image.name = stem
    image["stitcher_sha1"] = digest
    return image


def set_see_through(material):
    """Let the material's alpha show, in every supported Blender version."""
    if hasattr(material, "surface_render_method"):  # 4.2 and newer
        material.surface_render_method = "DITHERED"
    else:
        material.blend_method = "HASHED"
        material.shadow_method = "HASHED"


def make_material(fabric, files):
    """Returns (material, names of textures that could not be read)."""
    material = bpy.data.materials.new(fabric.name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    r, g, b, alpha = (*map(_linear, fabric.color[:3]), fabric.color[3])
    shader.inputs["Base Color"].default_value = (r, g, b, 1.0)
    shader.inputs["Metallic"].default_value = fabric.metallic
    shader.inputs["Roughness"].default_value = fabric.roughness
    shader.inputs["Alpha"].default_value = alpha
    material.diffuse_color = (r, g, b, alpha)
    material.roughness = fabric.roughness  # Solid view: metal there looks like chrome

    missing, placed, uv = [], {}, None
    see_through = alpha < 0.999
    for row, texture in enumerate(fabric.textures):
        if texture.kind == "height" and any(t.kind == "normal" for t in fabric.textures):
            continue  # the normal map already shows the same weave
        image = _image(texture, files)
        if image is None:
            missing.append(texture.file)
            continue
        if uv is None:
            uv = nodes.new("ShaderNodeUVMap")
            uv.uv_map, uv.location = UV_NAME, (-1100, 0)
        place = (texture.size, texture.angle, texture.offset)
        if place not in placed:
            mapping = placed[place] = nodes.new("ShaderNodeMapping")
            mapping.vector_type = "TEXTURE"
            mapping.location = (-900, -400 * (len(placed) - 1))
            mapping.inputs["Location"].default_value = (texture.offset[0] / 1000, texture.offset[1] / 1000, 0)
            mapping.inputs["Rotation"].default_value = (0, 0, math.radians(texture.angle))
            mapping.inputs["Scale"].default_value = (texture.size[0] / 1000, texture.size[1] / 1000, 1)
            links.new(uv.outputs["UV"], mapping.inputs["Vector"])
        node = nodes.new("ShaderNodeTexImage")
        node.image, node.location, node.label = image, (-680, 300 - 280 * row), texture.kind.title()
        links.new(placed[place].outputs["Vector"], node.inputs["Vector"])
        color = node.outputs["Color"]
        if texture.kind != "color":
            image.colorspace_settings.name = "Non-Color"

        if texture.kind == "color":
            if min(fabric.color[:3]) < 0.999:  # MD tints the texture
                mix = nodes.new("ShaderNodeMix")
                mix.data_type, mix.blend_type, mix.location = "RGBA", "MULTIPLY", (-320, 300)
                mix.inputs[0].default_value = 1.0
                mix.inputs[7].default_value = (r, g, b, 1.0)
                links.new(color, mix.inputs[6])
                color = mix.outputs[2]
            links.new(color, shader.inputs["Base Color"])
            if image.depth in (32, 64, 128) and not any(t.kind == "opacity" for t in fabric.textures):
                fade = nodes.new("ShaderNodeMath")
                fade.operation, fade.location = "MULTIPLY", (-320, 0)
                fade.inputs[1].default_value = alpha
                links.new(node.outputs["Alpha"], fade.inputs[0])
                links.new(fade.outputs[0], shader.inputs["Alpha"])
                see_through = True
        elif texture.kind == "normal":
            bump = nodes.new("ShaderNodeNormalMap")
            bump.uv_map, bump.location = UV_NAME, (-320, 300 - 280 * row)
            bump.inputs["Strength"].default_value = fabric.normal_strength
            links.new(color, bump.inputs["Color"])
            links.new(bump.outputs["Normal"], shader.inputs["Normal"])
        elif texture.kind == "height":
            bump = nodes.new("ShaderNodeBump")
            bump.location = (-320, 300 - 280 * row)
            bump.inputs["Distance"].default_value = 0.0005
            links.new(color, bump.inputs["Height"])
            links.new(bump.outputs["Normal"], shader.inputs["Normal"])
        elif texture.kind == "opacity":
            fade = nodes.new("ShaderNodeMath")
            fade.operation, fade.location = "MULTIPLY", (-320, 300 - 280 * row)
            fade.inputs[1].default_value = alpha
            links.new(color, fade.inputs[0])
            links.new(fade.outputs[0], shader.inputs["Alpha"])
            see_through = True
        else:
            links.new(color, shader.inputs[texture.kind.title()])

    if see_through:
        set_see_through(material)
    # Text, because an ID property map loses its order and types when linked
    material["md_physics"] = json.dumps(fabric.physics)
    return material, missing


def add_materials(obj, data):
    """Give a new garment its fabrics. Returns names of unreadable textures."""
    slots, missing = {}, []
    for index in dict.fromkeys(data["face_fabric"].tolist()):
        if 0 <= index < len(data["fabrics"]):
            material, lost = make_material(data["fabrics"][index], data["files"])
            slots[index] = len(obj.data.materials)
            obj.data.materials.append(material)
            missing += lost
    if slots:
        import numpy as np

        table = np.zeros(max(slots) + 1, dtype=np.int32)
        for index, slot in slots.items():
            table[index] = slot
        faces = np.clip(data["face_fabric"], 0, max(slots))
        obj.data.polygons.foreach_set("material_index", table[faces])
    return missing


def show(context):
    """Switch plain solid 3D views to Material Preview, so fabrics show."""
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D" and area.spaces.active.shading.type in {"SOLID", "WIREFRAME"}:
                area.spaces.active.shading.type = "MATERIAL"
                # Dotted lines from every button to its garment
                area.spaces.active.overlay.show_relationship_lines = False
