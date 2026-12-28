"""Add a mannequin for the garment to hang on, sized by a tape or to the garment."""

from dataclasses import asdict

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from mathutils import Matrix

from .. import drape, mannequin
from ..reg import safe_register_classes, safe_unregister_classes
from .simulate import MADE_FOR, STITCHER_OT_simulate

MANNEQUIN = "stitcher_mannequin"  # on the object: "WOMAN" or "MAN"
MEASURES = "stitcher_measures"  # on the object: what it was made from

# Name, label, least, most, what it says
_LENGTHS = (
    ("height", "Height", 0.8, 2.3, "From the floor to the top of the head"),
    ("bust", "Bust or Chest", 0.45, 1.8, "Around the fullest part"),
    ("waist", "Waist", 0.4, 1.8, "Around the narrowest part"),
    ("hip", "Hip", 0.45, 1.9, "Around the fullest part"),
    ("neck", "Neck", 0.2, 0.6, "Around the neck"),
    ("shoulders", "Shoulders", 0.2, 0.65, "From one shoulder point to the other"),
    ("arm", "Arm", 0.25, 0.85, "From the shoulder point to the wrist"),
    ("upper_arm", "Upper Arm", 0.14, 0.6, "Around the upper arm"),
    ("inseam", "Inside Leg", 0.3, 1.15, "From the crotch to the floor"),
    ("thigh", "Thigh", 0.25, 1.0, "Around the top of the leg"),
)
_ANGLES = (
    ("arm_angle", "Arms Out", 5, 95, "0 is hanging straight down, 90 is a T-pose"),
    ("arm_forward", "Arms Forward", -30, 45, "How far the arms point to the front"),
    ("elbow", "Elbows Bent", 0, 60, "How far the elbows are bent"),
    ("leg_angle", "Legs Apart", -5, 30, "How far each leg points outwards"),
    ("leg_forward", "Legs Forward", -20, 20, "How far the legs point to the front"),
)
_START = {"WOMAN": mannequin.WOMAN, "MAN": mannequin.MAN}


def _prop(name, label, low, high, text, angle):
    value = getattr(mannequin.WOMAN, name)
    if angle:
        return FloatProperty(name=label, description=text, default=np.radians(value), min=np.radians(low),
                             max=np.radians(high), subtype="ANGLE", options={"SKIP_SAVE"})
    return FloatProperty(name=label, description=text, default=value, min=low, max=high, step=1, precision=3,
                         subtype="DISTANCE", options={"SKIP_SAVE"})


def skeleton_of(obj):
    """The joints of a mannequin of ours, in its own space, or None for any other body."""
    if obj is None or MEASURES not in obj:
        return None
    kept = obj[MEASURES].to_dict()
    back, girth = kept.pop("back"), kept.pop("girth")
    return mannequin.skeleton(mannequin.Body(mannequin.Measures(**kept), girth), back)


def garment_of(context):
    """The garment to fit: the active object, if it is one."""
    obj = context.active_object
    if obj is None or obj.type != "MESH" or drape.BODY in obj or not len(obj.data.polygons):
        return None
    return obj if "md_layout_scale" in obj or obj.stitcher_md_project else None


class STITCHER_OT_add_mannequin(bpy.types.Operator):
    """Add a plain mannequin for the garment to hang on, posed and sized to fit the selected garment.
Pressing again replaces it. Its measurements can be changed in the panel at the bottom left"""

    bl_idname = "stitcher.add_mannequin"
    bl_label = "Add Mannequin"
    bl_options = {"REGISTER", "UNDO"}

    figure: EnumProperty(name="Figure", items=(("WOMAN", "Woman", ""), ("MAN", "Man", "")), options={"SKIP_SAVE"})
    fit: BoolProperty(
        name="Fit the Garment", default=True, options={"SKIP_SAVE"},
        description="Work out pose and measurements from the selected garment. Turn off to set them yourself")
    back: FloatProperty(options={"HIDDEN", "SKIP_SAVE"})  # how far back it stands, to suit the garment
    sized: EnumProperty(  # whose measurements the sliders show
        items=(("NONE", "", ""), ("WOMAN", "", ""), ("MAN", "", "")), options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and STITCHER_OT_simulate.active is None

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "figure")
        if garment_of(context):
            layout.prop(self, "fit")
        for rows in (_LENGTHS, _ANGLES):
            col = layout.column(align=True)
            col.enabled = not (self.fit and garment_of(context))
            for row in rows:
                col.prop(self, row[0])

    def read(self):
        values = {row[0]: getattr(self, row[0]) for row in _LENGTHS}
        values.update({row[0]: float(np.degrees(getattr(self, row[0]))) for row in _ANGLES})
        return mannequin.Measures(form=_START[self.figure].form, **values)

    def write(self, measures):
        for row in _LENGTHS:
            setattr(self, row[0], getattr(measures, row[0]))
        for row in _ANGLES:
            setattr(self, row[0], np.radians(getattr(measures, row[0])))
        self.sized = self.figure

    def execute(self, context):
        garment = garment_of(context)
        fitted = self.fit and garment is not None
        # MD garments stand on their own floor, wherever the object was moved to
        stand = garment.matrix_world.copy() if fitted and garment.stitcher_md_project else Matrix()
        cloth = drape.world_points(garment, stand.inverted()) if fitted else None
        if fitted:
            measures, self.back = mannequin.fit(cloth, _START[self.figure])
            self.write(measures)
        elif self.sized != self.figure:  # a new figure, except for what was asked for by name
            asked = {} if self.sized != "NONE" else {
                row[0]: getattr(self, row[0]) for row in _LENGTHS + _ANGLES if self.properties.is_property_set(row[0])}
            self.write(_START[self.figure])
            for name, value in asked.items():
                setattr(self, name, value)
        body = mannequin.make(self.read())
        points, quads = mannequin.surface(body)
        if fitted:
            points = mannequin.make_way(points, body, cloth - (0, self.back, 0))
        mesh = drape.body_mesh("Mannequin", points + (0, self.back, 0), quads)
        self._place(context, mesh, garment if fitted else None, stand)
        m = body.measures
        context.scene.stitcher_body[MEASURES] = {**asdict(m), "back": self.back, "girth": list(body.girth)}
        self.report({"INFO"}, f"Mannequin {m.height * 100:.0f} cm tall, {m.bust * 100:.0f} / {m.waist * 100:.0f} / "
                              f"{m.hip * 100:.0f} cm" + (", fitted to the garment" if fitted else ""))
        return {"FINISHED"}

    def _place(self, context, mesh, garment, stand):
        scene = context.scene
        obj = scene.stitcher_body
        if obj is None or MANNEQUIN not in obj:
            obj = next((o for o in scene.objects if MANNEQUIN in o), None)
        if obj is None:
            obj = bpy.data.objects.new("Mannequin", mesh)
            context.collection.objects.link(obj)
        else:
            old, obj.data = obj.data, mesh
            if not old.users:
                bpy.data.meshes.remove(old)
        obj.matrix_world = stand
        obj[drape.BODY], obj[MANNEQUIN] = True, self.figure
        obj[MADE_FOR] = garment.stitcher_md_project if garment is not None else ""
        if context.view_layer.objects.get(obj.name) is not None:
            obj.hide_set(False)
        scene.stitcher_body = obj
        if garment is None and context.active_object is None:
            context.view_layer.objects.active = obj


STITCHER_OT_add_mannequin.__annotations__.update(
    {row[0]: _prop(*row, False) for row in _LENGTHS} | {row[0]: _prop(*row, True) for row in _ANGLES})


def _menu(self, _context):
    for figure, name in (("WOMAN", "Mannequin, Woman"), ("MAN", "Mannequin, Man")):
        self.layout.operator("stitcher.add_mannequin", text=name, icon="OUTLINER_OB_ARMATURE").figure = figure


classes = (STITCHER_OT_add_mannequin,)


def register():
    safe_register_classes(classes)
    bpy.types.VIEW3D_MT_mesh_add.append(_menu)


def unregister():
    bpy.types.VIEW3D_MT_mesh_add.remove(_menu)
    safe_unregister_classes(classes)
