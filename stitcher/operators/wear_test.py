"""Simulate Poses: see what the garment does on a moving body, and plan the retopo by it."""

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty

from .. import deform, drape, drawing, jobs
from ..cloth import poses
from ..reg import safe_register_classes, safe_unregister_classes
from .add_mannequin import skeleton_of
from .deform_density import write_need
from .simulate import STITCHER_OT_simulate, Session, Stop


def source_of(obj):
    """The garment itself, also when its retopo is selected."""
    return bpy.data.objects.get(obj.get("stitcher_source", "")) or obj


class _Shown:
    """The avatar on screen, moved along while the test runs. Left alone when it is
    more than one plain mesh."""

    def __init__(self, scene, count):
        obj = scene.stitcher_body
        plain = (obj is not None and obj.data.shape_keys is None and not obj.modifiers
                 and len(obj.data.vertices) == count)
        self.obj = obj if plain else None
        if plain:
            self.before = np.empty(count * 3, np.float32)
            obj.data.vertices.foreach_get("co", self.before)

    def show(self, points):
        if self.obj is not None:
            drape.put_back(self.obj, points)

    def restore(self):
        if self.obj is not None:
            self.obj.data.vertices.foreach_set("co", self.before)
            self.obj.data.update()


class STITCHER_OT_simulate_poses(bpy.types.Operator):
    """Move the avatar through everyday poses with the garment simulated on it, and put more quads
where the cloth really bends, stretches and bunches. The garment is put back afterwards"""

    bl_idname = "stitcher.simulate_poses"
    bl_label = "Simulate Poses"
    bl_options = {"REGISTER"}

    distance: FloatProperty(
        name="Particle Distance (mm)", default=25, min=10, max=60, options={"SKIP_SAVE"},
        description="Smaller follows finer folds and takes longer")
    sensitivity: FloatProperty(
        name="Sensitivity", default=0.5, min=0.05, max=1.0,
        description="Higher counts more of the garment as moving a lot")
    combine: EnumProperty(
        name="With existing", default="REPLACE", options={"SKIP_SAVE"},
        items=[("MAX", "Combine", "Keep painted or automatic density where that is higher"),
               ("REPLACE", "Replace", "Overwrite the Density group")])

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (context.mode == "OBJECT" and obj is not None and obj.type == "MESH" and drape.BODY not in obj
                and STITCHER_OT_simulate.active is None and not drape.running)

    def execute(self, context):
        garment = source_of(context.active_object)
        if drape.body_parts(context.scene) is None:
            self.report({"ERROR"}, "Poses need a body to move. Under Simulation, press Woman or Man to add a mannequin")
            return {"CANCELLED"}
        if context.active_object is not garment:
            context.view_layer.objects.active = garment
        settings = context.scene.stitcher_sim
        kept, settings["distance"] = settings.distance, self.distance
        try:
            session = Session(context, garment)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            settings.distance = kept
        return jobs.start(context, "Simulate Poses", self._steps(session, self.sensitivity, self.combine), self.report)

    @staticmethod
    def _steps(session, sensitivity, combine):
        scene, name = session.scene, session.name
        drape.running.add(name)
        shown = _Shown(scene, len(session.body[0]))
        body = scene.stitcher_body
        joints = skeleton_of(body)
        if joints is not None:
            m = np.array(body.matrix_world)
            joints.head, joints.tail = (v @ m[:3, :3].T + m[:3, 3] for v in (joints.head, joints.tail))
        bpy.ops.ed.undo_push(message="Before Simulate Poses")
        try:
            def prepare(progress):
                session.prepare(progress)
                bodies = session.cloth.bodies

                def cloth():
                    out = session.light.cloth(True)
                    out.bodies = list(bodies)
                    out.gravity, out.layers, out.substeps, _grip = session.options
                    return out

                skeleton = joints or deform.fit_humanoid_body(session.body[0])
                return poses.WearTest(session.light, skeleton, *session.body, cloth)

            test = yield jobs.Work("getting ready", 0.0, 0.05, prepare)
            if not test.poses:
                return {"WARNING"}, "None of the poses moves this garment, so there is nothing to plan"
            count = len(test.poses)
            for k, pose in enumerate(test.poses):
                low, size = 0.05 + 0.9 * k / count, 0.9 / count
                frames, more = poses.MOVE + poses.SETTLE[0], True
                while more:
                    at = (min(test.at, frames - 1) if k == getattr(test, "number", -1) else 0) / frames

                    def frame(_progress, k=k, pose=pose):
                        if getattr(test, "number", -1) != k:
                            test.number = k
                            test.begin(pose)
                        going = test.step()
                        if not going:
                            test.finish()
                        points = session.light.dress(test.cloth.particles())
                        points = np.where(np.isfinite(points), points, session.before)
                        return going, points

                    more, points = yield jobs.Work(
                        f"{pose['name']} ({k + 1} of {count})", low + size * at, low + size * (at + 1 / frames), frame)
                    session.show(points)
                    shown.show(test.body)

            def map_back(_progress):
                light, mesh = session.light, session.mesh
                each = (test.result()[light.on] * light.share).sum(1)
                has = light.carried
                total = np.bincount(mesh.vertex[has], each[has], len(session.before))
                return total / np.maximum(np.bincount(mesh.vertex[has], minlength=len(session.before)), 1)

            need = yield jobs.Work("planning the retopo", 0.95, 1.0, map_back)
            flagged = write_need(session.object(), need, sensitivity=sensitivity, combine=combine)
            share = 100 * float((flagged > 0.5).mean())
            return {"INFO"}, (f"{count} poses simulated: {share:.0f}% of the garment needs more quads. "
                              "Retopo now follows that; Paint Density shows and changes it")
        finally:
            drape.running.discard(name)
            try:
                session.show(session.before)
                shown.restore()
            except (Stop, ReferenceError):
                pass
            drawing.tag_dirty()


classes = (STITCHER_OT_simulate_poses,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
