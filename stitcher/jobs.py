"""Long work without freezing Blender.

A job is a generator. It does its Blender work between yields, and yields what
should happen meanwhile:

    result = yield Work("Reading", 0.0, 0.4, function)   # runs in a thread
    yield Bake("NORMAL", "Baking normals", 0.6)           # a Cycles bake
    yield Note("Building", 0.5)                            # just show progress

``function`` gets a ``progress(share)`` callback and must not touch ``bpy``.
From a script or without a window, ``start`` simply runs it all in order.
"""

import os
import threading
import time
import traceback

import bpy

from .reg import safe_register_classes, safe_unregister_classes

running = []  # everything with .text, .share and .cancelled; drawn in the status bar


class Cancelled(Exception):
    pass


class Work:
    def __init__(self, label, low, high, function):
        self.label, self.low, self.high, self.function = label, low, high, function


class Bake:
    def __init__(self, kind, label, share):
        self.kind, self.label, self.share = kind, label, share


class Note:
    def __init__(self, label, share):
        self.label, self.share = label, share


def run_now(steps):
    """Run a job from start to end, blocking. Returns what the job returns."""
    result = None
    while True:
        try:
            step = steps.send(result)
        except StopIteration as end:
            return end.value
        result = None
        if isinstance(step, Work):
            result = step.function(lambda share: None)
        elif isinstance(step, Bake):
            began = time.time()
            bpy.ops.object.bake(type=step.kind)
            if os.environ.get("STITCHER_PROFILE"):
                print(f"   {step.label} {time.time() - began:.1f}s")


class _Threaded:
    def __init__(self, job, step):
        self.result = self.error = None
        self.done = False

        def progress(share):
            if job.cancelled:
                raise Cancelled
            job.share = step.low + (step.high - step.low) * min(max(share, 0.0), 1.0)

        def work():
            try:
                self.result = step.function(progress)
            except BaseException as error:
                self.error = error
            self.done = True

        threading.Thread(target=work, daemon=True).start()


class _Job:
    def __init__(self, title, steps):
        self.title, self.steps = title, steps
        self.label, self.share, self.cancelled = "Starting", 0.0, False

    @property
    def text(self):
        return f"{self.title}: {self.label}"


_waiting = []


def start(context, title, steps, report):
    """Run a job, in the background when there is a window to show it in."""
    if bpy.app.background or context.window is None:
        try:
            message = run_now(steps)
        except Exception as error:
            traceback.print_exc()
            report({"ERROR"}, f"{title} stopped: {error}")
            return {"CANCELLED"}
        if message:
            report(*message)
        return {"FINISHED"}
    _waiting.append(_Job(title, steps))
    bpy.ops.stitcher.run_job("INVOKE_DEFAULT")
    return {"FINISHED"}


def _redraw():
    from . import drawing

    drawing.refresh_status()


class STITCHER_OT_run_job(bpy.types.Operator):
    """Works through a Stitcher job while Blender stays usable"""

    bl_idname = "stitcher.run_job"
    bl_label = "Stitcher Job"
    bl_options = {"INTERNAL", "UNDO"}

    def invoke(self, context, _event):
        if not _waiting:
            return {"CANCELLED"}
        self.job = _waiting.pop(0)
        self.thread = None
        self.result = None
        running.append(self.job)
        self.timer = context.window_manager.event_timer_add(0.05, window=context.window)
        context.window_manager.modal_handler_add(self)
        _redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        _redraw()
        if self.thread is not None:
            if not self.thread.done:
                return {"PASS_THROUGH"}
            thread, self.thread = self.thread, None
            if thread.error is not None:
                return self.end(context, thread.error)
            self.result = thread.result
        if bpy.app.is_job_running("OBJECT_BAKE"):
            return {"PASS_THROUGH"}
        if self.job.cancelled:
            return self.end(context, Cancelled())
        try:
            step = self.job.steps.send(self.result)
        except StopIteration as done:
            return self.end(context, None, done.value)
        except Exception as error:
            return self.end(context, error)
        self.result = None
        self.job.label = step.label
        self.job.share = step.low if isinstance(step, Work) else step.share
        if isinstance(step, Work):
            self.thread = _Threaded(self.job, step)
        elif isinstance(step, Bake):
            try:
                bpy.ops.object.bake("INVOKE_DEFAULT", type=step.kind)
            except RuntimeError:
                try:
                    bpy.ops.object.bake(type=step.kind)
                except RuntimeError as error:
                    return self.end(context, error)
        _redraw()
        return {"PASS_THROUGH"}

    def end(self, context, error, message=None):
        try:
            # Lets the job put back what it changed
            self.job.steps.throw(Cancelled()) if error is not None else self.job.steps.close()
        except (Cancelled, StopIteration, RuntimeError, ReferenceError):
            pass
        except Exception:
            traceback.print_exc()
        self.leave(context)
        if isinstance(error, Cancelled):
            self.report({"INFO"}, f"{self.job.title} cancelled")
            return {"FINISHED"}
        if error is not None:
            traceback.print_exception(type(error), error, error.__traceback__)
            if isinstance(error, ReferenceError):
                error = "something it was working on was deleted or undone"
            self.report({"ERROR"}, f"{self.job.title} stopped: {error}")
            return {"FINISHED"}
        if message:
            self.report(*message)
        return {"FINISHED"}

    def leave(self, context):
        if self.job in running:
            running.remove(self.job)
        context.window_manager.event_timer_remove(self.timer)
        _redraw()

    def cancel(self, context):
        self.job.cancelled = True
        self.leave(context)


classes = (STITCHER_OT_run_job,)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
