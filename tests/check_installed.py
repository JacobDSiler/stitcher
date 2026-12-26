"""Check that the Stitcher Blender loaded came from the add-ons folder."""
import os
import sys

import addon_utils
import bpy

assert addon_utils.check("stitcher")[1], "Stitcher is not enabled"
import stitcher

print("Loaded from", os.path.dirname(stitcher.__file__), "in Blender", bpy.app.version_string)
assert "addons" in stitcher.__file__, stitcher.__file__
assert hasattr(bpy.types, "STITCHER_PT_main")
