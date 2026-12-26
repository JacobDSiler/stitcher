# Stitcher

Blender add-on that brings Marvelous Designer style sewing to Blender.
It is being rebuilt after the original source was lost, so expect gaps.

**Works now:** importing `.zprj` and `.zpac` garments, Magic Sew, Sew Segments,
Free Sewing, Group Sew, Edit Sewing, and quad retopo from UV islands.

## Working on it

GitHub is the source of truth. Every push is tested in Blender 4.0, 4.5 and 5.3,
and an installable `stitcher.zip` is attached to each run under Actions.

On Windows:

1. `update-from-github.cmd` brings this folder up to date. It never overwrites local edits.
2. `link-to-blender.cmd` makes Blender load Stitcher from this folder. Run it once per Blender version.
3. After an update, restart Blender, or press F3 and run "Reload Scripts".

To run the tests:

    blender -b --factory-startup --python-exit-code 1 --python tests/run_tests.py

`HANDOVER.md` describes the original design and the MD file format.

## Licence

GPL-2.0-or-later, as Blender requires for add-ons.
