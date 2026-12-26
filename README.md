# Stitcher

Blender add-on that brings Marvelous Designer style sewing to Blender.
It is being rebuilt after the original source was lost, so expect gaps.

**Works now:** importing `.zprj` and `.zpac` garments with their sewing and fabrics, Auto Sew, Segment Sewing,
Free Sewing, M:N sewing, Edit Sewing, and quad retopo from UV islands.

## Sewing by hand

The tools use Marvelous Designer's names and keys. The keys work while a sewing
tool is running, and while Stitcher is picked in the 3D View toolbar.

- **Edit Sewing (B):** click a sewing, then drag its ends, reverse it (Ctrl+B) or delete it.
- **Segment Sewing (N):** click two segments, near the ends where sewing should start.
- **Free Sewing (M):** click, move along the outline, click; then the same on the other
  piece. Seams can start and end anywhere. A blue point marks the matching length, and
  you can type an exact length in centimetres.
- Hold **Shift** on the second side to sew one piece to several. The M:N buttons sew
  several to several: press Enter between the two sides.

**Import Sewing** reads the exact seams from the MD project (importing a garment does
this for you). **Auto Sew** works without one, by pairing edges that touch. Nothing is
joined until you press **Sew Garment**, or **Sew All Garments**.

Fabrics come in as materials with their colors and textures at real size, on a second
UV map called "Fabric". Their physical values are kept on each material as `md_physics`.

Stitcher is not affiliated with or endorsed by CLO Virtual Fashion.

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
