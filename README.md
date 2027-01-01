# Stitcher

Blender add-on that brings Marvelous Designer style sewing to Blender.
New here? Open the guide: `stitcher/guide/index.html`, or the book button in the Stitcher tab.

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

## The 2D pattern window

"2D Pattern Window" in the Stitcher tab opens the flat patterns beside the 3D view, as in
Marvelous Designer. Patterns are at true size, with their prints, seams and notches.

- Click a pattern in either view to pick it in both. Shift adds more.
- Drag or press G to move a pattern, R to turn it (Ctrl: 15 degree steps), Home to see everything.
- B, N and M start Edit, Segment and Free Sewing. Start a seam in one view and finish it in the other.
- Arranging the sheet never changes the garment or its UVs. Ctrl+Z works as usual.

### Layers

Wearing a shirt under a coat? **Separate Layers** pushes the outer garments off the ones beneath, so nothing pokes
through. The button is at the top of the Stitcher tab and in the right-click menu as soon as there are two garments on
screen. It needs no selection, works out which garment is on top, sets the gap from the cloth's thickness, and takes
buttons and finished meshes along. Make Game-Ready does the same by itself.

## Right side and wrong side

Every pattern has a right side, as in MD, and Stitcher keeps MD's own sides on import. The wrong side is hatched in the
3D view and the 2D window; it is amber where a pattern shows nothing *but* its wrong side, which a game may not draw at
all. The Retopo & Finish panel lists those patterns, with a button that turns them over.

To turn a pattern over yourself, click it and right-click: **Flip Fabric Side (Normals)**. This works in the 3D view and
the 2D window, on the garment and on its retopo. The other pieces stay as they are: where a flipped pattern is sewn to
one that is not, the Finish keeps its thickness, and hems go to the wrong side of each.

A lapel or collar facing is *meant* to be sewn on turned over. That is why its right side shows when it folds back.

## Drawing your own patterns

**Draw Patterns** in the Stitcher tab opens the 2D window with the pen in hand. No MD file is needed.

- **Pen (H)**: click for a corner, drag for a curve, click the first point (or Enter) to close. Digits set the length
  and Tab the angle; Shift keeps to 15 degree steps, Ctrl to whole centimetres, Backspace takes the last point back.
- **F** before the first click: draw half a piece against a fold line. The other half mirrors as you draw, and stays linked.
- **Rectangle (S)** and **Ellipse (E)**: drag, or click and type the width, Tab, and the height.
- Started inside a pattern, any of them cuts a hole. **Dart (D)**: click an edge, then where the dart ends. It is sewn too.
- Move the mouse onto the body: the piece wraps around it, and a click puts it there. **Place on Body (A)** does the same
  for any piece. It centres itself, lines up with the piece on the other side and rises over the shoulders. R turns it,
  Tab changes between the body and one arm or leg, + and - move it off, Alt lets it go anywhere.
- **Ctrl D** duplicates a piece (a back from a front), **F2** sets its name and mesh size, **Delete** removes it.
- **Auto Sew** then joins the side seams, shoulders and sleeve seams that face each other. Curves such as armholes, and
  anything it leaves out, are sewn by hand with Segment Sewing.

- **Cut (K)**: click on one side of a piece, then beyond the other side. Clicks inside make corners, drags make curves,
  and one line can cut several pieces, those from MD too. Linked halves are cut along. The cut is sewn (**Sew Cuts**),
  and seams that run over it stay sewn on both new pieces.

Not there yet: inner lines for pockets and pleats, and drawing on the body itself.

## Changing the shape of a pattern

Press Z over the 2D window (Edit Pattern) or C (Curve).

- Drag a point or an edge; in Curve, drag an edge to bend it. Lengths show while you drag.
- Add a point with X and a click on an edge, or by double-clicking one; keep the button down to drag it on. It shows
  the lengths on both sides and catches the middle. Delete takes points away: the edge runs straight past them.
  What is sewn stays sewn, so a point where a sewing starts or ends stays too.
- Hold Shift for a straight move, type digits for an exact distance in cm, Shift-click for several points.
- "Matching Pieces" changes mirrored and identical pieces along with it, such as the other sleeve or a lining.
- "3D Follows 2D" re-drapes the garment by itself. While Simulate runs, it follows as you drag.
- Sewing, internal seams such as pockets, and the scale of the print are kept.

### Unfold and Symmetrize

Right-click in the 2D window.

- **Unfold at This Edge** mirrors a pattern over a straight edge, so half a front becomes a whole one, sewing included.
- **Symmetrize** gives a piece worn across the middle two equal halves (the half you click stays), or makes the piece on
  the other side of the body like this one. If there is none, it makes one and sews it on.
- Mirrored cloth stays linked: points, edges, curves and added points change on both sides. A dashed line shows the
  mirror. **Remove Mirror Link** ends it.
- What cannot be mirrored is refused with the reason, and nothing is changed.

Taking away a big corner gives the pattern a new mesh, unless it is being simulated at that moment.

## Simulation

Press Simulate in the Stitcher tab. The garment drapes live with the fabric values from MD, on the
avatar saved in the .zprj (loaded hidden; the eye button shows it) or on any mesh picked under Avatar.

- No avatar in the file? Woman or Man adds a plain mannequin, posed and sized to fit the garment (also under
  Add > Mesh). Its measurements are in the panel at the bottom left; it can be exported to MD as OBJ or FBX.
- Drag the cloth with the mouse. Space keeps the result, Esc puts the garment back.
- A garment from MD starts settled, so nothing moves until you pull it, reshape it or change its fabric.
  Move or swap the avatar, or change gravity, and the whole garment finds its own way again.
- Linings, facings and straps stay on the piece they are sewn to, and layers keep their order.
- Simulate Poses (under Retopo & Finish) moves the avatar through fourteen poses with the garment simulated on it.
  Where the cloth bends, stretches and bunches most, Retopo then puts more quads. Quick Estimate only guesses.
  An avatar with its own rig and animation plays that instead, over the scene's frame range; Motion chooses
  between the animation, the fourteen poses and both. The garment has to fit the avatar as it stands now, in the
  rest pose of its rig, or at the first frame. Legs may poke through a skirt in fast strides.
- Particle Distance works as in MD: a lighter copy is simulated and the full mesh follows.
- Fabric values can be changed while it runs. Presets are typical figures, not MD's own library.
- Seams pull shut but stay editable; Sew Garment still joins them for good.
- For patterns made in Blender: draw flat pieces, sew them, place them round a body, Simulate.
  Their flat shape is kept in a UV map called "Pattern". Give fixed points a vertex group called "Pin".

It is a new solver and an approximation of MD's: expect small differences in folds. The avatar does not
move while it runs, and pieces that are only threaded or buckled together come apart.

## Finish

**Add Finish** (under Retopo & Finish) puts a live modifier on the quads: a thickness in mm, sewn edges and an inside. It
follows armatures, shape keys and simulation, and can be changed or removed at any time.

- Every opening of the garment is listed (Bottom, Top, Left ...) and has an edge of its own: Raw Cut, Soft Edge, Turned
  Hem, Rolled Hem, Bound or Piped, with a width in mm. Hems lie where the cloth would lie if it were turned, with mitred
  corners. In Edit Mode, selected open edges can be made an opening of their own.
- Inside: everywhere, only near the openings, or none.
- UVs: each edge continues its pattern as a strip at the same scale, and the inside has mirrored islands at a size of
  your choice. Or both share the outside's texture and take no room. **Fit UVs** packs everything without overlaps, and
  baking fills the edges and the inside too.
- **Make Final Mesh** gives a plain mesh for export, with weights and shape keys.

## From MD file to game asset

"MD to Game Asset" imports a .zprj or .zpac, sews it, plans where quads are needed, builds a low-poly quad mesh, finishes
the edges, packs the UVs and bakes the textures, with a progress bar and an X to cancel. The gear beside it holds the
settings. They are kept between sessions, in every file, and can be saved under names.

The user guide is in `stitcher/guide/index.html`; the book button in the Stitcher tab opens it.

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
