# three-drape: notes and measurements

What was measured, tried and found while building three-drape, in full. The
[README](../README.md) has the short version of each section. All timings are from one machine
(Apple M2, Metal, a Chromium-based browser) unless a passage says otherwise.

## Cloth-cloth contact

On by default (`params.selfContact`). A cloth collides with itself, and separate sheets collide
with each other when they are parts of one mesh (one `addCloth` call); two `addCloth` cloths do not
see each other. It has the reference's three parts:

- Detection. At the start of every substep, every vertex-triangle and edge-edge pair closer than
  the query radius is listed, on the GPU (hash grids built and searched in compute shaders).
- A penalty force between listed pairs closer than `selfContactRadius` (2 mm), with friction.
- Divide and Truncate. Every position update is clipped so that listed pairs stop short of a plane
  between them, and so that no vertex moves more than 0.425 query radii from where it was at
  the last detection. Pairs that were not listed therefore cannot meet before the next one.

As in the reference, the pairs are detected again within a substep as soon as a vertex uses up
that allowance (since 2026-12-11, see "A moving body against the cloth"; before that detection
happened once per substep and the allowance was a speed limit). The automatic radius is 2 cm, or
0.6 mean edge lengths on a finer mesh, and shrinks for slow cloth, down to 3 contact radii: it
allows 1.5 times what the fastest vertex moved per substep in the last frame plus a gain of
0.3 m/s; raise `selfContactQueryRadius` to trade detections for more pairs. One thing differs:
the reference never pairs elements within two rings of each other; on a mesh whose edges are longer
than six contact radii this port only skips pairs that share a vertex, because on a coarse mesh
neighbouring triangles folding through each other is exactly what makes hard creases.

Measured in the demo (961 vertices, the moving-sphere option on for 20 s): 558 edge-triangle
intersections without cloth-cloth contact, 0 with it. Contact does not untangle cloth: folds that
passed through each other while it was switched off stay that way.

The pair buffers start at a fixed size and grow when the count read back with the positions comes
close to it; pairs beyond the capacity are dropped until then. That did not happen in these tests
(the longest row held 39 pairs of 64).

Pinning a large share of the vertices makes the pretrained optimizer erratic: with a fully pinned
sheet under a free one, vertices jumped by centimetres and one run diverged. The same two sheets,
both free on a floor plane, came to rest.

## Measured performance

Apple GPU (Metal) in a Chromium-based browser, one substep of 10 optimizer iterations at
`dt = 1/300`, a sheet starting to drape over a sphere, including reading positions back:

| vertices | float32 | float32 + contact | float16 | float16 + contact |
| -------: | ------: | ----------------: | ------: | ----------------: |
|    1 089 |     7.1 |               7.6 |     5.6 |               5.9 |
|    2 401 |    13.3 |              14.2 |     8.8 |               9.4 |
|    4 225 |    20.8 |              21.6 |    15.0 |              15.9 |
|    9 409 |    41.9 |              43.5 |    30.3 |              31.6 |
|   16 641 |    72.9 |              76.9 |    56.5 |              59.9 |

"+ contact" is cloth-cloth contact; the sheet in this benchmark has few contact pairs yet, the
demo numbers below are for a crumpled one. Nearly all of the time is the network's dense layers;
the energy gradient is under 0.2 ms.

float16 stores the network's activations and dense weights in half precision and multiplies them
that way; sums, biases, normalisation and the activation functions stay in float32. It takes 20 to
34% less time than float32 here, not the 2x a micro-benchmark of one layer had suggested. Two
things came out of measuring it:

- The shape of the dense kernel matters more than the number format. One invocation now computes
  two output vec4s for a tile of four vertices; with one output per invocation float16 gained only
  5 to 14%, and other shapes (four outputs, tiles of two or eight) were slower again. These numbers
  are from one Apple GPU and are likely to differ elsewhere.
- Summing in float16 as well was another 7% faster but agreed with the CPU reference ten times
  worse, so it is not used.

Cost grows with the vertex count, which grows with the square of the grid resolution: the demo's
30 x 30 sheet has 961 vertices, 64 x 64 has 4 225, 128 x 128 has 16 641. The demo runs 25 network
evaluations per displayed frame (5 substeps of 5 iterations), which fits in a 60 Hz frame only up
to roughly a thousand vertices on this machine. Beyond that the simulation runs slower than real
time and the cloth is redrawn only when a step finishes (about every 52 ms at 64 x 64), which
looks like stutter. Fewer substeps per second (120 instead of 300) or fewer iterations trade
accuracy for speed.

Cloth-cloth contact used to find its pairs on the CPU, which needed the positions read back every
substep; that column was 10.4 to 161.8 ms. In the demo (961 vertices, 5 substeps of 5 iterations
per frame, float32) a frame took about 24 ms with the cloth settled (2 300 pairs) and 26 ms on
average while the moving sphere dragged it around (6 000 pairs), against 22 ms without cloth-cloth
contact; with CPU detection the moving case took 75 ms. With float16 the same demo takes 23 ms
(0.73x real time) at 961 vertices, where about 20 ms seemed to be a floor set by something other
than the solver, and 52 ms instead of 79 ms at 4 225 vertices. (The floor was the wait for the
positions to be read back; steps now overlap it, see `maxPending` and the sheet scene below.)

The CPU backend exists to validate the GPU one. It takes about 0.3 s per substep for 169 vertices.

Mesh colliders cost one tree walk per cloth vertex per substep, whatever the iteration count. With
4 225 cloth vertices (float16, cloth-cloth contact off) a substep took 14.1 ms over the analytic
sphere, 14.2 ms over a 6 016-triangle mesh, 14.8 ms over 97 792 triangles and 17.3 ms over
1 046 528. Sampling and refitting the mesh in JavaScript is extra and happens once per `step()`
call while the mesh moves.

## Stability

The pretrained network was trained at `dt = 1/300`. In these tests it also stayed stable at 1/120
and 1/60, with one exception: collider contact is a penalty layer `contactRadius` thick (2 mm in
the paper). At `dt = 1/60` a cloth falling at 2 m/s moves 3 cm per step, lands far inside that
layer, and the solve diverged with 15 or more iterations. A 1 cm layer was stable at 60 Hz with 10
and 30 iterations; so was the 2 mm layer at 1/120 and 1/300.

Two more things were found with the dress demo:

- The optimizer diverges when the cloth is stiff for the weight of its vertices and the solve is
  short. A hanging dress with 5 cm edges, density 0.2 and stretch 20 exploded at 5 iterations with
  nothing touching it; it was stable with stretch 5 / area 10, with density 0.8, or with 15
  iterations. Roughly, keep `stretchStiffness * dt^2 / (density * area per vertex)` near 1 or
  below at 5 iterations: finer meshes need a softer or heavier cloth, more iterations or a smaller
  `dt`.
- The optimizer has no line search, so a hard kick (a running knee hitting the skirt) could send
  one substep's step scale off and the cloth to NaN, at every setting tried. Both solvers now
  reject such a substep: if its last gradient rms is more than 3 times its smallest, it ends at
  the iterate with the smallest gradient and the step scale starts over. Substeps that converge
  are unchanged (the tests and the GPU/CPU comparison give the same numbers as before). With it
  the running dress went 900 frames without failing, where before it failed within 80 to 550.

## Sheet scene: settings and look

The sheet scene (`/?sheet`) reproduces the reference's cloth-sphere scene: a 1.1 m sheet on a 31 x 31 grid dropped on
a sphere of radius 0.2 m, with that example's material (density 0.4, stretch 20, area 40, bend
0.003), `dt = 1/300`, 5 iterations and 5 substeps per frame. With cloth-cloth contact it ran at
about 0.7x real time.

A sheet that has landed should lie still, and without `frictionStick` it does not. Measured from
the drop, its vertices went on moving at about 1.2 mm/s (root mean square) for half a minute, with
a fold slipping every few seconds, before they came to rest (0.1 mm/s after two minutes). It was
a slow slide in one direction, not a tremble, and it was the cloth lying on the ground that moved,
not the part on the sphere. The reference's friction acts on how far a vertex slid within one
substep and is smoothed below `frictionEps`: there is no sticking, and what little force the folds
have left moves them. More iterations, `adaptiveStart` and taking small velocities away did not
change it; a `frictionEps` of 1 mm/s in place of 1 cm/s made the slide four times slower.

`frictionStick` (an addition, off by default, on in this scene) carries the slide a vertex has
made on a collider from substep to substep, up to `frictionEps dt`, and lets friction act on the
sum. A pull smaller than the friction is then met in full and the vertex stays; sliding friction
is unchanged. With it the sheet is at rest three seconds after it lands (0.01 mm/s, no fold
slipping in 20 s), with either `frictionEps`.

Cloth on cloth needs the same. With sticking on colliders only, two sheets dropped together kept
sliding on each other: 26 s after the drop their fastest vertex still moved at 0.8 mm/s (0.14 mm/s
root mean square), a fold slipped now and then, and the number of contact pairs never stood still,
since a millimetre a second carries pairs in and out of the query radius. So every contact pair
carries a slide too. The pairs are found anew in every substep, so after each detection a pair
looks itself up in the list from before (among the pairs of the same vertex, triangle or edge) and
takes over its slide; a new pair starts with none, and a pair that no longer touches drops it. With
that, two sheets are at rest six seconds after the drop and three sheets likewise (0.01 mm/s root
mean square, fastest vertex under 0.1 mm/s, which is what reading positions back as 32-bit floats
300 ms apart can resolve), and the pair count stays within a few pairs. It costs one more pass over
the pairs per substep and a lookup per detection; cloth updates a second did not change within
what a run varies (34 to 35 with two sheets, 19 with three). The GPU and CPU backends agree with
it on (the self-test runs both kinds with it).

Two settings matter most for smooth folds. A 60 Hz step with 10 iterations leaves the solve
unconverged, which shows up as small sharp wrinkles; 300 Hz steps do not. And like the authors'
demo, this one damps velocities: `damping` (0.9 /s) plus `velocitySmoothing` (0.045), which blends
each vertex's velocity toward its neighbours' mean after every substep. Neither is part of the
reference solver.

For scale: the authors' demo of this scene (three sheets, 2 883 vertices, cloth-cloth contact, 5
iterations at 300 Hz) ran at 0.42x real time on the same machine.

`sheets` (or `?layers=`) drops up to four sheets at once, stacked 8 mm apart as in the authors'
demo. They are one mesh, since two `addCloth` cloths do not see each other. Measured with steps
run back to back, 5 substeps a frame:

| sheets | vertices | contact pairs | frame | real time |
| --- | --- | --- | --- | --- |
| 1 | 961 | 2 100 | 21 ms | 0.79x |
| 2 | 1 922 | 41 500 | 36 ms | 0.46x |
| 3 | 2 883 | 62 000 | 53 ms | 0.31x |

Those are steps run one after the other. The demo now starts a step while the last one is read
back (`drape.maxPending`), which helps where the wait for the readback is a large part of a step
and not where the GPU is busy all the time: one sheet went from 53 to 59 cloth updates a second
(0.88x to 0.98x real time), two sheets from 33 to 35 (0.53x to 0.59x), three stayed at 19 to 20.
Those were measured in a small window (437 x 657 CSS pixels at a device pixel ratio of 2). Drawing
shares the GPU with the solver: at 1280 x 900 one sheet ran at 50 updates a second, 0.83x.

After 8 s on the sphere no edge of three sheets passed through a triangle, of its own sheet or
another. The authors' demo of the same three sheets advanced 0.40 s of simulation per second on
this machine (8.1 ms per substep, about 215 000 pairs); it draws every substep, so it looks smooth
while running slower than real time. Here a substep of three sheets takes 10.6 ms, and 6.8 ms with
cloth-cloth contact off: the difference to the authors' demo is in contact, not in the network.

Where contact's time goes (three sheets at rest, 114 000 pairs, per substep of 5 iterations):
detection 1.9 ms, the pair forces and their gathering 2.0 ms, the Divide-and-Truncate planes
2.3 ms. All three grow with the number of listed pairs, and that grows with the query radius. The
automatic radius therefore follows the cloth's speed now (see `contactSettings`): 2 cm while it
falls, 6 mm once it lies still, which halves the pairs and took the substep from 13.2 to 10.6 ms.
The rows for one and two sheets above were measured before that change.

At 60 substeps per second the demo makes the cloth 4 mm thick instead of 2 (and the collider's
contact layer 1 cm, as before). With 2 mm, three sheets on the sphere did not come to rest but
climbed upwards in waves: gravity moves a sheet 2.7 mm in a 60 Hz step, more than the gap to the
sheet below. 3 mm was enough in that scene, 10 iterations instead of 5 as well.

Cloth-cloth contact can be switched off in the demo's panel to see the difference: folds that land
on each other then pass through one another and leave hard creases where the sheet piles up.

## Dress on a character

The page's widget (`demo/character.ts`) puts a dress on three.js's Xbot (`public/models/Xbot.glb`,
from the three.js examples) and plays its clips. The dress is a tube built around the body; the
bodice rows are pinned and follow the skin weights of the nearest body vertex, the skirt is free.
Both skinned meshes are colliders through `drape.addMesh`, hands included, so a hand on the hip
presses the skirt in. The dress is cut with the arms out to the sides (the model's own pose) and
the arms then come down onto it in a second. Cut in the standing pose, the skirt was built around
the hands hanging at the hips: they stayed inside it through every animation and dragged it along
when walking.

Two things keep the skirt off the hands. The cloth does not collide with the hands as drawn but
with a mitten: the convex hull of each hand in its bind pose, an unseen mesh on the hand bone
(the hand's own triangles are left out with `triangles`). Fingers are thinner than the dress's
edges, and its vertices slipped between and around them. And the clips rest the hands 2 to 17 mm
off the thighs, less than the two collision margins and the cloth need: the cloth then had
nowhere to be but inside the leg, where it vanished, or outside the hand, which the skirt then
wrapped for good. No contact rule tried got out of that, so the pose is corrected instead: after
every animation update `clearHands` opens each arm at the shoulder by the degree or two that
leaves two margins and 12 mm between mitten and thigh (`/?clear=0` and `&hull=0`
switch the two off; `&hands=0.012` gives the hands extra margin instead). Cloth that does end up on the wrong side of a limb stays there until `reset`. The panel changes the
animation, its speed, turning, the dress (resolution, hem, flare), the material, wind and the
solver. Two copies of the character are kept: one is posed for the solver, the other is drawn in
the pose of the step that just resolved, so body and dress stay in step when a frame is late.

The floor is a dimmed mirror: the scene is drawn a second time for it at half the resolution,
which did not change the frame time here (16.4 ms at `high`, walking, with and without it).

Pinned vertices that no free vertex is connected to (the bodice, apart from its waist rows) are
left out of the solver by `addCloth` and only follow their pins. Before that, raising the hem
above the knees made the skirt come apart while walking (longest edge 75 cm at hem 0.8 m): the
pinned share of the cloth grew, which the pretrained optimizer does not take well (see
"Cloth-cloth contact"). Since then hems from 0.3 to 0.9 m stayed whole in walk and run. Triangles
left out this way take no part in cloth-cloth contact.

The picture is drawn between finished steps (`smooth playback` in the solver folder, `&blend=0`
in the URL to switch it off). A step of 20 ms does not fit the display's 16.7 ms, so without it
finished steps reach the screen unevenly: at 56 segments, 50 of 300 display frames repeated the
frame before them, at irregular moments, which shows as stutter in the run. With it none did, at
the cost of about two steps of delay; the motion still plays at the solver's pace (about 0.8 of
real time there). Steps are started against the wall clock, not one per display frame: at 40
segments a step takes 13 to 15 ms, but any step a little over 16.7 ms used to cost a whole frame,
which gave 42 to 56 cloth updates a second, changing all the time. A late step is now made up for
by the next ones starting at once: 60 updates a second and 1.00 of real time there. The time a step takes turned out not to depend on the animation or on the
hands: 21.3 ms running against 20.7 ms standing, the same with the hands held 15 cm further out
(`&gap=0.15`) and 20.0 ms with the body's contact switched off.

The run clip did not end where it starts: its last key had the right forearm 5.1 degrees (the
left 1.5) off its first, so the hands jumped a few centimetres every 0.7 s when the clip started
over. `closeLoop` in `demo/character.ts` spreads that difference over each clip's last six keys;
all five clips now close to within 0.04 degrees.

`shirt` (off by default, `?shirt=1`) is an experiment in making a garment the way a real one is
made (`buildShirt`): a front and a back panel are cut flat from one T-shaped pattern, for a figure
with the arms out to the sides, and sewn along the sides, the sleeves and the shoulders. Sewing is
sharing vertices: both panels are cut on the same grid, so the seam vertices of the two coincide.
The flat panels are the cloth's rest shape; it starts wrapped around the body
(`addCloth(mesh, { start })`) and the solver lets it settle as the arms come down. That second of dressing is simulated with the picture held
(`rebuild` in `demo/character.ts` steps the solver for 1.3 simulated seconds while the status
reads "Dressing"), so the T pose is never drawn; a notice in the middle of the scene says so, and
that cuts made in the old clothes are gone. Under the shirt
the dress keeps its bodice; where it comes through the shirt, `layerGarments` hides it. The shirt settles and holds standing and walking.
With vertices alone colliding it did not hold in the run: within some seconds an arm or a shoulder comes out through a sleeve or
the neck, differently from one try to the next. Cloth caught between the upper arm and the ribs
has no side to go to, and only cloth vertices collide with the body. What was tried: a smaller
neck, shorter sleeves, pinning the shoulder seams next to the neck (kept), holding the upper arms
17 degrees off the ribs (kept), a 12 mm collision margin (kept), a 4 instead of 12 mm contact
radius (kept). On a grid coarser than 2.2 cm it failed sooner, so the shirt has the same grid at
every quality (950 vertices; the frame went from 16 to 21 ms at `high`). Since 2026-12-11 the
demo collides triangle centres as well, at a 6 mm margin under the shirt, and the body stayed
inside the shirt in a 9 s run (see "A moving body against the cloth").

The shirt and the dress do not feel each other, so where a cut piece of the shirt hangs over the
skirt, the skirt can come through it. This is hidden in the drawing, not solved, with
`layerGarments` (see the API in the README): the shirt is always drawn over the dress.

`cut the clothes` turns cut mode on, and a note on screen says so; pressing the button again
leaves it. In cut mode the character comes to stand and is then held still like a tailor's dummy
(it takes up its animation again afterwards) while the cloth is simulated on. A drag that starts
on the character or within 45 pixels of it cuts (a cut from the side begins in the air next to
the skirt); one that starts further away turns the view, and zooming works as always, so the
clothes can be cut from all sides. A stroke cuts one garment: the shirt if it lay on the shirt for
more than a few pixels, else the dress. Where the stroke crosses an edge of the cloth's mesh on the screen, the cut passes
through that point, which is the vertex there if one is close and a new vertex on the edge if not
(`splitEdges`). So the cut is where it was drawn, not along the nearest edges. A cut that
stops one edge short of the border goes through it, so a piece cut off does not stay hanging by a
corner. Only the side facing the camera is cut; the inside of a garment counts only where the
trunk is not in front of it (a flap that has turned over is cut, the shirt's back seen through
its neck is not). The bodice is pinned to the body, and a cut through it would not open; so the cloth
within three edges of such a cut is let go of the body and simulated from then on (more cuts free
more of it). Under the shirt it is one edge: the two garments do not feel each other, and a wider
flap of the dress folded over and came out through a cut in the shirt. The shirt's shoulder seams, which it hangs by, cannot be cut. `reset` brings back the whole
dress. Cloth-cloth contact is off in this demo and has no switch in its panel (`?contact=1` turns
it on: it slows the dress down a lot and makes the skirt tremble), so the cut edges and loose
strips pass through each other and through the rest of the skirt.

`Dance` plays one of five Mixamo dance clips (`public/models/dances/*.dance`, fetched when first
picked). A `.dance` file holds the motion alone: `npx tsx tools/convert_dance.ts in.fbx out.dance`
reads a Mixamo FBX (downloaded without skin, no keyframe reduction) and writes the hips'
positions and every bone's rotations at 30 keys a second, rotations as 16-bit numbers (off by at
most 0.003 degrees). The five clips went from 5.8 MB to 0.72 MB; the FBX files are not in the
repository. Their bones have this model's names but other axes, so each clip is carried over bone by
bone (`retarget` in `demo/character.ts`): a bone's turn from its T pose, measured in the world, is
the same in both skeletons. A clip that travels has the travel taken out so that it repeats in
place. The tracks of a clip do not share their key times (in three of the five the hips' rotation
has more keys than the other bones), so every track is read at the same instants, 30 a second;
matching keys by their number let the body fall behind the hips, which showed as feet sinking into
the floor. After that the lowest a toe gets in any of the five is 0.1 cm under the floor.

Played for up to 8.7 s at `medium`, the dress alone held in all five: its longest edge was 7 to
11 cm (walking 7), in the floor spin 15, and a step cost the same as walking (16 ms): how busy a
dance is does not change the cost.

With the shirt on, salsa, freestyle and the floor spin at first tore the skirt about as well
(edges of 30 to 51 cm). The shirt was not the cause: with it on, the upper arms are held a little
off the ribs (see below), and that was measured against the character's heading and the world's
up. A dancer who turns around or leans has neither, and an arm jumped by up to a quarter turn in
one frame and went through the skirt. Measured in the torso's own frame (hips to neck, and out to
the shoulder), all five hold with the shirt on: dress 7 to 11 cm, shirt 7 to 10 cm against 3 at
rest (in freestyle over 8 cm for a second in all), about what running gives (8 and 9).

`quality` (the widget's Low / Medium / High, `medium` when the page opens) sets the resolution
and the smoothing level: `low` simulates 32 segments around the waist and draws
them subdivided twice, `medium` 40 and `high` 56, both subdivided once (`?quality=medium` in the
URL as well). `smoothing levels` 0 draws the simulated mesh itself. Walking, a frame took 18.6 ms
at `high` (17.8 ms unsmoothed), 14.8 ms at `medium` and 14.2 ms at `low`: `medium` is the first to
fit a 60 Hz frame, and `low` gains little over it because its wider collision margin makes the
collider query dearer.

Changing the resolution also sets the collision margin, 6 mm at 56 segments and growing with the
square of the edge length (12 mm at 40): with only cloth vertices colliding, coarser cloth cuts
deeper across a knee. With `triangleContact`, which the demo now turns on, it is half of that.

Speed, on this machine (Apple GPU), per display frame at `high`, 56 segments (1820 simulated
vertices): 38 ms at first, about 20 ms now. Where it went:

- The time is mostly the network on the GPU, and that scales with vertices x iterations: about
  0.3 microseconds per vertex per iteration, plus about 0.23 ms per iteration for its ~27
  dispatches. Leaving the bodice out removed 30% of the vertices.
- The demo now runs 180 substeps a second (3 per frame) instead of 300 (5 per frame); walk, run
  and short hems measured the same edge lengths at both. `substeps / second` in the solver folder
  sets it (`?rate=300` in the URL as well).
- On the CPU, posing the 28,000-vertex character for the collider took 4.2 ms a frame through
  `getVertexPosition`; with one matrix per bone it takes about 0.5 ms. Spreading the pins over
  the substeps took 2 ms and now takes next to nothing.

What is left at 20 ms is about 12 ms that does not depend on the dress (dispatch overhead, the
collider's hierarchy refit and upload, reading positions back) and 8 ms that does. Coarser or
shorter dresses reach 16 ms (resolution 40: 17.6 ms, hem 0.8 m: 15.9 ms).

The collider itself was then made cheaper, because the frame slowed down whenever a hand came near
the skirt (17.6 ms with the arms up, 21.6 ms with the hands at the hips, 25.5 ms walking):

- The hierarchy's boxes covered everything a triangle swept during the whole frame, 8 cm around a
  swinging hand, so cloth near it tested far more triangles. Each node now has a box per pose and
  the query blends them; it also visits the nearer child first. The query went from about 8 ms to
  2 ms a frame while walking.
- Only the new pose is uploaded each frame (the previous one is already on the GPU), and the
  refit and upload loops were rewritten: 5 ms of JavaScript a frame became 2 to 3.

After that every state measured 16.4 to 18.4 ms a frame (idle, agree, walk, run, arms coming
down), against 12.2 ms with no collider at all.

With the hands colliding, at 180 substeps a second: hems 0.55, 0.65 and 0.8 m through idle, agree,
headShake, walk and run kept every edge under 13.3 cm, and nine animation changes in a row at hem
0.65 m under 8.8 cm.

Measured with `bench()` from the console at 300 substeps a second, before the hands collided (longest dress edge seen; edges are about
5 cm at rest): idle 6.0 cm and walk 5.7 cm, run 7.5 cm over 900 frames, walk in a 6 m/s wind
10.1 cm. With cloth-cloth contact on, the run reached 21 cm and the knees came through the skirt:
that contact limits how far a vertex may move in a substep, less than a running knee moves. It
was off by default in this demo for that reason, and stays off for what it costs (both since
changed, see "A moving body against the cloth").

## How it was checked

- The TypeScript network reproduces `nedo/nn/network.py` on random inputs to 3e-6 relative error
  (`tools/make_reference.py` generates the fixture from the original code and checkpoint).
- The analytical gradient matches finite differences of the energy.
- The WebGPU solver matches the CPU solver to 1.4e-7 m after two substeps on a wrinkled, pinned cloth in
  contact with a sphere, with wind, damping and friction on, and to 3.6e-7 m on two wrinkled sheets
  in contact with each other (2 798 pairs). On a flat cloth in free fall the two
  drift apart: the gradient there is nearly zero, so float32 rounding decides the optimizer's
  direction.
- CPU pair detection returns exactly the pairs a brute-force search finds on a folded, noisy sheet
  (858 vertex-triangle, 2 440 edge-edge), and GPU detection found the same number of pairs as the
  CPU (2 798) in the two-sheet comparison above; the contact gradient matches finite differences.
- Mesh colliders: the tree search returns the same closest points as testing every triangle (4 000
  random points against a deforming, moving mesh); against a 6 016-triangle sphere the signed
  distance is within 0.35 mm of the exact sphere on both sides of the surface (the facets
  themselves sag 0.25 mm); the gradient matches finite differences; the WebGPU solver matches the
  CPU solver to 1.6e-7 m after two substeps over a moving mesh; and a cloth draped over a sliding
  mesh sphere keeps the clearance it has over the analytic one. Through the public API
  (`test/mesh.test.ts`): a skinned two-bone arm is followed to 6e-8 m when a bone turns without
  any render in between, a mirrored sphere keeps its outside, and a 6 mm margin moves the contact
  surface out by 6 mm. A `SmoothSurface` of a tilted flat sheet stays in its plane and outline. A
  cut across a sheet leaves two pieces, and a cloth started with a velocity moves at it.
- A sheet dropped on another sheet comes to rest 1.95 mm above it with no intersections, on both
  backends; without cloth-cloth contact it falls through.
- The complete reference solver (Warp energies, Triton network, CUDA graphs) needs Linux and an
  NVIDIA GPU and was not run, so there is no end-to-end comparison of trajectories against it.

## The reference's training release (2026-12-08)

The reference's commit 5f9e94f released its training code. Two things in it concern this port.

It caps the step scale: what an iteration hands on to the next is at most `log(0.5 gamma query
radius)`, the distance Divide and Truncate allows a vertex in a substep, "to prevent runaway scale
feedback". That is the failure the divergence guard was written for (see "Stability"), so the cap
is ported to both solvers (`stepScaleCap`); without cloth-cloth contact, where nothing truncates,
it takes the allowance of the full automatic query radius. The tests and the GPU/CPU comparison
give the same numbers with it, so nothing measured here reaches the cap; it is a second guard, not
a fix for anything seen.

It also added a second checkpoint, `2026-12-08.pt`: the same network (width 96, depth 1, 113 574
weights), trained anew. Converted and run side by side with the one shipped (`?weights=`), one run
each:

| | 2026-12-05 (shipped) | 2026-12-08 |
| --- | --- | --- |
| three sheets, 15 s after the drop (rms speed) | 0.009 mm/s | 0.016 mm/s |
| three sheets, edge lengths at rest | 32.5 to 57.7 mm | 34.1 to 57.4 mm |
| dress, run, 360 frames (longest edge) | 9.6 cm | 9.1 cm |
| dress, walk, 240 frames | 9.7 cm | 10.4 cm |
| dress and shirt, run, 360 frames | 8.6 cm | 8.7 cm |
| time per frame | the same | the same |

No difference beyond what two runs of the same weights give, so the shipped weights stay. The
converter no longer needs PyTorch (it reads the zip and the pickle itself and executes nothing
from them); its output for `2026-12-05.pt` is byte for byte the shipped file.

## Networks of other widths

The loader, the CPU solver and the WGSL network took the pretrained network's width of 96 as
given. They now read it from the weights file: any width that is a multiple of 8 runs, at depth 1
(`&weights=` picks the file in the demos and in `/?selftest`). With the pretrained weights nothing
changed: the tests and the GPU/CPU comparison give the same numbers as before.

What a narrower network costs was first measured with random weights of width 48 (the cloth does
nothing sensible with those; the GPU and the CPU still agree to 2e-4 mm after two substeps, with
and without contact). One substep of 10 iterations, float16, ms:

| vertices | width 96 | width 48 |
| -------: | -------: | -------: |
|    1 089 |      5.6 |      3.0 |
|    4 225 |     15.0 |      7.2 |
|   16 641 |     56.5 |     20.8 |

About twice as fast, not the four times the dense layers alone would give: the rest of a substep
does not shrink with the network. The dense kernel's shape (`DENSE_TILE`, `DENSE_OUTPUTS`) was
tuned for width 96 and not again for 48.

### A trained width-48 network (2026-12-10)

Trained with the reference's training code at width 48, otherwise as released: 500 000 steps on an
RTX 4060 Ti 16 GB. 29 142 weights (118 KB) against 113 574. It is `public/nedo-48.bin`, and
the demos load it since these measurements; the tests and the self-test stay on the reference network. Each
number below is one run on the MacBook, float16 unless said.

| | width 96 (shipped) | width 48 |
| --- | ---: | ---: |
| `/?selftest` drape on the sphere, 2 s: max edge stretch | 10.9% | 10.9% (float32 11.0%) |
| same, min sphere clearance | 1.81 mm | 1.81 mm |
| sheet dropped on sheet, 1 s: upper sheet's highest point after landing | 2.1 mm (float32 4.4) PASS | 35.9 mm (float32 98.4) FAIL |
| mesh collider sliding under the cloth: min clearance | 1.60 mm | 1.60 mm |
| GPU vs CPU, two substeps, float32 | 1.8e-4 mm | 2.0e-4 mm |
| one substep of 10 iterations, 4 225 vertices | 14.9 ms | 7.2 ms |
| character, dress, walk 240 frames: longest edge, frame time | 10.1 cm, 12.0 ms | 11.7 cm, 8.4 ms |
| character, dress, run 360 frames | 8.9 cm, 12.4 ms | 9.3 cm, 8.7 ms |
| sheet demo, two sheets on the sphere: cloth updates per second | 34 | 50 |
| same, rms speed at 9 s and 13 s | 0.002 mm/s | 0.001 mm/s |

The narrower network drapes, dresses the character through walk and run and lets two sheets come
to rest, at about two thirds of the frame time on the character and half the substep time on a
sheet. Where it is worse is the self-test's sheet dropped flat on a sheet: the upper one is thrown
back up after landing instead of settling within the second. The dress edge in walk is 1.6 cm
longer, which is near what two runs of one network differ by. Seen by eye afterwards, on the same
machine: no difference in the dress, the shirt or the sheets.
Cloth updates per second, width 96 then 48: character at high detail with the garments cut 48-50
and 58-62; dress and shirt with contact 27-30 and 38-42; two sheets pinned under the moving torus
0.38-0.46x and 0.5-0.6x.

#### Where the landing goes wrong

The same landing on the CPU solver (`CpuSolver`, no GPU code involved), highest point of the upper
sheet after landing, undamped, one run each:

| | 5 iterations | 10 | 15 |
| --- | ---: | ---: | ---: |
| width 96, reference | 4.8 mm | | 1.9 mm |
| width 96, reference's 2026-12-08 | 10.0 mm | | |
| width 48, step 500 000 (shipped) | 147 mm | 1.9 mm | 1.9 mm |
| width 48, step 490 000 / 450 000 / 400 000 / 300 000 | 40 / 5.5 / 7.5 / 56 mm | | |

Dropped from 2, 6 and 12 cm instead of 3, at 5 iterations: width 96 gives 1.9, 5.5 and 2.8 mm;
width 48 gives 1.9, 38 and 40 mm (step 450 000: 2.4, 76 and 33 mm).

So it is not the WGSL port (the CPU solver does the same) and not one unlucky checkpoint: at the
5 iterations the demos use, the 48-wide network has not solved a substep in which a whole flat
sheet hits another at once, and the sheet is thrown up; the 96-wide one has. At 10 iterations the
48-wide network lands as well as the 96-wide one does at 15. The demos' damping of 0.9 does not
cure it (37 mm). Ten iterations at width 48 cost about what five cost at width 96.

#### Width 64 (2026-12-11)

Trained the same way at width 64 (51 142 weights, 206 KB; not in the repository). One run each,
float16, the three networks measured in one session.

The landing above, on the CPU solver with the self-test's window (highest point of the upper sheet
from 0.2 s after it lands), dropped from 3, 6 and 12 cm:

| | 5 iterations | 10 iterations |
| --- | ---: | ---: |
| width 96, reference | 3.9, 2.4, 4.4 mm | 2.0, 1.9, 1.9 mm |
| width 64 | 70, 7.9, 150 mm | 1.9, 1.9, 1.9 mm |
| width 48 | 30, 91, 51 mm | 2.4, 9.7, 2.0 mm |

On the character and the sheets:

| | width 96 | width 64 | width 48 |
| --- | ---: | ---: | ---: |
| dress at `high`, walk 240 frames: frame time, longest edge | 16.7 ms, 10.7 cm | 13.5 ms, 10.9 cm | 10.8 ms, 11.6 cm |
| dress at `high`, run 360 frames | 17.4 ms, 11.0 cm | 14.4 ms, 11.4 cm | 11.8 ms, 14.6 cm |
| two sheets on the sphere, 16 s after the drop | 0.57x | 0.63x | 0.77x |

Width 64 does not buy back the landing at 5 iterations: it is thrown up as the 48-wide one is, and
lands like the reference at 10. Its training loss ends where the 48-wide one's does (median of the
last tenth 0.19 against 0.18). It costs a quarter more than width 48 on the dress, so the demos
stay on 48.

## A moving body against the cloth (2026-12-10, 2026-12-11)

Three things were wrong on the character. With cloth-cloth contact (`?contact=1`) the knees came
through the skirt in the run. A hand swinging into a skirt blown against it went in, stayed inside
for the whole walk and lifted the skirt from within. And in two of the dances a hand took the
skirt up with it.

The measure used below: collider edges that pass through a cloth triangle, counted on the drawn
frame and split into hands and arms, legs, and the rest (the pinned bodice). It is what one sees,
the body in front of the cloth. Cloth vertices inside the collider say nothing: there were none in
any of these cases. Dress at `high`, width-48 network, one run each unless said; rest edges are 5
to 6 cm.

### Cloth-cloth contact: detecting again within a substep

Divide and Truncate keeps every vertex within a budget (0.85 x query radius / 2, a few
millimetres) of where it was when the pairs were detected: within that distance no two parts of
the cloth can meet that are not listed. Pairs were detected once per substep here, so the budget
was a speed limit of about 1.5 m/s. A running leg or a swinging hand is faster: the cloth in front
of it could not get out of its way.

The solvers now do what the reference does. A vertex that reaches its budget asks for a new
detection where the cloth is now and goes on from there, up to 8 times on the way to where the
iterations start and once after every iteration but the last. On the GPU the truncation leaves the
request in the candidate's fourth component, one small stage turns it into the workgroup counts of
the snapshot and detection stages, and those are dispatched indirectly: nothing is read back, and
nothing runs while the cloth stays within its budget.

Hand and arm edges through the dress per frame, wind 10 m/s, in the order idle, run, walk, idle:

| cloth-cloth contact on | run | walk | idle after |
| --- | ---: | ---: | ---: |
| one detection per substep | 0.3 to 0.7 | 170 to 626 | 584 to 661 |
| detecting again | 1.5 to 7.1 | 11 to 16 | 7, then 0 |

The cost, ms per frame of the dress alone (three substeps):

| | walk | run |
| --- | ---: | ---: |
| no cloth-cloth contact | 10.8 | 11.7 |
| contact, one detection per substep (the cloth stretches to 27 cm in the run) | 15.3 | 23.0 |
| contact, detecting again | 22 | 25 to 28 |

Dress and shirt with contact: 39 ms a frame in the dances, 48 in the run. A detection with its
planes and truncation costs about 1.2 ms. The sheet scene at rest is unchanged (two sheets 0.87x,
three 0.50x).

Leaving out Divide and Truncate (`selfContactTruncation: false`: listed pairs only push each other
apart, nothing detects again) is not the cheap way out (2026-12-11). Dress at `high`, no wind, idle,
walk, run, walk:

| | walk: frame time | run | cloth edges through cloth after each stretch | pairs |
| --- | ---: | ---: | ---: | ---: |
| with truncation | 23.3 ms | 27.5 ms | 0, 0, 0 | 8 000 to 10 000 |
| without | 23.8 to 26.0 ms | 29.8 ms | 2 100, 7 000, 10 200 | 50 000 to 195 000 |

The skirt passes through itself in the first walk and never comes apart again; the folds that
pile up are listed as pairs and cost what the detections saved.

### Where a substep's time goes (2026-12-11)

The WebGPU solver can time itself: on a device with the `timestamp-query` feature
(`Drape.create({ profile: true })`, `?profile=1` in the dress demo), setting `solver.profiling`
encodes a substep as one compute pass per group of stages and adds up their GPU time by name in
`solver.profile`. The passes cost a little themselves (a frame takes 28 ms instead of 23), so the
shares count, not the sum. `solver.detections` counts the detections.

Dress at `high` (1 820 vertices, 3 substeps a frame), width-48 network, ms per substep:

| | walk, no cloth-cloth contact | walk, contact | run, contact |
| --- | ---: | ---: | ---: |
| collider query, start of the substep | 0.83 | 0.84 | 1.12 |
| network, 5 iterations | 1.94 | 1.86 | 1.85 |
| energy gradients | 0.18 | 0.18 | 0.18 |
| detection: query | | 2.34 | 3.29 |
| detection: grids, packing the pairs | | 0.55 | 0.63 |
| pair forces | | 0.43 | 0.44 |
| separating planes, truncation | 0.03 | 0.78 | 0.85 |
| detections per substep | | 3.5 | 4.4 |

With contact, detecting the pairs is two fifths of the substep and its query stage alone costs
more than the network. What the query spends its time on, in the walk:

| | query, ms per substep |
| --- | ---: |
| as it was | 2.39 |
| cells too small to hold a candidate (27 and 14 empty buckets per row) | 0.16 |
| every candidate walked and turned away at once | 1.16 |
| with a bounding ball per item (now) | 1.92 |

So it is the candidates: about 1 ms to walk the buckets' lists and 0.8 ms for the exact tests of
those that survive. A triangle's or edge's bounding ball is now stored with its link in the
bucket, and a candidate out of its reach is dropped without reading its vertices (the pairs are
the same; `/?selftest` agrees with the CPU on the same 2 798). That took a fifth off the query
and 1 ms off the frame (23.2 to 22.4 ms in the walk, 26.7 to 25.7 in the run).

A wider query radius does not buy fewer detections: at 3 cm the detections fall from 3.4 to 1.8 a
substep and the pairs rise from 9 000 to 99 000 (neighbours of neighbours on a 5 cm mesh), and the
frame takes 35 ms.

Who asks for the detections: when one is repeated within a substep, about 80 of the 1 820
vertices had reached their budget in the walk and 160 in the run (`solver.reached`); standing
still none is repeated. The whole cloth is searched again for the twentieth of it that moves
fast.

#### Detecting again only where the cloth moved: tried and taken out

The obvious answer to that, and it does not pay. A detection within a substep took a new snapshot
only of the vertices that had used half their budget; pairs with no such vertex were kept, and
only the others were searched for (a renewed vertex against all triangles, a triangle with one
against a grid of the vertices, an edge with one against all 27 cells). The list is the same as a
whole detection over the mixed snapshot would give, which is what the CPU solver did, and
`/?selftest` agreed on it (the same detections and pairs, 1.2e-3 mm apart after moving 31 mm).
Dress at `high` with contact, one run each:

| | walk, ms per frame | run | detections per substep | vertices renewed per detection | query, ms per substep (walk) |
| --- | ---: | ---: | ---: | ---: | ---: |
| whole cloth (as it is) | 22.4 | 25.7 | 3.5, 4.4 | 1 820 | 1.92 |
| vertices past half their budget | 22.4 to 23.6 | 24.5 to 27.3 | 3.4, 4.1 | 340, 455 | 2.16 |
| the same, query over a packed list of the rows | 24.5 | 27.6 | 3.5, 4.3 | 350 | 2.68 |
| only vertices at their budget | 31.3 | 33.8 | 6.6, 7.2 | 39 | 4.02 |

A query that looks for the pairs of 35 vertices takes as long as one for all 1 820. Timed apart
from the simulation (the same stage run again without writing its pairs): 0.65 ms for those 35
vertices, against 0.55 ms for the whole cloth and 0.01 ms for none. An edge's row walked about
380 candidates in its 27 buckets to find a handful of pairs (0.18 ms for the walk alone, 0.3 ms
for the exact tests of those within reach). The cells were 7.8 cm wide for edges of 2.6 cm,
because a cell had to hold the query radius (1.6 cm) and the longest edge (5 cm at rest, times
1.25).

So on this GPU (Apple, Metal) fewer rows bought nothing. Measured on that one GPU only. The
partial detection is out of the code again; the self-test case that makes the pairs be detected
again within a substep stayed.

Of three runs of `/?selftest` afterwards, one failed the float16 landing test by a hair (the
sheets 0.99 mm apart against a limit of 1 mm; 1.8 to 2.0 mm in the other runs). The order in
which pairs are listed differs from run to run, and with it the rounding.

At `medium` (940 vertices) the walk with contact takes 16.0 ms a frame and the run 18.1.

#### Fewer candidates in the query

What a detection's query costs, walking dress at `high`, milliseconds per detection, one run each
unless a range is given:

| | query |
| --- | ---: |
| as it was: a vertex looks at 27 cells of 4.7 cm, an edge at 14 of 7.8 cm | 0.52 to 0.61 |
| the same, one GPU thread per row and cell instead of per row | 0.56 |
| cells half as wide, a third as wide (misses pairs: for the timing only) | 0.38, 0.30 |
| the cells within reach of the row, 4.7 cm wide | 0.52 |
| the same, 3.1 cm, 2.3 cm, 1.6 cm | 0.48, 0.62, 0.87 |
| 4.7 cm, own triangles and edges turned away first | 0.44 |
| the same, 3.8 cm, 3.1 cm, 2.7 cm | 0.42, 0.42, 0.47 |

- Handing each row's cells to threads of their own changed nothing, so the query as a whole is
  not waiting for its longest row; the 35 vertices above were.
- Fewer candidates do help, but a fixed block of 27 cells cannot have them: its cells must be as
  wide as the reach. Now a triangle or an edge is in the grid by its centre as before, the cells
  are two thirds of the reach (the query radius plus half the longest edge), and a row looks at
  the cells within the reach of its own bounding box, an edge only at its own cell and those
  after it. Smaller cells than that cost more in cells looked up than they save in candidates.
- A vertex's six triangles and the ten edges that share an end with an edge are always within
  reach and never pairs. They were turned away only after their corners had been read.

A fit to these runs: a candidate walked costs about 0.2 ns, a cell looked up 0.4 ns, and about
0.25 ms of the 0.55 was neither, that is the exact tests and what they read.

Frames without the timing passes, old and new in one session: the walk 21.6 and 21.9 ms before,
20.5, 20.5 and 20.6 after; the run 24.3 and 24.8 before, 23.4, 23.4, 23.8, 24.4 and 24.6 after,
and once 30.4 with the skirt bunched into twice the pairs (19 071). The pairs are the same ones:
`/?selftest` finds the CPU's 2 798 and 2 878. A detection is now about 0.42 ms of query, 0.08 of
grids and 0.11 of packing, three to four times a substep, and it is that count which costs.

#### A query radius per vertex

The count comes from one radius for the whole cloth: the fastest vertex sets it, at its largest
(1.56 cm on this dress) the budget is 6.6 mm, and the hem moves more than that in a substep. Now
each vertex has its own radius, by how far it is about to move when the pairs are detected
(RADII in `src/contact.ts`); a pair is listed when it is closer than the mean of its two sides'
radii. The CPU solver and the GPU take the same radii, where before the GPU went by the travel of
its last read-back; `/?selftest` compares them (5 detections and 1 395 pairs on both, 9.3e-4 mm
apart after moving 32 mm; in half precision the pair counts differ by 1 %, the radii being a
matter of position now).

What it does not do is bring the count down. Walking dress at `high`, timing passes on,
milliseconds per substep, one run each; the largest radius as a multiple of the automatic one,
the margin on the travel, the gain in m/s:

| largest, margin, gain | detections per substep | detection | pair stages | frame |
| --- | ---: | ---: | ---: | ---: |
| 1, 1.5, 0.3 (as it is now) | 4.1 | 2.19 | 0.63 | 25.2 |
| 3, 1.5, 0.3 | 2.2 | 1.78 | 1.52 | 27.1 |
| 3, 2.5, 0.3 | 1.8 | 1.88 | 3.45 | 33.8 |
| 3, 1.5, 1.0 | 1.6 | 1.80 | 3.72 | 34.5 |
| 4, 3, 1.5 | 1.1 | 1.91 | 11.07 | 57.2 |

A radius wide enough for one detection per substep lists every fast triangle against its own
surroundings, two and three rings away, and the pairs cost more than the detections saved; each
detection also costs more with them. With the largest radius left where it was, the slow part of
the cloth has few pairs (the pair stages take half the time) and the vertices at the floor of 6 mm
ask for a detection more often (4.1 a substep against 3.3).

Frames without the timing passes, the commit before and this in one session: the walk 20.4 and
20.5 ms before, 19.7 to 20.1 after; the run 23.1 and 23.1 before, 22.1 to 22.4 after. No edge
through a triangle of the dress in any of the runs. Two sheets on the sphere come to rest as
before (0.01 mm/s, 13 473 pairs, 0.87x).

### Triangle centres against a mesh collider

Only cloth vertices collided with a mesh collider, so a knee showed through triangles stretched
over it and a hand went in between the vertices. With `triangleContact` the centre of every cloth
triangle gets a contact plane from the same query as the vertices and the same penalty and
friction, shared equally among its three corners; the start of a substep lifts a triangle whose
centre would begin inside the collider. It is the contact energy sampled at four points of a
triangle instead of three. A frame of the dress costs 0.2 to 0.5 ms more.

Without cloth-cloth contact (the demo's default), wind 10 m/s, edges through the dress per frame:

| | run: legs | run: hands | walk: hands | idle after |
| --- | ---: | ---: | ---: | ---: |
| vertices alone, 6 mm margin | 3.4 to 4.6 | 4 to 19 | 77 to 139 | 101 to 151 |
| with the centres, 3 mm margin | 0.5 to 0.7 | 2 to 3 | 15 to 19 | 4 |

The option is off by default in the library. The dress demo turns it on (`?triangles=0` and a
switch in its Advanced panel turn it off) and takes half the collision margin it derives for
vertices alone.

### The hand that took the skirt along

In the twist the dancer presses a fist into the skirt at the hip and sweeps it sideways at 3 m/s.
With triangle contact and the full margin the skirt went along, once up to shoulder height.
Traced frame by frame: the cloth around the fist was up to 8 mm inside the hand's surface, and
neighbouring samples had the normals of different faces of the hand, so the cloth was pushed out
on several sides of it. Two things act on that:

- The margin. With 12 mm on both the thigh and the hand, the cloth on the thigh stands higher
  than the underside of the fist, and the fist pushes it along instead of passing over it. Twist,
  triangle contact, no shirt, `medium`: 18 frames with an edge over 15 cm at 12 mm, 1 at 6 mm, 3
  at 3 mm. With the centres colliding the samples are closer together and half the margin is
  enough (3 mm at `high`, 6 under the shirt).
- A sample that is inside the collider keeps the side it was on a substep ago (`before` in
  `queryBody`): a surface it is behind and that faces away from its last contact normal is not
  its contact while another is in reach. Without it the twist under a shirt came apart at 6 mm
  (three runs of three); with it the longest edge is 18 to 19 cm.

Dress and shirt, longest edge:

| | twist: dress | twist: shirt | salsa: dress | salsa: shirt |
| --- | ---: | ---: | ---: | ---: |
| vertices alone, 12 mm, no contact | 12 cm | 8 | 8 | 7 |
| centres, 12 mm, no contact | 24 (18 frames over 15) | 13 | 8 | 10 |
| centres, 6 mm, no contact | 17 to 19 (2 to 6 frames) | 9 | 13 to 16 | 7 |
| centres, 6 mm, contact, detecting again | 21 (8 frames) | 9 | 13 | 8 |

Under the shirt the body stays inside it in a 9 s run at 6 mm (0.0 edges per frame through the
sleeves, 0.1 through the torso); at 3 mm the torso shows (0.7).

### Tried and taken out

- Letting cloth next to a collider move as far as the collider does, on top of the budget (three
  variants). It kept the knees in, and let those vertices pass pairs that were not listed: a
  skirt slit open and blown about tied itself into knots. Detecting again replaces it.
- The collider's vertices against the whole cloth triangle instead of its centre: no better on
  the hand, for more work per triangle.
- Putting a vertex back onto its collider plane after every truncation: fewer hand edges, and
  several times as many cloth edges through cloth triangles.
- Letting a pair's separating plane cut only the part of a step that goes towards it: a vertex
  that keeps its sideways motion slides past the edge of the triangle the plane stands for.

Two measuring mistakes, as a warning: a count of "skirt vertices inside the body" took in the
hands at hip height, not the knees; and a body query on the posed collider has to pass
`start = end = 1`, otherwise it walks the tree with the boxes of the pose before and reports
vertices inside fast limbs that are not there.

### Known limits

- The contact with a mesh collider is sampled: vertices and triangle centres, one closest surface
  each, found once per substep. The margin and the remembered side make up for that.
- With triangle contact the twist still stretches the skirt more than vertices alone do (17 to
  21 cm against 12).
- Detecting again is expensive on a moving garment; its cost is being worked on.
- With cloth-cloth contact the spin dance takes the dress apart: the figure crouches, the skirt is
  held between the thighs and the trunk, and in about half the passes it comes out of that
  stretched to 40 cm and more and stays in knots. See "The crouch in the spin dance" below.

The reference's commits after 8 December (a launch size on the CPU, a Warp graph kept alive, the
README) change nothing that is used here.


### The crouch in the spin dance

`?contact=1`, the spin dance, `medium`. Around frame 230 of the clip the figure crouches and the
skirt is a wad between the thighs and the trunk (12 000 pairs on 940 vertices). What was found,
each from a handful of runs:

- It is not new: the version of the last release does it in two runs of four.
- It needs the truncation. With `selfContactTruncation` off the longest edge stays at 18 to
  29 cm in four runs of four, as it does without cloth-cloth contact (17 cm).
- It needs the triangle contact with the body, mostly: with `triangleContact` off three runs of
  four were clean.
- It is not the arms. With the arms held out sideways for the whole dance the dress still came
  apart in three runs of three.
- A capacity of pairs and rows grown ahead, and a larger margin on the longest edge the grids
  assume, change nothing.

One cause is fixed (LIFTED in `src/body.ts`): a vertex that cloth-cloth contact kept inside the
collider for a few substeps came out several centimetres at once, and that distance was taken as
speed. Stepped one frame at a time through frames 190 to 300, the dress stayed under 22 cm in six
runs of six with the fix and went over 80 cm in three of three without. Running as the page
runs, it still tangles, more slowly: 40 to 110 cm within two passes of the dance in five runs of
five. Without cloth-cloth contact the fix leaves the longest edges where they were (walk 13 cm,
run 14, twist 18, spin 17; one run each, not compared in one session).

Tried and taken out: letting a vertex that is between two surfaces of the collider, or inside it,
move free of the planes and the budget. The cloth then goes through itself there (6 000 to
19 000 edges through triangles) and the truncation holds it in that state: 140 to 190 cm in three
runs of three.

What is left is the wad itself: held by its own planes it cannot keep up with the body, the body
goes into it, and the cloth comes out on the wrong side of a limb with no edge through a
triangle anywhere.


## Another figure in the character demo (2026-12-12)

The Character choice (`?character=woman`) loads a second figure, rigged by Mixamo
(`public/models/woman.fbx`: "Woman_model" by Bananaboy, from BlendSwap, CC BY), and starts the
demo over with it in the page. It has no motion of its own: the Xbot's clips and the dances are
carried over bone by bone, as the dances already were to the Xbot. The figure is scaled so that
its shoulders are at the Xbot's height, since the clothes are cut at heights measured there.

The measurements below were made on an earlier figure ("the new figure": a low-poly body of
5 000 vertices, modelled on raised heels, whose licence did not allow the file in the
repository). What follows is what a body the motions were not made for brought up; none of it is
set per figure, all is measured from the mesh and the skeleton.

### Loading a figure

- An FBX has a vertex for every corner of every triangle: 86 000 for a skin of 14 000. They are
  joined again on loading, since the skin is posed and collided with vertex by vertex.
- The rest pose is matched to the Xbot's (`matchRest`). The motions are carried over as turns
  from the rest pose, taken to be the same in both. The woman is rigged in an A pose: as loaded
  she stood with her feet wide apart and her forearms forward. Each bone, from the hips out, is
  turned the short way so that it points at its next bone as the Xbot's does.
- The dress is cut around outlines of the body (`bodyRing`). An outline was the skin's vertices
  within 2 cm of a height; on the low-poly figure, once its legs were turned, some directions
  saw no vertex, the hem was cut through the leg and the collider threw it to the floor (edges
  of 98 cm). The outline now also takes where the skin's triangles cross the height.

The woman, `medium`, no shirt, one short run each: walk 10.1 cm longest edge, run 11.5, twist
13.0, salsa 13.0, spin 10.9; 7.7 to 8.1 ms a frame. With the shirt: walk 10.1, salsa 12.9, about
10 ms; in one picture of the salsa a few points of the chest show through the shirt. Not looked
at with her: cloth-cloth contact, `high`, how the hands and the bodice's edge look in the dances.

The elf (`?character=elf`, `public/models/elf.fbx`: "Tetine Elfe v1.0" by Tetine, from
BlendSwap, CC BY; the body without its own clothes, 22 000 vertices, stylised: long legs, thin
limbs) needed nothing new. `medium`, one short run each: walk 8.9 cm, run 9.3, twist 9.9, salsa
9.9, samba 9.1, freestyle 9.6, spin 9.5; 8.3 to 9.0 ms a frame. With the shirt: walk 8.9, salsa
9.9, about 12 ms. Looked at standing only, with and without the shirt.

How the loaded figures are drawn: neither file has a picture for the skin, only a colour for
each material (skin, nails, brows, the parts of an eye). Those colours are written to the
vertices before the vertices are joined, with their mid tones raised (as plain surface colours
they are darker than what their own renderers showed), and one material draws everything: a soft
highlight and a warm sheen at grazing angles. Two things a file does not carry are listed per
figure (`FIGURES`): a picture that lies beside the model (the woman's iris), sampled at the
vertices, and a material that is a clear shell given as solid (the elf's cornea), left out. Where
a picture is clear its triangles are left out too. Looked at standing, from the front, only.

### Parts of the body that pass through one another

The motions put a hand into a thigh, a forearm into the trunk. Measured as the distance of the
hand's and forearm's points to the surface of the legs and the trunk, the walk into the twist
reaches -6.7 to -10 cm on the Xbot and -8.6 cm on the new figure. Both are colliders, so the
cloth between them has no place to be: the hand comes out under the skirt and carries it up (the
hem at 127 cm in one run of three, over the head in another).

So the pose is corrected before each step (`clearHands` in `demo/character.ts`):

- Each part of the legs and the trunk is profiled once: the largest distance of its skin from
  the bone's line, by position along it and direction around it.
- The hand's and the forearm's points are checked against all of them, both legs and both shins,
  and the arm is turned outward at the shoulder by what is lacking.
- Which way is out comes from all points that are too near, the nearer the more, and the
  thickness is blended between the measured directions. From the nearest point alone, and with
  the arm opened at once, the hand jumped whenever that point passed from one part to another.
- The turn follows what is wanted at 0.8 of the way a step when it grows, 0.15 back.

Largest change of a hand's displacement from one frame to the next, mm (one run each):

| | idle | walk | run | twist |
| --- | ---: | ---: | ---: | ---: |
| Xbot, the clip alone | 1.6 | 18.6 | 46.9 | 21.2 |
| Xbot, arms opened | 1.6 | 30.9 | 59.7 | 22.8 |
| new figure, the clip alone | 1.5 | 16.8 | 44.4 | 19.5 |
| new figure, nearest point, opened at once | 29 to 40 | 41 to 46 | 43 to 45 | 46 to 63 |
| new figure, arms opened as above | 1.6 | 29.6 | 44.5 | 29.1 |

It cannot be made slower than that: following at 0.4 of the way (walk 22 mm) the hand was in the
skirt before the arm had opened and the hem went to 156 cm in two runs of two; at 0.8 it stayed
at 66 cm in two of two.

The feet are the same matter against the floor. The same turns of the joints on other legs put
a foot under it: 7.8 cm in the twist and 2.6 in the walk on the new figure (3.8 and 2.4 on the
Xbot). Points on the soles are followed and the hips lifted by what the lowest is under the
floor (`standOnFloor`): 0.4 to 0.5 cm left. The new figure is also modelled with its heels
raised, for a shoe; `standFlat` turns each foot at the ankle until heel and ball are level,
before the motions are carried over.

### Skin through the pinned bodice

The bodice is pinned: it rides on the skin and does not collide with it. On a figure with soft
skinning the skin moved out between the pins in the dances, at the chest, the sides and the back.

- Letting the bodice be cloth, held by its top rows alone (`?held=2`), took the skin out of its
  middle, where the collision then acts. Under the arms there is no room between arm and ribs:
  the rows under the pinned edge were stretched to 13 to 25 cm in the walk and the run (7 to
  8.4 pinned), and the pinned edge itself still let 10 to 20 mm of skin through. Not the default.
- Kept: the body's triangles that lie wholly under the pinned bodice are not drawn (`underBodice`).
  It is worked out from the dress as it is cut. Under a shirt the body is drawn whole, and again
  once a cut lets pins go, since either shows what is under the bodice. The collider keeps the
  whole body.
- The top edge is measured too (`necklineOf`): under the arms at the sides, 3 cm above the
  fullest point of the chest in front.

### Results and what is open

Longest edge, `medium`, no shirt, one short run each: Xbot walk 6.7 to 7.5 cm, run 7.7 to 13.1,
twist 7.6 to 10.8, spin 8.7; new figure walk 6.9, run 8.5, twist 10.3, salsa 17.9, samba 8.4,
freestyle 7.9, spin 17 to 23. 7.5 to 9 ms a frame on both.

- In the spin's crouch the new figure's hands go to the floor under the hem and come up inside
  the skirt, which then lies over the forearm. The hand is not in the body there, so the rule
  above does not see it.
- Leaning forward, the chest above the top edge shows; a strip of 8 mm under the edge is still
  drawn and can show.
- Not looked at with the new figure: cloth-cloth contact, `high`, a cut through the bodice.

## A slip dress (2026-12-12)

The Style choice (`?style=slip`) is the same dress with shoulder straps and a satin finish, gold
unless another colour is picked. Nothing in it is a garment file: it is cut around whichever
figure is on, as the classic dress is.

- The straps are drawn, not simulated. Each follows the outline of the trunk (the skin without
  the arms) where an upright plane cuts it, half way from the neck's foot to the shoulder joint,
  from the dress's top edge in front over the shoulder to its top edge behind. Its vertices ride
  on the drawn figure's skin as the pinned bodice rides on the simulated one's. They go when a
  cut opens the bodice, and are not made under a shirt.
- Satin is a metal-like surface (metalness 0.8, roughness 0.34), which shows what is around it
  and the scene has only a sky and a sun; the dress alone is given a room to mirror.
- The cloth is the same, so the numbers are: the Xbot's walk 7.6 cm, the woman's walk 10.1, run
  11.5, twist 13.0, the elf's walk 8.9, run 9.3, salsa 9.9; 8 to 9 ms a frame.

Looked at from the front, standing and in one pose of the salsa. Not looked at: from behind,
with a cut, the straps in the dances with the arms overhead. The skirt keeps the classic flare;
the dresses this was modelled on ("Gold Dresses" on BlendSwap) hang straight and have finer
folds than 1 800 simulated vertices give.

## A cut over a curled edge (2026-12-12)

A stroke down the front of the shirt left its two halves joined at the hem. The hem lay curled on
the belly, so the stroke met the hem's edge on the screen before the edge above it; the way from
one point of the cut to the next then went back over the path (…, a, b, a, b, hem), and the
halves stayed joined by one vertex just above the hem. A cut's path now never passes a vertex
twice: where the way comes back to one, the path goes on from there.
