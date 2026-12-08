# three-drape

Real-time cloth for Three.js on WebGPU, built on the
[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo). NeDO replaces the inner
solver of an implicit cloth step with a small graph network that turns the energy gradient into a
position update. This package ports the inference path of the reference implementation (PyTorch +
Warp + Triton, CUDA only) to WGSL compute shaders and adds what it takes to dress an animated
Three.js character: skinned-mesh colliders, stability guards and contact rules of its own (see
"Differences from the reference").

three-drape is an independent project. It is not affiliated with or endorsed by the NeDO authors.

The NeDO authors have their own interactive WebGPU demo on the
[project page](https://zhoujingyu.com/nedo/), with cloth-cloth contact and float16; it is a fixed set
of scenes, not a library. This package is an independent port aimed at driving your own Three.js
meshes.

Status: cloth elasticity, pins, wind, sphere / plane / triangle-mesh colliders and cloth-cloth
contact work. Stitched garments are not ported yet.

```ts
import { Drape } from 'three-drape';

const drape = await Drape.create({ weights: '/nedo-weights.bin' });
const cloth = await drape.addCloth(mesh, { pin: (p) => p.y > 1.9 });
const ball = drape.addSphere(new THREE.Vector3(0, 0.3, 0), 0.3);
drape.addPlane(); // ground at y = 0
drape.addMesh(character); // any THREE.Mesh, also skinned or animated

renderer.setAnimationLoop(() => {
  ball.center.x = Math.sin(performance.now() / 1000);
  drape.step(1 / 60); // advances the cloth and writes the result into mesh.geometry
  renderer.render(scene, camera);
});
```

## Run the demo

```bash
npm install
```

```bash
npm run dev
```

Open the printed URL. The page is the showcase (`index.html`, `demo/page.css`): the dress on an
animated, rigged character runs in a widget on it (see "Dress on a character"), with a handful of
controls (motion, dance, quality, wind, floor reflection; dress colour, skirt length, T-shirt and its colour; cut, pause, reset).
The floor is a dimmed mirror: the scene is drawn a second time for it at half the resolution,
which did not change the frame time here (16.4 ms at `high`, walking, with and without it). Its `Advanced` switch
(or `/?advanced`) shows every setting and the timings. Two more scenes take the whole window and
are for checking and measuring: `/?selftest` checks the WebGPU solver against the CPU reference and
prints timings, and `/?sheet` (`demo/sheet.ts`) is the reference's cloth-sphere scene, in which the
sheet figures in this README were measured ("the demo" in those sections).

`npm run build` writes the page to `dist/` with relative paths, so it can be served from any
folder.

```bash
npm test
```

runs the CPU checks in Node: the network against the original PyTorch network, the energy gradient
against finite differences, and a drape test.

## API

- `Drape.create({ weights, backend?, device?, precision?, params? })` loads the weights and picks a
  backend (`'auto'` uses WebGPU and falls back to the CPU solver). `precision` is the network's
  number format on WebGPU: `'auto'` (default) uses float16 where the device has the `shader-f16`
  feature and float32 otherwise; `drape.precision` tells which one runs. A device you pass in
  yourself needs `requiredFeatures: ['shader-f16']` for float16.
- `drape.addCloth(mesh, { pin?, material?, weldTolerance? })` simulates any `THREE.Mesh`. The mesh's
  current world-space shape becomes the rest shape. Vertices that share a position (UV seams,
  non-indexed geometry) are welded for the simulation and written back to every copy.
- `drape.addSphere(center, radius)`, `drape.addPlane(normal, offset)`; move a sphere by changing
  `sphere.center`. Up to 8 colliders. Only cloth vertices collide with them, so a flat triangle
  cuts into a sphere of radius R between its corners, by `sqrt(R^2 + (d/2)^2) - R` for an edge of
  length d (6 mm for a 10 cm edge on a 20 cm sphere). Make the collider that much larger than the
  drawn object, as the demo does per grid resolution.
- `drape.addMesh(mesh, { margin?, vertexMargin?, triangles? })` makes any `THREE.Mesh` a collider (`drape.removeCollider` takes
  it out again). The mesh is read in world space at every `step()`, with skinning and morph
  targets applied (bones are brought up to date first, so it does not depend on a render), so a
  walking character or a turning prop needs nothing more than its usual animation; between two
  `step()` calls its motion is spread evenly over the substeps and drives friction. Any number of
  meshes can be added; they are searched as one triangle soup.
  - `vertexMargin` (also `collider.vertexMargin`) is extra margin per vertex of the mesh. Give it
    to parts thinner than the cloth's edges, such as fingers: only cloth vertices collide, so
    they pass either side of a finger and the cloth slowly wraps around the hand. About half a
    cloth edge of extra margin turns the hand into a mitten the cloth cannot slip around. The
    search is bounded per tree node by the node's own largest margin, so a wide margin on the
    hands does not slow the query for the rest of the body.
  - `drape.placeColliders()`: call it after snapping a mesh collider to another pose or place by
    hand. The next `step()` then takes the colliders as standing where they are; without it they
    sweep from the old pose to the new one in a single step and drag the cloth along.
  - The contact of a cloth vertex is the nearest point of the collider at the start of the
    substep, carried along with its triangle to the end of it (looking at the end pose fails on
    thin parts that move further than their thickness in a substep). A vertex that lies in front
    of a surface and within 1.5 contact radii of its margin keeps that surface as its contact even
    if another one is nearer: where a hand settles on a hip, the cloth on the hip is inside the
    hand's volume and the nearest surface would be the back of the hand.
  - Cloth in the gap between two surfaces that face each other (a hand and a thigh) has no room
    outside both when the gap is narrower than their two margins. There the wider margin gives
    way and the surface the vertex is deeper into is its contact, which keeps the cloth in the
    middle of the gap instead of inside one of the two. This only works while there is a gap: an
    animation that puts a hand closer to a leg than the cloth needs has to be corrected in the
    pose (the dress demo does, see below).
  - `margin` (metres, also `collider.margin` at runtime) keeps the cloth that far outside the
    triangles. As with spheres only cloth vertices collide, so a cloth triangle cuts across the
    collider's curves between its corners; set the margin to that depth, about `d^2 / (8 R)` for
    cloth edges of length d on a curve of radius R (the demo computes it per grid resolution).
  - Triangles must face outward: the side the cloth is pushed to is the front of the closest
    triangle. Mirrored meshes (negative scale) are handled. An open mesh works while the cloth
    stays on its front.
  - A part thinner than the distance the cloth or the mesh moves in a substep can be crossed.
  - `triangles(a, b, c)` (vertex indices) picks which triangles collide; return false to leave one
    out.
  - Cloth that a substep would leave inside the mesh is first moved out to its surface, so a limb
    swinging into a skirt carries it along instead of sinking into it.
- `drape.step(seconds)` runs `round(seconds / params.dt)` substeps (at most `drape.maxSubsteps`) and
  resolves when the meshes are updated. It can be called every frame without `await`. A step is
  submitted to the GPU when it is called, and up to `drape.maxPending` (2) steps may be under way
  at once: the next one is computed while the last one's positions are on their way back, which is
  where a third of the character demo's step time went (17.8 to 12.5 ms a step, Apple M2). Results
  are written in order; calls beyond the limit are skipped. Set `maxPending` to 1 to have every
  step finish before the next starts. When a step takes longer than a display frame, move
  colliders only when a step actually starts and draw them where they were for the step that just
  resolved (see the render loop in `demo/sheet.ts`); otherwise the drawn collider runs ahead of the
  cloth and looks as if it passes through it.
- `drape.params` and `cloth.material` are plain objects read on every step, so everything in them
  can be changed at runtime: `dt`, `iterations`, `gravity`, `damping`, `velocitySmoothing`, `adaptiveStart`, `wind`, `windDrag`,
  `contactRadius`, `contactStiffness`, `selfContact`, `selfContactRadius`, `selfContactStiffness`,
  `selfContactQueryRadius`, `selfContactTruncation`, and per cloth `density`, `stretchStiffness`,
  `areaStiffness`, `bendStiffness`, `friction`.
- Pinned vertices with no free vertex within a triangle (plus one more triangle for bending) are
  not given to the solver; they are drawn where their pins are. `cloth.vertexCount` counts the
  simulated ones.
- `cloth.setPinPosition(index, worldPosition)` moves a pinned vertex; `cloth.reset()` restores the
  start pose. A pin moved between two `step()` calls travels evenly over the substeps, like a
  collider, so pins can follow an animated character.
- `cutAlong(vertexCount, triangles, path)` cuts a mesh open along a path of its edges: it returns
  the triangles of the cut mesh and, for each of its vertices, the vertex it is or copies. A cloth's
  mesh cannot change while it is simulated, so a cut is made by adding the cut mesh as a new cloth
  that carries on from the old one: `addCloth(mesh, { start: { positions, velocities } })` takes
  the mesh's geometry as the rest shape and starts the cloth at the given world positions and
  velocities. The copies have to be moved a little off their originals first, or they are welded
  together again (`cutDress` in `demo/character.ts` does all of this). The cut follows the mesh's
  edges. For a cut that passes between the vertices, `splitEdges(vertexCount, triangles, edges)`
  first puts a vertex on each edge the cut crosses (you place it: rest shape, position and velocity
  taken from the edge's two ends); the new vertices are joined by edges that `cutAlong` can follow.
- `addCloth(mesh, { contactRadius })` (or `cloth.contactRadius`) gives one cloth its own collider
  contact radius in place of `params.contactRadius`, to keep a garment clear of one worn under it.
- `layerGarments([inner, ..., outer])` draws garments worn over one another in that order,
  whatever the simulation says. Two cloths do not collide with each other, so the one underneath
  can come through the one on top; this hides it in the drawing and costs nothing. The outermost
  is drawn first and marks its pixels in the stencil buffer, and each garment under it is drawn
  only where none above it has been, however far through it has come. The rest of the scene is
  sorted by depth as before (an arm in front of a shirt still covers it). It needs a renderer
  with a stencil buffer (`new WebGLRenderer({ stencil: true })`), opaque garments and one material
  per garment; call it again when a mesh is replaced. An inner garment that is rightly in front
  of an outer one (a skirt blown up over a shirt) is hidden too.
- `new SmoothSurface(cloth.mesh, levels)` makes a finer mesh to draw in place of a cloth (Loop
  subdivision, four triangles out of one per level): hide the cloth's own mesh, add
  `surface.mesh` to the scene and call `surface.update()` after every step. The solver's cost
  grows with the cloth's vertex count and this lets a cloth be simulated coarse and drawn smooth.
  It rounds off the coarse folds and adds none of its own; the fine mesh has no UVs, and where
  the cloth is curved it lies slightly inside it (2 to 4 mm on a sphere of radius 20 cm made of
  3 cm triangles), which the collision margin has to cover.

Units are metres, kilograms and seconds.

## Cloth-cloth contact

On by default (`params.selfContact`). A cloth collides with itself, and separate sheets collide
with each other when they are parts of one mesh (one `addCloth` call); two `addCloth` cloths do not
see each other. It has the reference's three parts:

- Detection. At the start of every substep, every vertex-triangle and edge-edge pair closer than
  the query radius is listed, on the GPU (hash grids built and searched in compute shaders).
- A penalty force between listed pairs closer than `selfContactRadius` (2 mm), with friction.
- Divide and Truncate. Every position update is clipped so that listed pairs stop short of a plane
  between them, and so that no vertex moves more than 0.425 query radii per substep. Pairs that
  were not listed therefore cannot meet before the next detection.

Two things differ from the reference. It re-detects in the middle of a substep as soon as a vertex
uses up that allowance; here detection happens once per substep, so the allowance is also a
speed limit: 2.5 m/s at the default 2 cm query radius and 300 substeps per second, less on fine
meshes (the automatic radius is 0.6 mean edge lengths there) or with longer substeps; raise
`selfContactQueryRadius` to trade speed for more pairs. The automatic radius also shrinks for slow
cloth, down to 3 contact radii: it allows 1.5 times what the fastest vertex moved per substep in
the last frame plus a gain of 0.3 m/s, so the limit rises from frame to frame as the cloth speeds up. A sphere moving faster than that limit
would pass through the cloth it pushes, so the automatic radius grows with the fastest sphere, up
to three times. In the demo scene the cloth stayed outside a sphere oscillating at up to 1.5 m/s;
at 3 m/s one vertex got 2.5 mm inside (72 mm without the growth) while the pair count rose from
4 000 to 64 000 and the frame time from 26 to 35 ms; at 6 m/s the sphere went through. And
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
(0.73x real time) at 961 vertices, where about 20 ms seems to be a floor set by something other
than the solver (not investigated), and 52 ms instead of 79 ms at 4 225 vertices.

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
It does not hold in the run: within some seconds an arm or a shoulder comes out through a sleeve or
the neck, differently from one try to the next. Cloth caught between the upper arm and the ribs
has no side to go to, and only cloth vertices collide with the body. What was tried: a smaller
neck, shorter sleeves, pinning the shoulder seams next to the neck (kept), holding the upper arms
17 degrees off the ribs (kept), a 12 mm collision margin (kept), a 4 instead of 12 mm contact
radius (kept). On a grid coarser than 2.2 cm it failed sooner, so the shirt has the same grid at
every quality (950 vertices; the frame went from 16 to 21 ms at `high`).

The shirt and the dress do not feel each other, so where a cut piece of the shirt hangs over the
skirt, the skirt can come through it. This is hidden in the drawing, not solved, with
`layerGarments` (see the API above): the shirt is always drawn over the dress.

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
square of the edge length (12 mm at 40): only cloth vertices collide, so coarser cloth cuts
deeper across a knee.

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
is off by default in this demo for that reason. Even with it off a knee can show through the
skirt for a frame in the run, because only cloth vertices collide.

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

## Differences from the reference

- Mesh colliders use the reference's contact (closest point of the body per cloth vertex, once per
  substep), with a bounding-volume hierarchy built in JavaScript and walked in WGSL instead of
  Warp's mesh queries. Inside or outside is read from the closest triangle's winding instead of
  ray parity, which is cheaper but needs consistently outward-facing triangles. The reference's
  limit on how far a body may move per substep is not ported; the contact search radius grows with
  the collider's speed instead.
- Cloth-cloth contact: detection once per substep (hash grids instead of a BVH), and a one-ring
  contact filter on coarse meshes (see "Cloth-cloth contact").
- Element gradients are gathered per vertex instead of scattered with atomics (WGSL has no float
  atomics).
- Activations and dense weights are float16 where the device supports it, with float32 sums (the
  reference's fused kernels use float16 activations); float32 otherwise.
- `velocitySmoothing` is an addition (see "Demo settings and look").
- `adaptiveStart` (off by default) is the reference's `initialization: adaptive`, taken from
  Vertex Block Descent: the first candidate of a substep leaves out the part of gravity that the
  vertex did not follow in the last substep, so cloth at rest on something starts where it rests.
  The reference now defaults to it. Here it made no measurable difference to the running dress,
  so it stays an option.
- Wind is an addition: drag on each face from the relative air speed, folded into the inertial
  target of the step. It also acts in still air (`windDrag` with no wind is air resistance).
- The divergence guard (see "Stability") and moving the step's target out of mesh colliders are
  additions.

- The step scale has the floor the reference got in its commit d858433 (`MIN_LOG_SCALE`).
- The contact rules for cloth between two parts of a collider (start-pose query, resting, opposed
  surfaces), per-vertex margins and `placeColliders` are additions, as is everything in
  `demo/character.ts` (the dress, the mitten hands, the hand clearance).

## Weights

`public/nedo-weights.bin` is the reference checkpoint `checkpoints/2026-12-05.pt` converted with
`tools/convert_checkpoint.py` (needs PyTorch), unchanged apart from the file format.

## Credits and license

three-drape is licensed under the Apache License 2.0 (see `LICENSE` and `NOTICE`).

It is derived from [NeDO](https://github.com/zhojyu/nedo), Apache-2.0, © Jingyu Zhou, Chenyang
Zhou, Junjie Cao, Miles Macklin and Anka He Chen: the energies, the network and the contact model
are ports of that code, and the pretrained checkpoint is theirs. According to the NeDO README the
checkpoint was trained on data from HOOD, ContourCraft and VTO-Dataset. If you use this in
research, cite their work:

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

`public/models/Xbot.glb` is the Xbot model from the three.js examples (three.js is MIT licensed).
