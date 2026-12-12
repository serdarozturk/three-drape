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
contact work. Stitched garments are not ported yet. Being worked on: what cloth-cloth contact
costs on a garment in motion.

```ts
import { Drape } from 'three-drape';

const drape = await Drape.create({ weights: '/nedo-48.bin' });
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
animated, rigged character runs in a widget on it (see "The demos"), with a handful of
controls (motion, dance, quality, wind, floor reflection; dress colour, skirt length, T-shirt and
its colour; cut, pause, reset). Its `Advanced` switch (or `/?advanced`) shows every setting and
the timings. Two more scenes take the whole window and
are for checking and measuring: `/?selftest` checks the WebGPU solver against the CPU reference and
prints timings, and `/?sheet` (`demo/sheet.ts`) is the reference's cloth-sphere scene, in which the
sheet figures in this README and the notes were measured.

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
    With `params.triangleContact` the centres of the cloth's triangles collide as well and half
    of that is enough.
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
  can be changed at runtime: `dt`, `iterations`, `gravity`, `damping`, `velocitySmoothing`, `adaptiveStart`, `frictionStick`, `triangleContact`, `wind`, `windDrag`,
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
see each other. As in the reference, pairs closer than a query radius are listed at the start of
every substep (on the GPU) and again within it whenever a vertex has moved as far as that list
allows, listed pairs closer than `selfContactRadius` (2 mm) push each other apart with friction,
and every update is clipped so that listed pairs cannot pass each other (Divide and Truncate).

- Cloth at rest needs one detection per substep; cloth in motion needs several, and they cost:
  the dress demo's walk takes 20 ms a frame with cloth-cloth contact and 11 without.
  `selfContactQueryRadius` trades detections for more pairs; left at 0 each vertex has its own,
  by how fast it moves.
- Contact does not untangle cloth that already passed through itself.
- Pinning a large share of the vertices makes the pretrained optimizer erratic.

## Performance

One substep of 10 iterations at `dt = 1/300`, a sheet draping over a sphere, positions read back
(ms, Apple M2). The first three columns are the reference network (width 96), the last the
48-wide one the demos load:

| vertices | float32 | float16 | float16 + contact | width 48, float16 |
| -------: | ------: | ------: | ----------------: | ----------------: |
|    1 089 |     7.1 |     5.6 |               5.9 |               3.0 |
|    4 225 |    20.8 |    15.0 |              15.9 |               7.2 |
|   16 641 |    72.9 |    56.5 |              59.9 |              20.8 |

The remaining numbers in this section were measured with the reference network; with the 48-wide
one the dress demo takes 11 ms a step at `high` and two sheets run at 0.87x (`docs/notes.md`).

- Nearly all of the time is the network, and it grows with vertices x iterations. At 5 substeps
  of 5 iterations a frame, about a thousand vertices fit a 60 Hz frame on this machine.
- Cloth-cloth contact costs with the number of listed pairs: the sheet scene runs at about real
  time with one sheet, 0.6x with two and 0.3x with three (0.42x in the authors' own demo of three).
- Drawing shares the GPU with the solver: the same sheet ran at 0.98x real time in a small window
  and 0.83x at 1280 x 900.
- A mesh collider costs one tree walk per cloth vertex per substep: 14.2 ms a substep over 6 000
  triangles against 14.1 ms over an analytic sphere, 17.3 ms over a million. `triangleContact`
  adds one walk per cloth triangle, 0.2 to 0.5 ms a frame of the dress demo.
- The dress demo, with its 28 000-vertex character as the collider, takes 12.5 ms a step (17.8 ms
  before steps overlapped their readback, see `drape.step`).

## Stability

- The network was trained at `dt = 1/300`. It also held at 1/120 and 1/60, given a contact layer
  thick enough for how far the cloth moves in a step (1 cm at 60 Hz instead of 2 mm).
- Stiff, light cloth with a short solve diverges: keep
  `stretchStiffness * dt^2 / (density * area per vertex)` near 1 or below at 5 iterations.
- The optimizer has no line search. A substep whose gradient grows instead of shrinking is
  rejected and ends at its best iterate (an addition); converging substeps are unchanged.
- Friction in the reference has no sticking, so cloth held by friction alone creeps for a long
  time. `frictionStick` (an addition, off by default) makes it hold, on colliders and on other
  cloth: sheets then come to rest within seconds of landing.

## The demos

- `/?sheet` is the reference's cloth-sphere scene (a 1.1 m sheet, 961 vertices, dropped on a
  sphere), with up to four sheets and mesh colliders in place of the sphere. It damps velocities
  (`damping`, `velocitySmoothing`), as the authors' demo does.
- The page's widget puts a dress on three.js's Xbot and plays its clips and five dance clips.
  The dress's bodice is pinned to the skin, the skirt is free, and the character's meshes are the
  collider; the hands collide as mittens. A T-shirt sewn from two flat panels can be worn over
  it, and both garments can be cut by dragging across them.
- The Character choice puts the same clothes and motions on two more figures, rigged by Mixamo,
  one of them in an A pose. Nothing is set by hand for them: the rest pose is matched to the
  Xbot's, and the neckline, the feet and the clearances below are measured from each mesh and
  skeleton.
- The Style choice turns the dress into a slip dress: shoulder straps laid over whichever
  figure is on, and gold satin.
- A clip moves the body's parts through one another (a hand through a thigh by 6 to 10 cm in the
  twist), and more so on a body it was not made for. The colliders then meet inside the cloth
  and it is carried off. The demo corrects the pose before each step: the arms are opened where
  a hand or forearm is in the legs or the trunk or closer than the cloth needs, and the hips are
  lifted where a foot is under the floor (see "Another figure" in the notes).
- Known limits there: the shirt and the dress do not feel each other (the drawing hides it with
  `layerGarments`), and cloth-cloth contact is off (`?contact=1` turns it on; it about doubles the
  frame time while the character moves, more with the shirt).

## How it was checked

- `npm test`: the TypeScript network against the original PyTorch network (3e-6 relative error),
  the energy and contact gradients against finite differences, pair detection and the mesh
  collider's tree search against brute force, and drape tests.
- `/?selftest`: the WebGPU solver against the CPU solver after two substeps, to 1.4e-7 m on a
  pinned cloth on a sphere and 3.1e-7 m on two sheets in contact (the same 2 798 pairs).
- The complete reference solver needs Linux and an NVIDIA GPU and was not run, so there is no
  end-to-end comparison of trajectories against it.

Each of these sections is the short version. What was measured, what was tried and what did not
work is in [docs/notes.md](docs/notes.md).

## Differences from the reference

- Mesh colliders use the reference's contact (closest point of the body per cloth vertex, once per
  substep), with a bounding-volume hierarchy built in JavaScript and walked in WGSL instead of
  Warp's mesh queries. Inside or outside is read from the closest triangle's winding instead of
  ray parity, which is cheaper but needs consistently outward-facing triangles. The reference's
  limit on how far a body may move per substep is not ported.
- Cloth-cloth contact: hash grids instead of a BVH, at most 8 detections before a substep's
  iterations and one after each of them, and a one-ring contact filter on coarse meshes (see
  "Cloth-cloth contact" in the notes).
- Element gradients are gathered per vertex instead of scattered with atomics (WGSL has no float
  atomics).
- Activations and dense weights are float16 where the device supports it, with float32 sums (the
  reference's fused kernels use float16 activations); float32 otherwise.
- `velocitySmoothing` and `frictionStick` are additions (see "Stability" and "The demos").
- `triangleContact` (an addition, off by default; the dress demo turns it on and halves its
  collision margin) gives the centre of every cloth triangle the same contact with mesh colliders
  as the vertices have: a hand or a knee no longer comes through the middle of a triangle.
- `adaptiveStart` (off by default) is the reference's `initialization: adaptive`, taken from
  Vertex Block Descent: the first candidate of a substep leaves out the part of gravity that the
  vertex did not follow in the last substep, so cloth at rest on something starts where it rests.
  The reference now defaults to it. Here it made no measurable difference to the running dress,
  so it stays an option.
- Wind is an addition: drag on each face from the relative air speed, folded into the inertial
  target of the step. It also acts in still air (`windDrag` with no wind is air resistance).
- The divergence guard (see "Stability") and moving the step's target out of mesh colliders are
  additions.
- The step scale has the floor the reference got in its commit d858433 (`MIN_LOG_SCALE`) and the
  cap it got in 5f9e94f: what an iteration hands on to the next is at most the distance Divide and
  Truncate allows a vertex per substep.
- The contact rules for cloth between two parts of a collider (start-pose query, resting, opposed
  surfaces, the side a point inside the collider came from), per-vertex margins and `placeColliders` are additions, as is everything in
  `demo/character.ts` (the dress, the mitten hands, the hand clearance).

## Weights

Two networks are in `public/`, both converted with `tools/convert_checkpoint.py`:

- `nedo-weights.bin` is the reference checkpoint `checkpoints/2026-12-05.pt` (width 96), unchanged
  apart from the file format. The tests and `/?selftest` run on it.
- `nedo-48.bin` is a network of half the width (118 KB), trained for this project with the
  reference's training code and data, otherwise as released. The demos load it: a substep takes
  about half the time and the dress, the walk and the run came out the same. It is worse where a
  flat sheet lands flat on another (see the notes).

`?weights=<file in public/>` loads another file in either demo; `?weights=nedo-weights.bin` is the
original. Any width that is a multiple of 8 runs, at depth 1.

## Credits and license

three-drape is licensed under the Apache License 2.0 (see `LICENSE` and `NOTICE`).

It is derived from [NeDO](https://github.com/zhojyu/nedo), Apache-2.0, © Jingyu Zhou, Chenyang
Zhou, Junjie Cao, Miles Macklin and Anka He Chen: the energies, the network and the contact model
are ports of that code, and the pretrained checkpoint is theirs (`nedo-48.bin` was trained with
their code on the same data). According to the NeDO README the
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
`public/models/woman.fbx` is "Woman_model" by Bananaboy, from
[BlendSwap](https://blendswap.com/blend/12423), under CC BY (3.0 in the download, 4.0 on its
page); changed here: the body and eyes alone, scaled, rigged with Mixamo. Its eye picture
(`woman.woman_HighPolyEyesEye_brown.png`) comes with it.
`public/models/elf.fbx` is "Tetine Elfe v1.0" by Tetine, from
[BlendSwap](https://blendswap.com/blend/2606), under CC BY (3.0 in the download, 4.0 on its
page); changed here: the body and eyes alone, subdivided once, scaled, rigged with Mixamo.
