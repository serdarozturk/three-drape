/**
 * Checks for the CPU reference solver:
 *  1. the network port reproduces the original PyTorch network (fixture from tools/make_reference.py)
 *  2. the analytical energy gradient matches finite differences
 *  3. a cloth dropped on a sphere stays finite, unstretched and outside the sphere
 *  4. cloth-cloth contact: detection against brute force, its gradient, and a sheet landing on a sheet
 *  5. mesh colliders: the tree query against brute force and a sphere's exact answer, its gradient, a drape
 */
import { readFileSync } from 'node:fs';
import { buildBody, queryBody, refitBody, type BodyFrame } from '../src/body';
import { CpuSolver, bodyContacts, evaluateEnergy, initialHistory, networkUpdate } from '../src/cpu';
import { ContactTracker, EDGE_EPS, countIntersections, segmentClosest, triangleClosest } from '../src/contact';
import { buildModel } from '../src/model';
import { parseWeights } from '../src/weights';
import { ColliderKind, DEFAULT_MATERIAL, DEFAULT_PARAMS, type ColliderData } from '../src/types';

const here = new URL('.', import.meta.url);
const file = readFileSync(new URL('../public/nedo-weights.bin', here));
const weights = parseWeights(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
// The two long simulations can run as processes of their own (see test/run.ts): `tsx test/cpu.test.ts drape`
// runs only the part named 'drape'; without arguments every part runs.
const parts = process.argv.slice(2);
const part = (name: 'quick' | 'drape' | 'carry') => parts.length === 0 || parts.includes(name);
let failures = 0, lastCheck = performance.now();
function check(name: string, ok: boolean, detail: string) {
  const seconds = ((performance.now() - lastCheck) / 1000).toFixed(1);
  lastCheck = performance.now();
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} (${seconds} s): ${detail}`);
  if (!ok) failures++;
}

function gridCloth(nx: number, nz: number, side: number, height: number) {
  const rest = new Float32Array(nx * nz * 3);
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < nz; j++) {
      rest.set([(i / (nx - 1) - 0.5) * side, height, (j / (nz - 1) - 0.5) * side * (nz - 1) / (nx - 1)], 3 * (i * nz + j));
    }
  }
  const faces: number[] = [];
  for (let i = 0; i < nx - 1; i++) {
    for (let j = 0; j < nz - 1; j++) {
      const a = i * nz + j, b = a + nz;
      faces.push(a, b + 1, b, a, a + 1, b + 1);
    }
  }
  return { rest, faces: Uint32Array.from(faces) };
}

// 1. Network vs PyTorch.
if (part('quick')) {
  const ref = JSON.parse(readFileSync(new URL('fixtures/network_ref.json', here), 'utf8'));
  const { rest } = gridCloth(ref.nx, ref.nz, 1, 0);
  const model = buildModel(rest, Uint32Array.from(ref.faces), Uint8Array.from(ref.pinned));
  const history = initialHistory(model.vertexCount, weights.initialScale);
  let worst = 0, worstScale = 0;
  for (const step of ref.steps) {
    const update = networkUpdate(weights, model, Float64Array.from(step.gradient), history);
    const magnitude = Math.max(...step.update.map(Math.abs));
    for (let i = 0; i < update.length; i++) worst = Math.max(worst, Math.abs(update[i] - step.update[i]) / magnitude);
    for (let c = 0; c < 3; c++) worstScale = Math.max(worstScale, Math.abs(history.logScale[c] - step.log_scale[c]));
  }
  check('network matches PyTorch', worst < 1e-4 && worstScale < 1e-4,
    `max relative update error ${worst.toExponential(2)}, max log-scale error ${worstScale.toExponential(2)}`);
}

// 2. Gradient vs finite differences (friction off: its gradient is lagged by design).
if (part('quick')) {
  const { rest, faces } = gridCloth(5, 4, 0.3, 0.2);
  const model = buildModel(rest, faces);
  let seed = 3;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) - 0.5;
  const x = Float64Array.from(rest, (v) => v + 0.02 * random());
  const current = Float64Array.from(rest, (v) => v + 0.02 * random());
  const inertial = Float64Array.from(rest, (v) => v + 0.02 * random());
  const colliders: ColliderData[] = [
    { kind: ColliderKind.Sphere, a: [0, 0.05, 0], r: 0.16, motion: [0, 0, 0] },
    { kind: ColliderKind.Plane, a: [0, 1, 0], r: 0.19, motion: [0, 0, 0] },
  ];
  const input = {
    model, params: { ...DEFAULT_PARAMS, contactRadius: 0.05 },
    material: { ...DEFAULT_MATERIAL, friction: 0, bendStiffness: 0.05 }, colliders, x, inertial, current,
  };
  const gradient = new Float64Array(x.length);
  evaluateEnergy(input, gradient);
  let worst = 0, largest = 0;
  for (let i = 0; i < x.length; i++) {
    const h = 1e-6, keep = x[i];
    x[i] = keep + h; const plus = evaluateEnergy(input);
    x[i] = keep - h; const minus = evaluateEnergy(input);
    x[i] = keep;
    worst = Math.max(worst, Math.abs((plus - minus) / (2 * h) - gradient[i]));
    largest = Math.max(largest, Math.abs(gradient[i]));
  }
  check('gradient matches finite differences', worst / largest < 1e-5,
    `max error ${worst.toExponential(2)} against gradient magnitude ${largest.toExponential(2)}`);
}

// 3. Cloth dropped on a sphere.
if (part('drape')) {
  const { rest, faces } = gridCloth(13, 13, 0.5, 0.42);
  const model = buildModel(rest, faces);
  const solver = new CpuSolver(model, weights, rest);
  const sphere: ColliderData = { kind: ColliderKind.Sphere, a: [0, 0.2, 0], r: 0.2, motion: [0, 0, 0] };
  const ground: ColliderData = { kind: ColliderKind.Plane, a: [0, 1, 0], r: 0, motion: [0, 0, 0] };
  const params = { ...DEFAULT_PARAMS };
  const started = performance.now();
  const steps = 300;
  for (let s = 0; s < steps; s++) solver.step(params, DEFAULT_MATERIAL, [sphere, ground]);
  const elapsed = performance.now() - started;
  const p = solver.positions;
  let finite = true, minClearance = Infinity, maxStretch = 0, lowest = Infinity, speed = 0;
  for (let v = 0; v < model.vertexCount; v++) {
    finite &&= Number.isFinite(p[3 * v] + p[3 * v + 1] + p[3 * v + 2]);
    minClearance = Math.min(minClearance, Math.hypot(p[3 * v], p[3 * v + 1] - 0.2, p[3 * v + 2]) - 0.2);
    lowest = Math.min(lowest, p[3 * v + 1]);
    speed = Math.max(speed, Math.hypot(solver.velocity[3 * v], solver.velocity[3 * v + 1], solver.velocity[3 * v + 2]));
  }
  for (let e = 0; e < model.edges.length / 2; e++) {
    const a = 3 * model.edges[2 * e], b = 3 * model.edges[2 * e + 1];
    const now = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
    const before = Math.hypot(rest[a] - rest[b], rest[a + 1] - rest[b + 1], rest[a + 2] - rest[b + 2]);
    maxStretch = Math.max(maxStretch, Math.abs(now / before - 1));
  }
  check('cloth drapes on sphere', finite && minClearance > -0.004 && maxStretch < 0.25 && lowest > -0.004,
    `after ${steps} steps (${(steps * params.dt).toFixed(2)} s): min clearance ${(minClearance * 1000).toFixed(2)} mm, ` +
    `lowest y ${(lowest * 1000).toFixed(1)} mm, max edge stretch ${(maxStretch * 100).toFixed(1)}%, ` +
    `max speed ${speed.toFixed(2)} m/s, ${(elapsed / steps).toFixed(1)} ms/step for ${model.vertexCount} vertices`);
}

/** Two sheets stacked `gap` apart in one mesh. */
function twoSheets(n: number, side: number, height: number, gap: number) {
  const sheet = gridCloth(n, n, side, height);
  const count = n * n;
  const rest = new Float32Array(2 * count * 3);
  rest.set(sheet.rest);
  // Shift the upper sheet by a fraction of a cell so vertices do not sit exactly above vertices.
  for (let v = 0; v < count; v++) {
    rest.set([sheet.rest[3 * v] + 0.013, height + gap, sheet.rest[3 * v + 2] + 0.007], 3 * (count + v));
  }
  const faces = new Uint32Array(2 * sheet.faces.length);
  faces.set(sheet.faces);
  faces.set(sheet.faces.map((i) => i + count), sheet.faces.length);
  return { model: buildModel(rest, faces), rest, count };
}

// 4a. Detection against brute force on a crumpled sheet.
if (part('quick')) {
  const { rest, faces } = gridCloth(14, 14, 0.5, 0.3);
  const model = buildModel(rest, faces);
  let seed = 11;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) - 0.5;
  // Fold the sheet in half onto itself and add noise, so plenty of non-neighbouring parts are close.
  const x = new Float64Array(rest.length);
  for (let v = 0; v < model.vertexCount; v++) {
    const px = rest[3 * v], pz = rest[3 * v + 2];
    x[3 * v] = Math.abs(px) + 0.004 * random();
    x[3 * v + 1] = 0.3 + (px < 0 ? 0.012 : 0) + 0.01 * random();
    x[3 * v + 2] = pz + 0.004 * random();
  }
  const radius = 0.02;
  const tracker = new ContactTracker(model);
  const started = performance.now();
  tracker.detect(x, radius);
  const elapsed = performance.now() - started;
  const found = new Set<string>();
  for (let p = 0; p < tracker.count; p++) {
    found.add(`${p < tracker.vtCount ? 'vt' : 'ee'}:${Array.from(tracker.ids.subarray(4 * p, 4 * p + 4)).join(',')}`);
  }
  const at = (i: number): [number, number, number] => [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
  const near = (a: number, b: number) => {
    for (let e = model.neighborOffsets[a]; e < model.neighborOffsets[a + 1]; e++) if (model.neighbors[e] === b) return true;
    return false;
  };
  const expected = new Set<string>();
  for (let v = 0; v < model.vertexCount; v++) {
    for (let f = 0; f < model.faceCount; f++) {
      const [a, b, c] = model.faces.subarray(3 * f, 3 * f + 3);
      if (near(v, a) || near(v, b) || near(v, c)) continue;
      const q = triangleClosest(at(a), at(b), at(c), at(v)).point;
      if (Math.hypot(x[3 * v] - q[0], x[3 * v + 1] - q[1], x[3 * v + 2] - q[2]) < radius) expected.add(`vt:${v},${a},${b},${c}`);
    }
  }
  const edgeCount = model.edges.length / 2;
  for (let i = 0; i < edgeCount; i++) {
    for (let j = i + 1; j < edgeCount; j++) {
      const a0 = model.edges[2 * i], a1 = model.edges[2 * i + 1], b0 = model.edges[2 * j], b1 = model.edges[2 * j + 1];
      if (near(a0, b0) || near(a0, b1) || near(a1, b0) || near(a1, b1)) continue;
      const [s, t] = segmentClosest(at(a0), at(a1), at(b0), at(b1), EDGE_EPS);
      let d = 0;
      for (let k = 0; k < 3; k++) {
        d += (x[3 * a0 + k] + s * (x[3 * a1 + k] - x[3 * a0 + k]) - x[3 * b0 + k] - t * (x[3 * b1 + k] - x[3 * b0 + k])) ** 2;
      }
      if (Math.sqrt(d) < radius) expected.add(`ee:${a0},${a1},${b0},${b1}`);
    }
  }
  let missing = 0;
  for (const key of expected) if (!found.has(key)) missing++;
  check('contact detection matches brute force', missing === 0 && found.size === expected.size && expected.size > 100,
    `${tracker.vtCount} vertex-triangle and ${tracker.count - tracker.vtCount} edge-edge pairs, ` +
    `${missing} missing, ${found.size - (expected.size - missing)} extra, ${elapsed.toFixed(2)} ms for ${model.vertexCount} vertices`);
}

// 4b. Contact gradient vs finite differences (friction off).
if (part('quick')) {
  const { model, rest } = twoSheets(5, 0.2, 0.3, 0.003);
  let seed = 5;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) - 0.5;
  const x = Float64Array.from(rest, (v) => v + 0.002 * random());
  const tracker = new ContactTracker(model);
  tracker.detect(x, 0.02);
  const gradient = new Float64Array(x.length);
  const energy = () => tracker.energy(x, x, 0.006, 1000, 0, 0.01);
  tracker.energy(x, x, 0.006, 1000, 0, 0.01, gradient);
  let worst = 0, largest = 0;
  for (let i = 0; i < x.length; i++) {
    const h = 1e-7, keep = x[i];
    x[i] = keep + h; const plus = energy();
    x[i] = keep - h; const minus = energy();
    x[i] = keep;
    worst = Math.max(worst, Math.abs((plus - minus) / (2 * h) - gradient[i]));
    largest = Math.max(largest, Math.abs(gradient[i]));
  }
  check('contact gradient matches finite differences', largest > 0 && worst / largest < 1e-4,
    `${tracker.count} pairs, max error ${worst.toExponential(2)} against gradient magnitude ${largest.toExponential(2)}`);
}

// 4c. Two free sheets over a floor: the upper one lands on the lower one and comes to rest there.
//     Without self-contact it falls through and both end up on the floor. (A fully pinned lower
//     sheet is not used: with half the vertices pinned the pretrained optimizer becomes erratic.)
if (part('quick')) {
  const run = (selfContact: boolean) => {
    const { model, rest, count } = twoSheets(7, 0.2, 0.3, 0.02);
    const solver = new CpuSolver(model, weights, rest);
    const params = { ...DEFAULT_PARAMS, iterations: 5, selfContact };
    const floor: ColliderData = { kind: ColliderKind.Plane, a: [0, 1, 0], r: 0.298, motion: [0, 0, 0] };
    for (let s = 0; s < 120; s++) solver.step(params, DEFAULT_MATERIAL, [floor]);
    let gap = Infinity, speed = 0;
    for (let v = 0; v < count; v++) {
      // The sheets are shifted sideways by less than a cell, so compare each vertex with its twin.
      gap = Math.min(gap, solver.positions[3 * (count + v) + 1] - solver.positions[3 * v + 1]);
    }
    for (let i = 0; i < solver.velocity.length; i++) speed = Math.max(speed, Math.abs(solver.velocity[i]));
    return { gap, speed, finite: solver.positions.every(Number.isFinite), crossings: countIntersections(model, solver.positions), pairs: solver.contacts.count };
  };
  const on = run(true), off = run(false);
  check('sheet lands on sheet', on.finite && on.gap > 0.001 && on.speed < 0.02 && on.crossings === 0 && off.gap < 0.0005,
    `with self-contact the sheets rest at least ${(on.gap * 1000).toFixed(2)} mm apart, max speed ${on.speed.toFixed(4)} m/s ` +
    `(${on.pairs} pairs, ${on.crossings} intersections); without it the smallest gap is ${(off.gap * 1000).toFixed(2)} mm`);
}

/** Sphere as an outward-facing triangle mesh. */
function sphereMesh(radius: number, centre: number[], rings: number, segments: number) {
  const positions: number[] = [];
  for (let r = 0; r <= rings; r++) {
    const polar = (Math.PI * r) / rings;
    for (let s = 0; s < segments; s++) {
      const around = (2 * Math.PI * s) / segments;
      positions.push(centre[0] + radius * Math.sin(polar) * Math.cos(around), centre[1] + radius * Math.cos(polar),
        centre[2] + radius * Math.sin(polar) * Math.sin(around));
    }
  }
  const faces: number[] = [];
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segments; s++) {
      const a = r * segments + s, b = r * segments + ((s + 1) % segments), c = a + segments, d = b + segments;
      if (r > 0) faces.push(a, b, c);
      if (r < rings - 1) faces.push(b, d, c);
    }
  }
  return { positions: Float32Array.from(positions), faces };
}

// 5. Mesh colliders.
{
  let seed = 11;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) - 0.5;
  const still = sphereMesh(0.2, [0, 0.2, 0], 48, 64);
  const stillBody = buildBody(still.positions, still.faces);
  if (part('quick')) {
    // A lumpy sphere that moves and deforms between two poses.
    const ball = sphereMesh(0.2, [0, 0.2, 0], 24, 32);
    const from = Float32Array.from(ball.positions, (v) => v + 0.01 * random());
    const to = Float32Array.from(from, (v, i) => v + (i % 3 === 0 ? 0.03 : 0) + 0.004 * random());
    const body = buildBody(from, ball.faces);
    refitBody(body, from, to);
    const frame: BodyFrame = { body, from, to, start: 0.25, end: 0.5, travel: 0.01 };
    const tree = new Float64Array(9), brute = new Float64Array(9);
    let worst = 0, hits = 0, mismatched = 0;
    for (let trial = 0; trial < 4000; trial++) {
      const p = [0.6 * random(), 0.2 + 0.6 * random(), 0.6 * random()];
      const a = queryBody(frame, p, 0.05, tree), b = queryBody(frame, p, 0.05, brute, false);
      if (a !== b) mismatched++;
      if (!a || !b) continue;
      hits++;
      // Where two triangles tie, the two searches may settle on either side; the closest point is the same.
      for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(tree[k] - brute[k]));
    }
    check('mesh collider tree query matches brute force', mismatched === 0 && hits > 300 && worst < 1e-9,
      `${hits} of 4000 points within reach, ${mismatched} disagreements, max closest-point difference ${worst.toExponential(2)} ` +
      `(${ball.faces.length / 3} triangles, ${body.nodeCount} nodes)`);

    // Against the exact sphere: the closest point lies on the surface along the radius, the normal points out.
    // The mesh is faceted: its flat triangles sag up to 0.25 mm below the sphere and tilt by up to 3 degrees.
    const rest: BodyFrame = { body: stillBody, from: still.positions, to: still.positions, start: 0, end: 1, travel: 0 };
    let normalError = 0, gapError = 0, inside = 0, found = 0;
    for (let trial = 0; trial < 2000; trial++) {
      const direction = [random(), random(), random()];
      const length = Math.hypot(...direction);
      const distance = 0.2 + 0.03 * random(); // up to 15 mm inside or outside
      const p = direction.map((v, k) => (v / length) * distance + (k === 1 ? 0.2 : 0));
      if (!queryBody(rest, p, 0.03, tree)) continue;
      found++;
      if (distance < 0.2) inside++;
      const gap = (p[0] - tree[0]) * tree[3] + (p[1] - tree[1]) * tree[4] + (p[2] - tree[2]) * tree[5];
      gapError = Math.max(gapError, Math.abs(gap - (distance - 0.2)));
      normalError = Math.max(normalError, 1 - (tree[3] * direction[0] + tree[4] * direction[1] + tree[5] * direction[2]) / length);
    }
    check('mesh collider finds side and distance', found === 2000 && inside > 500 && gapError < 5e-4 && normalError < 0.01,
      `${found} of 2000 points found (${inside} inside the mesh), signed distance within ${(gapError * 1000).toFixed(3)} mm ` +
      `of the exact sphere, normal within ${(Math.acos(1 - normalError) * 180 / Math.PI).toFixed(2)} degrees`);

    // Gradient with a mesh collider in reach (friction off, as in 2).
    {
      const { rest: sheet, faces } = gridCloth(5, 4, 0.3, 0.41);
      const model = buildModel(sheet, faces);
      const x = Float64Array.from(sheet, (v) => v + 0.02 * random());
      const current = Float64Array.from(sheet, (v) => v + 0.02 * random());
      const inertial = Float64Array.from(sheet, (v) => v + 0.02 * random());
      const params = { ...DEFAULT_PARAMS, contactRadius: 0.05 };
      const contacts = bodyContacts(rest, current, params.contactRadius, model.faces);
      const input = {
        model, params, material: { ...DEFAULT_MATERIAL, friction: 0 }, colliders: [], x, inertial, current, body: contacts,
      };
      const gradient = new Float64Array(x.length);
      const withBody = evaluateEnergy(input, gradient);
      const without = evaluateEnergy({ ...input, body: undefined });
      let error = 0, largest = 0;
      for (let i = 0; i < x.length; i++) {
        const h = 1e-6, keep = x[i];
        x[i] = keep + h; const plus = evaluateEnergy(input);
        x[i] = keep - h; const minus = evaluateEnergy(input);
        x[i] = keep;
        error = Math.max(error, Math.abs((plus - minus) / (2 * h) - gradient[i]));
        largest = Math.max(largest, Math.abs(gradient[i]));
      }
      const touching = contacts.hit.reduce((sum, hit) => sum + hit, 0);
      const centres = contacts.faceHit.reduce((sum, hit) => sum + hit, 0);
      check('mesh collider gradient matches finite differences', error / largest < 1e-5 && withBody > without && touching > 5 && centres > 5,
        `max error ${error.toExponential(2)} against gradient magnitude ${largest.toExponential(2)}, ` +
        `${touching} of ${model.vertexCount} vertices and ${centres} of ${model.faceCount} triangle centres near the mesh, ` +
        `contact energy ${(withBody - without).toExponential(2)}`);
    }
  }

  // The drape of test 3 with the sphere given as a mesh that also slides sideways for a while.
  if (part('carry')) {
    const { rest: sheet, faces } = gridCloth(13, 13, 0.5, 0.42);
    const model = buildModel(sheet, faces);
    const solver = new CpuSolver(model, weights, sheet);
    const ground: ColliderData = { kind: ColliderKind.Plane, a: [0, 1, 0], r: 0, motion: [0, 0, 0] };
    const params = { ...DEFAULT_PARAMS };
    let pose = Float32Array.from(still.positions);
    const steps = 300, speed = 0.3; // m/s along x between steps 100 and 200
    let centre = 0;
    for (let s = 0; s < steps; s++) {
      const shift = s >= 100 && s < 200 ? speed * params.dt : 0;
      const next = Float32Array.from(pose, (v, i) => (i % 3 === 0 ? v + shift : v));
      centre += shift;
      refitBody(stillBody, pose, next);
      solver.step(params, DEFAULT_MATERIAL, [ground], { body: stillBody, from: pose, to: next, start: 0, end: 1, travel: shift });
      pose = next;
    }
    const p = solver.positions;
    let finite = true, clearance = Infinity, lowest = Infinity, mean = 0;
    for (let v = 0; v < model.vertexCount; v++) {
      finite &&= Number.isFinite(p[3 * v] + p[3 * v + 1] + p[3 * v + 2]);
      clearance = Math.min(clearance, Math.hypot(p[3 * v] - centre, p[3 * v + 1] - 0.2, p[3 * v + 2]) - 0.2);
      lowest = Math.min(lowest, p[3 * v + 1]);
      mean += p[3 * v] / model.vertexCount;
    }
    check('cloth drapes on a moving mesh collider', finite && clearance > -0.004 && lowest > -0.004 && mean > 0.5 * centre,
      `after ${steps} steps: min clearance ${(clearance * 1000).toFixed(2)} mm to the exact sphere, lowest y ` +
      `${(lowest * 1000).toFixed(1)} mm; the collider moved ${(centre * 1000).toFixed(0)} mm and carried the cloth ${(mean * 1000).toFixed(0)} mm`);
  }
}

process.exit(failures ? 1 : 0);
