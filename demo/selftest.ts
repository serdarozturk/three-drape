/**
 * Open /?selftest to check the WebGPU solver against the CPU reference and time it.
 * Results are printed on the page and stored on window.drapeSelftest.
 */
import { SphereGeometry } from 'three';
import { buildBody, refitBody, type BodyFrame } from '../src/body';
import { countIntersections } from '../src/contact';
import { CpuSolver } from '../src/cpu';
import { GpuSolver } from '../src/gpu/solver';
import { buildModel } from '../src/model';
import { loadWeights } from '../src/weights';
import { ColliderKind, DEFAULT_MATERIAL, DEFAULT_PARAMS, type ColliderData } from '../src/types';

function grid(n: number, side: number, height: number, pinCorners: boolean) {
  const rest = new Float32Array(n * n * 3);
  const pinned = new Uint8Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) rest.set([(i / (n - 1) - 0.5) * side + 0.03, height, (j / (n - 1) - 0.5) * side], 3 * (i * n + j));
  }
  if (pinCorners) pinned[0] = pinned[n - 1] = 1;
  const faces: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    for (let j = 0; j < n - 1; j++) {
      const a = i * n + j, b = a + n;
      faces.push(a, b + 1, b, a, a + 1, b + 1);
    }
  }
  return buildModel(rest, Uint32Array.from(faces), pinned);
}

/** float16 against the float64 CPU reference: allowed difference as a share of the largest movement. */
const HALF_TOLERANCE = 0.05;

export async function run() {
  const report = document.getElementById('report')!;
  report.style.display = 'block';
  const lines: string[] = [];
  const log = (line: string) => {
    lines.push(line);
    report.textContent = lines.join('\n');
  };
  const result: Record<string, unknown> = { done: false };
  Object.assign(window, { drapeSelftest: result });
  try {
    const weights = await loadWeights(`/${new URLSearchParams(location.search).get('weights') ?? 'nedo-weights.bin'}`); // `&weights=` picks another file in public/
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    const f16 = adapter?.features.has('shader-f16') ?? false;
    const device = await adapter?.requestDevice({ requiredFeatures: f16 ? ['shader-f16'] : [] });
    if (!adapter || !device) throw new Error('WebGPU is not available');
    log(`adapter: ${adapter.info?.vendor ?? '?'} ${adapter.info?.architecture ?? ''} ${adapter.info?.description ?? ''}`);
    // Everything is checked in float32 against the CPU reference, then again in float16, where the
    // network's rounding differs and only a loose agreement can be expected.
    const precisions = f16 ? [false, true] : [false];
    const label = (half: boolean) => (half ? 'float16' : 'float32');
    if (!f16) log('shader-f16 is not available: float16 is not tested');
    device.addEventListener('uncapturederror', (event) => log(`GPU ERROR: ${(event as GPUUncapturedErrorEvent).error.message}`));

    const colliders: ColliderData[] = [
      { kind: ColliderKind.Sphere, a: [0, 0.2, 0], r: 0.2, motion: [0.0004, 0, 0] },
      { kind: ColliderKind.Plane, a: [0, 1, 0], r: 0, motion: [0, 0, 0] },
    ];

    // 1. Agreement with the CPU reference on a wrinkled cloth touching the sphere, with pins, wind,
    //    damping and friction all active. A flat cloth in free fall is deliberately avoided: its
    //    gradient is almost zero, so float32 rounding alone decides the optimizer's direction.
    const model = grid(15, 0.5, 0.4005, true);
    const start = Float32Array.from(model.rest, (v, i) => v + 0.002 * Math.sin(i * 1.7));
    // The query radius is given: the automatic one follows the cloth's speed, which the two backends
    // measure differently (the GPU from its readbacks), and the budget of a step follows the radius.
    const params = { ...DEFAULT_PARAMS, adaptiveStart: true, frictionStick: true, triangleContact: true, selfContactQueryRadius: 0.02, dt: 1 / 120, iterations: 4, wind: [1.5, 0, 0.5] as [number, number, number], damping: 0.5, velocitySmoothing: 0.2 };
    for (const half of precisions) {
    const cpu = new CpuSolver(model, weights, start);
    const gpu = await GpuSolver.create(device, model, weights, start, half);
    for (let s = 0; s < 2; s++) {
      cpu.step(params, DEFAULT_MATERIAL, colliders);
      await gpu.step(params, DEFAULT_MATERIAL, colliders);
    }
    const got = await gpu.readPositions();
    let worst = 0, moved = 0;
    for (let i = 0; i < got.length; i++) {
      worst = Math.max(worst, Math.abs(got[i] - cpu.positions[i]));
      moved = Math.max(moved, Math.abs(cpu.positions[i] - start[i]));
    }
    result[`agreement-${label(half)}`] = { maxErrorMm: worst * 1000, movedMm: moved * 1000 };
    log(`${label(half)}: gpu vs cpu after two substeps of 4 iterations: max difference ${(worst * 1000).toExponential(2)} mm ` +
      `(vertices moved up to ${(moved * 1000).toFixed(3)} mm) ${worst < (half ? HALF_TOLERANCE * moved : 1e-6) ? 'PASS' : 'FAIL'}`);

    // Long run on the GPU: the cloth should settle on the sphere without stretching or sinking in.
    const drape = { ...DEFAULT_PARAMS, dt: 1 / 60, iterations: 10 };
    const still: ColliderData[] = [{ ...colliders[0], motion: [0, 0, 0] }, colliders[1]];
    for (let s = 0; s < 120; s++) await gpu.step(drape, DEFAULT_MATERIAL, still);
    const p = await gpu.readPositions();
    let clearance = Infinity, stretch = 0, lowest = Infinity;
    for (let v = 0; v < model.vertexCount; v++) {
      if (model.pinned[v]) continue;
      clearance = Math.min(clearance, Math.hypot(p[3 * v], p[3 * v + 1] - 0.2, p[3 * v + 2]) - 0.2);
      lowest = Math.min(lowest, p[3 * v + 1]);
    }
    for (let e = 0; e < model.edges.length / 2; e++) {
      const a = 3 * model.edges[2 * e], b = 3 * model.edges[2 * e + 1];
      const now = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
      const rest = Math.hypot(model.rest[a] - model.rest[b], model.rest[a + 1] - model.rest[b + 1], model.rest[a + 2] - model.rest[b + 2]);
      stretch = Math.max(stretch, Math.abs(now / rest - 1));
    }
    const settled = p.every(Number.isFinite) && clearance > -0.004 && lowest > -0.004 && stretch < 0.25;
    result[`drape-${label(half)}`] = { clearanceMm: clearance * 1000, lowestMm: lowest * 1000, stretch };
    log(`${label(half)}: gpu drape after 2 s at dt 1/60, 10 iterations: min sphere clearance ${(clearance * 1000).toFixed(2)} mm, ` +
      `lowest y ${(lowest * 1000).toFixed(1)} mm, max edge stretch ${(stretch * 100).toFixed(1)}% ${settled ? 'PASS' : 'FAIL'}`);
    gpu.dispose();
    }

    // 2. Cloth-cloth contact: two free sheets in one mesh over a floor. First the upper one rests
    //    1.5 mm above the lower one with wrinkles, so contact forces and truncation are both active.
    //    (The lower sheet is not pinned: with half the vertices pinned the optimizer becomes erratic.)
    {
      const n = 9, count = n * n;
      const sheet = grid(n, 0.3, 0.3, false);
      const rest = new Float32Array(2 * count * 3);
      rest.set(sheet.rest);
      for (let v = 0; v < count; v++) rest.set([sheet.rest[3 * v] + 0.011, 0.3015, sheet.rest[3 * v + 2] + 0.007], 3 * (count + v));
      const faces = new Uint32Array(2 * sheet.faces.length);
      faces.set(sheet.faces);
      faces.set(sheet.faces.map((i) => i + count), sheet.faces.length);
      const layered = buildModel(rest, faces);
      const floor: ColliderData[] = [{ kind: ColliderKind.Plane, a: [0, 1, 0], r: 0.298, motion: [0, 0, 0] }];
      const wrinkled = Float32Array.from(rest, (v, i) => (i >= 3 * count && i % 3 === 1 ? v + 0.0004 * Math.sin(i * 1.3) : v));
      const contactParams = { ...DEFAULT_PARAMS, frictionStick: true, selfContactQueryRadius: 0.02, iterations: 4 };
      for (const half of precisions) {
      const cpu2 = new CpuSolver(layered, weights, wrinkled);
      const gpu2 = await GpuSolver.create(device, layered, weights, wrinkled, half);
      for (let s = 0; s < 2; s++) {
        cpu2.step(contactParams, DEFAULT_MATERIAL, floor);
        await gpu2.step(contactParams, DEFAULT_MATERIAL, floor);
      }
      const got2 = await gpu2.readPositions();
      let worst2 = 0, moved2 = 0;
      for (let i = 0; i < got2.length; i++) {
        worst2 = Math.max(worst2, Math.abs(got2[i] - cpu2.positions[i]));
        moved2 = Math.max(moved2, Math.abs(cpu2.positions[i] - wrinkled[i]));
      }
      const samePairs = gpu2.contacts.count === cpu2.contacts.count;
      result[`contactAgreement-${label(half)}`] = { maxErrorMm: worst2 * 1000, movedMm: moved2 * 1000, pairs: gpu2.contacts.count, cpuPairs: cpu2.contacts.count };
      log(`${label(half)}: self-contact, gpu vs cpu after two substeps (${gpu2.contacts.count} pairs, cpu ${cpu2.contacts.count}): max difference ` +
        `${(worst2 * 1000).toExponential(2)} mm (moved up to ${(moved2 * 1000).toFixed(3)} mm) ${worst2 < (half ? HALF_TOLERANCE * moved2 : 2e-6) && samePairs ? 'PASS' : 'FAIL'}`);

      // Drop the upper sheet from 3 cm and let it settle for a second.
      const dropped = Float32Array.from(rest, (v, i) => (i >= 3 * count && i % 3 === 1 ? 0.33 : v));
      gpu2.reset(dropped);
      const landing = { ...DEFAULT_PARAMS, iterations: 5 };
      let highest2 = 0;
      for (let s = 0; s < 300; s++) {
        await gpu2.step(landing, DEFAULT_MATERIAL, floor);
        if (s >= 60 && s % 5 === 0) {
          const now = await gpu2.readPositions();
          for (let v = count; v < 2 * count; v++) highest2 = Math.max(highest2, now[3 * v + 1] - 0.3);
        }
      }
      const landed = await gpu2.readPositions();
      let gap = Infinity;
      for (let v = 0; v < count; v++) gap = Math.min(gap, landed[3 * (count + v) + 1] - landed[3 * v + 1]);
      const crossings = countIntersections(layered, landed);
      const ok = landed.every(Number.isFinite) && gap > 0.001 && highest2 < 0.01 && crossings === 0;
      result[`landing-${label(half)}`] = { gapMm: gap * 1000, highestMm: highest2 * 1000, crossings };
      log(`${label(half)}: self-contact, sheet dropped on sheet, 1 s: sheets rest at least ${(gap * 1000).toFixed(2)} mm apart, upper sheet never above ` +
        `${(highest2 * 1000).toFixed(2)} mm after landing, ${crossings} intersections ${ok ? 'PASS' : 'FAIL'}`);
      gpu2.dispose();

      // Part of the upper sheet moves faster than a budget per substep, so the pairs are detected
      // again within the substeps (see REFRESH in src/contact.ts).
      const pushed = new Float32Array(rest.length);
      for (let v = count; v < 2 * count; v++) {
        const along = Math.min(Math.max((rest[3 * v] + 0.05) / 0.1, 0), 1);
        pushed.set([5 * along * along * (3 - 2 * along), 0.6 * along, 0], 3 * v);
      }
      // Once with the one radius of the tests above, once with the automatic radius: one per
      // vertex, by how far it is about to move (see RADII in src/contact.ts).
      for (const own of [false, true]) {
        const stepParams = own ? { ...contactParams, selfContactQueryRadius: 0 } : contactParams;
        const cpu3 = new CpuSolver(layered, weights, wrinkled);
        const gpu3 = await GpuSolver.create(device, layered, weights, wrinkled, half);
        cpu3.reset(wrinkled, pushed);
        gpu3.reset(wrinkled, pushed);
        const before = cpu3.contacts.version;
        for (let s = 0; s < 2; s++) {
          cpu3.step(stepParams, DEFAULT_MATERIAL, floor);
          await gpu3.step(stepParams, DEFAULT_MATERIAL, floor);
        }
        const got3 = await gpu3.readPositions();
        let worst3 = 0, moved3 = 0;
        for (let i = 0; i < got3.length; i++) {
          worst3 = Math.max(worst3, Math.abs(got3[i] - cpu3.positions[i]));
          moved3 = Math.max(moved3, Math.abs(cpu3.positions[i] - wrinkled[i]));
        }
        const cpuDetections = cpu3.contacts.version - before;
        // In half precision the positions differ a little, and with them the radii: a pair at the edge of two radii may be listed on one side only.
        const spare = own && half ? 0.02 * cpu3.contacts.count : 0;
        const same3 = Math.abs(gpu3.contacts.count - cpu3.contacts.count) <= spare && gpu3.detections === cpuDetections && cpuDetections > 2;
        result[`${own ? 'ownRadii' : 'partial'}Agreement-${label(half)}`] = { maxErrorMm: worst3 * 1000, movedMm: moved3 * 1000, pairs: gpu3.contacts.count, cpuPairs: cpu3.contacts.count, detections: gpu3.detections, cpuDetections };
        log(`${label(half)}: self-contact${own ? ', a radius per vertex,' : ''} with detections within the substeps (${gpu3.detections}, cpu ${cpuDetections}; ${gpu3.contacts.count} pairs, cpu ${cpu3.contacts.count}), ` +
          `gpu vs cpu after two substeps: max difference ${(worst3 * 1000).toExponential(2)} mm (moved up to ${(moved3 * 1000).toFixed(3)} mm) ` +
          `${worst3 < (half ? HALF_TOLERANCE : 1e-3) * moved3 && same3 ? 'PASS' : 'FAIL'}`);
        gpu3.dispose();
      }
      }
    }

    // 3. Mesh colliders: the sphere of test 1 as a triangle mesh that moves during the substeps.
    {
      const ball = (segments: number, rings: number) => {
        const geometry = new SphereGeometry(0.2, segments, rings).translate(0, 0.2, 0);
        return { positions: Float32Array.from(geometry.getAttribute('position').array), faces: Array.from(geometry.getIndex()!.array) };
      };
      const { positions: at, faces } = ball(64, 48);
      const moved = Float32Array.from(at, (v, i) => (i % 3 === 0 ? v + 0.0008 : v));
      const body = buildBody(at, faces);
      refitBody(body, at, moved);
      const frames: BodyFrame[] = [0, 1].map((s) => ({ body, from: at, to: moved, start: s / 2, end: (s + 1) / 2, travel: 0.0004 }));
      const floor = [colliders[1]];
      for (const half of precisions) {
        const cpu = new CpuSolver(model, weights, start);
        const gpu = await GpuSolver.create(device, model, weights, start, half);
        for (let s = 0; s < 2; s++) {
          cpu.step(params, DEFAULT_MATERIAL, floor, frames[s]);
          await gpu.step(params, DEFAULT_MATERIAL, floor, frames[s]);
        }
        const got = await gpu.readPositions();
        let worst = 0, travelled = 0;
        for (let i = 0; i < got.length; i++) {
          worst = Math.max(worst, Math.abs(got[i] - cpu.positions[i]));
          travelled = Math.max(travelled, Math.abs(cpu.positions[i] - start[i]));
        }
        result[`meshAgreement-${label(half)}`] = { maxErrorMm: worst * 1000, movedMm: travelled * 1000 };
        log(`${label(half)}: mesh collider (${faces.length / 3} triangles), gpu vs cpu after two substeps: max difference ` +
          `${(worst * 1000).toExponential(2)} mm (moved up to ${(travelled * 1000).toFixed(3)} mm) ` +
          `${worst < (half ? HALF_TOLERANCE * travelled : 2e-6) ? 'PASS' : 'FAIL'}`);

        // Drape for a second while the mesh slides 3 cm sideways under the cloth, then stands still.
        const drape = { ...DEFAULT_PARAMS, iterations: 5 };
        let pose = moved, centre = 0.0008;
        for (let s = 0; s < 300; s++) {
          const shift = s < 150 ? 0.0002 : 0;
          const next = Float32Array.from(pose, (v, i) => (i % 3 === 0 ? v + shift : v));
          centre += shift;
          refitBody(body, pose, next);
          await gpu.step(drape, DEFAULT_MATERIAL, floor, { body, from: pose, to: next, start: 0, end: 1, travel: shift });
          pose = next;
        }
        const p = await gpu.readPositions();
        let clearance = Infinity, lowest = Infinity;
        for (let v = 0; v < model.vertexCount; v++) {
          if (model.pinned[v]) continue;
          clearance = Math.min(clearance, Math.hypot(p[3 * v] - centre, p[3 * v + 1] - 0.2, p[3 * v + 2]) - 0.2);
          lowest = Math.min(lowest, p[3 * v + 1]);
        }
        const ok = p.every(Number.isFinite) && clearance > -0.004 && lowest > -0.004;
        result[`meshDrape-${label(half)}`] = { clearanceMm: clearance * 1000, lowestMm: lowest * 1000 };
        log(`${label(half)}: mesh collider sliding 30 mm under the cloth, 1 s: min clearance to the exact sphere ` +
          `${(clearance * 1000).toFixed(2)} mm, lowest y ${(lowest * 1000).toFixed(1)} mm ${ok ? 'PASS' : 'FAIL'}`);
        gpu.dispose();
      }

      // What the query costs: 4 225 cloth vertices over meshes of growing size, float32, no cloth-cloth contact.
      const big = grid(65, 1.2, 0.62, false);
      const bench = { ...DEFAULT_PARAMS, iterations: 10, selfContact: false };
      const cost: Record<string, number> = {};
      for (const [segments, rings] of [[0, 0], [64, 48], [256, 192], [1024, 512]]) {
        const solver = await GpuSolver.create(device, big, weights, big.rest, precisions[precisions.length - 1]);
        let frame: BodyFrame | undefined, sphere = [...floor, { ...colliders[0], a: [0, 0.3, 0] as [number, number, number], r: 0.3, motion: [0, 0, 0] as [number, number, number] }];
        let triangles = 0;
        if (segments) {
          const mesh = ball(segments, rings);
          const scaled = Float32Array.from(mesh.positions, (v) => v * 1.5);
          const moving = Float32Array.from(scaled, (v, i) => (i % 3 === 0 ? v + 0.0003 : v));
          const large = buildBody(scaled, mesh.faces);
          refitBody(large, scaled, moving);
          frame = { body: large, from: scaled, to: moving, start: 0, end: 1, travel: 0.0003 };
          sphere = floor;
          triangles = mesh.faces.length / 3;
        }
        for (let s = 0; s < 5; s++) await solver.step(bench, DEFAULT_MATERIAL, sphere, frame);
        await solver.readPositions();
        const started = performance.now();
        for (let s = 0; s < 60; s++) await solver.step(bench, DEFAULT_MATERIAL, sphere, frame);
        await solver.readPositions();
        cost[triangles] = (performance.now() - started) / 60;
        solver.dispose();
      }
      result.meshCost = cost;
      log(`mesh collider cost, ${big.vertexCount} cloth vertices, ms per substep of 10 iterations: ` +
        Object.entries(cost).map(([triangles, ms]) => `${Number(triangles) ? `${triangles} triangles` : 'analytic sphere'} ${ms.toFixed(2)}`).join(', '));
    }

    // 4. Timing: substeps of 10 iterations at dt 1/300 on a sheet draping over a sphere, with and
    //    without cloth-cloth contact. GPU work is awaited through the position read-back.
    const timings: Record<string, Record<string, number>> = {};
    for (const n of [32, 48, 64, 96, 128]) {
      const big = grid(n + 1, 1.2, 0.62, false);
      const wide: ColliderData[] = [{ kind: ColliderKind.Sphere, a: [0, 0.3, 0], r: 0.3, motion: [0, 0, 0] }, colliders[1]];
      const measured: Record<string, number> = {};
      let finite = true;
      for (const half of precisions) {
        for (const selfContact of [false, true]) {
          const solver = await GpuSolver.create(device, big, weights, big.rest, half);
          const bench = { ...DEFAULT_PARAMS, iterations: 10, selfContact };
          for (let s = 0; s < 5; s++) await solver.step(bench, DEFAULT_MATERIAL, wide);
          await solver.readPositions();
          const rounds = 60;
          const started = performance.now();
          for (let s = 0; s < rounds; s++) await solver.step(bench, DEFAULT_MATERIAL, wide);
          const positions = await solver.readPositions();
          measured[`${label(half)}${selfContact ? '+contact' : ''}`] = (performance.now() - started) / rounds;
          finite &&= positions.every(Number.isFinite);
          solver.dispose();
        }
      }
      timings[big.vertexCount] = measured;
      log(`${String(big.vertexCount).padStart(6)} vertices, ms per substep of 10 iterations: ` +
        Object.entries(measured).map(([name, ms]) => `${name} ${ms.toFixed(2)}`).join(', ') +
        (finite ? '' : '  (NON-FINITE POSITIONS)'));
    }
    result.timings = timings;
    result.ok = true;
  } catch (error) {
    log(`FAILED: ${error instanceof Error ? error.stack ?? error.message : error}`);
    result.ok = false;
  }
  result.lines = lines;
  result.done = true;
}
