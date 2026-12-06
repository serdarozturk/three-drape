/**
 * Checks for `drape.addMesh` through the public API, on the CPU backend:
 *  1. a skinned mesh is followed as its bones move
 *  2. a mirrored mesh (negative scale) still has its outside outside
 *  3. `margin` moves the contact surface out by that distance
 *  4. SmoothSurface: the finer mesh drawn in place of a cloth
 */
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import { queryBody, type BodyFrame, type BodyMesh } from '../src/body';
import { Drape, SmoothSurface } from '../src/index';
import { parseWeights } from '../src/weights';

const file = readFileSync(new URL('../public/nedo-weights.bin', import.meta.url));
const weights = parseWeights(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
let failures = 0, lastCheck = performance.now();
function check(name: string, ok: boolean, detail: string) {
  const seconds = ((performance.now() - lastCheck) / 1000).toFixed(1);
  lastCheck = performance.now();
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name} (${seconds} s): ${detail}`);
  if (!ok) failures++;
}
type Internals = { body: BodyMesh; bodyFrom: Float32Array; bodyTo: Float32Array };
const frameOf = (drape: Drape): BodyFrame => {
  const { body, bodyFrom, bodyTo } = drape as unknown as Internals;
  return { body, from: bodyFrom, to: bodyTo, start: 0, end: 1, travel: 0 };
};
async function world() {
  const drape = await Drape.create({ weights, backend: 'cpu', params: { iterations: 1 } });
  const sheet = new THREE.Mesh(new THREE.PlaneGeometry(0.1, 0.1, 2, 2));
  sheet.position.set(0, 5, 0); // far from every collider
  await drape.addCloth(sheet);
  return drape;
}

// 1. An arm of two bones: the upper half of a cylinder follows the second bone.
{
  const drape = await world();
  const geometry = new THREE.CylinderGeometry(0.05, 0.05, 0.4, 16, 8);
  const position = geometry.getAttribute('position');
  const indices: number[] = [], skinWeights: number[] = [];
  for (let i = 0; i < position.count; i++) {
    const upper = THREE.MathUtils.clamp(position.getY(i) / 0.1 + 0.5, 0, 1); // blends over the middle 10 cm
    indices.push(0, 1, 0, 0);
    skinWeights.push(1 - upper, upper, 0, 0);
  }
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(indices, 4));
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
  const root = new THREE.Bone(), elbow = new THREE.Bone();
  root.position.y = -0.2;
  elbow.position.y = 0.2;
  root.add(elbow);
  const arm = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  arm.add(root);
  arm.bind(new THREE.Skeleton([root, elbow]));
  const group = new THREE.Group();
  group.position.set(1, 0.5, 0);
  group.add(arm);
  drape.addMesh(arm);
  await drape.step();
  const straight = Float32Array.from(frameOf(drape).to);
  elbow.rotation.z = Math.PI / 3; // nothing renders here, so only the solver can notice
  await drape.step();
  const bent = frameOf(drape).to;
  let bindError = 0, bendError = 0, lowerMoved = 0;
  const expected = new THREE.Vector3(), axis = new THREE.Vector3(0, 0, 1);
  for (let i = 0; i < position.count; i++) {
    expected.fromBufferAttribute(position, i);
    bindError = Math.max(bindError, Math.hypot(straight[3 * i] - expected.x - 1, straight[3 * i + 1] - expected.y - 0.5, straight[3 * i + 2] - expected.z));
    const moved = Math.hypot(bent[3 * i] - straight[3 * i], bent[3 * i + 1] - straight[3 * i + 1], bent[3 * i + 2] - straight[3 * i + 2]);
    if (skinWeights[4 * i + 1] === 0) lowerMoved = Math.max(lowerMoved, moved);
    if (skinWeights[4 * i + 1] === 1) {
      expected.applyAxisAngle(axis, Math.PI / 3); // the elbow sits at the cylinder's centre
      bendError = Math.max(bendError, Math.hypot(bent[3 * i] - expected.x - 1, bent[3 * i + 1] - expected.y - 0.5, bent[3 * i + 2] - expected.z));
    }
  }
  check('skinned mesh collider follows its bones', bindError < 1e-6 && bendError < 1e-6 && lowerMoved < 1e-6,
    `bind pose off by ${bindError.toExponential(1)} m, upper arm after a 60 degree bend off by ${bendError.toExponential(1)} m, ` +
    `lower arm moved ${lowerMoved.toExponential(1)} m`);
}

// 2 and 3. A sphere, mirrored, with and without a margin.
{
  const drape = await world();
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.2, 48, 32));
  ball.scale.x = -1;
  const collider = drape.addMesh(ball);
  await drape.step();
  const out = new Float64Array(9);
  const gapAt = (distance: number) => {
    const p = [0.48 * distance, 0.6 * distance, 0.64 * distance]; // a unit direction
    if (!queryBody(frameOf(drape), p, 0.05, out)) return NaN;
    return (p[0] - out[0]) * out[3] + (p[1] - out[1]) * out[4] + (p[2] - out[2]) * out[5];
  };
  const outside = gapAt(0.21), inside = gapAt(0.19);
  check('mirrored mesh collider keeps its outside', Math.abs(outside - 0.01) < 5e-4 && Math.abs(inside + 0.01) < 5e-4,
    `10 mm outside reads ${(outside * 1000).toFixed(2)} mm, 10 mm inside reads ${(inside * 1000).toFixed(2)} mm`);
  collider.margin = 0.006;
  await drape.step();
  const padded = gapAt(0.21);
  check('margin moves the contact surface out', Math.abs(padded - 0.004) < 5e-4,
    `with a 6 mm margin, 10 mm outside reads ${(padded * 1000).toFixed(2)} mm`);
}

// 4. Drawing a cloth finer than it is simulated.
{
  // A tilted flat sheet stays flat and keeps its outline; a sphere stays a sphere, slightly smaller.
  const sheet = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.6, 5, 3));
  sheet.rotation.set(0.4, 0.2, 0.1);
  sheet.position.set(0.3, 1, -0.2);
  const surface = new SmoothSurface(sheet, 2);
  const fine = surface.mesh.geometry.getAttribute('position');
  let offPlane = 0, outside = 0;
  for (let i = 0; i < fine.count; i++) {
    offPlane = Math.max(offPlane, Math.abs(fine.getZ(i)));
    outside = Math.max(outside, Math.abs(fine.getX(i)) - 0.5, Math.abs(fine.getY(i)) - 0.3);
  }
  const triangles = surface.mesh.geometry.getIndex()!.count / 3;
  const placed = surface.mesh.matrix.elements.every((value, k) => Math.abs(value - sheet.matrixWorld.elements[k]) < 1e-12);
  const ball = new THREE.Mesh(new THREE.IcosahedronGeometry(0.2, 3));
  const round = new SmoothSurface(ball, 1).mesh.geometry.getAttribute('position');
  let nearest = Infinity, farthest = 0;
  for (let i = 0; i < round.count; i++) {
    const radius = Math.hypot(round.getX(i), round.getY(i), round.getZ(i));
    nearest = Math.min(nearest, radius);
    farthest = Math.max(farthest, radius);
  }
  check('smooth surface follows the cloth', offPlane < 1e-6 && outside < 1e-6 && triangles === 30 * 16 && fine.count === 273 && placed
    && nearest > 0.19 && farthest <= 0.2 + 1e-6,
    `flat sheet: ${fine.count} vertices and ${triangles} triangles from 24 and 30, ${offPlane.toExponential(1)} m off its plane; ` +
    `sphere of radius 200 mm: ${(nearest * 1000).toFixed(2)} to ${(farthest * 1000).toFixed(2)} mm`);
}

process.exit(failures ? 1 : 0);
