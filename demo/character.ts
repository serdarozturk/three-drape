/**
 * /?character: a dress on an animated, skinned character.
 *
 * The character (three.js' Xbot, or another figure with Mixamo's bones: the Character choice) is
 * a mesh collider; the dress is a tube fitted around its body. The bodice is pinned and skinned
 * to the same bones as the body under it, the skirt hangs free.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import GUI from 'three/addons/libs/lil-gui.module.min.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { ConvexHull } from 'three/addons/math/ConvexHull.js';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { action, choice, slider, swatches, toggle, type Control } from './panel';
import { Drape, SmoothSurface, cutAlong, splitEdges, layerGarments, type DrapeCloth } from '../src/index';

/** Body parts the dress is fitted around; arms and hands are left out. */
const TORSO = /(Hips|Spine|Spine1|Spine2|LeftUpLeg|RightUpLeg|LeftLeg|RightLeg)$/;
/** Heights in the character's standing pose, in metres. */
const NECKLINE = 1.36;
/**
 * Rows at the top of the dress that are pinned to the body; by default the whole bodice, down to
 * the waist. `?held=2` leaves the rest of the bodice to the solver, as the skirt is: it then
 * collides with the body, but under the arms it has no room between arm and ribs and is dragged.
 */
const HELD_ROWS = Number(new URLSearchParams(location.search).get('held') ?? Infinity);
const WAIST = 1.1;
/** Seconds the arms take to come down onto a newly cut dress. */
const ARMS_DOWN = 1;

interface BodySample {
  /** World position of every torso and leg vertex, and where its skin data lives. */
  positions: Float32Array;
  mesh: THREE.SkinnedMesh[];
  vertex: Uint32Array;
  /** The skin's triangles that lie wholly in the sample, as indices into it. */
  triangles: Uint32Array;
}

function sampleBody(meshes: THREE.SkinnedMesh[], bones = TORSO): BodySample {
  const positions: number[] = [], owner: THREE.SkinnedMesh[] = [], vertex: number[] = [], triangles: number[] = [];
  const point = new THREE.Vector3();
  for (const mesh of meshes) {
    const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
    const sampled = new Int32Array(skinIndex.count).fill(-1);
    for (let i = 0; i < skinIndex.count; i++) {
      let best = 0;
      for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
      if (!bones.test(mesh.skeleton.bones[skinIndex.getComponent(i, best)].name)) continue;
      mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld);
      sampled[i] = owner.length;
      positions.push(point.x, point.y, point.z);
      owner.push(mesh);
      vertex.push(i);
    }
    const index = mesh.geometry.getIndex();
    for (let t = 0; t + 2 < (index ? index.count : skinIndex.count); t += 3) {
      const a = sampled[index ? index.getX(t) : t], b = sampled[index ? index.getX(t + 1) : t + 1], c = sampled[index ? index.getX(t + 2) : t + 2];
      if (a >= 0 && b >= 0 && c >= 0) triangles.push(a, b, c);
    }
  }
  return { positions: Float32Array.from(positions), mesh: owner, vertex: Uint32Array.from(vertex), triangles: Uint32Array.from(triangles) };
}

/**
 * Where the top of the dress goes on a figure standing with its arms out. At the sides it passes
 * under the arms, so no higher than that; in front it goes over the fullest part of the chest
 * (3 cm above the point of the trunk that is furthest forward). Neither is lower than NECKLINE.
 */
function necklineOf(meshes: THREE.SkinnedMesh[]) {
  const point = new THREE.Vector3();
  let armpit = Infinity, forward = -Infinity, fullest = 0;
  for (const mesh of meshes) {
    const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
    for (let i = 0; i < skinIndex.count; i++) {
      let best = 0;
      for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
      const name = mesh.skeleton.bones[skinIndex.getComponent(i, best)].name;
      const arm = /(Left|Right)Arm$/.test(name);
      if (!arm && !/Spine\d?$/.test(name)) continue;
      mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld);
      if (arm) armpit = Math.min(armpit, point.y);
      else if (point.z > forward) { forward = point.z; fullest = point.y; }
    }
  }
  const sides = Math.max(NECKLINE, Math.min(fullest + 0.03, armpit - 0.01));
  return { sides, front: Math.max(sides, fullest + 0.03) };
}

/** Outline of the body at one height: a centre and the largest radius in each direction around it. */
function bodyRing(body: BodySample, height: number, segments: number) {
  const { positions, triangles } = body;
  const band = 0.02;
  // The skin near that height: its vertices within 2 cm, and where its triangles cross the
  // height, every 4 mm along the crossing. The vertices alone leave a coarse skin (a leg with
  // its vertices 8 cm apart) with directions in which nothing is seen, and the dress was then
  // cut through the leg there.
  const near: number[] = [];
  let vertices = 0;
  for (let i = 0; i < positions.length; i += 3) {
    if (Math.abs(positions[i + 1] - height) <= band) near.push(positions[i], positions[i + 2]);
  }
  vertices = near.length / 2;
  const ends: number[] = [];
  for (let t = 0; t < triangles.length; t += 3) {
    ends.length = 0;
    for (let k = 0; k < 3; k++) {
      const a = 3 * triangles[t + k], b = 3 * triangles[t + ((k + 1) % 3)];
      const ya = positions[a + 1] - height, yb = positions[b + 1] - height;
      if (ya > 0 === yb > 0) continue;
      const f = ya / (ya - yb);
      ends.push(positions[a] + f * (positions[b] - positions[a]), positions[a + 2] + f * (positions[b + 2] - positions[a + 2]));
    }
    if (ends.length < 4) continue;
    const steps = Math.max(1, Math.ceil(Math.hypot(ends[2] - ends[0], ends[3] - ends[1]) / 0.004));
    for (let step = 0; step <= steps; step++) {
      near.push(ends[0] + ((ends[2] - ends[0]) * step) / steps, ends[1] + ((ends[3] - ends[1]) * step) / steps);
    }
  }
  // The centre is that of the vertices, as long as there are any.
  const centred = vertices > 0 ? 2 * vertices : near.length;
  let cx = 0, cz = 0;
  for (let i = 0; i < centred; i += 2) { cx += near[i]; cz += near[i + 1]; }
  const count = near.length / 2;
  cx /= Math.max(centred / 2, 1); cz /= Math.max(centred / 2, 1);
  const radius = new Float32Array(segments).fill(-1);
  for (let i = 0; i < near.length; i += 2) {
    const dx = near[i] - cx, dz = near[i + 1] - cz;
    const bin = Math.floor(((Math.atan2(dz, dx) / (2 * Math.PI) + 1) % 1) * segments) % segments;
    radius[bin] = Math.max(radius[bin], Math.hypot(dx, dz));
  }
  // Directions that look between the legs see nothing: bridge them from their neighbours.
  for (let s = 0; s < segments; s++) {
    if (radius[s] >= 0) continue;
    let before = 1, after = 1;
    while (before < segments && radius[(s - before + segments) % segments] < 0) before++;
    while (after < segments && radius[(s + after) % segments] < 0) after++;
    const a = radius[(s - before + segments) % segments], b = radius[(s + after) % segments];
    radius[s] = -2 - (a * after + b * before) / (before + after); // marked, so it is not used as a neighbour
  }
  for (let s = 0; s < segments; s++) if (radius[s] < -1) radius[s] = -2 - radius[s];
  // Round the outline off without ever going inside it.
  let smooth = Float32Array.from(radius);
  for (let pass = 0; pass < 6; pass++) {
    smooth = smooth.map((_, s) => Math.max(radius[s],
      0.25 * smooth[(s + segments - 1) % segments] + 0.5 * smooth[s] + 0.25 * smooth[(s + 1) % segments]));
  }
  return { cx, cz, radius: smooth, found: count > 0 };
}

/**
 * The solver's cost grows with the number of dress vertices, so the lower settings simulate a
 * coarser dress and draw it subdivided (see SmoothSurface): `segments` around the waist, `smooth`
 * levels of subdivision for drawing.
 */
// The page starts at `medium`: `high` keeps a laptop's GPU busy all the time.
const DEFAULT_QUALITY = 'medium';
const QUALITY: Record<string, { segments: number; smooth: number }> = {
  low: { segments: 32, smooth: 2 },
  medium: { segments: 40, smooth: 1 },
  high: { segments: 56, smooth: 1 },
};

/**
 * Some figures are modelled standing on the balls of their feet, as in heeled shoes, and the
 * motions are made for flat feet: every clip then walks on tiptoe. This turns each foot about its
 * ankle until the heel is as low as the ball, and the toes back by as much so that they stay on
 * the ground, in the pose the figure is in (its rest pose, which the motions are carried over
 * from). A foot that is flat already is not turned. The hips are then moved so that the figure
 * stands on the ground its root is on.
 */
function standFlat(root: THREE.Object3D) {
  root.updateMatrixWorld(true);
  const meshes: THREE.SkinnedMesh[] = [];
  root.traverse((object) => (object as THREE.SkinnedMesh).isSkinnedMesh && meshes.push(object as THREE.SkinnedMesh));
  const point = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
  // The lowest point of what the bones named by `part` move most, as the vertices are now.
  const lowest = (part: RegExp, where?: (at: THREE.Vector3) => boolean) => {
    let low = Infinity;
    for (const mesh of meshes) {
      mesh.skeleton.update();
      const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
      for (let i = 0; i < skinIndex.count; i++) {
        let best = 0;
        for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
        if (!part.test(mesh.skeleton.bones[skinIndex.getComponent(i, best)].name)) continue;
        mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld);
        if (!where || where(point)) low = Math.min(low, point.y);
      }
    }
    return low;
  };
  const turn = (bone: THREE.Object3D, axis: THREE.Vector3, angle: number) => {
    const world = bone.getWorldQuaternion(new THREE.Quaternion());
    const above = bone.parent!.getWorldQuaternion(new THREE.Quaternion());
    bone.quaternion.copy(above.invert()).multiply(new THREE.Quaternion().setFromAxisAngle(axis, angle)).multiply(world);
    root.updateMatrixWorld(true);
  };
  for (const side of ['Left', 'Right']) {
    let foot: THREE.Object3D | undefined, toes: THREE.Object3D | undefined;
    root.traverse((object) => {
      if (new RegExp(`${side}Foot$`).test(object.name)) foot = object;
      if (new RegExp(`${side}ToeBase$`).test(object.name)) toes = object;
    });
    if (!foot || !toes) continue;
    const ankle = foot.getWorldPosition(new THREE.Vector3());
    const forward = toes.getWorldPosition(new THREE.Vector3()).sub(ankle).setY(0).normalize();
    const axis = new THREE.Vector3().crossVectors(forward, up).normalize(); // turning about it lifts the toes
    const footPart = new RegExp(`${side}Foot$`), toePart = new RegExp(`${side}Toe`);
    // How much higher the heel stands than the ball, with the foot turned by `angle` and the toes back.
    const footRest = foot.quaternion.clone(), toesRest = toes.quaternion.clone();
    const pose = (angle: number) => {
      foot!.quaternion.copy(footRest);
      toes!.quaternion.copy(toesRest);
      root.updateMatrixWorld(true);
      turn(foot!, axis, angle);
      turn(toes!, axis, -angle);
    };
    const heelOverBall = (angle: number) => {
      pose(angle);
      const heel = lowest(footPart, (at) => at.clone().sub(foot!.getWorldPosition(new THREE.Vector3())).dot(forward) < 0);
      return heel - lowest(toePart);
    };
    if (!(heelOverBall(0) > 0.005)) { pose(0); continue; } // flat already (or no toes to go by)
    let low = 0, high = Math.PI / 3;
    for (let step = 0; step < 12; step++) {
      const middle = 0.5 * (low + high);
      if (heelOverBall(middle) > 0) low = middle; else high = middle;
    }
    pose(0.5 * (low + high));
  }
  // Back onto the ground: the hips come down by what the soles now stand above it.
  let hips: THREE.Object3D | undefined;
  root.traverse((object) => { if (!hips && /Hips$/.test(object.name)) hips = object; });
  const height = lowest(/./);
  if (hips && Number.isFinite(height)) {
    const at = hips.getWorldPosition(new THREE.Vector3());
    at.y -= height - root.getWorldPosition(new THREE.Vector3()).y;
    hips.position.copy(hips.parent!.worldToLocal(at));
    root.updateMatrixWorld(true);
  }
}

/**
 * Make a clip end where it starts. The run's last key has the right forearm 5 degrees (the left
 * 1.5) off its first key, so every 0.7 s, when the clip starts over, the hands jump some
 * centimetres in one frame. The difference is spread over the clip's last keys: each gets a
 * growing share of the turn (or the shift) that takes the last key onto the first. Tracks that
 * already close, or end far from where they start (not a loop), are left alone.
 */
/**
 * Put a figure into the pose another one rests in. The motions are carried over as turns from
 * the rest pose, which is taken to be the same in both: a figure rigged with its arms half down
 * and its feet apart (an A pose) would dance with its arms that much lower and its feet that
 * much wider. Each bone, from the hips out, is turned the short way so that it points at its
 * next bone as the same bone of `like` does. The skin follows, since its binding is left alone.
 */
function matchRest(root: THREE.Object3D, like: THREE.Object3D) {
  const named = (from: THREE.Object3D) => {
    const bones = new Map<string, THREE.Object3D>();
    from.traverse((object) => { if ((object as THREE.Bone).isBone) bones.set(object.name, object); });
    return bones;
  };
  const theirs = named(like);
  // The bone a bone points at: the one on the middle line if there is one (the spine from the
  // hips, the neck from the chest), the middle finger from the hand, else the only or first one.
  const next = (bone: THREE.Object3D) => {
    const both = bone.children.filter((child) => (child as THREE.Bone).isBone && theirs.get(bone.name)?.children.some((other) => other.name === child.name));
    return both.find((child) => !/(Left|Right)/.test(child.name)) ?? both.find((child) => /Middle/.test(child.name)) ?? both[0];
  };
  const pointing = (bone: THREE.Object3D, to: THREE.Object3D) => to.getWorldPosition(new THREE.Vector3()).sub(bone.getWorldPosition(new THREE.Vector3())).normalize();
  like.updateMatrixWorld(true);
  const turn = new THREE.Quaternion(), above = new THREE.Quaternion();
  const walk = (bone: THREE.Object3D) => {
    const to = next(bone), model = theirs.get(bone.name);
    if (to && model) {
      root.updateMatrixWorld(true);
      turn.setFromUnitVectors(pointing(bone, to), pointing(model, model.children.find((child) => child.name === to.name)!));
      bone.parent!.getWorldQuaternion(above);
      bone.quaternion.premultiply(above).premultiply(turn).premultiply(above.invert());
    }
    for (const child of bone.children) if ((child as THREE.Bone).isBone) walk(child);
  };
  root.traverse((object) => { if ((object as THREE.Bone).isBone && !(object.parent as THREE.Bone).isBone) walk(object); });
  root.updateMatrixWorld(true);
}

function closeLoop(clip: THREE.AnimationClip, keys = 6) {
  const first = new THREE.Quaternion(), last = new THREE.Quaternion(), fix = new THREE.Quaternion();
  const part = new THREE.Quaternion(), none = new THREE.Quaternion(), key = new THREE.Quaternion();
  for (const track of clip.tracks) {
    const count = track.times.length, size = track.getValueSize(), values = track.values;
    const spread = Math.min(keys, count - 1);
    if (spread < 1) continue;
    const share = (k: number) => {
      const t = (k - (count - 1 - spread)) / spread; // 0 on the last untouched key, 1 on the last key
      return t * t * (3 - 2 * t);
    };
    if (track instanceof THREE.QuaternionKeyframeTrack) {
      first.fromArray(values, 0);
      last.fromArray(values, 4 * (count - 1));
      const gap = first.angleTo(last);
      if (gap < 1e-4 || gap > 0.5) continue;
      fix.copy(first).multiply(last.invert());
      for (let k = count - spread; k < count; k++) {
        part.slerpQuaternions(none, fix, share(k));
        key.fromArray(values, 4 * k).premultiply(part).normalize().toArray(values, 4 * k);
      }
    } else if (track instanceof THREE.VectorKeyframeTrack) {
      const gap = Array.from({ length: size }, (_, c) => values[c] - values[size * (count - 1) + c]);
      const length = Math.hypot(...gap), extent = Math.hypot(...values.slice(0, size)) + 1e-9;
      if (length < 1e-6 * extent || length > 0.2 * extent) continue;
      for (let k = count - spread; k < count; k++) {
        for (let c = 0; c < size; c++) values[size * k + c] += share(k) * gap[c];
      }
    }
  }
}

interface DressShape { segments: number; hem: number; flare: number; ease: number; neckline: number; front?: number; held?: number }

/** A tube around the body from the neckline to the hem; rows above the waist are the bodice. */
function buildDress(body: BodySample, shape: DressShape) {
  const { segments, hem, flare, ease, neckline } = shape;
  const front = shape.front ?? neckline;
  const band = neckline < NECKLINE ? 0.003 : 0.008; // a waistband under a shirt lies closer to the body
  const spacing = (2 * Math.PI * 0.16) / segments; // about square cells at the waist
  const rows = Math.max(4, Math.round((neckline - hem) / spacing));
  const positions = new Float32Array((rows + 1) * segments * 3);
  const pinned: number[] = [];
  const held = shape.held ?? Infinity; // rows from the top that are pinned
  let above = 0; // rows of the bodice
  const waist = bodyRing(body, WAIST, segments);
  for (let r = 0; r <= rows; r++) {
    const level = neckline + ((hem - neckline) * r) / rows;
    const bodice = level >= WAIST - 1e-6;
    const flat = bodyRing(body, level, segments);
    for (let s = 0; s < segments; s++) {
      const angle = ((s + 0.5) / segments) * 2 * Math.PI;
      // The top edge rises from the sides to `front` (the figure faces +z), and the rows of the
      // bodice under it by as much as they are above the waist.
      const rise = bodice ? (front - neckline) * Math.max(0, Math.sin(angle)) ** 2 * (level - WAIST) / (neckline - WAIST) : 0;
      const height = level + rise;
      const ring = rise > 1e-4 ? bodyRing(body, height, segments) : flat;
      let radius = ring.radius[s] + (bodice ? band : ease);
      let cx = ring.cx, cz = ring.cz;
      if (!bodice) {
        // The skirt opens like a cone from the waist and never comes closer to the legs than `ease`.
        const cone = waist.radius[s] + band + flare * (WAIST - height);
        const ox = ring.cx + radius * Math.cos(angle) - waist.cx, oz = ring.cz + radius * Math.sin(angle) - waist.cz;
        radius = Math.max(cone, Math.hypot(ox, oz));
        cx = waist.cx; cz = waist.cz;
      }
      const at = r * segments + s;
      positions.set([cx + radius * Math.cos(angle), height, cz + radius * Math.sin(angle)], 3 * at);
      if (bodice) { above = r + 1; if (r < held) pinned.push(at); }
    }
  }
  const index: number[] = [];
  for (let r = 0; r < rows; r++) {
    for (let s = 0; s < segments; s++) {
      const a = r * segments + s, b = r * segments + ((s + 1) % segments), c = a + segments, d = b + segments;
      // Alternate the diagonal so the cloth has no preferred direction.
      if ((r + s) % 2) index.push(a, c, b, b, c, d); else index.push(a, c, d, a, d, b);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return { geometry, pinned, rows, above };
}

/**
 * Two shoulder straps for a dress: from its top edge in front, over the shoulder, to its top edge
 * behind, lying on the skin. Each follows the outline of the trunk where the upright plane at
 * `side` from the middle cuts it (`trunk` is the skin without the arms, `top` the dress's top row).
 * They are drawn, not simulated: the caller lets them ride on the body as the pinned bodice does.
 */
function buildStraps(trunk: BodySample, top: ArrayLike<number>, side: number, width = 0.014) {
  const { positions, triangles } = trunk;
  const out: number[] = [], index: number[] = [];
  let mz = 0;
  for (let i = 0; i < top.length; i += 3) mz += top[i + 2] / (top.length / 3);
  for (const x of [-side, side]) {
    // Where the strap leaves the dress: the top row's vertex nearest to the plane, in front and behind.
    const ends = [1, -1].map((face) => {
      let best = -1;
      for (let i = 0; i < top.length; i += 3) {
        if ((top[i + 2] - mz) * face <= 0) continue;
        if (best < 0 || Math.abs(top[i] - x) < Math.abs(top[best] - x)) best = i;
      }
      return best < 0 ? null : { y: top[best + 1], z: top[best + 2] };
    });
    const [front, back] = ends;
    if (!front || !back) continue;
    // The trunk's outline in that plane, above the dress: by direction about a point between the
    // two ends (0 is forward, a quarter turn is up), the furthest skin.
    const cy = Math.min(front.y, back.y) - 0.02, cz = 0.5 * (front.z + back.z);
    const BINS = 48, radius = new Float32Array(BINS).fill(-1);
    const see = (z: number, y: number) => {
      const angle = Math.atan2(y - cy, z - cz);
      if (angle < 0) return;
      const bin = Math.min(BINS - 1, Math.floor((angle / Math.PI) * BINS));
      radius[bin] = Math.max(radius[bin], Math.hypot(z - cz, y - cy));
    };
    const cross: number[] = [];
    for (let t = 0; t < triangles.length; t += 3) {
      cross.length = 0;
      for (let k = 0; k < 3; k++) {
        const a = 3 * triangles[t + k], b = 3 * triangles[t + ((k + 1) % 3)];
        const xa = positions[a] - x, xb = positions[b] - x;
        if (xa > 0 === xb > 0) continue;
        const f = xa / (xa - xb);
        cross.push(positions[a + 2] + f * (positions[b + 2] - positions[a + 2]), positions[a + 1] + f * (positions[b + 1] - positions[a + 1]));
      }
      if (cross.length < 4) continue;
      const steps = Math.max(1, Math.ceil(Math.hypot(cross[2] - cross[0], cross[3] - cross[1]) / 0.004));
      for (let step = 0; step <= steps; step++) see(cross[0] + ((cross[2] - cross[0]) * step) / steps, cross[1] + ((cross[3] - cross[1]) * step) / steps);
    }
    const from = Math.atan2(front.y - cy, front.z - cz), to = Math.atan2(back.y - cy, back.z - cz);
    const line: number[] = [front.z, front.y];
    for (let bin = 0; bin < BINS; bin++) {
      const angle = ((bin + 0.5) / BINS) * Math.PI;
      if (angle <= from + 0.06 || angle >= to - 0.06) continue;
      // A direction in which no skin was seen takes the nearest one's.
      let r = -1;
      for (let reach = 0; reach < BINS && r < 0; reach++) r = Math.max(radius[Math.min(BINS - 1, bin + reach)], radius[Math.max(0, bin - reach)]);
      if (r < 0) continue;
      line.push(cz + (r + 0.004) * Math.cos(angle), cy + (r + 0.004) * Math.sin(angle));
    }
    line.push(back.z, back.y);
    if (line.length < 8) continue;
    // Smoothed twice, the ends held, so that a coarse skin does not show as corners in the strap.
    for (let pass = 0; pass < 2; pass++) {
      const was = line.slice();
      for (let i = 2; i < line.length - 2; i++) line[i] = 0.25 * was[i - 2] + 0.5 * was[i] + 0.25 * was[i + 2];
    }
    const base = out.length / 3;
    for (let i = 0; i < line.length; i += 2) out.push(x - 0.5 * width, line[i + 1], line[i], x + 0.5 * width, line[i + 1], line[i]);
    for (let i = 0; i + 2 < line.length; i += 2) {
      const a = base + i, b = a + 1, c = a + 2, d = a + 3;
      index.push(a, c, b, b, c, d);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(out), 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}

/**
 * A short-sleeved shirt made the way a real one is: a front and a back panel cut flat from the
 * same T-shaped pattern (the body and both sleeves in one piece, for a figure with the arms out to
 * the sides) and sewn together along the sides, under and over the sleeves and over the shoulders.
 * The neck, the sleeve ends and the hem stay open.
 *
 * Sewing is sharing vertices: both panels are cut on the same grid, so their seam vertices coincide
 * and each pair becomes one vertex. `rest` is the two flat panels lying on each other (1 mm apart
 * away from the seams, so that only seam vertices are welded): that is the shape the cloth wants.
 * `worn` is where it starts, wrapped around the body: the body part around an ellipse about the
 * spine, the sleeves around a tube about the arm, the part above the arms over the shoulders. The
 * solver takes it from there. `hung` are the shoulder seams' vertices next to the neck, for the
 * caller to pin: left free, the shirt slid off a shoulder in some runs.
 */
function buildShirt(spacing: number, arm: THREE.Vector3, hem: number) {
  const HALF = 0.22, RISE = 0.1, SLEEVE = 0.25, NECK = 0.075;
  const armpit = arm.y - RISE, top = arm.y + RISE;
  const nx = 2 * Math.round(SLEEVE / spacing), ny = Math.round((top - hem) / spacing);
  const dx = (2 * SLEEVE) / nx, dy = (top - hem) / ny;
  const inside = (i: number, j: number, neckDepth: number) => {
    if (i < 0 || j < 0 || i >= nx || j >= ny) return false;
    const x = -SLEEVE + (i + 0.5) * dx, y = hem + (j + 0.5) * dy;
    if (Math.abs(x) > HALF && y < armpit) return false;
    if (neckDepth === 0) return true;
    // Only cells wholly inside the neckline are cut away, so that a coarse grid makes the opening
    // smaller and not larger: through a larger one the shirt slid off the shoulders in the run.
    for (const cx of [x - dx / 2, x + dx / 2]) {
      for (const cy of [y - dy / 2, y + dy / 2]) if ((cx / NECK) ** 2 + ((top - cy) / neckDepth) ** 2 > 1) return true;
    }
    return false;
  };
  // A seam vertex lies on the outline of the T, but not on the hem or a sleeve end.
  const seam = (i: number, j: number) => {
    if (j === 0 || i === 0 || i === nx) return false;
    const around = [inside(i - 1, j - 1, 0), inside(i, j - 1, 0), inside(i - 1, j, 0), inside(i, j, 0)];
    return around.some((cell) => cell) && !around.every((cell) => cell);
  };
  const smooth = (from: number, to: number, value: number) => {
    const t = Math.min(1, Math.max(0, (value - from) / (to - from)));
    return t * t * (3 - 2 * t);
  };
  const radius = (2 * RISE) / Math.PI; // of the sleeve tube: half its circumference is the sleeve's height
  const wear = (x: number, y: number, side: number) => {
    const sleeve = smooth(0.15, 0.23, Math.abs(x)) * smooth(armpit - 0.06, armpit, y);
    const around = Math.min(1, Math.max(-1, x / HALF)) * Math.PI / 2;
    const over = y > arm.y ? Math.min(1, (y - arm.y) / RISE) * Math.PI / 2 : 0;
    const body = [0.165 * Math.sin(around), y > arm.y ? arm.y + 0.055 * Math.sin(over) : y, side * 0.12 * Math.cos(around) * Math.cos(over)];
    const turn = Math.min(1, Math.max(-1, (y - arm.y) / RISE)) * Math.PI / 2;
    const tube = [x, arm.y + radius * Math.sin(turn), arm.z + side * radius * Math.cos(turn)];
    return body.map((value, c) => value + sleeve * (tube[c] - value));
  };
  const rest: number[] = [], worn: number[] = [], index: number[] = [], hung: number[] = [];
  const ids = [new Map<number, number>(), new Map<number, number>()];
  const vertex = (panel: number, i: number, j: number) => {
    const key = j * (nx + 1) + i, sewn = seam(i, j);
    const own = ids[sewn ? 0 : panel];
    let id = own.get(key);
    if (id === undefined) {
      id = rest.length / 3;
      own.set(key, id);
      const x = -SLEEVE + i * dx, y = hem + j * dy, side = panel ? -1 : 1;
      rest.push(x, y, sewn ? 0 : side * 0.001);
      worn.push(...wear(x, y, side));
      if (sewn && j === ny && Math.abs(x) < 0.12) hung.push(id);
    }
    return id;
  };
  for (let panel = 0; panel < 2; panel++) {
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        if (!inside(i, j, panel ? 0.035 : 0.075)) continue;
        const a = vertex(panel, i, j), b = vertex(panel, i + 1, j), c = vertex(panel, i, j + 1), d = vertex(panel, i + 1, j + 1);
        const quad = (i + j) % 2 ? [a, b, c, b, d, c] : [a, b, d, a, d, c];
        // The back panel is seen from behind.
        for (let k = 0; k < 6; k += 3) index.push(quad[k], quad[k + (panel ? 2 : 1)], quad[k + (panel ? 1 : 2)]);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(rest, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return { geometry, worn: Float32Array.from(worn), hung };
}
/**
 * The shirt's own collider contact radius: it settles about 0.9 of it outside the collision margin,
 * over the waistband. With 12 mm the cloth under the arm had no room between arm and ribs in the
 * run, and the arms came out of the sleeves.
 */
const SHIRT_CONTACT = 0.004;

/** Pinned dress vertices ride on the body: each copies the skin weights of the body vertex nearest to it. */
class Attachment {
  private local: Float32Array;
  private bones: THREE.Bone[][] = [];
  private inverses: THREE.Matrix4[][] = [];
  private weights: Float32Array;
  private blend = new THREE.Matrix4();
  private part = new THREE.Matrix4();
  private point = new THREE.Vector3();

  constructor(private indices: number[], positions: ArrayLike<number>, body: BodySample) {
    this.local = new Float32Array(indices.length * 3);
    this.weights = new Float32Array(indices.length * 4);
    indices.forEach((vertex, n) => {
      const x = positions[3 * vertex], y = positions[3 * vertex + 1], z = positions[3 * vertex + 2];
      let best = 0, bestSq = Infinity;
      for (let i = 0; i < body.vertex.length; i++) {
        const d = (body.positions[3 * i] - x) ** 2 + (body.positions[3 * i + 1] - y) ** 2 + (body.positions[3 * i + 2] - z) ** 2;
        if (d < bestSq) { bestSq = d; best = i; }
      }
      const mesh = body.mesh[best], v = body.vertex[best];
      const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
      this.bones.push([0, 1, 2, 3].map((k) => mesh.skeleton.bones[skinIndex.getComponent(v, k)]));
      this.inverses.push([0, 1, 2, 3].map((k) => mesh.skeleton.boneInverses[skinIndex.getComponent(v, k)]));
      for (let k = 0; k < 4; k++) this.weights[4 * n + k] = skinWeight.getComponent(v, k);
      // Undo the current pose, so the vertex can be posed again later.
      this.point.set(x, y, z).applyMatrix4(this.matrix(n).invert()).toArray(this.local, 3 * n);
    });
  }

  private matrix(n: number) {
    const e = this.blend.elements.fill(0);
    for (let k = 0; k < 4; k++) {
      const weight = this.weights[4 * n + k];
      if (weight === 0) continue;
      const p = this.part.multiplyMatrices(this.bones[n][k].matrixWorld, this.inverses[n][k]).elements;
      for (let i = 0; i < 16; i++) e[i] += weight * p[i];
    }
    return this.blend;
  }

  /** Let go of the vertices that `kept` does not accept: they are pins no longer (see `cutDress`). */
  keep(kept: (vertex: number) => boolean) {
    const stay = this.indices.map((vertex, n) => (kept(vertex) ? n : -1)).filter((n) => n >= 0);
    this.local = Float32Array.from(stay.flatMap((n) => [...this.local.subarray(3 * n, 3 * n + 3)]));
    this.weights = Float32Array.from(stay.flatMap((n) => [...this.weights.subarray(4 * n, 4 * n + 4)]));
    this.bones = stay.map((n) => this.bones[n]);
    this.inverses = stay.map((n) => this.inverses[n]);
    this.indices = stay.map((n) => this.indices[n]);
  }

  /** Write where the bones have the vertices now into `positions`. */
  place(positions: Float32Array) {
    this.indices.forEach((vertex, n) => {
      this.point.fromArray(this.local, 3 * n).applyMatrix4(this.matrix(n)).toArray(positions, 3 * vertex);
    });
  }

  /** Move the pins to where the bones are now. */
  apply(cloth: DrapeCloth) {
    this.indices.forEach((vertex, n) => {
      cloth.setPinPosition(vertex, this.point.fromArray(this.local, 3 * n).applyMatrix4(this.matrix(n)));
    });
  }
}

/** Where the demo lives on the page: the canvas goes into `stage`, the simple controls into `controls`. */
export interface Widget {
  stage: HTMLElement;
  stats: HTMLElement;
  status: HTMLElement;
  controls: HTMLElement;
}

/**
 * `?tour=1`: the demo plays itself, for a recording. A shot is who wears what, the motion, the
 * wind, how long, and the camera from one place to another (where it is, then what it looks at).
 * A shot of another figure starts the demo over, so where the tour is lives out here.
 */
interface TourShot {
  figure: string; style: 'classic' | 'slip'; shirt?: boolean; play: string; seconds: number;
  wind?: [number, number]; from: number[]; to: number[]; caption?: string; cut?: boolean;
}
const TOUR: TourShot[] = [
  { figure: 'elf', style: 'slip', play: 'salsa', seconds: 8, from: [0.3, 1.45, 1.1, 0, 1.3, 0], to: [1.3, 1.2, 2.6, 0, 0.95, 0], caption: 'A dress simulated live, in the browser' },
  { figure: 'elf', style: 'slip', play: 'idle', seconds: 6, wind: [0, 8], from: [-1.6, 1.1, 2.4, 0, 0.9, 0], to: [-0.9, 1.0, 2.0, 0, 0.85, 0], caption: 'Wind' },
  { figure: 'xbot', style: 'classic', shirt: true, play: 'idle', seconds: 2.5, cut: true, from: [0.5, 1.3, 2.4, 0, 1.1, 0], to: [0, 1.2, 2.1, 0, 1.1, 0], caption: 'Cut it open' },
  { figure: 'xbot', style: 'classic', shirt: true, play: 'walk', seconds: 4, wind: [0, 3], from: [0, 1.2, 2.1, 0, 1.1, 0], to: [1.0, 1.1, 2.8, 0, 0.95, 0], caption: 'Cut it open' },
  { figure: 'xbot', style: 'classic', shirt: true, play: 'run', seconds: 4, wind: [3, 3], from: [1.0, 1.1, 2.8, 0, 0.95, 0], to: [-0.9, 1.0, 2.7, 0, 0.95, 0], caption: 'Cut it open' },
  { figure: 'xbot', style: 'classic', play: 'walk', seconds: 4, wind: [2, 2], from: [0, 1.0, 3.0, 0, 0.9, 0], to: [0.8, 1.0, 2.7, 0, 0.9, 0], caption: 'Cut around any figure' },
  { figure: 'woman', style: 'classic', play: 'walk', seconds: 4, wind: [2, 2], from: [0.8, 1.0, 2.7, 0, 0.9, 0], to: [1.4, 1.1, 2.2, 0, 0.9, 0], caption: 'Cut around any figure' },
  { figure: 'elf', style: 'classic', play: 'run', seconds: 5, wind: [3, 3], from: [1.4, 1.1, 2.2, 0, 0.9, 0], to: [-1.2, 0.7, 2.4, 0, 0.9, 0], caption: 'Cut around any figure' },
  { figure: 'woman', style: 'slip', play: 'salsa', seconds: 8, from: [-1.5, 0.6, 3.0, 0, 0.9, 0], to: [1.3, 1.3, 2.9, 0, 0.95, 0], caption: 'three-drape' },
];
let tourShot = -1; // not begun

export async function run(ui: Widget) {
  const { stage, stats, status } = ui;
  const query = new URLSearchParams(location.search);
  const assets = import.meta.env.BASE_URL;
  const renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(stage.clientWidth, stage.clientHeight);
  renderer.shadowMap.enabled = true;
  stage.prepend(renderer.domElement);
  // What to take away again when the demo is started over with another figure (see `startOver`).
  const found = new Set(Array.from(stage.children)), ending = new AbortController();
  let started = false, over = false;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14161a);
  const camera = new THREE.PerspectiveCamera(35, stage.clientWidth / stage.clientHeight, 0.05, 50);
  camera.position.set(2, 1.46, 3.88);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.9, 0);
  controls.update();
  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x30281f, 1.2));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(1.5, 3.5, 2);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -1.5, right: 1.5, top: 2.2, bottom: -0.5, near: 0.1, far: 8 });
  scene.add(sun);
  /*
   * The floor is black glass: a mirror that shows the scene dimmed (the widget's Reflection switch
   * or `?mirror=0` puts the plain grey floor back). The scene is drawn a second time for it, from under the floor, at half the
   * resolution. Its render target gets a stencil buffer so that garments are layered in the
   * reflection as well (see layerGarments).
   */
  const MIRROR_SCALE = 0.5, MIRROR_STRENGTH = 0.32;
  const mirrorSize = () => [stage.clientWidth, stage.clientHeight].map((side) => Math.max(1, Math.round(side * renderer.getPixelRatio() * MIRROR_SCALE)));
  const stock = (Reflector as unknown as { ReflectorShader: { fragmentShader: string } }).ReflectorShader; // not in the typings
  const mirror = new Reflector(new THREE.PlaneGeometry(40, 40), {
    textureWidth: mirrorSize()[0], textureHeight: mirrorSize()[1], multisample: 4,
    shader: {
      ...stock,
      fragmentShader: stock.fragmentShader.replace(
        'gl_FragColor = vec4( blendOverlay( base.rgb, color ), 1.0 );',
        `gl_FragColor = vec4( base.rgb * ${MIRROR_STRENGTH.toFixed(2)}, 1.0 );`),
    },
  });
  mirror.getRenderTarget().stencilBuffer = true;
  mirror.rotation.x = -Math.PI / 2;
  // The plain floor, shown when the reflection is switched off (a hidden mirror is not drawn into).
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(8, 8).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x23272e, roughness: 0.95 }));
  ground.receiveShadow = true;
  scene.add(mirror, ground);
  const showMirror = (on: boolean) => {
    mirror.visible = on;
    ground.visible = !on;
  };
  showMirror(query.get('mirror') !== '0');

  // In the middle of the scene while there is nothing new to see: loading at first, later while the
  // picture is held for new clothes, with a word that these come without the cuts made in the old
  // ones. That word stays up a little longer.
  const notice = document.createElement('div');
  notice.className = 'notice busy';
  notice.setAttribute('role', 'status');
  const noticeTitle = document.createElement('strong'), noticeNote = document.createElement('span');
  notice.append(noticeTitle, noticeNote);
  stage.appendChild(notice);
  const CUTS_NOTE = 2000; // ms
  let noticeTimer = 0, cutsLost = false, loaded = false;
  noticeTitle.textContent = 'Loading…';
  function showNotice(dressing: boolean): void {
    clearTimeout(noticeTimer);
    notice.classList.toggle('busy', dressing);
    if (loaded) noticeTitle.textContent = dressing ? 'Dressing…' : 'New clothes';
    if (!dressing) loaded = true;
    noticeNote.textContent = cutsLost ? 'Your cuts were reset.' : '';
    notice.hidden = !dressing && !cutsLost;
    if (!dressing && cutsLost) {
      cutsLost = false;
      noticeTimer = window.setTimeout(() => (notice.hidden = true), CUTS_NOTE);
    }
  }
  status.textContent = 'Loading';
  let drape: Drape;
  let gltf: Awaited<ReturnType<GLTFLoader['loadAsync']>>;
  try {
    [drape, gltf] = await Promise.all([
      Drape.create({
        weights: new URL(`${assets}${query.get('weights') ?? 'nedo-48.bin'}`, location.href), // `?weights=` picks another file in public/
        backend: (query.get('backend') ?? 'auto') as 'auto' | 'webgpu' | 'cpu',
        profile: query.get('profile') === '1', // for measuring: see `profiling` in src/gpu/solver.ts
        // Air drag matters here: without it a kicked hem flies up over the character's back.
        // Cloth-cloth contact is off and has no switch here (`?contact=1` turns it on): it slows the
        // dress down, more so with the shirt on (see "A moving body against the cloth" in
        // docs/notes.md).
        // 180 substeps a second is the default: the network was trained at 300, which costs 5 substeps
        // a display frame instead of 3 and looked the same here (see README, "Dress on a character").
        params: { dt: 1 / Number(query.get('rate') ?? 180), iterations: 5, damping: 0.9, velocitySmoothing: 0.045, windDrag: 1, selfContact: query.get('contact') === '1' },
      }),
      new GLTFLoader().loadAsync(`${assets}models/Xbot.glb`),
    ]);
  } catch (error) {
    status.textContent = 'Could not start';
    notice.hidden = true;
    stats.hidden = false;
    stats.textContent = String(error);
    return;
  }

  // `?character=woman` or `elf`: another figure, rigged by Mixamo (public/models/<name>.fbx), in
  // place of the Xbot. It has no motion of its own: the Xbot's clips and the dances are carried over to it.
  const figures = ['xbot', 'woman', 'elf'];
  // What a model's file does not carry: the pictures that colour a material, which lie beside
  // it as public/models/<figure>.<material>.png, and the materials that are clear shells.
  const FIGURES: Record<string, { pictures?: string[]; clear?: string[] }> = {
    xbot: {},
    woman: { pictures: ['woman_HighPolyEyesEye_brown'] },
    elf: { clear: ['cornee'] },
  };
  const figure = figures.includes(query.get('character') ?? '') ? query.get('character')! : 'xbot';
  let other: THREE.Object3D | undefined;
  if (figure !== 'xbot') {
    try {
      const { FBXLoader } = await import('three/addons/loaders/FBXLoader.js');
      const loaded = await new FBXLoader().loadAsync(`${assets}models/${figure}.fbx`);
      // The file counts in centimetres. The dress and the shirt are cut at heights measured on the
      // Xbot, so the figure is brought to the Xbot's size: its shoulders to the same height.
      const shoulder = (root: THREE.Object3D) => {
        root.updateMatrixWorld(true);
        const at = new THREE.Vector3();
        root.traverse((object) => { if (/LeftArm$/.test(object.name)) object.getWorldPosition(at); });
        return at.y;
      };
      loaded.scale.setScalar(0.01);
      // An FBX has a vertex of its own for every corner of every triangle: three times the skin
      // to pose and to collide with. They are joined again. What the file says of colour (a
      // colour for each of its materials: skin, nails, brows, the parts of an eye; a picture
      // where one lies beside the model) is first written to the vertices, so that the joined
      // mesh needs neither the file's materials nor its texture coordinates.
      const skins: THREE.SkinnedMesh[] = [];
      loaded.traverse((object) => { if ((object as THREE.SkinnedMesh).isSkinnedMesh) skins.push(object as THREE.SkinnedMesh); });
      for (const mesh of skins) {
        if (mesh.geometry.getIndex()) mesh.geometry = mesh.geometry.toNonIndexed();
        const geometry = mesh.geometry, count = geometry.getAttribute('position').count;
        const materials = (Array.isArray(mesh.material) ? mesh.material : [mesh.material]) as THREE.MeshPhongMaterial[];
        const uv = geometry.getAttribute('uv');
        const pictures = await Promise.all(materials.map(async (material) => {
          if (!uv || !FIGURES[figure].pictures?.includes(material.name)) return undefined;
          const image = await new THREE.ImageLoader().loadAsync(`${assets}models/${figure}.${material.name}.png`);
          const canvas = document.createElement('canvas');
          canvas.width = image.width; canvas.height = image.height;
          const context = canvas.getContext('2d')!;
          context.drawImage(image, 0, 0);
          return context.getImageData(0, 0, image.width, image.height);
        }));
        // A corner is clear where its picture is, or where its material is a clear shell that
        // the file gives as solid (the cornea over an eye); a triangle of clear corners is left out.
        const colours = new Float32Array(3 * count), clear = new Uint8Array(count), colour = new THREE.Color();
        const groups = geometry.groups.length ? geometry.groups : [{ start: 0, count, materialIndex: 0 }];
        for (const group of groups) {
          const material = materials[group.materialIndex ?? 0] ?? materials[0], picture = pictures[group.materialIndex ?? 0];
          for (let i = group.start; i < Math.min(group.start + group.count, count); i++) {
            if (picture) {
              const x = Math.min(picture.width - 1, Math.max(0, Math.floor(uv.getX(i) * picture.width)));
              const y = Math.min(picture.height - 1, Math.max(0, Math.floor((1 - uv.getY(i)) * picture.height)));
              const at = 4 * (y * picture.width + x);
              colour.setRGB(picture.data[at] / 255, picture.data[at + 1] / 255, picture.data[at + 2] / 255, THREE.SRGBColorSpace);
              clear[i] = picture.data[at + 3] < 128 ? 1 : 0;
            } else {
              // A file's colour is what its own renderer lit through the skin; drawn as a plain
              // surface it is too dark, so the mid tones are raised (black and white stay).
              colour.copy(material.color);
              colour.setRGB(colour.r ** 0.7, colour.g ** 0.7, colour.b ** 0.7);
              clear[i] = FIGURES[figure].clear?.includes(material.name) ? 1 : 0;
            }
            colours.set([colour.r, colour.g, colour.b], 3 * i);
          }
        }
        for (const name of Object.keys(geometry.attributes)) if (!['position', 'skinIndex', 'skinWeight'].includes(name)) geometry.deleteAttribute(name);
        geometry.setAttribute('color', new THREE.BufferAttribute(colours, 3));
        geometry.clearGroups();
        const kept: number[] = [];
        for (let i = 0; i + 2 < count; i += 3) if (!(clear[i] && clear[i + 1] && clear[i + 2])) kept.push(i, i + 1, i + 2);
        if (kept.length < count) {
          for (const name of Object.keys(geometry.attributes)) {
            const from = geometry.getAttribute(name) as THREE.BufferAttribute;
            const to = new (from.array.constructor as Float32ArrayConstructor)(kept.length * from.itemSize);
            kept.forEach((corner, at) => { for (let k = 0; k < from.itemSize; k++) to[at * from.itemSize + k] = from.array[corner * from.itemSize + k]; });
            geometry.setAttribute(name, new THREE.BufferAttribute(to, from.itemSize, from.normalized));
          }
        }
        mesh.geometry = mergeVertices(geometry);
        mesh.geometry.computeVertexNormals();
      }
      matchRest(loaded, gltf.scene);
      standFlat(loaded);
      loaded.scale.multiplyScalar(shoulder(gltf.scene) / shoulder(loaded));
      loaded.traverse((object) => {
        const mesh = object as THREE.Mesh;
        // Skin: a soft highlight, and a warm sheen at grazing angles in place of the light that
        // real skin lets through.
        if (mesh.isMesh) mesh.material = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.5, sheen: 0.35, sheenColor: 0xff9a7a, sheenRoughness: 0.5 });
      });
      other = new THREE.Group().add(loaded);
    } catch (error) {
      status.textContent = 'Could not start';
      stats.hidden = false;
      stats.textContent = String(error);
      return;
    }
  }

  // Two copies of the character. `actor` is animated and simulated against; `shown` is drawn and
  // takes over a pose only when the cloth for that pose has arrived, so the two never disagree.
  const shown = other ?? gltf.scene;
  const actor = cloneSkinned(shown);
  shown.traverse((object) => {
    object.castShadow = object.receiveShadow = true;
    object.frustumCulled = false;
  });
  scene.add(shown);
  const skinned = (root: THREE.Object3D) => {
    const meshes: THREE.SkinnedMesh[] = [];
    root.traverse((object) => (object as THREE.SkinnedMesh).isSkinnedMesh && meshes.push(object as THREE.SkinnedMesh));
    return meshes;
  };
  const bonesOf = (root: THREE.Object3D) => {
    const bones: THREE.Object3D[] = [];
    root.traverse((object) => (object as THREE.Bone).isBone && bones.push(object));
    return bones;
  };
  const actorBones = bonesOf(actor), shownBones = bonesOf(shown);
  const pose = () => actorBones.map((bone) => ({ p: bone.position.clone(), q: bone.quaternion.clone() }));
  const show = (snapshot: ReturnType<typeof pose>) => snapshot.forEach(({ p, q }, i) => {
    shownBones[i].position.copy(p);
    shownBones[i].quaternion.copy(q);
  });

  // The pose the model was made in, arms out to the sides: the dress is cut in it (see rebuild).
  const armsOut = pose();

  const mixer = new THREE.AnimationMixer(actor);
  /*
   * Dances: Mixamo clips, each fetched when it is first picked, as `.dance` files (the motion
   * alone, made from the FBX by tools/convert_dance.ts). The bones have the same names as this
   * model's but not the same axes (a thigh at rest is turned half a turn about its own length
   * there and not here), so a clip cannot be played as it is. It is carried over bone by bone:
   * how far a bone is turned from its T pose, measured in the world, is the same in both
   * skeletons, and each key is rewritten as the local rotation that gives this model's bone that turn.
   */
  const restLocal = new Map(actorBones.map((bone, index) => [bone.name, armsOut[index].q]));
  type Motion = {
    duration: number; keys: number; root: number[]; hips: string; positions: Float32Array;
    bones: Map<string, { rest: THREE.Quaternion; turns: ArrayLike<number>; keys: number }>;
  };
  // The dances are written for the frame the Xbot's hips hang in. Another figure's hips hang in
  // a frame of its own and at another height: `fromXbot` turns the one into the other, `stride`
  // is how much further its hips travel. Both are nothing for the Xbot itself.
  const fromXbot = new THREE.Quaternion();
  let stride = 1;
  if (other) {
    const frame = (root: THREE.Object3D) => {
      root.updateMatrixWorld(true);
      const hips = bonesOf(root).find((bone) => /Hips$/.test(bone.name))!;
      const turn = hips.parent!.getWorldQuaternion(new THREE.Quaternion());
      const size = hips.parent!.getWorldScale(new THREE.Vector3()).y;
      return { turn, height: hips.getWorldPosition(new THREE.Vector3()).y / size };
    };
    const ours = frame(actor), theirs = frame(gltf.scene);
    fromXbot.copy(ours.turn).invert().multiply(theirs.turn);
    stride = ours.height / theirs.height;
  }
  /** A clip of the Xbot's as a motion to carry over: its bones' rotations and its hips' positions, 30 keys a second. */
  const readClip = (clip: THREE.AnimationClip): Motion => {
    const source = gltf.scene, bones = bonesOf(source);
    const hips = bones.find((bone) => /Hips$/.test(bone.name))!;
    const rest = bones.map((bone) => bone.quaternion.clone()), hipsRest = hips.position.clone();
    const keys = Math.max(2, Math.round(clip.duration * 30) + 1);
    const sampler = new THREE.AnimationMixer(source);
    sampler.clipAction(clip).play();
    const turns = bones.map(() => new Float32Array(4 * keys)), positions = new Float32Array(3 * keys);
    for (let k = 0; k < keys; k++) {
      sampler.setTime((clip.duration * k) / (keys - 1) * 0.9999);
      bones.forEach((bone, index) => bone.quaternion.toArray(turns[index], 4 * k));
      hips.position.toArray(positions, 3 * k);
    }
    sampler.stopAllAction();
    sampler.uncacheRoot(source);
    bones.forEach((bone, index) => bone.quaternion.copy(rest[index]));
    hips.position.copy(hipsRest);
    return {
      duration: clip.duration, keys, root: [0, 0, 0, 1], hips: hips.name, positions,
      bones: new Map(bones.map((bone, index) => [bone.name, { rest: rest[index], turns: turns[index], keys }])),
    };
  };
  /** A `.dance` file (see tools/convert_dance.ts): the hips' positions and every bone's rotations, 30 keys a second. */
  const readDance = (file: ArrayBuffer): Motion => {
    const length = new DataView(file).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, length))) as {
      duration: number; keys: number; root: number[]; hips: string; bones: { name: string; rest: number[]; keys: number }[];
    };
    let offset = 4 + length;
    const positions = new Float32Array(file.slice(offset, offset + 12 * header.keys));
    offset += 12 * header.keys;
    const bones = new Map(header.bones.map((bone) => {
      const turns = new Int16Array(file.slice(offset, offset + 8 * bone.keys));
      offset += 8 * bone.keys;
      return [bone.name, { rest: new THREE.Quaternion().fromArray(bone.rest), turns, keys: bone.keys }];
    }));
    return { ...header, positions, bones };
  };
  const retarget = (name: string, dance: Motion) => {
    const { keys } = dance;
    const times = Float32Array.from({ length: keys }, (_, k) => (dance.duration * k) / (keys - 1));
    const hips = actorBones.find((bone) => bone.name === dance.hips)!;
    // Rest rotations in the world, theirs and ours, for every bone both skeletons have.
    const order: { name: string; parent: number; theirs: { rest: THREE.Quaternion; turns: ArrayLike<number>; keys: number }; theirRest: THREE.Quaternion; ourRest: THREE.Quaternion; out: Float32Array }[] = [];
    const theirRoot = new THREE.Quaternion().fromArray(dance.root);
    const walk = (bone: THREE.Object3D, parent: number) => {
      const theirs = dance.bones.get(bone.name);
      if (!theirs) return;
      const above = parent < 0 ? null : order[parent];
      order.push({
        name: bone.name, parent, theirs,
        theirRest: (above ? above.theirRest.clone() : theirRoot.clone()).multiply(theirs.rest),
        ourRest: (above ? above.ourRest.clone() : fromXbot.clone().invert()).multiply(restLocal.get(bone.name)!),
        out: new Float32Array(4 * keys),
      });
      const index = order.length - 1;
      for (const child of bone.children) if ((child as THREE.Bone).isBone) walk(child, index);
    };
    walk(hips, -1);
    const theirWorld = order.map(() => new THREE.Quaternion()), ourWorld = order.map(() => new THREE.Quaternion());
    const local = new THREE.Quaternion(), inverse = new THREE.Quaternion();
    for (let k = 0; k < keys; k++) {
      order.forEach((bone, index) => {
        const at = 4 * Math.min(k, bone.theirs.keys - 1), packed = bone.theirs.turns; // a bone that does not turn has one key
        local.set(packed[at], packed[at + 1], packed[at + 2], packed[at + 3]).normalize();
        theirWorld[index].copy(bone.parent < 0 ? theirRoot : theirWorld[bone.parent]).multiply(local);
        ourWorld[index].copy(theirWorld[index]).multiply(inverse.copy(bone.theirRest).invert()).multiply(bone.ourRest);
        if (bone.parent < 0) local.copy(fromXbot).multiply(ourWorld[index]);
        else local.copy(inverse.copy(ourWorld[bone.parent]).invert()).multiply(ourWorld[index]);
        local.normalize().toArray(bone.out, 4 * k);
      });
    }
    const tracks: THREE.KeyframeTrack[] = order.map((bone) => new THREE.QuaternionKeyframeTrack(`${bone.name}.quaternion`, times, bone.out));
    // The hips also move. Both files count in centimetres under the hips, so only their parent's turn applies.
    const point = new THREE.Vector3(), values = new Float32Array(3 * keys);
    for (let k = 0; k < keys; k++) {
      point.fromArray(dance.positions, 3 * k).applyQuaternion(theirRoot).applyQuaternion(fromXbot).multiplyScalar(stride).toArray(values, 3 * k);
    }
    tracks.push(new THREE.VectorKeyframeTrack(`${hips.name}.position`, times, values));
    return new THREE.AnimationClip(name, dance.duration, tracks);
  };
  const clips = gltf.animations.filter((clip) => clip.duration > 0.5) // the rest are single poses
    .map((clip) => (other ? retarget(clip.name, readClip(clip)) : clip));
  clips.forEach(closeLoop);
  const actions = Object.fromEntries(clips.map((clip) => [clip.name, mixer.clipAction(clip)]));
  const loadDance = async (name: string) => {
    if (actions[name]) return actions[name].getClip();
    const response = await fetch(`${assets}models/dances/${name}.dance`);
    if (!response.ok) throw new Error(`${name}.dance: ${response.status}`);
    const clip = retarget(name, readDance(await response.arrayBuffer()));
    // A dance that ends somewhere else than it starts (the samba travels 3.9 m) would jump back
    // when it repeats: the hips' travel over the clip is taken out evenly, so it ends where it began.
    const hips = clip.tracks.find((track) => /Hips\.position$/.test(track.name));
    if (hips) {
      const values = hips.values, last = values.length - 3, end = hips.times[hips.times.length - 1];
      const drift = [values[last] - values[0], values[last + 2] - values[2]];
      hips.times.forEach((time, k) => {
        values[3 * k] -= (drift[0] * time) / end;
        values[3 * k + 2] -= (drift[1] * time) / end;
      });
    }
    closeLoop(clip);
    actions[name] = mixer.clipAction(clip);
    return clip;
  };
  const settings = {
    animation: query.get('animation') ?? 'idle',
    speed: 1,
    turn: 0,
    quality: query.get('quality') ?? DEFAULT_QUALITY,
    segments: Number(query.get('n') ?? QUALITY[query.get('quality') ?? DEFAULT_QUALITY]?.segments ?? 56),
    smooth: Number(query.get('smooth') ?? QUALITY[query.get('quality') ?? DEFAULT_QUALITY]?.smooth ?? 1),
    hem: 0.55,
    flare: 0.35,
    margin: 0.006,
    handGap: Number(query.get('gap') ?? 0),
    blend: query.get('blend') !== '0',
    rate: Number(query.get('rate') ?? 180),
    substepsPerFrame: Math.round(Number(query.get('rate') ?? 180) / 60),
    windX: 0,
    windZ: 0,
    paused: false,
    reset: () => rebuild(),
    blade: false,
    cut: () => {},
    shirt: query.get('shirt') === '1',
    // The dress's cut: 'classic' (strapless, matte) or 'slip' (shoulder straps, satin).
    style: query.get('style') === 'slip' ? 'slip' : 'classic',
    mirror: query.get('mirror') !== '0',
  };
  let current = actions[settings.animation] ?? actions.idle;
  current.play();
  const playAnimation = (name: string, fade = 0.35) => {
    const next = actions[name];
    if (!next || next === current) return;
    next.reset().play();
    if (fade > 0) current.crossFadeTo(next, fade, false); else current.stop();
    current = next;
  };

  // The dress collides with the whole body, hands included, so a hand resting on the hip presses
  // the skirt in.
  // Fingers are thinner than the dress's edges: its vertices slip between and around them and the
  // skirt creeps over a hand resting on it. So the cloth does not meet the hands as drawn but a
  // mitten: the convex hull of each hand in its bind pose, an unseen mesh that rides on the hand
  // bone. (A hull on the skinned vertices themselves folds inside out when the fingers make a fist.)
  const handHulls = query.get('hull') !== '0';
  const handOf = (name: string) => (!handHulls || !/Hand/.test(name) ? 0 : /Left/.test(name) ? 1 : 2);
  const hullPoints: THREE.Vector3[][] = [[], []];
  const handBones: (THREE.Bone | undefined)[] = [undefined, undefined];
  const colliders = skinned(actor).map((mesh) => {
    const position = mesh.geometry.getAttribute('position');
    const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
    const { bones, boneInverses } = mesh.skeleton;
    // 0: not a hand, 1: left hand, 2: right hand, by the bone that moves the vertex most.
    const hand = new Uint8Array(position.count);
    const wrist = [bones.findIndex((bone) => /LeftHand$/.test(bone.name)), bones.findIndex((bone) => /RightHand$/.test(bone.name))];
    for (let i = 0; i < hand.length; i++) {
      let best = 0;
      for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
      const side = hand[i] = handOf(bones[skinIndex.getComponent(i, best)].name);
      if (!side || wrist[side - 1] < 0) continue;
      handBones[side - 1] = bones[wrist[side - 1]];
      // Where the vertex is for the hand bone: a mesh on the bone then draws it where the skin has it in the bind pose.
      hullPoints[side - 1].push(new THREE.Vector3().fromBufferAttribute(position, i)
        .applyMatrix4(mesh.bindMatrix).applyMatrix4(boneInverses[wrist[side - 1]]));
    }
    return drape.addMesh(mesh, { margin: settings.margin, triangles: (a, b, c) => !(hand[a] && hand[b] && hand[c]) });
  });
  hullPoints.forEach((points, side) => {
    const bone = handBones[side];
    if (!bone || points.length < 4) return;
    const corners: number[] = [];
    for (const face of new ConvexHull().setFromPoints(points).faces) {
      let edge = face.edge;
      do {
        corners.push(...edge.head().point.toArray());
        edge = edge.next;
      } while (edge !== face.edge);
    }
    const geometry = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(corners, 3));
    const mitten = new THREE.Mesh(geometry);
    mitten.visible = false;
    bone.add(mitten);
    colliders.push(drape.addMesh(mitten, { margin: settings.margin }));
  });
  // The clips rest the hands a few millimetres off the thighs, closer than the two collision
  // margins and the cloth between them need: the cloth then has nowhere to be but inside the leg
  // or outside the hand. And a motion made for one figure, played on another with wider hips or
  // narrower shoulders, takes the hand and the forearm through the body itself: the skirt between
  // them ends up over the arm and is carried about. So after every animation update the arms are
  // opened at the shoulder by what gives the cloth its room, against the thighs and the trunk.
  const bonesNamed = (pattern: RegExp) => actorBones.find((bone) => pattern.test(bone.name)) as THREE.Bone | undefined;
  /**
   * How thick a part of the body is around its bone: the largest distance of the skin that
   * follows the bone from the line to the next joint, by position along the line and direction
   * around it, in the bone's own frame (so it holds in every pose).
   */
  const ALONG = 8, AROUND = 16;
  type Part = { bone: THREE.Bone; axis: THREE.Vector3; u: THREE.Vector3; v: THREE.Vector3; from: number; to: number; radius: Float32Array; scale: number };
  actor.updateMatrixWorld(true);
  const profile = (bone: THREE.Bone | undefined, next: THREE.Object3D | undefined): Part | null => {
    if (!bone || !next) return null;
    const inverse = bone.matrixWorld.clone().invert();
    const axis = next.getWorldPosition(new THREE.Vector3()).applyMatrix4(inverse).normalize();
    const u = new THREE.Vector3(1, 0, 0);
    if (Math.abs(axis.x) > 0.9) u.set(0, 1, 0);
    u.addScaledVector(axis, -u.dot(axis)).normalize();
    const v = new THREE.Vector3().crossVectors(axis, u);
    const points: number[] = [];
    const at = new THREE.Vector3();
    for (const mesh of skinned(actor)) {
      const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
      for (let i = 0; i < skinIndex.count; i++) {
        let best = 0;
        for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
        if (mesh.skeleton.bones[skinIndex.getComponent(i, best)] !== bone) continue;
        mesh.getVertexPosition(i, at).applyMatrix4(mesh.matrixWorld).applyMatrix4(inverse);
        points.push(at.dot(axis), Math.atan2(at.dot(v), at.dot(u)), Math.hypot(at.dot(u), at.dot(v)));
      }
    }
    if (points.length < 9) return null;
    let from = Infinity, to = -Infinity;
    for (let i = 0; i < points.length; i += 3) { from = Math.min(from, points[i]); to = Math.max(to, points[i]); }
    const radius = new Float32Array(ALONG * AROUND).fill(-1);
    for (let i = 0; i < points.length; i += 3) {
      const row = Math.min(ALONG - 1, Math.floor((ALONG * (points[i] - from)) / (to - from)));
      const column = Math.floor(((points[i + 1] / (2 * Math.PI) + 1) % 1) * AROUND) % AROUND;
      radius[row * AROUND + column] = Math.max(radius[row * AROUND + column], points[i + 2]);
    }
    // A direction no vertex lies in takes the larger of its neighbours'.
    for (let pass = 0; pass < AROUND; pass++) {
      for (let row = 0; row < ALONG; row++) {
        for (let column = 0; column < AROUND; column++) {
          if (radius[row * AROUND + column] >= 0) continue;
          const left = radius[row * AROUND + (column + AROUND - 1) % AROUND], right = radius[row * AROUND + (column + 1) % AROUND];
          if (left >= 0 || right >= 0) radius[row * AROUND + column] = Math.max(left, right);
        }
      }
    }
    return { bone, axis, u, v, from, to, radius, scale: bone.getWorldScale(new THREE.Vector3()).x };
  };
  const trunkParts = [
    profile(bonesNamed(/Hips$/), bonesNamed(/Spine$/)), profile(bonesNamed(/Spine$/), bonesNamed(/Spine1$/)),
    profile(bonesNamed(/Spine1$/), bonesNamed(/Spine2$/)), profile(bonesNamed(/Spine2$/), bonesNamed(/Neck$/)),
  ].filter((part): part is Part => !!part);
  // Both legs for each hand: bent over, a hand reaches the other knee as easily as its own.
  const legParts = ['Left', 'Right'].flatMap((name) => [
    profile(bonesNamed(new RegExp(`${name}UpLeg$`)), bonesNamed(new RegExp(`${name}Leg$`))),
    profile(bonesNamed(new RegExp(`${name}Leg$`)), bonesNamed(new RegExp(`${name}Foot$`))),
  ]).filter((part): part is Part => !!part);
  const clearance = ['Left', 'Right'].map((name, side) => {
    const arm = bonesNamed(new RegExp(`${name}Arm$`)), forearm = bonesNamed(new RegExp(`${name}ForeArm$`));
    // A spread of the mitten's corners is enough to find its nearest one.
    const points = hullPoints[side].filter((_, i) => i % Math.max(1, Math.floor(hullPoints[side].length / 80)) === 0);
    // The forearm, as points on its skin: where the skin that follows it lies around its line, in its own frame.
    const skin: THREE.Vector3[] = [];
    if (forearm) {
      const inverse = forearm.matrixWorld.clone().invert(), at = new THREE.Vector3();
      for (const mesh of skinned(actor)) {
        const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
        for (let i = 0; i < skinIndex.count; i++) {
          let best = 0;
          for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
          if (mesh.skeleton.bones[skinIndex.getComponent(i, best)] !== forearm) continue;
          skin.push(mesh.getVertexPosition(i, at).applyMatrix4(mesh.matrixWorld).applyMatrix4(inverse).clone());
        }
      }
    }
    const forearmPoints = skin.filter((_, i) => i % Math.max(1, Math.floor(skin.length / 60)) === 0);
    return { parts: [...legParts, ...trunkParts], arm, forearm, hand: handBones[side], points, forearmPoints, angle: 0, nearest: Infinity, turn: new THREE.Vector3() };
  });
  const probe = new THREE.Vector3(), outward = new THREE.Vector3(), shoulder = new THREE.Vector3(), wrist = new THREE.Vector3();
  const turn = new THREE.Quaternion(), parentTurn = new THREE.Quaternion(), toPart = new THREE.Matrix4(), partInverse = new THREE.Matrix4();
  /** Open the arms where a hand or a forearm is closer to the body than the cloth needs. Call after the mixer. */
  const clearHands = () => {
    if (query.get('clear') === '0') return;
    actor.updateMatrixWorld(true);
    const wanted = 2 * settings.margin + 0.012 + settings.handGap;
    for (const side of clearance) {
      if (!side.arm || !side.hand) continue;
      let nearest = Infinity;
      const away = new THREE.Vector3();
      for (const part of side.parts) {
        partInverse.copy(part.bone.matrixWorld).invert();
        for (const [bone, points] of [[side.hand, side.points], [side.forearm, side.forearmPoints]] as const) {
          if (!bone) continue;
          toPart.multiplyMatrices(partInverse, bone.matrixWorld);
          for (const point of points) {
            probe.copy(point).applyMatrix4(toPart);
            const t = probe.dot(part.axis);
            const x = probe.dot(part.u), y = probe.dot(part.v);
            // The part's thickness there, blended between the directions and positions it was
            // measured at: taken from the nearest one alone it jumps as the arm moves, and the arm with it.
            const row = THREE.MathUtils.clamp((ALONG * (t - part.from)) / (part.to - part.from) - 0.5, 0, ALONG - 1);
            const column = ((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * AROUND - 0.5 + AROUND;
            const r0 = Math.floor(row), r1 = Math.min(ALONG - 1, r0 + 1), c0 = Math.floor(column) % AROUND, c1 = (c0 + 1) % AROUND;
            const fr = row - r0, fc = column - Math.floor(column);
            const thick = (1 - fr) * ((1 - fc) * part.radius[r0 * AROUND + c0] + fc * part.radius[r0 * AROUND + c1])
              + fr * ((1 - fc) * part.radius[r1 * AROUND + c0] + fc * part.radius[r1 * AROUND + c1]);
            // Past an end of the part the distance is to that end, so that nothing changes at once there either.
            const past = Math.max(part.from - t, t - part.to, 0);
            const beside = Math.hypot(x, y) - thick;
            const gap = (past > 0 ? Math.hypot(Math.max(beside, 0), past) : beside) * part.scale;
            nearest = Math.min(nearest, gap);
            // Which way is out: from all that is too near, the nearer the more. From the nearest
            // point alone the direction jumps when that passes from one part of the body to another.
            const lacking = wanted - gap;
            if (lacking > 0) {
              outward.copy(part.u).multiplyScalar(x).addScaledVector(part.v, y).transformDirection(part.bone.matrixWorld);
              away.addScaledVector(outward, lacking * lacking);
            }
          }
        }
      }
      side.arm.getWorldPosition(shoulder);
      side.hand.getWorldPosition(wrist).sub(shoulder);
      const target = Math.min(0.35, Math.max(0, wanted - nearest) / wrist.length());
      // The turn (its axis times its angle) follows what is wanted, quickly when it grows and
      // slowly back. Following at 0.4 of the way a step, a hand swung at the thigh was in the
      // skirt before the arm had opened, and carried it up (new figure, walk into twist).
      outward.crossVectors(wrist, away);
      if (outward.lengthSq() > 1e-12) outward.normalize().multiplyScalar(target); else outward.set(0, 0, 0);
      side.turn.lerp(outward, outward.lengthSq() > side.turn.lengthSq() ? 0.8 : 0.15);
      side.angle = side.turn.length();
      side.nearest = nearest;
      if (side.angle < 1e-4) continue;
      turn.setFromAxisAngle(outward.copy(side.turn).normalize(), side.angle);
      side.arm.parent!.getWorldQuaternion(parentTurn);
      side.arm.quaternion.premultiply(parentTurn).premultiply(turn).premultiply(parentTurn.invert());
    }
  };

  // The motions are made for the figure they were recorded on. On another, with other legs and
  // feet, the same turns of the joints put a foot under the floor. The soles are followed (points
  // of the skin on each foot and its toes) and the hips lifted by what the lowest is under it.
  const soles = (() => {
    const found: { bone: THREE.Bone; points: THREE.Vector3[] }[] = [];
    const at = new THREE.Vector3();
    for (const mesh of skinned(actor)) {
      const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
      const byBone = new Map<THREE.Bone, THREE.Vector3[]>();
      for (let i = 0; i < skinIndex.count; i++) {
        let best = 0;
        for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
        const bone = mesh.skeleton.bones[skinIndex.getComponent(i, best)];
        if (!/(Foot|Toe)/.test(bone.name)) continue;
        if (!byBone.has(bone)) byBone.set(bone, []);
        byBone.get(bone)!.push(mesh.getVertexPosition(i, at).applyMatrix4(mesh.matrixWorld).clone());
      }
      for (const [bone, points] of byBone) {
        const inverse = bone.matrixWorld.clone().invert();
        const spread = points.filter((_, i) => i % Math.max(1, Math.floor(points.length / 60)) === 0);
        found.push({ bone, points: spread.map((point) => point.applyMatrix4(inverse)) });
      }
    }
    return found;
  })();
  const hipBone = bonesNamed(/Hips$/);
  const standOnFloor = () => {
    if (!hipBone || query.get('floor') === '0') return;
    actor.updateMatrixWorld(true);
    let low = 0;
    for (const { bone, points } of soles) {
      for (const point of points) low = Math.min(low, probe.copy(point).applyMatrix4(bone.matrixWorld).y);
    }
    if (low >= 0) return;
    hipBone.getWorldPosition(probe).y -= low;
    hipBone.position.copy(hipBone.parent!.worldToLocal(probe));
  };

  // Extra margin on the hands (see MeshCollider.vertexMargin), off unless asked for: /?character&hands=0.01
  const fitHands = () => {
    const extra = Number(query.get('hands') ?? 0);
    for (const collider of colliders) {
      const mesh = collider.mesh as THREE.SkinnedMesh;
      if (!mesh.isSkinnedMesh) continue;
      const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
      const margins = new Float32Array(skinIndex.count);
      for (let i = 0; i < margins.length; i++) {
        let weight = 0;
        for (let k = 0; k < 4; k++) {
          if (/Hand/.test(mesh.skeleton.bones[skinIndex.getComponent(i, k)].name)) weight += skinWeight.getComponent(i, k);
        }
        margins[i] = extra * weight;
      }
      collider.vertexMargin = margins;
    }
  };
  fitHands();
  drape.addPlane(new THREE.Vector3(0, 1, 0), 0);

  // A mesh this fine has very light vertices, and at 5 iterations the optimizer diverges when the
  // cloth is stiff for its weight (see README, "Stability"), so the dress is softer than the sheet.
  const materialSettings = { density: 0.3, stretchStiffness: 6, areaStiffness: 12, bendStiffness: 1.5e-3, friction: 0.3 };
  const dressMaterial = new THREE.MeshStandardMaterial({ color: 0xc8423c, roughness: 0.75, side: THREE.DoubleSide });
  // Satin: mostly a mirror of what is around it, so it gets a room to mirror (the scene itself
  // has none: its light is a sky and a sun).
  let room: THREE.Texture | null = null;
  const finish = async () => {
    const satin = settings.style === 'slip';
    if (satin && !room) {
      const { RoomEnvironment } = await import('three/addons/environments/RoomEnvironment.js');
      const pmrem = new THREE.PMREMGenerator(renderer);
      room = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      pmrem.dispose();
    }
    dressMaterial.metalness = satin ? 0.8 : 0;
    dressMaterial.roughness = satin ? 0.34 : 0.75;
    dressMaterial.envMap = satin ? room : null;
    dressMaterial.envMapIntensity = 1.1;
    dressMaterial.needsUpdate = true;
  };
  // The slip dress's shoulder straps: drawn only, riding on the drawn figure's skin.
  let straps: { mesh: THREE.Mesh; attachment: Attachment } | null = null;
  const dropStraps = () => {
    if (!straps) return;
    scene.remove(straps.mesh);
    straps.mesh.geometry.dispose();
    straps = null;
  };
  let cloth: DrapeCloth | null = null;
  // What is drawn; the simulated mesh itself is hidden.
  let surface: SmoothSurface | null = null;
  // The shirt: a second cloth over the dress. The two do not collide with each other; the shirt
  // keeps clear of the bodice with a larger collider contact radius of its own.
  const shirtMaterial = new THREE.MeshStandardMaterial({ color: 0xf2eadb, roughness: 0.85, side: THREE.DoubleSide });
  // The shirt and the dress do not feel each other, so the skirt can come through a piece of the
  // shirt that hangs over it. That is hidden in the drawing: the shirt is always drawn over the dress.
  // The same in the sun's shadow map: a bit of dress that has come through the shirt is hidden in
  // the picture but shaded the shirt around it. Under a shirt the dress casts its shadow from
  // about two centimetres further from the sun (the offset is in steps of the depth buffer).
  const underDepth = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 30000 });
  const layer = () => {
    layerGarments([surface?.mesh, shirt?.surface.mesh].filter((mesh): mesh is THREE.Mesh => !!mesh));
    if (surface) surface.mesh.customDepthMaterial = shirt ? underDepth : undefined;
  };
  let shirt: { cloth: DrapeCloth; surface: SmoothSurface; attachment: Attachment; rest: Float32Array; faces: Uint32Array; pinned: number[] } | null = null;

  /*
   * Playback. A step that takes 20 ms does not fit the display's 16.7 ms, so finished steps reach
   * the screen unevenly, some after one display frame and some after two, which looks like
   * stutter on fast motion. So finished steps are queued, each stamped with its simulated time,
   * and every display frame draws the blend of the two steps around a playback clock. The clock
   * runs at the pace the steps arrive at (real time, or slower when the solver is) and stays
   * about two steps behind the newest one, which costs some 35 ms of delay.
   */
  interface Shot { time: number; cloth: Float32Array; shirt: Float32Array | null; pose: ReturnType<typeof pose>; heading: number }
  const BEHIND = 2; // steps
  const playback = { shots: [] as Shot[], simulated: 0, shown: 0, pace: 1, arrivals: [] as number[], ahead: BEHIND, arrived: 0, drawn: 0, blend: new Float32Array(0), shirtBlend: new Float32Array(0), shirtOnScreen: null as Float32Array | null, onScreen: null as Float32Array | null };
  const restartPlayback = () => {
    playback.shots.length = 0;
    playback.simulated = playback.shown = playback.arrived = playback.drawn = 0;
    playback.onScreen = playback.shirtOnScreen = null;
    playback.pace = 1;
    playback.arrivals.length = 0;
    playback.ahead = BEHIND;
  };
  /** A step finished: queue what it produced. */
  const record = (snapshot: ReturnType<typeof pose>, heading: number, seconds: number) => {
    const now = performance.now();
    // The pace steps arrive at, over the last second and a half: steady enough that the playback
    // clock does not speed up and slow down with every late step.
    const { arrivals } = playback;
    if (arrivals.length && now - arrivals[arrivals.length - 1] > 250) arrivals.length = 0; // paused in between
    arrivals.push(now);
    while (now - arrivals[0] > 1500) arrivals.shift();
    if (arrivals.length > 10) playback.pace = Math.min(1, ((arrivals.length - 1) * seconds * 1000) / (now - arrivals[0]));
    playback.arrived = now;
    playback.simulated += seconds;
    const positions = cloth!.mesh.geometry.getAttribute('position').array as Float32Array;
    const old = playback.shots.length >= 4 ? playback.shots.shift()! : null;
    const copy = old && old.cloth.length === positions.length ? old.cloth : new Float32Array(positions.length);
    copy.set(positions);
    let worn: Float32Array | null = null;
    if (shirt) {
      const from = shirt.cloth.mesh.geometry.getAttribute('position').array as Float32Array;
      worn = old?.shirt && old.shirt.length === from.length ? old.shirt : new Float32Array(from.length);
      worn.set(from);
    }
    playback.shots.push({ time: playback.simulated, cloth: copy, shirt: worn, pose: snapshot, heading });
  };
  /** Draw the dress and the body as they were at the playback clock. */
  const present = (now: number) => {
    const { shots } = playback;
    const newest = shots[shots.length - 1];
    if (!newest || !surface) return;
    const elapsed = playback.drawn ? Math.min(0.05, (now - playback.drawn) / 1000) : 0;
    playback.drawn = now;
    const step = settings.substepsPerFrame * drape.params.dt;
    if (!settings.blend || settings.paused || shots.length < 2) {
      playback.shown = newest.time;
    } else {
      // Slightly faster or slower than the steps arrive, to keep the wanted distance to the newest.
      playback.ahead += 0.05 * ((newest.time - playback.shown) / step - playback.ahead);
      const pace = playback.pace * (1 + 0.2 * (playback.ahead - BEHIND));
      playback.shown = Math.min(newest.time, Math.max(shots[0].time, playback.shown + elapsed * Math.max(0, pace)));
    }
    let later = shots.length - 1;
    while (later > 1 && shots[later - 1].time >= playback.shown) later--;
    const a = shots[Math.max(0, later - 1)], b = shots[later];
    const t = b.time > a.time ? Math.min(1, Math.max(0, (playback.shown - a.time) / (b.time - a.time))) : 1;
    if (t >= 1 || a.cloth.length !== b.cloth.length) {
      playback.onScreen = b.cloth;
      surface.update(b.cloth);
      if (shirt && b.shirt) { shirt.surface.update(b.shirt); playback.shirtOnScreen = b.shirt; }
      show(b.pose);
      shown.rotation.y = b.heading;
      return;
    }
    if (playback.blend.length !== b.cloth.length) playback.blend = new Float32Array(b.cloth.length);
    const blend = playback.blend;
    for (let i = 0; i < blend.length; i++) blend[i] = a.cloth[i] + t * (b.cloth[i] - a.cloth[i]);
    playback.onScreen = blend;
    surface.update(blend);
    if (shirt && a.shirt && b.shirt && a.shirt.length === b.shirt.length) {
      if (playback.shirtBlend.length !== b.shirt.length) playback.shirtBlend = new Float32Array(b.shirt.length);
      const worn = playback.shirtBlend;
      for (let i = 0; i < worn.length; i++) worn[i] = a.shirt[i] + t * (b.shirt[i] - a.shirt[i]);
      shirt.surface.update(worn);
      playback.shirtOnScreen = worn;
    }
    for (let i = 0; i < shownBones.length; i++) {
      shownBones[i].position.lerpVectors(a.pose[i].p, b.pose[i].p, t);
      shownBones[i].quaternion.slerpQuaternions(a.pose[i].q, b.pose[i].q, t);
    }
    shown.rotation.y = a.heading + t * (b.heading - a.heading);
  };
  let attachment: Attachment | null = null;
  /**
   * Under a shirt the upper arms are kept a little away from the ribs. Where an arm lies against the
   * body the cloth between them belongs inside neither and came out on the far side of the arm:
   * within a second of the run both arms were outside their sleeves. Call after the mixer.
   */
  const ARM_OPEN = Number(query.get('open') ?? 0.3); // radians between the upper arm and straight down, seen from the front
  const armBones = ['Left', 'Right'].map((name) => ({
    arm: bonesNamed(new RegExp(`${name}Arm$`)), elbow: bonesNamed(new RegExp(`${name}ForeArm$`)),
  }));
  const torso = { hips: bonesNamed(/Hips$/), neck: bonesNamed(/Neck$/) };
  const clearArms = () => {
    if (!settings.shirt || building) return;
    actor.updateMatrixWorld(true);
    const from = new THREE.Vector3(), upper = new THREE.Vector3(), side = new THREE.Vector3(), axis = new THREE.Vector3();
    const spin = new THREE.Quaternion(), parent = new THREE.Quaternion();
    // Up and sideways are the torso's own, from hips to neck and out to the shoulder: in a dance the
    // body turns and leans, and the world's up and the character's heading are not the torso's.
    // (Measured against the heading, an arm jumped by up to a quarter turn in one frame when the
    // dancer turned around, and the hand went through the skirt.)
    const low = new THREE.Vector3(), up = new THREE.Vector3();
    if (!torso.hips || !torso.neck) return;
    torso.hips.getWorldPosition(low);
    up.subVectors(torso.neck.getWorldPosition(up), low).normalize();
    armBones.forEach(({ arm, elbow }) => {
      if (!arm || !elbow) return;
      arm.getWorldPosition(from);
      upper.subVectors(elbow.getWorldPosition(upper), from);
      side.subVectors(from, low);
      side.addScaledVector(up, -side.dot(up)).normalize();
      const open = Math.asin(THREE.MathUtils.clamp(upper.dot(side) / upper.length(), -1, 1));
      if (open >= ARM_OPEN || upper.dot(up) > 0) return; // open enough already, or raised
      spin.setFromAxisAngle(axis.crossVectors(upper, side).normalize(), ARM_OPEN - open);
      arm.parent!.getWorldQuaternion(parent);
      arm.quaternion.premultiply(parent).premultiply(spin).premultiply(parent.invert());
    });
  };
  let building = false;
  let stepping = 0; // steps under way: the next one is submitted while the last is read back

  // The dress as it was cut: its rest shape and triangles, which `slash` changes.
  let dress: { rest: Float32Array; faces: Uint32Array; pinned: number[]; segments: number; rows: number; top: number } | null = null;

  /**
   * Cut the skirt open along a random straight line across its front, as a blade would. The cut
   * follows edges of the mesh (see cutAlong), so it is as straight as the mesh allows; the dress
   * then goes on from where it is, as a new cloth with the same rest shape and the cut in it.
   */
  function slash() {
    if (!dress) return;
    const { segments, rows, top } = dress; // top: the first row below the bodice
    // A line from a point on the front, in rows down and segments around. From a vertex with an
    // even sum of row and segment both diagonals are edges, and each move below ends on one again.
    const angle = (25 + 130 * Math.random()) * Math.PI / 180;
    const along = [Math.sin(angle), Math.cos(angle)];
    let r = top + 1 + Math.floor(Math.random() * (rows - top) * 0.4);
    let s = Math.round(segments / 4 + (Math.random() - 0.5) * segments / 4);
    if ((r + s) % 2) s++;
    const start = [r, s];
    const at = (row: number, segment: number) => row * segments + ((segment % segments) + segments) % segments;
    const path = [at(r, s)];
    const moves = [[[1, 1]], [[1, -1]], [[1, 0], [1, 0]], [[0, 1], [0, 1]], [[0, -1], [0, -1]]];
    const reach = (rows - top) * (0.5 + 0.6 * Math.random());
    while (r < rows && Math.hypot(r - start[0], s - start[1]) < reach) {
      let best: number[][] | null = null, bestOff = Infinity;
      const gone = (r - start[0]) * along[0] + (s - start[1]) * along[1];
      for (const move of moves) {
        const dr = r + move.length * move[0][0] - start[0], ds = s + move.length * move[0][1] - start[1];
        if (r + move.length * move[0][0] > rows || dr * along[0] + ds * along[1] <= gone) continue;
        const off = Math.abs(dr * along[1] - ds * along[0]);
        if (off < bestOff) { bestOff = off; best = move; }
      }
      if (!best) break;
      for (const [dr, ds] of best) path.push(at(r += dr, s += ds));
    }
    return cutDress(path);
  }

  /** Cut the dress open along a path of its vertices, each joined to the next by an edge. */
  type Garment = 'dress' | 'shirt';
  /** What cutting needs of a garment: its cloth, its rest shape and triangles, its pinned vertices. */
  const garment = (which: Garment) => {
    if (which === 'shirt') return shirt;
    return cloth && dress && surface ? { cloth, surface, rest: dress.rest, faces: dress.faces, pinned: dress.pinned } : null;
  };
  let wasCut = false; // the clothes worn now have a cut in them
  // Edges from a cut through pinned cloth within which the cloth is let go. Under a shirt only the
  // cut's own edges: the two cloths do not feel each other, and a wider flap of the dress folded
  // over and came out through the shirt's opening, where nothing hides it.
  const RELEASE = 3, RELEASE_UNDER = 1;
  /**
   * `path` runs along edges. For a cut that passes between the vertices, `splits` lists edges to
   * put a vertex on first, each as [a, b, t]: the vertex lies at a + t (b - a) and is numbered
   * after the ones there are, in the order given (see `splitEdges`); `path` may name it.
   */
  async function cutDress(path: number[], which: Garment = 'dress', splits: number[][] = []) {
    const worn = garment(which);
    if (!worn || building || path.length < 2) return;
    building = true;
    while (stepping) await new Promise((resolve) => setTimeout(resolve, 10));
    const { pinned } = worn;
    const given = worn.rest.length / 3, count = given + splits.length;
    const split = splits.length ? splitEdges(given, worn.faces, splits.flatMap(([a, b]) => [a, b])) : worn.faces;
    const cut = cutAlong(count, split, path);
    const total = cut.source.length;
    if (total === count) { building = false; return; }
    wasCut = true;
    // A cut through pinned cloth (the bodice, which rides on the body) would not open: both of
    // its sides stay where the body has them. So the cloth within a few edges of the cut is let
    // go there, and is simulated from now on. Only around the pinned part of the cut: a slit in
    // the skirt that ends near the waist leaves the waist as it is.
    let pins = pinned;
    if (which === 'dress') {
      const wasPinned = new Uint8Array(count);
      for (const v of pinned) wasPinned[v] = 1;
      for (const [k, [from, to]] of splits.entries()) wasPinned[given + k] = wasPinned[from] & wasPinned[to];
      const onPath = new Uint8Array(count);
      for (const v of path) onPath[v] = 1;
      let ring: number[] = [];
      const free = new Uint8Array(total);
      for (let v = 0; v < total; v++) if (onPath[cut.source[v]] && wasPinned[cut.source[v]]) { free[v] = 1; ring.push(v); }
      if (ring.length) {
        const next: number[][] = Array.from({ length: total }, () => []);
        for (let t = 0; t < cut.faces.length; t += 3) {
          for (let k = 0; k < 3; k++) next[cut.faces[t + k]].push(cut.faces[t + ((k + 1) % 3)], cut.faces[t + ((k + 2) % 3)]);
        }
        for (let hop = 0; hop < (shirt ? RELEASE_UNDER : RELEASE); hop++) {
          const following: number[] = [];
          for (const v of ring) for (const w of next[v]) if (!free[w]) { free[w] = 1; following.push(w); }
          ring = following;
        }
        pins = pinned.filter((v) => !free[v]);
      }
    }
    const before = worn.cloth, now = before.mesh.geometry.getAttribute('position').array as Float32Array;
    const shots = playback.shots, a = shots[shots.length - 2], b = shots[shots.length - 1];
    const was = a && (which === 'shirt' ? a.shirt : a.cloth), is = b && (which === 'shirt' ? b.shirt : b.cloth);
    const moving = was && is && was.length === now.length && is.length === now.length && b.time > a.time;
    const rest = new Float32Array(3 * total), positions = new Float32Array(3 * total), velocities = new Float32Array(3 * total);
    /** A value at a vertex of the split mesh: a vertex on an edge takes it from the edge's ends. */
    const at = (values: ArrayLike<number>, v: number, c: number) => {
      if (v < given) return values[3 * v + c];
      const [from, to, t] = splits[v - given];
      return values[3 * from + c] + t * (values[3 * to + c] - values[3 * from + c]);
    };
    for (let v = 0; v < total; v++) {
      const from = cut.source[v];
      for (let c = 0; c < 3; c++) {
        rest[3 * v + c] = at(worn.rest, from, c);
        positions[3 * v + c] = at(now, from, c);
        if (moving) velocities[3 * v + c] = (at(is, from, c) - at(was, from, c)) / (b.time - a.time);
      }
    }
    // A copy lies where its original does, and vertices at the same place are welded together
    // again: each copy is moved a fifth of a millimetre towards the triangles it belongs to.
    for (const shape of [rest, positions]) {
      const centre = new Float32Array(3 * total), uses = new Uint32Array(total);
      for (let t = 0; t < cut.faces.length; t += 3) {
        for (let k = 0; k < 3; k++) {
          const v = cut.faces[t + k];
          if (v < count) continue;
          uses[v] += 3;
          for (let j = 0; j < 3; j++) for (let c = 0; c < 3; c++) centre[3 * v + c] += shape[3 * cut.faces[t + j] + c];
        }
      }
      for (let v = count; v < total; v++) {
        const d = [0, 1, 2].map((c) => centre[3 * v + c] / Math.max(uses[v], 1) - shape[3 * v + c]);
        const length = Math.hypot(...d) || 1;
        for (let c = 0; c < 3; c++) shape[3 * v + c] += (2e-4 * d[c]) / length;
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(rest), 3)); // addCloth moves it
    geometry.setIndex(new THREE.BufferAttribute(cut.faces, 1));
    const mesh = new THREE.Mesh(geometry, which === 'shirt' ? shirtMaterial : dressMaterial);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    mesh.visible = false;
    try {
      const made = await drape.addCloth(mesh, {
        pin: pins, material: materialSettings, start: { positions, velocities },
        contactRadius: which === 'shirt' ? SHIRT_CONTACT : undefined,
      });
      drape.removeCloth(before);
      scene.remove(before.mesh);
      before.mesh.geometry.dispose();
      scene.add(mesh);
      worn.surface.dispose();
      const drawn = new SmoothSurface(mesh, settings.smooth);
      scene.add(drawn.mesh);
      if (which === 'shirt') {
        Object.assign(shirt!, { cloth: made, surface: drawn, rest, faces: cut.faces });
      } else {
        cloth = made;
        surface = drawn;
        dress!.rest = rest;
        dress!.faces = cut.faces;
        if (pins !== pinned) {
          underBodice.show(); // the bodice is open now: the body is seen through the cut
          dropStraps(); // and its straps hold nothing
          const stays = new Set(pins);
          dress!.pinned = pins;
          attachment!.keep((v) => stays.has(v));
        }
      }
      layer();
      restartPlayback();
    } catch (error) {
      stats.textContent = String(error);
    }
    building = false;
  }

  /*
   * The blade: with `blade` on, dragging over the clothes cuts them where the pointer went. The
   * stroke is a line on the screen, and so are the edges of the cloth's mesh under it: where the
   * stroke crosses an edge the cut passes through that point. Close to an end of the edge that is
   * the vertex there; anywhere else the edge gets a new vertex (see `splitEdges`), so the cut goes
   * where it was drawn and not along the nearest edges of the mesh, which made every slanted cut
   * a staircase. A stroke that comes onto the cloth or leaves it over its border crosses a border
   * edge, and the cut is open there.
   */
  const stroke: number[][] = [];
  const trace = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const traceLine = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
  trace.setAttribute('style', 'position:fixed;inset:0;width:100%;height:100%;pointer-events:none');
  traceLine.setAttribute('style', 'fill:none;stroke:#fff;stroke-width:2;stroke-linecap:round;opacity:0.9');
  trace.appendChild(traceLine);
  document.body.appendChild(trace);
  const raycaster = new THREE.Raycaster();
  /** A ray from the camera through a point of the window. */
  const aim = (x: number, y: number) => {
    const frame = renderer.domElement.getBoundingClientRect();
    raycaster.setFromCamera(new THREE.Vector2(((x - frame.left) / frame.width) * 2 - 1, 1 - ((y - frame.top) / frame.height) * 2), camera);
  };
  /** Is the trunk, the neck or the head on the ray, nearer than `distance`? Bones with 11 cm around them. */
  const trunk: THREE.Object3D[] = [];
  shown.traverse((object) => { if ((object as THREE.Bone).isBone && /(Hips|Spine\d?|Neck|Head)$/.test(object.name)) trunk.push(object); });
  const joint = new THREE.Vector3(), parentJoint = new THREE.Vector3(), onRay = new THREE.Vector3();
  const trunkBefore = (distance: number) => trunk.some((bone) => {
    if (!bone.parent || !trunk.includes(bone.parent)) return false;
    bone.getWorldPosition(joint);
    bone.parent.getWorldPosition(parentJoint);
    return raycaster.ray.distanceSqToSegment(parentJoint, joint, onRay) < 0.11 ** 2 && onRay.distanceTo(raycaster.ray.origin) < distance - 0.03;
  });
  const SNAP = 0.3; // a crossing this near an end of its edge, as a part of the edge, is that end
  function bladePath(points: number[][], which: Garment = 'dress'): { path: number[]; splits: number[][]; on: number } {
    const nothing = { path: [] as number[], splits: [] as number[][], on: 0 };
    const worn = garment(which);
    if (!worn || points.length < 2) return nothing;
    const count = worn.rest.length / 3;
    const shown = which === 'shirt' ? playback.shirtOnScreen : playback.onScreen;
    const where = shown?.length === 3 * count ? shown : worn.cloth.mesh.geometry.getAttribute('position').array;
    // The stroke cuts what it is drawn on: where another garment is in front, this one is missed.
    const all = [surface?.mesh, shirt?.surface.mesh].filter((mesh): mesh is THREE.Mesh => !!mesh);
    // The shirt's pins (its shoulder seams) are left alone: it hangs by them. The dress's bodice
    // is cut like the rest, and comes off the body around the cut (see `cutDress`).
    const fixed = new Uint8Array(count);
    if (which === 'shirt') for (const v of worn.pinned) fixed[v] = 1;
    // Samples a few pixels apart along the stroke.
    const samples: number[][] = [points[0]];
    for (const point of points) {
      const last = samples[samples.length - 1], gap = Math.hypot(point[0] - last[0], point[1] - last[1]);
      for (let k = 1; k <= Math.floor(gap / 5); k++) samples.push([last[0] + ((point[0] - last[0]) * 5 * k) / gap, last[1] + ((point[1] - last[1]) * 5 * k) / gap]);
    }
    if (samples.length < 2) return nothing;
    // Where each sample lands on this garment, if it does.
    const hits: (THREE.Vector3 | null)[] = samples.map(([x, y]) => {
      aim(x, y);
      // The nearest as drawn: the shirt is drawn over the dress, so it wins when it is a little behind.
      const seen = (found: THREE.Intersection) => found.distance - (found.object === shirt?.surface.mesh ? 0.1 : 0);
      const hit = raycaster.intersectObjects(all, false).sort((a, b) => seen(a) - seen(b))[0];
      if (!hit || hit.object !== worn.surface.mesh || !hit.face) return null;
      // Through the neck of the shirt the inside of its back is seen, and a stroke that started on
      // the neck cut the back. So cloth seen from inside (the shirt's triangles face out, the
      // dress's in) counts only where the trunk is not in front of it: a flap that has turned over
      // is cut, the far side of a garment is not.
      const normal = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
      const inside = normal.dot(raycaster.ray.direction) * (which === 'shirt' ? 1 : -1) > 0;
      return inside && trunkBefore(hit.distance) ? null : hit.point.clone();
    });
    const on = hits.filter((hit) => hit).length; // samples that landed on this garment
    if (!on) return nothing;
    nothing.on = on;
    /** Where the stroke landed around sample i: at it, or at the nearest sample that landed. */
    const landed = (i: number) => {
      for (let k = 0; k <= 4; k++) {
        const hit = hits[i - k] ?? hits[i + 1 + k];
        if (hit) return hit;
      }
      return null;
    };
    // The cloth's vertices on the screen, in the pixels the stroke is in.
    const frame = renderer.domElement.getBoundingClientRect();
    const screen = new Float32Array(2 * count), corner = new THREE.Vector3();
    let behind = false;
    for (let v = 0; v < count; v++) {
      corner.set(where[3 * v], where[3 * v + 1], where[3 * v + 2]).project(camera);
      if (corner.z > 1) behind = true;
      screen[2 * v] = frame.left + ((corner.x + 1) / 2) * frame.width;
      screen[2 * v + 1] = frame.top + ((1 - corner.y) / 2) * frame.height;
    }
    if (behind) return nothing; // the camera is inside the cloth
    const box = [Infinity, Infinity, -Infinity, -Infinity];
    for (const [x, y] of samples) {
      box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y);
      box[2] = Math.max(box[2], x); box[3] = Math.max(box[3], y);
    }
    // Each edge once, and how long the edges are.
    const faces = worn.faces;
    const edges = new Map<number, number[]>();
    let length = 0;
    for (let t = 0; t < faces.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const a = faces[t + k], b = faces[t + ((k + 1) % 3)];
        const key = Math.min(a, b) * count + Math.max(a, b);
        if (edges.has(key)) continue;
        edges.set(key, [Math.min(a, b), Math.max(a, b)]);
        length += Math.hypot(where[3 * a] - where[3 * b], where[3 * a + 1] - where[3 * b + 1], where[3 * a + 2] - where[3 * b + 2]);
      }
    }
    const reach = 1.5 * (length / edges.size);
    // Where the stroke crosses the edges. The far side of the cloth is under the stroke as well:
    // a crossing counts where the stroke landed near it.
    const crossings: { along: number; a: number; b: number; t: number }[] = [];
    for (const [a, b] of edges.values()) {
      if (fixed[a] && fixed[b]) continue;
      const ax = screen[2 * a], ay = screen[2 * a + 1], bx = screen[2 * b], by = screen[2 * b + 1];
      if (Math.max(ax, bx) < box[0] || Math.min(ax, bx) > box[2] || Math.max(ay, by) < box[1] || Math.min(ay, by) > box[3]) continue;
      for (let i = 0; i + 1 < samples.length; i++) {
        const [px, py] = samples[i], qx = samples[i + 1][0] - px, qy = samples[i + 1][1] - py;
        const ex = bx - ax, ey = by - ay, cross = qx * ey - qy * ex;
        if (Math.abs(cross) < 1e-9) continue;
        const s = ((ax - px) * ey - (ay - py) * ex) / cross, t = ((ax - px) * qy - (ay - py) * qx) / cross;
        if (s < 0 || s >= 1 || t < 0 || t > 1) continue;
        // (The drawn surface lies a little inside the mesh at its border, so the samples on both
        // sides of a border edge can have missed.)
        const hit = landed(i);
        if (!hit) break;
        const d = Math.hypot(
          where[3 * a] + t * (where[3 * b] - where[3 * a]) - hit.x,
          where[3 * a + 1] + t * (where[3 * b + 1] - where[3 * a + 1]) - hit.y,
          where[3 * a + 2] + t * (where[3 * b + 2] - where[3 * a + 2]) - hit.z);
        if (d < reach) crossings.push({ along: i + s, a, b, t });
        break; // an edge is cut once, where the stroke first comes to it
      }
    }
    crossings.sort((a, b) => a.along - b.along);
    // The points of the cut in the order of the stroke: vertices, and edges to put a vertex on.
    // Vertices that may not be cut (`fixed`) are left alone.
    const splits: number[][] = [], nodes: number[] = [], taken = new Set<number>();
    for (const { a, b, t } of crossings) {
      const near = t < SNAP ? a : t > 1 - SNAP ? b : -1;
      if (near >= 0 && !fixed[near]) {
        if (!taken.has(near)) { taken.add(near); nodes.push(near); }
      } else if (t > SNAP / 2 && t < 1 - SNAP / 2) {
        nodes.push(count + splits.length);
        splits.push([a, b, t]);
      }
    }
    if (nodes.length < 2) return nothing;
    // The mesh with those vertices in it: who is joined to whom, and which vertices are on the border.
    const total = count + splits.length;
    const split = splits.length ? splitEdges(count, faces, splits.flatMap(([a, b]) => [a, b])) : faces;
    const next: number[][] = Array.from({ length: total }, () => []);
    const sides = new Map<number, number>();
    for (let t = 0; t < split.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const a = split[t + k], b = split[t + ((k + 1) % 3)];
        const key = Math.min(a, b) * total + Math.max(a, b);
        if (!sides.has(key)) { next[a].push(b); next[b].push(a); }
        sides.set(key, (sides.get(key) ?? 0) + 1);
      }
    }
    const border = new Uint8Array(total);
    for (const [key, uses] of sides) if (uses === 1) border[Math.floor(key / total)] = border[key % total] = 1;
    /** The shortest way along edges from a vertex to the first one that `wanted` accepts, within `reach` edges. */
    const walk = (from: number, wanted: (v: number) => boolean, reach: number) => {
      const before = new Map<number, number>([[from, -1]]);
      let ring = [from];
      for (let hop = 0; hop <= reach && ring.length; hop++) {
        const following: number[] = [];
        for (const v of ring) {
          if (wanted(v)) {
            const way = [v];
            while (before.get(way[0])! >= 0) way.unshift(before.get(way[0])!);
            return way;
          }
          for (const w of next[v]) if (!before.has(w) && !(w < count && fixed[w])) { before.set(w, v); following.push(w); }
        }
        ring = following;
      }
      return null;
    };
    // Two points in a row are joined by an edge when the stroke went through one triangle from
    // the one to the other. Where they are not (the stroke left the cloth for a moment: a hand in
    // front, the outline), they are joined along edges if that is not far, and else the cut starts
    // again and its longest stretch is kept.
    let path = [nodes[0]], longest: number[] = [];
    for (let i = 1; i < nodes.length; i++) {
      const way = walk(path[path.length - 1], (v) => v === nodes[i], 10);
      // Where the cloth curls (a hem lying on the belly) the stroke meets its edges out of order
      // on the screen, and the way to the next point goes back over the path. A cut does not pass
      // a vertex twice (the two sides stayed joined by it): it goes on from where it was before.
      if (way) for (const v of way.slice(1)) {
        const before = path.indexOf(v);
        if (before >= 0) path.length = before + 1; else path.push(v);
      }
      else {
        if (path.length > longest.length) longest = path;
        path = [nodes[i]];
      }
    }
    if (longest.length > path.length) path = longest;
    // The cut runs from the first edge the stroke crossed to the last. A stroke that began or
    // ended off the cloth without crossing a border edge on the screen (the border seen edge on)
    // still cuts through the border, if it is close; and a cut that stops one edge short of the
    // border goes through as well, as cloth would tear there. Without this a piece cut off stayed
    // hanging by a corner.
    if (!border[path[0]]) {
      const way = walk(path[0], (v) => border[v] === 1, hits[0] ? 1 : 3);
      if (way) path = [...way.slice(1).reverse(), ...path];
    }
    if (!border[path[path.length - 1]]) {
      const way = walk(path[path.length - 1], (v) => border[v] === 1, hits[hits.length - 1] ? 1 : 3);
      if (way) path.push(...way.slice(1));
    }
    if (path.length < 2) return nothing;
    // Only the new vertices the cut passes through are made.
    const kept = splits.map((_, k) => path.includes(count + k));
    const renumbered = new Map<number, number>();
    kept.forEach((keep, k) => keep && renumbered.set(count + k, count + renumbered.size));
    return { path: path.map((v) => renumbered.get(v) ?? v), splits: splits.filter((_, k) => kept[k]), on };
  }
  /**
   * Is this point of the window on the character or close beside it? Close counts: a cut from the
   * side begins in the air next to the skirt. The cloth's vertices and the body's joints on the
   * screen, with 45 pixels around them.
   */
  const figureBones: THREE.Object3D[] = [];
  shown.traverse((object) => { if ((object as THREE.Bone).isBone) figureBones.push(object); });
  const onFigure = (x: number, y: number) => {
    const frame = renderer.domElement.getBoundingClientRect(), at = new THREE.Vector3();
    const near = () => {
      at.project(camera);
      return Math.hypot(frame.left + ((at.x + 1) / 2) * frame.width - x, frame.top + ((1 - at.y) / 2) * frame.height - y) < 45;
    };
    for (const shownCloth of [playback.onScreen, playback.shirtOnScreen]) {
      if (!shownCloth) continue;
      for (let i = 0; i < shownCloth.length; i += 3) if (at.set(shownCloth[i], shownCloth[i + 1], shownCloth[i + 2]) && near()) return true;
    }
    return figureBones.some((bone) => bone.getWorldPosition(at) && near());
  };
  // In cut mode a drag that starts on the character or close to it cuts, and one that starts away
  // from it turns the view as always: clothes are cut from all sides. Before the controls hear of
  // it (capture).
  renderer.domElement.addEventListener('pointerdown', (event) => {
    if (!settings.blade || event.button !== 0) return;
    if (!event.isPrimary) { // a second finger: this is a pinch, not a cut
      stroke.length = 0;
      traceLine.setAttribute('points', '');
      controls.enableRotate = true;
      return;
    }
    const cutting = onFigure(event.clientX, event.clientY);
    controls.enableRotate = !cutting;
    if (!cutting) return;
    renderer.domElement.setPointerCapture(event.pointerId);
    stroke.length = 0;
    stroke.push([event.clientX, event.clientY]);
  }, { capture: true });
  renderer.domElement.addEventListener('pointermove', (event) => {
    if (!stroke.length) return;
    stroke.push([event.clientX, event.clientY]);
    traceLine.setAttribute('points', stroke.map((point) => point.join(',')).join(' '));
  });
  const endStroke = () => {
    if (!stroke.length) return;
    // Each garment is cut where the stroke lay on it.
    // One stroke cuts one garment: a cut down the shirt that ends on the skirt below it is not
    // meant for the skirt. The outer one, if the stroke lay on it for more than a few pixels:
    // scissors meet what is on top, and around an open shirt every stroke begins or ends on the
    // dress under it. (Samples are 5 pixels apart.)
    const cuts = (['shirt', 'dress'] as const).map((which) => ({ which, ...bladePath(stroke, which) }));
    stroke.length = 0;
    traceLine.setAttribute('points', '');
    const { which, path, splits } = cuts[0].on >= 3 || cuts[0].on >= cuts[1].on ? cuts[0] : cuts[1];
    if (path.length > 1) cutDress(path, which, splits);
  };
  renderer.domElement.addEventListener('pointerup', endStroke);
  renderer.domElement.addEventListener('pointercancel', endStroke);

  // A request that arrives while the clothes are being made is not dropped (the last change to a
  // setting would be lost): they are made once more when this round is done.
  let rebuildAgain = false, settling = false, frozen = false;
  const SETTLE = 0.3; // seconds the cloth is given after the arms are down
  /*
   * The bodice is pinned: it rides on the body and does not collide with it, so nothing keeps the
   * skin under it from showing where the two move apart (a soft body in a dance: at the chest,
   * the sides, the back). What the bodice covers is therefore not drawn, as tight clothes are
   * done in games: the body's triangles that lie wholly under it, a little inside its top edge
   * and above the waist, where the free skirt begins and one can see under it. The collider keeps
   * the whole body. Worked out from the dress as it is cut, for any figure.
   */
  const underBodice = (() => {
    const meshes = skinned(shown).map((mesh) => {
      const whole = mesh.geometry.getIndex()?.array ?? Uint32Array.from({ length: mesh.geometry.getAttribute('position').count }, (_, i) => i);
      mesh.geometry = mesh.geometry.clone(); // the actor's copy, which the collider reads, stays whole
      return { mesh, whole: Uint32Array.from(whole) };
    });
    const show = () => meshes.forEach(({ mesh, whole }) => mesh.geometry.setIndex(new THREE.BufferAttribute(whole, 1)));
    const hide = (positions: ArrayLike<number>, pinned: number[]) => {
      show();
      if (pinned.length < 3 || query.get('skin') === 'all') return;
      // The bodice by direction around its middle: how high it reaches there.
      const BINS = 32;
      let cx = 0, cz = 0;
      for (const v of pinned) { cx += positions[3 * v]; cz += positions[3 * v + 2]; }
      cx /= pinned.length; cz /= pinned.length;
      const bin = (x: number, z: number) => Math.floor(((Math.atan2(z - cz, x - cx) / (2 * Math.PI) + 1) % 1) * BINS) % BINS;
      const top = new Float32Array(BINS).fill(-Infinity);
      for (const v of pinned) {
        const at = bin(positions[3 * v], positions[3 * v + 2]);
        top[at] = Math.max(top[at], positions[3 * v + 1]);
      }
      // A direction with no vertex of its own takes the lower of its neighbours'.
      const reach = (at: number) => {
        if (top[at] > -Infinity) return top[at];
        return Math.min(top[(at + 1) % BINS], top[(at + BINS - 1) % BINS]);
      };
      shown.updateMatrixWorld(true);
      const point = new THREE.Vector3();
      for (const { mesh, whole } of meshes) {
        const skinIndex = mesh.geometry.getAttribute('skinIndex'), skinWeight = mesh.geometry.getAttribute('skinWeight');
        const covered = new Uint8Array(skinIndex.count);
        for (let i = 0; i < covered.length; i++) {
          let best = 0;
          for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, best)) best = k;
          if (/(Arm|Hand)/.test(mesh.skeleton.bones[skinIndex.getComponent(i, best)].name)) continue;
          mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld);
          covered[i] = point.y > WAIST + 0.01 && point.y < reach(bin(point.x, point.z)) - 0.008 ? 1 : 0;
        }
        const kept: number[] = [];
        for (let t = 0; t < whole.length; t += 3) {
          if (!(covered[whole[t]] && covered[whole[t + 1]] && covered[whole[t + 2]])) kept.push(whole[t], whole[t + 1], whole[t + 2]);
        }
        mesh.geometry.setIndex(kept);
      }
    };
    return { hide, show };
  })();

  async function rebuild(): Promise<void> {
    if (building || settling) {
      rebuildAgain = true;
      return;
    }
    building = true;
    frozen = true;
    cutsLost ||= wasCut;
    wasCut = false;
    showNotice(true);
    while (stepping) await new Promise((resolve) => setTimeout(resolve, 10));
    if (cloth) {
      drape.removeCloth(cloth);
      scene.remove(cloth.mesh);
      cloth.mesh.geometry.dispose();
      cloth = null;
      surface?.dispose();
      surface = null;
    }
    dropStraps();
    if (shirt) {
      drape.removeCloth(shirt.cloth);
      scene.remove(shirt.cloth.mesh);
      shirt.cloth.mesh.geometry.dispose();
      shirt.surface.dispose();
      shirt = null;
    }
    // The dress is cut with the arms out to the sides and the arms then come down onto it. Cut in
    // the standing pose, the skirt would be built around the hands hanging at the hips, and a hand
    // that starts inside the skirt stays there and drags it along.
    mixer.stopAllAction();
    armsOut.forEach(({ p, q }, i) => {
      actorBones[i].position.copy(p);
      actorBones[i].quaternion.copy(q);
    });
    actor.rotation.y = shown.rotation.y = 0;
    actor.updateMatrixWorld(true);
    drape.placeColliders();
    show(pose());
    const body = sampleBody(skinned(actor));
    const top = necklineOf(skinned(actor));
    const { geometry, pinned, rows, above } = buildDress(body, {
      segments: settings.segments, hem: settings.hem, flare: settings.flare, ease: 0.015,
      // Under a shirt only a waistband is left of the bodice: pinned to the body it does not move
      // as the shirt does, and showed through the shirt's back in the run.
      neckline: top.sides, front: top.front, held: HELD_ROWS,
    });
    dress = {
      rest: Float32Array.from(geometry.getAttribute('position').array), faces: Uint32Array.from(geometry.getIndex()!.array),
      pinned, segments: settings.segments, rows, top: above,
    };
    const mesh = new THREE.Mesh(geometry, dressMaterial);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    scene.add(mesh);
    try {
      cloth = await drape.addCloth(mesh, { pin: pinned, material: materialSettings });
      attachment = new Attachment(pinned, geometry.getAttribute('position').array, body);
      // Not under a shirt: cut open, it showed the hole where the body was not drawn.
      if (settings.shirt) underBodice.show(); else underBodice.hide(geometry.getAttribute('position').array, pinned);
      surface = new SmoothSurface(mesh, settings.smooth);
      mesh.visible = false;
      scene.add(surface.mesh);
      await finish();
      if (settings.style === 'slip' && !settings.shirt && HELD_ROWS === Infinity) {
        // Half way from the neck's foot to the shoulder joint, on the figure that is drawn.
        shown.updateMatrixWorld(true);
        const inner = new THREE.Vector3(), outer = new THREE.Vector3();
        shown.traverse((object) => {
          if (/LeftShoulder$/.test(object.name)) object.getWorldPosition(inner);
          if (/LeftArm$/.test(object.name)) object.getWorldPosition(outer);
        });
        const trunk = sampleBody(skinned(shown), /(Spine\d?|Neck|Shoulder)$/);
        const cut = buildStraps(trunk, (geometry.getAttribute('position').array as Float32Array).subarray(0, 3 * settings.segments), 0.5 * (Math.abs(inner.x) + Math.abs(outer.x)));
        const count = cut.getAttribute('position').count;
        if (count) {
          const worn = new THREE.Mesh(cut, dressMaterial);
          worn.castShadow = worn.receiveShadow = true;
          worn.frustumCulled = false;
          scene.add(worn);
          straps = { mesh: worn, attachment: new Attachment(Array.from({ length: count }, (_, i) => i), cut.getAttribute('position').array, trunk) };
        }
      }
      if (settings.shirt) {
        const arm = new THREE.Vector3();
        actor.traverse((object) => { if (/LeftArm$/.test(object.name)) object.getWorldPosition(arm); });
        // The same grid at every quality: on a coarser one (3 cm and up) a shoulder slipped between
        // the vertices and out through the neck in the run.
        const cut = buildShirt(0.0215, arm, WAIST);
        const flat = Float32Array.from(cut.geometry.getAttribute('position').array);
        const worn = new THREE.Mesh(cut.geometry, shirtMaterial);
        worn.castShadow = worn.receiveShadow = true;
        worn.frustumCulled = false;
        worn.visible = false;
        scene.add(worn);
        // The shoulder seams next to the neck rest on the shoulders and ride on the body from there.
        // (Not the neck: found within reach of a seam's end, it lifted the collar's corners up onto it.)
        const upper = sampleBody(skinned(actor), /(Spine1|Spine2|LeftShoulder|RightShoulder)$/);
        for (const v of cut.hung) {
          let highest = -Infinity;
          for (let i = 0; i < upper.positions.length; i += 3) {
            if (Math.hypot(upper.positions[i] - cut.worn[3 * v], upper.positions[i + 2] - cut.worn[3 * v + 2]) < 0.025) highest = Math.max(highest, upper.positions[i + 1]);
          }
          if (highest > 0) cut.worn[3 * v + 1] = Math.min(highest, arm.y + 0.06) + 0.012;
        }
        const shirtCloth = await drape.addCloth(worn, { pin: cut.hung, material: materialSettings, contactRadius: SHIRT_CONTACT, start: { positions: cut.worn } });
        const shirtSurface = new SmoothSurface(worn, settings.smooth);
        scene.add(shirtSurface.mesh);
        shirt = {
          cloth: shirtCloth, surface: shirtSurface, attachment: new Attachment(cut.hung, cut.worn, upper),
          rest: flat, faces: Uint32Array.from(cut.geometry.getIndex()!.array), pinned: cut.hung,
        };
      }
      layer();
      restartPlayback();
    } catch (error) {
      stats.textContent = String(error);
    }
    // While an action fades in the mixer blends it with the pose above, which lowers the arms.
    current = actions[settings.animation] ?? actions.idle;
    current.reset().fadeIn(ARMS_DOWN).play();
    building = false;
    /*
     * The clothes are made on the T pose and the arms then come down with the cloth simulated, which
     * takes a second and is not something to watch. So that second is simulated with the picture
     * held: nothing is drawn from the moment the old clothes go until the new ones hang, and then
     * the newest state is shown at once.
     */
    if (!rebuildAgain && cloth) {
      settling = true;
      const frame = settings.substepsPerFrame * drape.params.dt;
      for (let time = 0; time < ARMS_DOWN + SETTLE && !rebuildAgain; time += frame) await advance();
      settling = false;
      playback.shots.splice(0, playback.shots.length - 1); // straight to the last of them
    }
    if (rebuildAgain) {
      rebuildAgain = false;
      return rebuild();
    }
    frozen = false;
    showNotice(false);
  }

  // Every setting, for those who want them: shown by the widget's `advanced` switch.
  const gui = new GUI({ title: 'Advanced', container: stage });
  const characterFolder = gui.addFolder('character');
  const DANCES = ['twist', 'salsa', 'samba', 'freestyle', 'spin'];
  // Into and out of a dance the poses are further apart than between walking and running.
  const animate = (name: string) => playAnimation(name, DANCES.includes(name) || DANCES.includes(settings.animation) ? 0.6 : 0.35);
  let animationControl = characterFolder.add(settings, 'animation', Object.keys(actions)).onChange(animate);
  characterFolder.add(settings, 'speed', 0, 1.5, 0.05).name('animation speed');
  characterFolder.add(settings, 'turn', -2, 2, 0.1).name('turn (rad/s)');
  drape.params.triangleContact = query.get('triangles') !== '0';
  const marginControl = characterFolder.add(settings, 'margin', 0.002, 0.03, 0.001).name('collision margin')
    .onChange((margin: number) => colliders.forEach((collider) => (collider.margin = margin)));
  // Only cloth vertices collide, so a cloth triangle cuts across a knee by about d^2 / (8 R) for
  // edges of length d on a curve of radius R: a coarser dress needs a larger margin to hide that.
  // Under a shirt at least 12 mm: with 6 the arms came out of their sleeves in a long run.
  // With triangleContact the centres of the triangles collide as well and half of that is enough.
  // It also has to be less: where a hand comes closer to the body than the two margins, the cloth
  // on the body stands higher than the underside of the hand, and the hand pushes it along instead
  // of passing over it (in the twist it took the skirt up with it, see docs/notes.md).
  const fitMargin = () => {
    const vertices = Math.max(settings.shirt ? 0.012 : 0.004, +(0.006 * (56 / settings.segments) ** 2).toFixed(3));
    marginControl.setValue(Math.min(0.03, drape.params.triangleContact ? vertices / 2 : vertices));
  };
  fitMargin();
  const dressFolder = gui.addFolder('dress');
  const segmentsControl = dressFolder.add(settings, 'segments', [32, 40, 56, 72, 96]).name('resolution').onChange(() => {
    fitMargin();
    fitHands();
    rebuild();
  });
  const smoothControl = dressFolder.add(settings, 'smooth', [0, 1, 2]).name('smoothing levels').onChange(rebuild);
  // The preset on top: it only sets the two controls above.
  const qualityControl = dressFolder.add(settings, 'quality', Object.keys(QUALITY)).onChange((name: string) => {
    settings.smooth = QUALITY[name].smooth;
    smoothControl.updateDisplay();
    if (settings.segments === QUALITY[name].segments) rebuild();
    else segmentsControl.setValue(QUALITY[name].segments);
  });
  const hemControl = dressFolder.add(settings, 'hem', 0.25, 0.95, 0.05).name('hem height (m)').onFinishChange(rebuild);
  dressFolder.add(settings, 'flare', 0, 0.8, 0.05).onFinishChange(rebuild);
  const colorControl = dressFolder.addColor(dressMaterial, 'color');
  // One button turns the blade on and off. While it is on, dragging cuts and does not turn the
  // view (the wheel still zooms), and a note on screen says so.
  const hint = document.createElement('div');
  hint.textContent = 'Drag across the clothes to cut · away from them to turn';
  hint.className = 'hint';
  hint.style.display = 'none';
  stage.appendChild(hint);
  let sync = () => {};
  settings.cut = () => {
    settings.blade = !settings.blade;
    controls.enableRotate = true; // decided at each press while cutting (see the pointerdown above)
    bladeTime = 0;
    held = null;
    renderer.domElement.style.cursor = settings.blade ? 'crosshair' : '';
    hint.style.display = settings.blade ? '' : 'none';
    cutButton.name(settings.blade ? 'stop cutting' : 'cut the clothes');
    // The character stands still to be cut: on a running one the stroke lands somewhere else by
    // the time it is finished. Once it stands it does not move at all, like a tailor's dummy (see
    // `advance`); the cloth is simulated on. Leaving cut mode takes up the animation again.
    if (settings.blade) {
      resume = { animation: settings.animation, turn: settings.turn };
      settings.animation = 'idle';
      settings.turn = 0;
    } else if (resume) {
      Object.assign(settings, resume);
      resume = null;
    }
    playAnimation(settings.animation);
    gui.controllersRecursive().forEach((controller) => controller.updateDisplay());
    sync();
  };
  let resume: { animation: string; turn: number } | null = null;
  let bladeTime = 0; // simulated seconds in cut mode
  let held: ReturnType<typeof pose> | null = null; // the pose the character is held in while it is cut
  const cutButton = dressFolder.add(settings, 'cut').name('cut the clothes');
  const shirtControl = dressFolder.add(settings, 'shirt').onChange(() => { fitMargin(); rebuild(); });
  const shirtColorControl = dressFolder.addColor(shirtMaterial, 'color').name('shirt color');
  const mirrorControl = dressFolder.add(settings, 'mirror').name('floor reflection').onChange(showMirror);
  const materialFolder = gui.addFolder('material');
  const applyMaterial = () => {
    if (cloth) Object.assign(cloth.material, materialSettings);
    if (shirt) Object.assign(shirt.cloth.material, materialSettings);
  };
  materialFolder.add(materialSettings, 'stretchStiffness', 1, 100, 1).name('stretch').onChange(applyMaterial);
  materialFolder.add(materialSettings, 'areaStiffness', 1, 100, 1).name('area').onChange(applyMaterial);
  materialFolder.add(materialSettings, 'bendStiffness', 0, 0.02, 0.0005).name('bend').onChange(applyMaterial);
  materialFolder.add(materialSettings, 'density', 0.05, 1, 0.05).onChange(applyMaterial);
  materialFolder.add(materialSettings, 'friction', 0, 1.5, 0.05).onChange(applyMaterial);
  // Off unless switched on here: cloth resting on the body holds on to it instead of creeping.
  materialFolder.add({ stick: !!drape.params.frictionStick }, 'stick').name('sticking friction')
    .onChange((on: boolean) => { drape.params.frictionStick = on; });
  materialFolder.add({ triangles: !!drape.params.triangleContact }, 'triangles').name('triangle contact')
    .onChange((on: boolean) => { drape.params.triangleContact = on; fitMargin(); });
  const windFolder = gui.addFolder('wind');
  const windControl = windFolder.add(settings, 'windX', -10, 10, 0.5).name('x (m/s)');
  windFolder.add(settings, 'windZ', -10, 10, 0.5).name('z (m/s)');
  windFolder.add(drape.params, 'windDrag', 0, 3, 0.05).name('air drag');
  const solverFolder = gui.addFolder('solver').close();
  const substepControl = solverFolder.add(settings, 'substepsPerFrame', 1, 8, 1).name('substeps / frame');
  solverFolder.add(settings, 'rate', [120, 180, 240, 300]).name('substeps / second').onChange((rate: number) => {
    drape.params.dt = 1 / rate;
    substepControl.setValue(Math.round(rate / 60));
  });
  solverFolder.add(drape.params, 'iterations', 1, 30, 1);
  solverFolder.add(settings, 'blend').name('smooth playback');
  solverFolder.add(drape.params, 'damping', 0, 5, 0.1);
  solverFolder.add(drape.params, 'velocitySmoothing', 0, 0.3, 0.005).name('velocity smoothing');
  gui.add(settings, 'paused');
  gui.add(settings, 'reset');

  /*
   * The widget's own controls: the few choices that need no explaining. Each one drives the
   * control of the same setting in the panel above, so the two cannot disagree.
   */
  const motions = ['idle', 'walk', 'run'].filter((name) => actions[name]);
  const pick = async (name: string) => {
    if (!actions[name]) {
      await loadDance(name);
      animationControl.destroy(); // the list has grown
      animationControl = characterFolder.add(settings, 'animation', Object.keys(actions)).onChange(animate);
    }
    animate(name); // before the setting changes: the fade depends on what is playing now
    settings.animation = name;
    animationControl.updateDisplay();
    sync();
  };
  const motion = choice('Motion', motions, settings.animation, pick);
  const dance = choice('Dance', DANCES, settings.animation, pick);
  const quality = choice('Quality', Object.keys(QUALITY), settings.quality, (name) => qualityControl.setValue(name));
  // Another figure is another skeleton, body sample, collider and fit of the clothes: the demo is
  // started over with it, in the page as it is. The address says which, so that loading the page
  // again gives the same figure; whatever else it asks for is kept.
  const character = choice('Character', figures, figure, (name) => {
    if (name === figure) return;
    if (!started || over) return character.set(figure); // still loading
    const address = new URL(location.href);
    if (name === 'xbot') address.searchParams.delete('character'); else address.searchParams.set('character', name);
    history.replaceState(null, '', address);
    void startOver();
  });
  // Light, low in saturation, so each sits with any of the dress colours: cream, blush, sky, sage, butter.
  const SHIRT_COLORS = ['#f2eadb', '#f1d0c8', '#cddff0', '#cfdfc6', '#f3e3ab'];
  const shirtColor = swatches('Shirt colour', SHIRT_COLORS, SHIRT_COLORS[0], (picked) => {
    shirtMaterial.color.set(picked);
    shirtColorControl.updateDisplay();
  });
  shirtColor.element.hidden = !settings.shirt;
  const shirtSwitch = toggle('T-shirt', settings.shirt, (on) => {
    shirtColor.element.hidden = !on;
    shirtControl.setValue(on);
  });
  // Skirt length: the slider runs from short to long, the setting is the hem's height above the floor.
  const HEM_SPAN = 1.15;
  const length = slider('Length', 0.4, 0.8, HEM_SPAN - settings.hem, (long) => {
    settings.hem = +(HEM_SPAN - long).toFixed(2);
    hemControl.updateDisplay();
    rebuild();
  }, true);
  const wind = slider('Wind', 0, 8, settings.windX, (speed) => {
    settings.windX = speed;
    windControl.updateDisplay();
  });
  const mirrorSwitch = toggle('Reflection', settings.mirror, (on) => mirrorControl.setValue(on));
  const COLORS = ['#c8423c', '#2f6f9f', '#3f8f5f', '#b17302', '#3a3a44'];
  const GOLD = COLORS[3];
  const color = swatches('Dress', COLORS, settings.style === 'slip' ? GOLD : COLORS[0], (picked) => {
    dressMaterial.color.set(picked);
    colorControl.updateDisplay();
  });
  if (settings.style === 'slip') dressMaterial.color.set(GOLD);
  // The cut: the strapless dress, or a slip dress (shoulder straps, satin; gold unless another
  // colour was picked for it).
  const style = choice('Style', ['Classic', 'Slip'], settings.style === 'slip' ? 'Slip' : 'Classic', (picked) => {
    const was = settings.style === 'slip' ? GOLD : COLORS[0], now = picked === 'Slip' ? GOLD : COLORS[0];
    settings.style = picked === 'Slip' ? 'slip' : 'classic';
    if (`#${dressMaterial.color.getHexString()}` === was) {
      dressMaterial.color.set(now);
      color.set(now);
      colorControl.updateDisplay();
    }
    rebuild();
  });
  const cutAction = action('Cut the clothes', () => settings.cut());
  const pauseAction = action('Pause', () => {
    settings.paused = !settings.paused;
    gui.controllersRecursive().forEach((controller) => controller.updateDisplay());
    sync();
  });
  const resetAction = action('Reset', () => settings.reset());
  // Advanced: the full panel and the numbers.
  const showAdvanced = (on: boolean) => {
    gui.domElement.style.display = on ? '' : 'none';
    stats.hidden = !on;
  };
  /*
   * Zooming. The wheel over the widget scrolls the page until the scene has been pressed or
   * dragged: someone scrolling past should not be caught in it. After that the wheel zooms until
   * the pointer leaves. A pinch on a trackpad (a wheel event with ctrl held) and the two buttons
   * always zoom; on a touch screen one finger turns the view and two fingers zoom and move it.
   */
  controls.minDistance = 1.2;
  controls.maxDistance = 7;
  let engaged = false;
  stage.addEventListener('pointerdown', () => {
    engaged = true;
    guide.classList.add('seen');
  }, { signal: ending.signal });
  stage.addEventListener('pointerleave', () => (engaged = false), { signal: ending.signal });
  stage.addEventListener('wheel', (event) => (controls.enableZoom = engaged || event.ctrlKey), { capture: true, signal: ending.signal });
  // The buttons glide to the new distance, as the wheel does, and do not jump there. Pressed again
  // on the way, the glide goes on to the further distance.
  let zoomTo = 0, zooming = 0;
  const zoomBy = (factor: number) => {
    const distance = () => camera.position.distanceTo(controls.target);
    zoomTo = THREE.MathUtils.clamp((zooming ? zoomTo : distance()) * factor, controls.minDistance, controls.maxDistance);
    if (zooming) return;
    let last = performance.now();
    const glide = (now: number) => {
      // A fixed part of what is left in every moment: fast at first, then easing out.
      const part = 1 - Math.exp(-(now - last) / 90);
      last = now;
      const from = distance(), to = Math.abs(zoomTo - from) < 0.002 ? zoomTo : from + (zoomTo - from) * part;
      camera.position.sub(controls.target).setLength(to).add(controls.target);
      controls.update();
      zooming = to === zoomTo ? 0 : requestAnimationFrame(glide);
    };
    zooming = requestAnimationFrame(glide);
  };
  // In a corner of the scene: a note that it is 3D and can be turned, and the zoom buttons.
  const guide = document.createElement('div');
  guide.className = 'guide';
  guide.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 4 7.5v9L12 21l8-4.500v-9L12 3Zm0 0v9m0 0 8-4.500M12 12 4 7.500"/></svg>' +
    '<span>Drag to rotate · scroll or pinch to zoom</span>';
  const zoomButtons = document.createElement('div');
  zoomButtons.className = 'zoom';
  for (const [label, name, factor] of [['+', 'Zoom in', 0.8], ['−', 'Zoom out', 1.25]] as const) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-label', name);
    button.addEventListener('click', () => zoomBy(factor));
    zoomButtons.appendChild(button);
  }
  stage.append(guide, zoomButtons);
  const advancedSwitch = toggle('Advanced', query.has('advanced'), showAdvanced);
  showAdvanced(query.has('advanced'));
  sync = () => {
    motion.set(settings.animation);
    dance.set(settings.animation);
    cutAction.set(settings.blade ? 'Stop cutting' : 'Cut the clothes');
    cutAction.active(settings.blade);
    pauseAction.set(settings.paused ? 'Play' : 'Pause');
  };
  const choices = document.createElement('div'), clothes = document.createElement('div'), buttons = document.createElement('div');
  choices.className = clothes.className = 'choices';
  buttons.className = 'actions';
  choices.append(character.element, motion.element, dance.element, quality.element);
  clothes.append(color.element, style.element, length.element, shirtSwitch.element, shirtColor.element);
  buttons.append(cutAction.element, pauseAction.element, resetAction.element, wind.element, mirrorSwitch.element, advancedSwitch.element);
  ui.controls.append(choices, clothes, buttons);


  const resized = new ResizeObserver(() => {
    if (!stage.clientWidth || !stage.clientHeight) return;
    camera.aspect = stage.clientWidth / stage.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stage.clientWidth, stage.clientHeight);
    mirror.getRenderTarget().setSize(mirrorSize()[0], mirrorSize()[1]);
  });
  resized.observe(stage);
  // Scrolled out of sight, the widget stops stepping: nobody is watching, and it keeps the GPU busy.
  let inSight = true;
  const sighted = new IntersectionObserver((entries) => (inSight = entries[entries.length - 1].isIntersecting));
  sighted.observe(stage);

  /** One display frame of simulation: pose the actor, move the pins, step, then show that pose. */
  const advance = () => {
    const frame = settings.substepsPerFrame * drape.params.dt;
    // In cut mode the pose is held once the character has come to stand (half a second).
    // The pose is put back every step: the hands and arms are moved clear of the cloth after it,
    // and a mixer that is not moving does not write the bones again.
    if (settings.blade) bladeTime += frame;
    if (held) held.forEach(({ p, q }, i) => { actorBones[i].position.copy(p); actorBones[i].quaternion.copy(q); });
    else mixer.update(frame * settings.speed);
    if (settings.blade && bladeTime > 0.5) held ??= pose();
    actor.rotation.y += settings.turn * frame;
    clearHands();
    clearArms();
    standOnFloor();
    actor.updateMatrixWorld(true);
    attachment!.apply(cloth!);
    shirt?.attachment.apply(shirt.cloth);
    const snapshot = pose(), heading = actor.rotation.y;
    drape.params.wind = [settings.windX, 0, settings.windZ];
    stepping++;
    const begun = (schedule.started = performance.now());
    schedule.simulated += frame; // counted when it starts: the next step may start before this one is back
    return drape.step(frame).then(() => {
      fps.stepped++;
      record(snapshot, heading, frame);
    }).finally(() => {
      stepping--;
      // A step that took over two display frames to come back: work has piled up behind it. The
      // steps under way are let finish before another starts. Going on two at a time keeps the
      // pile, and every step then takes as long (44 cloth updates a second where 60 were possible).
      if (stepping && performance.now() - begun > 36) draining = true;
      if (!stepping) draining = false;
      // Behind the clock: straight on to the next step. Waiting for the next display frame would
      // round a 20 ms step up to two frames, and would never make up for a late step. Only while
      // frames are being drawn, though: a tab in the background or a hidden pane draws few or
      // none, and stepping on at full speed there would take the GPU from whatever is in front.
      // And only with no other step under way (see `apart`).
      if (!stepping && ready() && !document.hidden && performance.now() - schedule.frame < 100 && due()) advance();
    });
  };
  /*
   * When to step. The simulation is held to the wall clock: a step starts when the simulated time
   * is behind the time passed, so a step that came late is made up for by the next ones starting
   * at once, and the dress runs at real time whenever the solver can on average. (Starting one
   * step per display frame, any step a little over 16.7 ms cost a whole frame: 42 to 56 cloth
   * updates a second, changing all the time, where 60 were possible.) A solver that cannot keep
   * up is not asked to: more than three steps behind, the clock is set back.
   */
  const schedule = { origin: 0, simulated: 0, last: 0, frame: 0, started: 0 };
  /*
   * With a step under way, the next one starts only at a display frame, and never within half a
   * frame of the last. Started the moment a result came back, the steps kept two under way all
   * the time and each then took 46 ms to come back where it takes 28: 44 cloth updates a second
   * in place of 60, fewer than without the overlap, and it did not recover by itself.
   */
  const apart = () => performance.now() - schedule.started > 8;
  const due = () => {
    const now = performance.now(), frame = settings.substepsPerFrame * drape.params.dt;
    if (now - schedule.last > 250) { // just started, or paused for a while
      schedule.origin = now;
      schedule.simulated = 0;
    }
    schedule.last = now;
    const behind = (now - schedule.origin) / 1000 - schedule.simulated;
    if (behind > 3 * frame) schedule.origin = now - (schedule.simulated + 3 * frame) * 1000;
    return behind > -0.5 * frame;
  };
  let draining = false;
  const ready = () => !!cloth && !!attachment && !settings.paused && !building && !settling && stepping < (draining ? 1 : drape.maxPending) && inSight;

  // Frames drawn and cloth updates finished, counted over half a second.
  const fps = { drawn: 0, stepped: 0, since: performance.now(), display: 0, cloth: 0 };
  const countFps = () => {
    fps.drawn++;
    const elapsed = performance.now() - fps.since;
    if (elapsed < 500) return;
    fps.display = (fps.drawn * 1000) / elapsed;
    fps.cloth = (fps.stepped * 1000) / elapsed;
    fps.drawn = fps.stepped = 0;
    fps.since = performance.now();
  };
  let smoothed = 0;
  /** Take this demo down (its loop, solver, renderer and what it put on the page) and run it again. */
  async function startOver(): Promise<void> {
    over = true;
    settings.paused = true;
    while (stepping || frozen) await new Promise((resolve) => setTimeout(resolve, 10));
    renderer.setAnimationLoop(null);
    clearTimeout(noticeTimer);
    ending.abort();
    resized.disconnect();
    sighted.disconnect();
    gui.destroy();
    controls.dispose();
    drape.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    for (const child of Array.from(stage.children)) if (!found.has(child)) child.remove();
    renderer.domElement.remove();
    trace.remove();
    ui.controls.replaceChildren();
    await run(ui);
  }
  await rebuild(); // here, not earlier: it steps the simulation (see the end of rebuild)
  started = true;
  const tour = async () => {
    controls.enabled = false;
    guide.hidden = zoomButtons.hidden = true; // nothing to drag or zoom while it plays
    guide.style.display = zoomButtons.style.display = notice.style.display = 'none'; // nor a note about the clothes being made
    // `?tour=3` begins at the third shot.
    if (tourShot < 0) tourShot = Math.min(TOUR.length - 1, Math.max(0, Math.round(Number(query.get('tour')) || 1) - 1));
    // The camera goes with the figure: a dance carries it about the floor and out of the picture.
    let hips: THREE.Object3D | undefined;
    shown.traverse((object) => { if (/Hips$/.test(object.name)) hips ??= object; });
    const follow = new THREE.Vector3(), now = new THREE.Vector3();
    let following = false;
    const caption = document.createElement('div');
    caption.style.cssText = 'position:absolute;left:24px;bottom:24px;font:600 20px/1.2 system-ui,sans-serif;color:#fff;text-shadow:0 1px 14px #000,0 0 3px #000;pointer-events:none;opacity:0;transition:opacity .5s';
    if (query.get('captions') !== '0') stage.appendChild(caption);
    const wait = (seconds: number) => new Promise((resolve) => setTimeout(resolve, 1000 * seconds));
    const made = async () => {
      await wait(0.1);
      while (building || settling || frozen || rebuildAgain) await wait(0.05);
    };
    /** Press what a visitor would: the button of a choice that reads `label`, unless it is on. */
    const press = (control: Control<string>, label: string) => {
      const button = Array.from(control.element.querySelectorAll('button')).find((each) => each.textContent?.toLowerCase() === label);
      if (button && button.getAttribute('aria-pressed') !== 'true') button.click();
    };
    const place = (at: number[], cut = false) => {
      if (hips) {
        hips.getWorldPosition(now).setY(0);
        if (cut || !following) follow.copy(now); else follow.lerp(now, 0.06);
        following = true;
      }
      camera.position.set(at[0], at[1], at[2]).add(follow);
      controls.target.set(at[3], at[4], at[5]).add(follow);
      camera.lookAt(controls.target);
    };
    /** The camera from one place to the other and the wind from one speed to the other, eased. */
    const film = (shot: TourShot, seconds = shot.seconds) => new Promise<void>((resolve) => {
      const begun = performance.now(), at = new Array<number>(6);
      const frame = (now: number) => {
        if (over) return resolve();
        const t = Math.min(1, (now - begun) / (1000 * seconds)), eased = t * t * (3 - 2 * t);
        for (let i = 0; i < 6; i++) at[i] = shot.from[i] + (shot.to[i] - shot.from[i]) * eased;
        place(at);
        if (shot.wind) {
          settings.windX = shot.wind[0] + (shot.wind[1] - shot.wind[0]) * eased;
          wind.set(settings.windX);
        }
        if (t < 1) requestAnimationFrame(frame); else resolve();
      };
      requestAnimationFrame(frame);
    });
    /** Scissors down the front of the shirt: from the neck's opening to under its hem, as a stroke on the screen. */
    const scissors = async () => {
      shown.updateMatrixWorld(true);
      const neck = new THREE.Vector3(), point = new THREE.Vector3();
      shown.traverse((object) => { if (/Neck$/.test(object.name)) object.getWorldPosition(neck); });
      // Kept as parts of the picture: the page may be scrolled while the stroke is drawn.
      const stroke: number[][] = [];
      for (let i = 0; i <= 60; i++) {
        point.set(neck.x, neck.y + 0.1 + (WAIST - 0.32 - neck.y - 0.1) * (i / 60), neck.z + 0.12).project(camera);
        stroke.push([0.5 * (point.x + 1), 0.5 * (1 - point.y)]);
      }
      const onScreen = () => {
        const canvas = renderer.domElement.getBoundingClientRect();
        return stroke.map(([x, y]) => [canvas.left + x * canvas.width, canvas.top + y * canvas.height]);
      };
      for (let i = 2; i <= stroke.length; i += 2) {
        traceLine.setAttribute('points', onScreen().slice(0, i).map((each) => each.join(',')).join(' '));
        await wait(0.012);
      }
      const { path, splits } = bladePath(onScreen(), 'shirt');
      traceLine.setAttribute('points', '');
      if (path.length > 1) await cutDress(path, 'shirt', splits);
    };
    while (tourShot < TOUR.length && !over) {
      const shot = TOUR[tourShot];
      if (!figures.includes(shot.figure)) { tourShot++; continue; }
      if (shot.figure !== figure) return press(character, shot.figure); // the demo starts over and goes on from here
      caption.style.opacity = '0';
      if (!shot.wind) wind.set((settings.windX = 0));
      press(style, shot.style);
      if (!!shot.shirt !== settings.shirt) shirtSwitch.element.querySelector('button')?.click();
      await made();
      await pick(shot.play);
      place(shot.from, true);
      caption.textContent = shot.caption ?? '';
      caption.style.opacity = shot.caption ? '1' : '0';
      if (shot.cut) {
        await film(shot);
        await scissors();
        await wait(0.6);
      } else await film(shot);
      tourShot++;
    }
    caption.remove();
    notice.style.display = ''; // the hint and the zoom buttons stay away: a recording may still be running
    controls.enabled = true;
    controls.update();
  };
  if (query.get('tour')) void tour();
  renderer.setAnimationLoop((time: number) => {
    countFps();
    schedule.frame = performance.now();
    if (ready() && apart() && due()) advance();
    // The frame's own time, not the time this callback happens to run: display frames are evenly
    // spaced, callbacks are not, and the playback clock should move by the same amount every frame.
    if (frozen) {
      status.textContent = 'Dressing';
      return; // the last picture stays up (see rebuild)
    }
    present(time);
    if (cloth) {
      smoothed += (drape.lastStepMs - smoothed) * 0.1;
      stats.textContent =
        `backend   ${drape.backend} ${drape.backend === 'webgpu' ? drape.precision : ''}\n` +
        `dress     ${cloth.vertexCount} vertices simulated${surface ? `, ${surface.mesh.geometry.getAttribute('position').count} drawn` : ''}\n` +
        (shirt ? `shirt     ${shirt.cloth.vertexCount} vertices simulated\n` : '') +
        `fps       ${fps.display.toFixed(0)} drawn, ${fps.cloth.toFixed(0)} cloth updates\n` +
        `frame     ${smoothed.toFixed(1)} ms  (${drape.lastSubsteps} substeps x ${drape.params.iterations} iterations)\n` +
        `sim rate  ${(fps.cloth * drape.lastSubsteps * drape.params.dt).toFixed(2)}x real time`;
      status.textContent = `${drape.backend === 'webgpu' ? 'WebGPU' : 'CPU'} · ${fps.cloth.toFixed(0)} cloth updates/s`;
    }
    if (straps) {
      shown.updateMatrixWorld(true);
      const at = straps.mesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      straps.attachment.place(at.array as Float32Array);
      at.needsUpdate = true;
      straps.mesh.geometry.computeVertexNormals();
    }
    renderer.render(scene, camera);
  });
  /**
   * For checking stability from the console: restart, play `animation` for `frames` display frames
   * as fast as the solver goes, and report the longest dress edge seen (its rest length is ~5 cm).
   */
  const bench = async (animation: string, frames = 360, setup?: () => void) => {
    settings.paused = true;
    while (stepping) await new Promise((resolve) => setTimeout(resolve, 10));
    settings.animation = 'idle';
    await rebuild();
    setup?.();
    playAnimation(animation);
    const geometry = cloth!.mesh.geometry, index = geometry.getIndex()!.array;
    let longest = 0, longestAt = 0, failedAt = 0;
    const started = performance.now();
    let running: Promise<void> = Promise.resolve();
    for (let f = 1; f <= frames && !failedAt; f++) {
      running = advance();
      if (stepping >= drape.maxPending) await running; // as the demo runs: the next step starts before this one is back
      const p = geometry.getAttribute('position').array;
      let edge = 0;
      for (let t = 0; t < index.length; t += 3) {
        for (let k = 0; k < 3; k++) {
          const a = 3 * index[t + k], b = 3 * index[t + ((k + 1) % 3)];
          edge = Math.max(edge, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]));
        }
      }
      if (!(edge < 1e6)) failedAt = f;
      else if (edge > longest) { longest = edge; longestAt = f; }
    }
    await running;
    return `${animation}: longest edge ${(longest * 100).toFixed(1)} cm at frame ${longestAt}` +
      `${failedAt ? `, NOT FINITE at frame ${failedAt}` : ''}, ${((performance.now() - started) / frames).toFixed(1)} ms/frame`;
  };
  Object.assign(window, { raycaster, aim, drape, scene, getCloth: () => cloth, getSurface: () => surface, getShirt: () => shirt, playback, settings, actions, advance, playAnimation, bench, slash, loadDance, actor, bladePath, cutDress, camera, clearance });
}
