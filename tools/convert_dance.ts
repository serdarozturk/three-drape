/**
 * Turns a Mixamo FBX animation (downloaded "without skin") into the small file the dress demo
 * plays: `npx tsx tools/convert_dance.ts in.fbx out.dance`.
 *
 * Only the motion is kept. Every rotation track is read at the same instants, 30 a second (the
 * tracks of a clip do not share their key times), and stored as four 16-bit numbers per key; the
 * hips' positions stay 32-bit floats. Together with each bone's rest rotation that is all the
 * demo needs to carry the clip over to its own skeleton (see `retarget` in demo/character.ts).
 *
 * Layout, little-endian: uint32 header length, the header as JSON (padded with spaces to a
 * multiple of four bytes), the hips' positions (float32, 3 per key), then the rotations (int16,
 * 4 per key, 32767 = 1) bone by bone in the header's order. A bone that does not turn has one key.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';

const [input, output] = process.argv.slice(2);
if (!input || !output) throw new Error('usage: convert_dance.ts in.fbx out.dance');
const file = readFileSync(input);
const source = new FBXLoader().parse(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer, '');
const clip = source.animations[0];
source.updateMatrixWorld(true);

const keys = Math.max(2, Math.round(clip.duration * 30) + 1);
const times = Array.from({ length: keys }, (_, k) => (clip.duration * k) / (keys - 1));
type Reader = { evaluate(time: number): ArrayLike<number> };
const reader = (track: THREE.KeyframeTrack) => (track as unknown as { createInterpolant(): Reader }).createInterpolant();

const bones: THREE.Object3D[] = [];
source.traverse((object) => (object as THREE.Bone).isBone && bones.push(object));
const hips = bones.find((bone) => /Hips$/.test(bone.name))!;
const moved = clip.tracks.find((track) => track.name === `${hips.name}.position`)!;
const positions = new Float32Array(3 * keys), readPosition = reader(moved);
times.forEach((time, k) => positions.set(Array.from(readPosition.evaluate(time)), 3 * k));

const header = {
  duration: clip.duration, keys,
  root: hips.parent!.getWorldQuaternion(new THREE.Quaternion()).toArray(),
  hips: hips.name,
  bones: [] as { name: string; rest: number[]; keys: number }[],
};
const turns: Int16Array[] = [];
let worst = 0;
for (const bone of bones) {
  const track = clip.tracks.find((candidate) => candidate.name === `${bone.name}.quaternion`);
  const count = track && track.times.length > 1 ? keys : 1;
  const packed = new Int16Array(4 * count), q = new THREE.Quaternion(), back = new THREE.Quaternion();
  const read = track && reader(track);
  for (let k = 0; k < count; k++) {
    if (read) q.fromArray(read.evaluate(times[k])).normalize(); else q.copy(bone.quaternion);
    for (let c = 0; c < 4; c++) packed[4 * k + c] = Math.round(q.toArray()[c] * 32767);
    back.set(packed[4 * k] / 32767, packed[4 * k + 1] / 32767, packed[4 * k + 2] / 32767, packed[4 * k + 3] / 32767).normalize();
    worst = Math.max(worst, q.angleTo(back));
  }
  header.bones.push({ name: bone.name, rest: bone.quaternion.toArray(), keys: count });
  turns.push(packed);
}

let text = JSON.stringify(header);
text += ' '.repeat((4 - (Buffer.byteLength(text) % 4)) % 4);
const head = Buffer.from(text);
const length = Buffer.alloc(4);
length.writeUInt32LE(head.length);
const body = Buffer.concat([length, head, Buffer.from(positions.buffer), ...turns.map((packed) => Buffer.from(packed.buffer))]);
writeFileSync(output, body);
console.log(`${input}: ${clip.duration.toFixed(2)} s, ${keys} keys, ${header.bones.length} bones, ` +
  `${(file.length / 1024).toFixed(0)} KB -> ${(body.length / 1024).toFixed(0)} KB, worst rounding ${(worst * 180 / Math.PI).toFixed(4)} degrees`);
