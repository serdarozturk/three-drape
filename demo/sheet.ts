import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import GUI from 'three/addons/libs/lil-gui.module.min.js';
import { Drape, type DrapeCloth } from '../src/index';

const query = new URLSearchParams(location.search);

/** The reference's cloth-sphere scene, kept for measuring (`/?sheet`); the page shows the dress. */
export async function run() {
  const stats = document.getElementById('stats')!;
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14161a);
  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.05, 50);
  camera.position.set(1.35, 0.95, 1.6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.2, 0);
  controls.update();

  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x30281f, 1.1));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(1.5, 3, 1);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -1.5, right: 1.5, top: 1.5, bottom: -1.5, near: 0.1, far: 8 });
  scene.add(sun);

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(6, 6).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x23272e, roughness: 0.95 }));
  ground.receiveShadow = true;
  scene.add(ground);

  // Same scene as the reference's cloth_sphere example: a 1.1 m sheet dropped from 0.1 m above a
  // sphere of radius 0.2 m, with that example's material and the paper's 300 Hz step.
  const sphereRadius = 0.2;
  const sheetSide = 1.1;
  const ball = new THREE.Mesh(
    new THREE.SphereGeometry(sphereRadius - 0.002, 48, 32) /* drawnRadius below */,
    new THREE.MeshStandardMaterial({ color: 0x8a94a6, roughness: 0.6 }));
  ball.position.set(0, sphereRadius, 0);
  ball.castShadow = true;
  ball.receiveShadow = true;
  scene.add(ball);

  const settings = {
    backend: query.get('backend') ?? 'auto',
    resolution: Number(query.get('n') ?? 30),
    layers: Math.max(1, Math.min(4, Number(query.get('layers') ?? 1))),
    stepsPerSecond: 300,
    pinCorners: false,
    substepsPerFrame: 5,
    windX: 0,
    windZ: 0,
    collider: query.get('collider') ?? 'sphere',
    moveSphere: false,
    paused: false,
    reset: () => cloth?.reset(),
  };

  let drape: Drape;
  try {
    drape = await Drape.create({
      weights: new URL(`${import.meta.env.BASE_URL}${query.get('weights') ?? 'nedo-weights.bin'}`, location.href), // `?weights=` picks another file in public/
      backend: settings.backend as 'auto' | 'webgpu' | 'cpu',
      // frictionStick: without it the cloth lying on the ground went on sliding at over a millimetre
      // a second for half a minute after it had landed (see the README).
      params: { dt: 1 / 300, iterations: 5, damping: 0.9, velocitySmoothing: 0.045, frictionStick: true },
    });
  } catch (error) {
    stats.textContent = String(error);
    return;
  }
  // Only vertices collide, so a flat triangle cuts through the ball between its corners: by
  // sqrt(R^2 + (d / 2)^2) - R for an edge of length d whose ends rest on the ball. The collider is
  // therefore larger than the drawn ball by that much for the mesh's longest edge (the diagonal),
  // plus 2 mm for stretch, and at least 4 mm. Cloth vertices settle about 0.9 contact radii
  // outside a collider, which is subtracted again; the floor gets 1 mm.
  const drawnRadius = sphereRadius - 0.002;
  const sphere = drape.addSphere(ball.position, sphereRadius);
  const floor = drape.addPlane(new THREE.Vector3(0, 1, 0), 0);
  let insetColliders = () => {
    const rest = 0.9 * drape.params.contactRadius;
    const diagonal = (Math.SQRT2 * sheetSide) / settings.resolution;
    const cut = Math.hypot(drawnRadius, diagonal / 2) - drawnRadius;
    sphere.radius = drawnRadius + Math.max(0.004, cut + 0.002) - rest;
    floor.offset = 0.001 - rest;
  };

  // Mesh colliders. `shape` is what is drawn; the cloth collides with `shell`, the same geometry at
  // the pose of the step being simulated, with the margin worked out above (for the tube's radius).
  const shapes: Record<string, { geometry: () => THREE.BufferGeometry; radius: number; height: number }> = {
    torus: { geometry: () => new THREE.TorusGeometry(0.25, 0.075, 24, 72).rotateX(Math.PI / 2), radius: 0.075, height: 0.3 },
    'torus knot': { geometry: () => new THREE.TorusKnotGeometry(0.17, 0.055, 200, 20).rotateX(Math.PI / 2), radius: 0.055, height: 0.3 },
  };
  const shape = new THREE.Mesh(new THREE.BufferGeometry(), ball.material);
  shape.castShadow = true;
  shape.receiveShadow = true;
  shape.visible = false;
  scene.add(shape);
  const shell = new THREE.Mesh(shape.geometry);
  let meshCollider: ReturnType<Drape['addMesh']> | null = null;
  let shown = '';
  const setCollider = () => {
    const chosen = shapes[settings.collider];
    if (shown !== settings.collider) {
      shown = settings.collider;
      shape.geometry.dispose();
      shape.geometry = chosen ? chosen.geometry() : new THREE.BufferGeometry();
      shape.position.set(0, chosen?.height ?? 0, 0);
      shape.rotation.set(0, 0, 0);
      shell.position.copy(shape.position);
      shell.rotation.copy(shape.rotation);
      ball.visible = !chosen;
      shape.visible = !!chosen;
      if (meshCollider) drape.removeCollider(meshCollider);
      meshCollider = chosen ? drape.addMesh(shell) : null;
      drape.removeCollider(sphere);
      if (!chosen) drape.colliders.unshift(sphere);
    }
    if (!chosen) return;
    const diagonal = (Math.SQRT2 * sheetSide) / settings.resolution;
    const cut = Math.hypot(chosen.radius, diagonal / 2) - chosen.radius;
    const margin = Math.max(0.004, cut + 0.002) - 0.9 * drape.params.contactRadius;
    shell.geometry = shape.geometry;
    meshCollider!.margin = margin;
  };
  const insetSphere = insetColliders;
  insetColliders = () => {
    insetSphere();
    setCollider();
  };
  insetColliders();

  const clothMaterial = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, side: THREE.DoubleSide });
  const layerColors = [0xd9573f, 0x3f8fd9, 0xe0b23c, 0x4fae6a];
  let cloth: DrapeCloth | null = null;
  let building = false;

  async function rebuild() {
    if (building) return;
    building = true;
    if (cloth) {
      drape.removeCloth(cloth);
      scene.remove(cloth.mesh);
      cloth.mesh.geometry.dispose();
      cloth = null;
    }
    insetColliders();
    // Sheets only collide with each other as parts of one mesh, so the layers are one geometry:
    // each sheet 8 mm above the last, in a colour of its own (as in the authors' demo).
    const n = settings.resolution;
    const geometry = new THREE.BufferGeometry();
    const positions: number[] = [], colors: number[] = [], indices: number[] = [], corners: number[] = [];
    for (let layer = 0; layer < settings.layers; layer++) {
      const sheet = new THREE.PlaneGeometry(sheetSide, sheetSide, n, n).rotateX(-Math.PI / 2).translate(0, 0.008 * layer, 0);
      const base = positions.length / 3;
      const color = new THREE.Color(layerColors[layer % layerColors.length]);
      positions.push(...sheet.getAttribute('position').array);
      for (let i = 0; i < sheet.getAttribute('position').count; i++) colors.push(color.r, color.g, color.b);
      for (const i of sheet.getIndex()!.array) indices.push(base + i);
      corners.push(base, base + n); // the two ends of the sheet's first row
      sheet.dispose();
    }
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const mesh = new THREE.Mesh(geometry, clothMaterial);
    mesh.position.set(0, 2 * sphereRadius + 0.1, 0);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
    try {
      cloth = await drape.addCloth(mesh, {
        pin: settings.pinCorners ? corners : undefined,
      });
      Object.assign(cloth.material, materialSettings);
    } catch (error) {
      stats.textContent = String(error);
    }
    building = false;
  }

  const materialSettings = { density: 0.4, stretchStiffness: 20, areaStiffness: 40, bendStiffness: 3e-3, friction: 0.6 };
  const gui = new GUI({ title: 'three-drape' });
  gui.add(settings, 'resolution', [16, 30, 48, 64, 96, 128]).name('grid resolution').onChange(rebuild);
  gui.add(settings, 'layers', [1, 2, 3, 4]).name('sheets').onChange(rebuild);
  gui.add(settings, 'pinCorners').name('pin two corners').onChange(rebuild);
  const solverFolder = gui.addFolder('solver');
  // At 60 Hz a falling cloth lands several centimetres inside a 2 mm contact layer and the solve
  // diverges (see README, "Stability"), so the coarse steps get a thicker layer.
  const contactLayer: Record<number, number> = { 300: 0.002, 120: 0.004, 60: 0.01 };
  // Stacked sheets need a thicker cloth as well at 60 Hz: gravity moves a sheet 2.7 mm in such a
  // step, more than a 2 mm gap to the sheet below, and on the sphere three sheets then climbed
  // upwards in waves instead of coming to rest.
  const clothLayer: Record<number, number> = { 300: 0.002, 120: 0.002, 60: 0.004 };
  solverFolder.add(settings, 'stepsPerSecond', [300, 120, 60]).name('substeps / second').onChange((rate: number) => {
    drape.params.dt = 1 / rate;
    drape.params.contactRadius = contactLayer[rate];
    drape.params.selfContactRadius = clothLayer[rate];
    settings.substepsPerFrame = Math.round(rate / 60);
    insetColliders();
    gui.controllersRecursive().forEach((controller) => controller.updateDisplay());
  });
  solverFolder.add(settings, 'substepsPerFrame', 1, 8, 1).name('substeps / frame');
  solverFolder.add(drape.params, 'iterations', 1, 30, 1);
  solverFolder.add(drape.params, 'damping', 0, 5, 0.1);
  solverFolder.add(drape.params, 'velocitySmoothing', 0, 0.3, 0.005).name('velocity smoothing');
  solverFolder.add(drape.params, 'contactStiffness', 0, 5000, 50).name('contact stiffness');
  solverFolder.add(drape.params, 'contactRadius', 0.002, 0.02, 0.001).name('contact radius').onChange(insetColliders);
  const selfFolder = gui.addFolder('cloth-cloth contact');
  selfFolder.add(drape.params, 'selfContact').name('on');
  selfFolder.add(drape.params, 'selfContactRadius', 0.001, 0.01, 0.0005).name('thickness');
  selfFolder.add(drape.params, 'selfContactQueryRadius', 0, 0.06, 0.005).name('query radius (0 = auto)');
  const materialFolder = gui.addFolder('material');
  const applyMaterial = () => cloth && Object.assign(cloth.material, materialSettings);
  materialFolder.add(materialSettings, 'stretchStiffness', 1, 100, 1).name('stretch').onChange(applyMaterial);
  materialFolder.add(materialSettings, 'areaStiffness', 1, 100, 1).name('area').onChange(applyMaterial);
  materialFolder.add(materialSettings, 'bendStiffness', 0, 0.02, 0.0005).name('bend').onChange(applyMaterial);
  materialFolder.add(materialSettings, 'density', 0.05, 1, 0.05).onChange(applyMaterial);
  materialFolder.add(materialSettings, 'friction', 0, 1.5, 0.05).onChange(applyMaterial);
  const windFolder = gui.addFolder('wind');
  windFolder.add(settings, 'windX', -10, 10, 0.5).name('x (m/s)');
  windFolder.add(settings, 'windZ', -10, 10, 0.5).name('z (m/s)');
  windFolder.add(drape.params, 'windDrag', 0, 1, 0.05).name('drag');
  gui.add(settings, 'collider', ['sphere', ...Object.keys(shapes)]).onChange(() => {
    insetColliders();
    cloth?.reset();
  });
  gui.add(settings, 'moveSphere').name('move collider');
  gui.add(settings, 'paused');
  gui.add(settings, 'reset');

  await rebuild();

  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });

  let time = 0;
  let smoothed = 0;
  // Steps under way. The next one is submitted while the last is read back (see `maxPending`).
  let stepping = 0, draining = false, begun = 0;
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
  const ready = () => !!cloth && !settings.paused && !building && stepping < (draining ? 1 : drape.maxPending);
  /**
   * One display frame of simulation. A step can take longer than a display frame: the sphere only
   * advances when a step starts, and the drawn ball moves when that step's cloth arrives, so the
   * two always match.
   */
  const advance = () => {
    const frame = settings.substepsPerFrame * drape.params.dt;
    if (settings.moveSphere) {
      time += frame;
      sphere.center.x = 0.3 * Math.sin(time * 1.5);
    }
    // The mesh collider is read from `shell` when the step starts; `shape` follows when it is done.
    shell.position.x = sphere.center.x;
    shell.rotation.y = 0.8 * time;
    const simulated = sphere.center.clone();
    const turned = shell.rotation.y;
    drape.params.wind = [settings.windX, 0, settings.windZ];
    stepping++;
    const started = (begun = performance.now());
    drape.step(frame).then(() => {
      fps.stepped++;
      ball.position.copy(simulated);
      shape.position.x = simulated.x;
      shape.rotation.y = turned;
    }).finally(() => {
      stepping--;
      // A step that took over two display frames to come back: work has piled up behind it, and
      // the steps under way are let finish before another starts (see the character demo).
      if (stepping && performance.now() - started > 36) draining = true;
      if (!stepping) draining = false;
      // With nothing under way, a step that took longer than a display frame goes straight on to
      // the next: waiting for the next frame would round a 20 ms step up to two frames. A faster
      // step waits for the frame, which keeps the cloth at real time.
      if (!stepping && ready() && performance.now() - started >= 1000 / 60) advance();
    });
  };
  renderer.setAnimationLoop(() => {
    countFps();
    if (ready() && performance.now() - begun > 8) advance(); // never two steps started together
    if (cloth) {
      smoothed += (drape.lastStepMs - smoothed) * 0.1;
      stats.textContent =
        `backend   ${drape.backend} ${drape.backend === 'webgpu' ? drape.precision : ''}\n` +
        `vertices  ${cloth.vertexCount}\n` +
        `fps       ${fps.display.toFixed(0)} drawn, ${fps.cloth.toFixed(0)} cloth updates\n` +
        `frame     ${smoothed.toFixed(1)} ms  (${drape.lastSubsteps} substeps x ${drape.params.iterations} iterations)\n` +
        `sim rate  ${(fps.cloth * drape.lastSubsteps * drape.params.dt).toFixed(2)}x real time\n` +
        `contacts  ${drape.params.selfContact ? `${cloth.solver.contacts.count} pairs` : 'off'}`;
    }
    renderer.render(scene, camera);
  });
  Object.assign(window, { drape, scene, getCloth: () => cloth });
}
