// BeyondContact motion viewer: one human demonstration -> Unitree G1 on four new objects (ours vs. a baseline).
// Static and offline: three.js r160 vendored under vendor/, data under data/ (see data/manifest.json; export pipeline in ../export).
// URL parameters: obj=A1|A2|B|C  view=side|ours|base  frame=<source frame> (starts paused)  paused=1  speed=0.25..2
//                 shot=demo|ours|base&w=..&h=.. (one panel at an exact pixel size, no UI; for screenshots)
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

THREE.ColorManagement.enabled = false;          // colours and lighting in display space, as the MuJoCo renders of the paper

const ROOT = document.getElementById('bcv');
const BASE = new URL(ROOT.dataset.base || './', document.baseURI).href;
const Q = new URLSearchParams(location.search);
const SHOT = Q.get('shot');
const PI = Math.PI;
const LOOK = {                                  // MuJoCo scene of the paper renders (toolkit scene.ensure_render_assets)
  ambient: 0.30, head: 0.30, key: 0.45, fill: 0.15,
  keyDir: [-0.3, 0.25, -1], fillDir: [0.35, -0.3, -1],
  specular: 0x050505, shininess: 64,
  shadowOpacity: 0.30, aoOpacity: 0.50, aoHeight: 0.5,
};

// ------------------------------------------------------------------ data
async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  let b = new Uint8Array(await r.arrayBuffer());
  if (b[0] === 0x1f && b[1] === 0x8b) {          // gzip container (servers that already inflated it are handled too)
    const s = new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'));
    b = new Uint8Array(await new Response(s).arrayBuffer());
  }
  return b;
}
function decodeD16(bytes, a) {                   // codec d16p: int16 frame deltas as two byte planes -> Float32Array(T*N)
  const n = a.T * a.N, lo = bytes.subarray(a.offset, a.offset + n), hi = bytes.subarray(a.offset + n, a.offset + 2 * n);
  const out = new Float32Array(n), acc = new Int32Array(a.N), o = a.origin, no = o.length, st = a.step;
  for (let t = 0; t < a.T; t++) {
    const b0 = t * a.N;
    for (let j = 0; j < a.N; j++) {
      let d = lo[b0 + j] | (hi[b0 + j] << 8); if (d & 0x8000) d -= 0x10000;
      acc[j] += d; out[b0 + j] = o[j % no] + st * acc[j];
    }
  }
  return out;
}
function decodeU16(bytes, a) { return new Uint16Array(bytes.slice(a.offset, a.offset + 2 * a.count).buffer); }

const gltfLoader = new GLTFLoader();
const glbCache = new Map();
function loadGLB(url) {
  if (!glbCache.has(url)) glbCache.set(url, new Promise((res, rej) => gltfLoader.load(BASE + url, g => res(g.scene), undefined, rej)));
  return glbCache.get(url);
}
const binCache = new Map();
function loadBin(url) { if (!binCache.has(url)) binCache.set(url, fetchBytes(BASE + url)); return binCache.get(url); }

function phong(rgb) {
  return new THREE.MeshPhongMaterial({ color: new THREE.Color(rgb[0], rgb[1], rgb[2]), specular: LOOK.specular, shininess: LOOK.shininess, side: THREE.DoubleSide });
}
const matCache = new Map();
function restyle(group) {                        // GLB materials -> MuJoCo-like Phong, shadows on, no culling
  group.traverse(o => {
    if (!o.isMesh) return;
    const c = o.material.color, key = o.material.name + c.getHexString();
    if (!matCache.has(key)) matCache.set(key, phong([c.r, c.g, c.b]));
    o.material = matCache.get(key); o.castShadow = true; o.receiveShadow = false; o.frustumCulled = false;
  });
  return group;
}

// ------------------------------------------------------------------ soft ground: key-light shadow (VSM) + contact shadow (ambient occlusion)
const blurScene = new THREE.Scene(), blurCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const blurMat = new THREE.ShaderMaterial({
  uniforms: { tDiffuse: { value: null }, dir: { value: new THREE.Vector2() } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: `uniform sampler2D tDiffuse; uniform vec2 dir; varying vec2 vUv;
    void main(){ vec4 s = texture2D(tDiffuse, vUv) * 0.1964825501511404;
      s += (texture2D(tDiffuse, vUv + dir * 1.411764705882353) + texture2D(tDiffuse, vUv - dir * 1.411764705882353)) * 0.2969069646728344;
      s += (texture2D(tDiffuse, vUv + dir * 3.2941176470588234) + texture2D(tDiffuse, vUv - dir * 3.2941176470588234)) * 0.09447039785044732;
      s += (texture2D(tDiffuse, vUv + dir * 5.176470588235294) + texture2D(tDiffuse, vUv - dir * 5.176470588235294)) * 0.010381362401148057;
      gl_FragColor = s; }`,
  depthTest: false, depthWrite: false,
});
const blurQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), blurMat); blurQuad.frustumCulled = false; blurScene.add(blurQuad);
const aoDepthMat = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide, transparent: true, depthTest: false, depthWrite: false });
aoDepthMat.onBeforeCompile = sh => {
  sh.fragmentShader = sh.fragmentShader.replace('gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );', 'gl_FragColor = vec4( vec3( 0.0 ), ( 1.0 - fragCoordZ ) * 0.55 );');
};

class Ground {
  constructor(scene, floorZ, center, lightDir, size = 4.0) {
    this.scene = scene; this.size = size; this.floorZ = floorZ;
    const g = new THREE.Mesh(new THREE.PlaneGeometry(24, 24), new THREE.ShadowMaterial({ opacity: LOOK.shadowOpacity, depthWrite: false }));
    g.position.set(center[0], center[1], floorZ); g.receiveShadow = true; g.renderOrder = 1; scene.add(g); this.shadowPlane = g;
    const L = new THREE.DirectionalLight(0xffffff, 0);              // shadow only (no shading), fixed in the world like the paper's light
    L.castShadow = true; L.shadow.mapSize.set(1024, 1024); L.shadow.radius = 12; L.shadow.blurSamples = 16; L.shadow.bias = -0.0006;
    const c = L.shadow.camera; c.left = -2.2; c.right = 2.2; c.top = 2.2; c.bottom = -2.2; c.near = 0.1; c.far = 12;
    const ld = new THREE.Vector3(...lightDir).normalize();
    L.target.position.set(center[0], center[1], floorZ); L.position.copy(L.target.position).addScaledVector(ld, 6);
    scene.add(L, L.target); this.light = L;
    // contact shadow: depth of everything up to LOOK.aoHeight above the floor seen from below, blurred
    const res = 256; this.rt = new THREE.WebGLRenderTarget(res, res); this.rt2 = new THREE.WebGLRenderTarget(res, res);
    this.rt.texture.generateMipmaps = this.rt2.texture.generateMipmaps = false; this.res = res;
    const pg = new THREE.PlaneGeometry(size, size), uv = pg.attributes.uv;
    for (let i = 0; i < uv.count; i++) uv.setX(i, 1 - uv.getX(i));   // camera looks up: mirror x
    const ao = new THREE.Mesh(pg, new THREE.MeshBasicMaterial({ map: this.rt.texture, transparent: true, opacity: LOOK.aoOpacity, depthWrite: false }));
    ao.position.set(center[0], center[1], floorZ + 0.0005); ao.renderOrder = 2; scene.add(ao); this.ao = ao;
    const h = size / 2; this.cam = new THREE.OrthographicCamera(-h, h, h, -h, 0, LOOK.aoHeight);
    this.cam.position.set(center[0], center[1], floorZ); this.cam.up.set(0, 1, 0); this.cam.lookAt(center[0], center[1], floorZ + 1);
  }
  update(renderer) {
    const sc = this.scene, bg = sc.background;
    this.shadowPlane.visible = this.ao.visible = false; sc.overrideMaterial = aoDepthMat; sc.background = null;
    const cc = renderer.getClearColor(new THREE.Color()), ca = renderer.getClearAlpha(), sci = renderer.getScissorTest();
    renderer.setScissorTest(false); renderer.setClearColor(0x000000, 0);
    renderer.setRenderTarget(this.rt); renderer.clear(); renderer.render(sc, this.cam);
    sc.overrideMaterial = null; sc.background = bg; this.shadowPlane.visible = this.ao.visible = true;
    for (const r of [4.0, 2.5, 1.2]) {                              // separable gaussian passes (broad: like the 0.5 m sky occlusion of the paper renders)
      blurMat.uniforms.tDiffuse.value = this.rt.texture; blurMat.uniforms.dir.value.set(r / this.res, 0);
      renderer.setRenderTarget(this.rt2); renderer.clear(); renderer.render(blurScene, blurCam);
      blurMat.uniforms.tDiffuse.value = this.rt2.texture; blurMat.uniforms.dir.value.set(0, r / this.res);
      renderer.setRenderTarget(this.rt); renderer.clear(); renderer.render(blurScene, blurCam);
    }
    renderer.setRenderTarget(null); renderer.setClearColor(cc, ca); renderer.setScissorTest(sci);
  }
}

function addLights(scene) {
  scene.add(new THREE.AmbientLight(0xffffff, LOOK.ambient * PI));
  for (const [I, d] of [[LOOK.key, LOOK.keyDir], [LOOK.fill, LOOK.fillDir]]) {
    const L = new THREE.DirectionalLight(0xffffff, I * PI); L.position.set(-d[0], -d[1], -d[2]); scene.add(L);
  }
  const head = new THREE.DirectionalLight(0xffffff, LOOK.head * PI); scene.add(head, head.target);   // MuJoCo headlight: along the view
  return head;
}

// ------------------------------------------------------------------ panels
class Panel {
  constructor(id, el, camera, controls) {
    this.id = id; this.el = el; this.camera = camera; this.controls = controls;
    this.scene = new THREE.Scene(); this.head = addLights(this.scene); this.ground = null; this.dirty = true;
  }
  setGround(floorZ, center, lightDir) {
    if (this.ground) {
      const g = this.ground; for (const o of [g.shadowPlane, g.ao, g.light, g.light.target]) this.scene.remove(o);
      g.rt.dispose(); g.rt2.dispose(); g.light.dispose(); g.ao.geometry.dispose(); g.ao.material.dispose(); g.shadowPlane.geometry.dispose(); g.shadowPlane.material.dispose();
    }
    this.ground = new Ground(this.scene, floorZ, center, lightDir);
  }
}

function el(tag, cls, attrs = {}, text) {
  const e = document.createElement(tag); if (cls) e.className = cls;
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text; return e;
}
const ICON = {
  play: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z"/></svg>',
  pause: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>',
};

async function main() {
  const man = await (await fetch(BASE + 'data/manifest.json')).json();
  const fps = man.fps;

  // ---------------- DOM
  if (SHOT) ROOT.classList.add('bcv-shot');
  const bar = el('div', 'bcv-bar'), gObj = el('div', 'bcv-group', { role: 'group', 'aria-label': 'Target object' }), gView = el('div', 'bcv-group', { role: 'group', 'aria-label': 'View' });
  gObj.append(el('span', 'bcv-group-label', {}, 'Object'));
  gView.append(el('span', 'bcv-group-label', {}, 'View'));
  bar.append(gObj, gView);
  const stage = el('div', 'bcv-stage'), canvas = el('canvas', 'bcv-canvas');
  const mkPanel = (id, label, sub) => {
    const p = el('div', 'bcv-panel', { 'data-panel': id, tabindex: '0' }), l = el('div', 'bcv-label');
    l.append(document.createTextNode(label)); if (sub != null) l.append(el('span', 'bcv-sub', {}, sub));
    p.append(l, el('div', 'bcv-note')); return p;
  };
  const pDemo = mkPanel('demo', man.person.label, 'SMPL body · source chair');
  const pOurs = mkPanel('ours', 'Ours', man.robots.g1.label);
  const pBase = mkPanel('base', 'Baseline', man.robots.g1.label);
  const loading = el('div', 'bcv-loading', {}, 'Loading…');
  stage.append(canvas, pDemo, pOurs, pBase, loading);
  const tr = el('div', 'bcv-transport');
  const bPlay = el('button', 'bcv-btn', { type: 'button', 'aria-label': 'Pause' }); bPlay.innerHTML = ICON.pause;
  const range = el('input', 'bcv-range', { type: 'range', min: '0', max: '1', step: '1', value: '0', 'aria-label': 'Frame' });
  const fLabel = el('span', 'bcv-frame', { 'aria-live': 'off' });
  const sel = el('select', 'bcv-select', { 'aria-label': 'Playback speed' });
  for (const s of [0.25, 0.5, 1, 2]) sel.append(el('option', '', { value: String(s) }, `${s}×`));
  const bReset = el('button', 'bcv-btn', { type: 'button', title: 'Reset the cameras' }, 'Reset view');
  tr.append(bPlay, range, fLabel, sel, bReset);
  const legend = el('div', 'bcv-legend');
  for (const [k, lab] of [['sit', 'seat'], ['back', 'backrest'], ['rest', 'armrest']]) {
    const s = el('span'), sw = el('span', 'bcv-sw'); const c = man.palette[k].rgb || [0.8, 0.8, 0.8];
    sw.style.background = `rgb(${c.map(x => Math.round(255 * x)).join(',')})`; s.append(sw, document.createTextNode(lab)); legend.append(s);
  }
  { const s = el('span'), sw = el('span', 'bcv-sw'); sw.style.background = 'var(--bcv-neutral)'; s.append(sw, document.createTextNode('other parts')); legend.append(s); }
  const objNote = el('span', 'bcv-objnote'); legend.append(objNote);
  legend.append(el('span', 'bcv-hint', {}, 'Drag to orbit · right-drag to pan · click, then scroll to zoom'));
  ROOT.append(bar, stage, tr, legend);
  if (SHOT) { bar.hidden = tr.hidden = legend.hidden = true; }

  // ---------------- renderer
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: !!SHOT });
  } catch (e) { ROOT.replaceChildren(el('div', 'bcv-error', {}, 'This viewer needs WebGL, which is not available in this browser.')); return; }
  renderer.setPixelRatio(SHOT ? 1 : Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.setClearColor(0xffffff, 1);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.VSMShadowMap;
  renderer.autoClear = false;

  const camDemo = new THREE.PerspectiveCamera(50, 1, 0.02, 60), camBot = new THREE.PerspectiveCamera(50, 1, 0.02, 60);
  camDemo.up.set(0, 0, 1); camBot.up.set(0, 0, 1);
  const mkControls = (cam, dom) => {
    const c = new OrbitControls(cam, dom); c.enableDamping = true; c.dampingFactor = 0.12; c.enableZoom = false; c.zoomSpeed = 0.8;
    c.minDistance = 0.4; c.maxDistance = 12; c.rotateSpeed = 0.8;
    dom.addEventListener('pointerdown', () => { c.enableZoom = true; });          // wheel zoom only after a click: page scroll is not captured
    dom.addEventListener('pointerleave', () => { c.enableZoom = false; });
    return c;
  };
  const ctlDemo = mkControls(camDemo, pDemo), ctlOurs = mkControls(camBot, pOurs), ctlBase = mkControls(camBot, pBase);
  ctlBase.target = ctlOurs.target;                                                    // ours and baseline share one camera (same object pose)
  const panels = { demo: new Panel('demo', pDemo, camDemo, ctlDemo), ours: new Panel('ours', pOurs, camBot, ctlOurs), base: new Panel('base', pBase, camBot, ctlBase) };
  const markAll = () => { for (const p of Object.values(panels)) p.dirty = true; };
  for (const c of [ctlDemo, ctlOurs, ctlBase]) c.addEventListener('change', markAll);

  // ---------------- static assets
  const robotProto = restyle(await loadGLB(man.robots.g1.glb));
  const bodyNames = man.robots.g1.bodies;
  function robotInstance() {
    const g = robotProto.clone(true); const nodes = bodyNames.map(n => g.getObjectByName(n));
    if (nodes.some(n => !n)) throw new Error('robot body missing in GLB');
    for (const n of nodes) n.matrixAutoUpdate = true;
    return { group: g, nodes };
  }
  const robots = { ours: robotInstance(), base: robotInstance() };
  panels.ours.scene.add(robots.ours.group); panels.base.scene.add(robots.base.group);

  // person: per-frame SMPL vertices + source chair
  const P = man.person, pb = await loadBin(P.file);
  const pVerts = decodeD16(pb, P.arrays.verts), pChair = decodeD16(pb, P.arrays.chair), pFaces = decodeU16(pb, P.arrays.faces);
  const pGeo = new THREE.BufferGeometry(), pPos = new THREE.BufferAttribute(new Float32Array(P.nverts * 3), 3);
  pPos.setUsage(THREE.DynamicDrawUsage); pGeo.setAttribute('position', pPos); pGeo.setIndex(new THREE.BufferAttribute(pFaces, 1));
  const person = new THREE.Mesh(pGeo, phong(P.colour)); person.castShadow = true; person.frustumCulled = false;
  const chair = restyle((await loadGLB(P.chair_glb)).clone(true));
  panels.demo.scene.add(person, chair);
  { const j = P.camera; panels.demo.setGround(P.floor_z, [j.lookat[0], j.lookat[1]], j.shadow_light_dir); }
  let personRow = -1;
  function setPerson(row) {
    if (row === personRow) return; personRow = row;
    pPos.array.set(pVerts.subarray(row * P.nverts * 3, (row + 1) * P.nverts * 3)); pPos.needsUpdate = true; pGeo.computeVertexNormals();
    const c = pChair.subarray(row * 7, row * 7 + 7); chair.position.set(c[0], c[1], c[2]); chair.quaternion.set(c[4], c[5], c[6], c[3]).normalize();
    panels.demo.dirty = true;
  }

  // ---------------- objects (loaded on demand, cached)
  const objCache = new Map();
  async function loadObject(o) {
    if (!objCache.has(o.id)) objCache.set(o.id, (async () => {
      const g = restyle(await loadGLB(o.glb));
      const mots = {};
      for (const m of o.motions) {
        const b = await loadBin(m.file);
        mots[m.id] = { meta: m, pos: decodeD16(b, m.arrays.pos), quat: decodeD16(b, m.arrays.quat) };
      }
      return { proto: g, mots };
    })());
    return objCache.get(o.id);
  }
  const objByID = Object.fromEntries(man.objects.map(o => [o.id, o]));

  // ---------------- state
  let cur = null, objInst = {}, nF = 1, playhead = 0, playing = !(Q.has('frame') || Q.get('paused') === '1' || SHOT);
  let speed = Math.min(2, Math.max(0.25, parseFloat(Q.get('speed') || '1') || 1)); sel.value = String(speed);
  let view = ['side', 'ours', 'base'].includes(Q.get('view')) ? Q.get('view') : 'side';
  let shownK = -1;

  // Default camera: the paper camera's direction, distance and target fitted so the whole clip stays in the panel (fovy 45, 6 % margin).
  // cam=ref (default in screenshot mode): exactly the supp-video camera (eye, lookat, fovy of the padded 1400 x 1320 canvas).
  const CAMREF = (Q.get('cam') || (SHOT ? 'ref' : 'fit')) === 'ref';
  function fitView(ref, pts, aspect, fovy = 45, mx = 0.05, mTop = 0.12, mBot = 0.07) {   // margins: top keeps the panel label clear
    const eye = new THREE.Vector3(...ref.eye), L = new THREE.Vector3(...ref.lookat);
    const fwd = L.clone().sub(eye).normalize(), right = fwd.clone().cross(new THREE.Vector3(0, 0, 1)).normalize(), up = right.clone().cross(fwd);
    const n = pts.length / 3, X = new Float32Array(n), Y = new Float32Array(n), F = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const dx = pts[3 * i] - L.x, dy = pts[3 * i + 1] - L.y, dz = pts[3 * i + 2] - L.z;
      X[i] = dx * right.x + dy * right.y + dz * right.z; Y[i] = dx * up.x + dy * up.y + dz * up.z; F[i] = dx * fwd.x + dy * fwd.y + dz * fwd.z;
    }
    const t = Math.tan(fovy * PI / 360), kx = t * aspect * (1 - mx), kT = t * (1 - 2 * mTop), kB = t;
    const solve = D => {
      let aL = -1e9, aH = 1e9, bL = -1e9, bH = 1e9;
      for (let i = 0; i < n; i++) {
        const d = D + F[i]; if (d < 0.1) return null;
        aL = Math.max(aL, X[i] - kx * d); aH = Math.min(aH, X[i] + kx * d); bL = Math.max(bL, Y[i] - kT * d); bH = Math.min(bH, Y[i] + kB * (1 - 2 * mBot) * d);
      }
      return aL <= aH && bL <= bH ? [(aL + aH) / 2, (bL + bH) / 2] : null;
    };
    let lo = 0.3, hi = 20; if (!solve(hi)) return { eye: ref.eye, lookat: ref.lookat, fovy_deg: ref.fovy_deg };
    for (let it = 0; it < 40; it++) { const m = (lo + hi) / 2; if (solve(m)) hi = m; else lo = m; }
    const [a, b] = solve(hi), T = L.clone().addScaledVector(right, a).addScaledVector(up, b), E = T.clone().addScaledVector(fwd, -hi);
    return { eye: E.toArray(), lookat: T.toArray(), fovy_deg: fovy };
  }
  function boxCorners(obj, out) {
    obj.updateMatrixWorld(true); const b = new THREE.Box3().setFromObject(obj, true);
    for (let i = 0; i < 8; i++) out.push(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z);
  }
  robotProto.updateMatrixWorld(true);
  const bodyBox = bodyNames.map(nm => { const b = new THREE.Box3().setFromObject(robotProto.getObjectByName(nm), true); const c = [];
    for (let i = 0; i < 8; i++) c.push(new THREE.Vector3(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z)); return c; });
  function robotPoints(mot, r0, r1, out) {
    const B = bodyNames.length, v = new THREE.Vector3(), q = new THREE.Quaternion();
    for (let r = r0; r <= r1; r++) for (let b = 0; b < B; b++) {
      const i3 = (r * B + b) * 3, i4 = (r * B + b) * 4; q.set(mot.quat[i4 + 1], mot.quat[i4 + 2], mot.quat[i4 + 3], mot.quat[i4]).normalize();
      for (const c of bodyBox[b]) { v.copy(c).applyQuaternion(q); out.push(v.x + mot.pos[i3], v.y + mot.pos[i3 + 1], v.z + mot.pos[i3 + 2]); }
    }
  }
  const chairBox = (() => { const g = chair.clone(true); g.position.set(0, 0, 0); g.quaternion.identity(); const c = []; boxCorners(g, c); return c; })();
  function personPoints(f0, f1, out) {
    const q = new THREE.Quaternion(), v = new THREE.Vector3();
    for (let r = f0; r <= f1; r += 2) {
      for (let i = 0; i < P.nverts; i += 5) { const k = (r * P.nverts + i) * 3; out.push(pVerts[k], pVerts[k + 1], pVerts[k + 2]); }
      const c = pChair.subarray(r * 7, r * 7 + 7); q.set(c[4], c[5], c[6], c[3]).normalize();
      for (let j = 0; j < chairBox.length; j += 3) { v.set(chairBox[j], chairBox[j + 1], chairBox[j + 2]).applyQuaternion(q); out.push(v.x + c[0], v.y + c[1], v.z + c[2]); }
    }
  }
  let userMoved = false;
  for (const c of [ctlDemo, ctlOurs, ctlBase]) c.addEventListener('start', () => { userMoved = true; });
  function placeCamera(cam, ctl, j) {
    cam.position.set(...j.eye); ctl.target.set(...j.lookat); cam.fov = j.fovy_deg; cam.lookAt(ctl.target); cam.updateProjectionMatrix(); ctl.update();
  }
  const aspectOf = el_ => { const r = el_.getBoundingClientRect(); return r.width > 2 && r.height > 2 ? r.width / r.height : 1400 / 1320; };
  function resetCameras() {
    userMoved = false;
    for (const c of [ctlDemo, ctlOurs, ctlBase]) { c.enableDamping = false; c.update(); c.enableDamping = true; }   // drop any orbit inertia
    if (CAMREF || !cur) { placeCamera(camDemo, ctlDemo, P.camera); if (cur) placeCamera(camBot, ctlOurs, cur.camera); markAll(); return; }
    const pp = [], rp = [], D = objInst.data;
    personPoints(Math.min(cur.window[0], P.frames - 1), Math.min(cur.window[1], P.frames - 1), pp);
    placeCamera(camDemo, ctlDemo, fitView(P.camera, pp, aspectOf(pDemo)));
    boxCorners(objInst.ours, rp);
    for (const m of cur.motions) { const r0 = cur.window[0] - m.frames[0]; robotPoints(D.mots[m.id], r0, r0 + nF - 1, rp); }
    placeCamera(camBot, ctlOurs, fitView(cur.camera, rp, aspectOf(pBase.hidden ? pOurs : pBase)));
    markAll();
  }

  function setPose(inst, mot, row) {
    const B = bodyNames.length, p = mot.pos, q = mot.quat;
    for (let b = 0; b < B; b++) {
      const n = inst.nodes[b], i3 = (row * B + b) * 3, i4 = (row * B + b) * 4;
      n.position.set(p[i3], p[i3 + 1], p[i3 + 2]); n.quaternion.set(q[i4 + 1], q[i4 + 2], q[i4 + 3], q[i4]).normalize();
    }
  }
  function setFrame(k) {
    if (!cur) return;
    k = Math.max(0, Math.min(nF - 1, k)); shownK = k;
    const f = cur.window[0] + k, D = objInst.data;
    setPose(robots.ours, D.mots[cur.motions[0].id], f - cur.motions[0].frames[0]);
    setPose(robots.base, D.mots[cur.motions[1].id], f - cur.motions[1].frames[0]);
    const prow = Math.min(f, P.frames - 1); setPerson(prow);
    pDemo.querySelector('.bcv-note').textContent = f > P.frames - 1 ? `the demonstration ends here (last frame held)` : '';
    range.value = String(k); fLabel.textContent = `${(k / 30).toFixed(1)} s / ${((nF - 1) / 30).toFixed(1)} s`;
    panels.ours.dirty = panels.base.dirty = true;
  }

  async function selectObject(id) {
    const o = objByID[id] || man.objects[0];
    for (const b of gObj.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.id === o.id));
    loading.hidden = false;
    const data = await loadObject(o);
    for (const k of ['ours', 'base']) { if (objInst[k]) panels[k].scene.remove(objInst[k]); }
    objInst = { ours: data.proto.clone(true), base: data.proto.clone(true), data };
    for (const k of ['ours', 'base']) {
      const g = objInst[k]; g.position.set(o.pose[0], o.pose[1], o.pose[2]); g.quaternion.set(o.pose[4], o.pose[5], o.pose[6], o.pose[3]).normalize();
      panels[k].scene.add(g); panels[k].setGround(0.0, [o.pose[0], o.pose[1]], o.camera.shadow_light_dir);
    }
    cur = o; nF = o.window[1] - o.window[0] + 1; range.max = String(nF - 1);
    pOurs.querySelector('.bcv-label').firstChild.textContent = o.motions[0].label;
    pBase.querySelector('.bcv-label').firstChild.textContent = o.motions[1].label;
    pBase.querySelector('.bcv-sub').textContent = 'baseline · ' + man.robots[o.motions[1].robot].label;
    pOurs.querySelector('.bcv-note').textContent = o.label; objNote.textContent = o.note || '';
    pBase.querySelector('.bcv-note').textContent = o.label;
    const fq = parseInt(Q.get('frame'), 10);
    playhead = (cur === o && Number.isFinite(fq) && !selectObject.done) ? Math.max(0, Math.min(nF - 1, fq - o.window[0])) : 0;
    selectObject.done = true;
    resetCameras(); setFrame(Math.floor(playhead)); loading.hidden = true;
    for (const p of man.objects) if (p.id !== o.id) loadObject(p);             // warm the cache
  }

  function setView(v) {
    view = v;
    for (const b of gView.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.v === v));
    if (SHOT) return;                                                           // screenshot mode: only the requested panel
    pOurs.hidden = v === 'base'; pBase.hidden = v === 'ours';
    stage.classList.toggle('bcv-two', v !== 'side'); markAll(); if (cur && !userMoved) resetCameras();
  }
  for (const o of man.objects) {
    const b = el('button', 'bcv-chip', { type: 'button', 'data-id': o.id, 'aria-pressed': 'false' }, o.label);
    b.addEventListener('click', () => selectObject(o.id)); gObj.append(b);
  }
  for (const [v, lab] of [['side', 'Side by side'], ['ours', 'Ours'], ['base', 'Baseline']]) {
    const b = el('button', 'bcv-chip', { type: 'button', 'data-v': v, 'aria-pressed': 'false' }, lab);
    b.addEventListener('click', () => setView(v)); gView.append(b);
  }
  const setPlaying = p => { playing = p; bPlay.innerHTML = p ? ICON.pause : ICON.play; bPlay.setAttribute('aria-label', p ? 'Pause' : 'Play'); };
  bPlay.addEventListener('click', () => setPlaying(!playing));
  range.addEventListener('input', () => { playhead = parseInt(range.value, 10); setFrame(playhead); });
  sel.addEventListener('change', () => { speed = parseFloat(sel.value); });
  bReset.addEventListener('click', resetCameras);
  ROOT.addEventListener('keydown', e => {
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' && e.key !== ' ') return;
    if (e.key === ' ') { e.preventDefault(); setPlaying(!playing); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); setPlaying(false); playhead = (Math.floor(playhead) + (e.key === 'ArrowRight' ? 1 : nF - 1)) % nF; setFrame(playhead); }
  });

  // ---------------- screenshot mode
  if (SHOT) {
    const w = parseInt(Q.get('w') || '1400', 10), h = parseInt(Q.get('h') || '1320', 10);
    for (const [k, p] of Object.entries(panels)) { p.el.hidden = k !== SHOT; p.el.style.width = w + 'px'; p.el.style.height = h + 'px'; }
    stage.style.width = w + 'px'; stage.style.height = h + 'px';
  }

  // ---------------- render loop
  let visible = true;
  new IntersectionObserver(es => { visible = es.some(e => e.isIntersecting); markAll(); }).observe(ROOT);
  let lastT = performance.now();
  function frame(now) {
    const dt = Math.min(0.25, (now - lastT) / 1000); lastT = now;
    if (cur && playing && visible) { playhead = (playhead + dt * fps * speed) % nF; const k = Math.floor(playhead); if (k !== shownK) setFrame(k); }
    ctlDemo.update(); ctlOurs.update(); ctlBase.update();
    if (visible) render();
    requestAnimationFrame(frame);
  }
  function render() {
    const W = stage.clientWidth, H = stage.clientHeight;
    const cs = renderer.getSize(new THREE.Vector2());
    if (cs.x !== W || cs.y !== H) { renderer.setSize(W, H, false); markAll(); if (cs.x && !userMoved && cur) resetCameras(); }
    if (!Object.values(panels).some(p => p.dirty && !p.el.hidden)) return;
    const sr = stage.getBoundingClientRect();
    renderer.setScissorTest(false); renderer.setRenderTarget(null); renderer.setViewport(0, 0, W, H); renderer.clear();
    for (const p of Object.values(panels)) {
      if (p.el.hidden) continue;
      const r = p.el.getBoundingClientRect(), x = r.left - sr.left, y = sr.bottom - r.bottom;
      if (r.width < 2 || r.height < 2) continue;
      if (p.ground) p.ground.update(renderer);
      p.camera.aspect = r.width / r.height; p.camera.updateProjectionMatrix();
      p.head.position.copy(p.camera.position); p.head.target.position.copy(p.controls.target);
      renderer.setViewport(x, y, r.width, r.height); renderer.setScissor(x, y, r.width, r.height); renderer.setScissorTest(true);
      renderer.render(p.scene, p.camera); p.dirty = false;
    }
    renderer.setScissorTest(false);
    if (SHOT && !window.__bcvShotDone) { window.__bcvShotDone = true; document.title = 'READY'; }
  }

  setView(view); setPlaying(playing);
  await selectObject(Q.get('obj') || man.objects[0].id);
  ROOT.bcv = { get frame() { return cur.window[0] + shownK; }, get object() { return cur.id; }, get playing() { return playing; },   // read-only state (tests)
               camBot, camDemo, get renders() { return renderer.info.render.frame; } };
  if (SHOT && Q.get('seq') === '1') {                                           // verification only: every frame of the window -> POST upload/ (export/seqserver.py)
    for (let k = 0; k < nF; k++) {
      setFrame(k); for (const p of Object.values(panels)) p.dirty = true; render();
      const blob = await new Promise(r => canvas.toBlob(r, 'image/png'));
      await fetch(`upload/${cur.id}_${SHOT}_f${cur.window[0] + k}.png`, { method: 'POST', body: blob });
    }
    document.title = 'SEQDONE'; return;
  }
  requestAnimationFrame(frame);
}

main().catch(e => { console.error(e); ROOT.append(el('div', 'bcv-error', {}, 'Could not load the viewer: ' + e.message)); });
