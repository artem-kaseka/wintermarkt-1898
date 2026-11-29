import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  dot,
  float,
  max,
  mix,
  normalWorld,
  normalize,
  positionLocal,
  positionWorld,
  sin,
  smoothstep,
  uniform,
  uv,
  varying,
  vec3,
  vertexColor,
} from 'three/tsl';
import type {
  InteractableTarget,
  LoadedWorld,
  StaticCollider,
  TrainFrameEvent,
  TSLShaderBundle,
} from '../types/MarketTypes';

// ---------------------------------------------------------------------------
// Public API Types
// ---------------------------------------------------------------------------

export interface LivingMarketConfig {
  world: LoadedWorld;
  shaders: TSLShaderBundle;
}

export interface LivingMarketUpdateInput {
  dt: number;
  elapsed: number;
  camera: THREE.Camera;
  playerPosition: THREE.Vector3;
  trainEvent: TrainFrameEvent;
}

export interface SantaGreetingResult {
  giftName: string;
  position: THREE.Vector3;
}

export interface SnowmanCheerResult {
  name: string;
  position: THREE.Vector3;
}

// ---------------------------------------------------------------------------
// Constants & Festive 1898 Holiday Catalog
// ---------------------------------------------------------------------------

const MAX_DT = 0.08;
const PARTICLE_COUNT = 120;
const SPLINE_SAMPLES = 96;
const FAR_THROTTLE_DIST_SQ = 26 * 26;
const HEIGHT_GRID_MIN = -15;
const HEIGHT_GRID_MAX = 15;
const HEIGHT_GRID_SIZE = 31; // 1.0m spacing covering [-15, 15]

const SANTA_GIFTS: readonly string[] = [
  'Spiced Nuremberg Lebkuchen Star',
  'Golden Winterbahn Keepsake Ticket',
  'Hand-Carved Alpine Nutcracker',
  'Sugared Roasted Almonds Cone',
  'Silver Bethlehem Tree Ornament',
  'Peppermint Candy Cane Bundle',
];

// ---------------------------------------------------------------------------
// Deterministic Seeded PRNG & Math Helpers
// ---------------------------------------------------------------------------

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function wrapAnglePi(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function lerpAngle(current: number, target: number, alpha: number): number {
  return current + wrapAnglePi(target - current) * alpha;
}

// ---------------------------------------------------------------------------
// Shared Lightweight Low-Poly Geometry Cache (8-12 segments, disposed cleanly)
// ---------------------------------------------------------------------------

interface SharedGeometries {
  sphere6: THREE.BufferGeometry;
  sphere8: THREE.BufferGeometry;
  sphere12: THREE.BufferGeometry;
  hemi10: THREE.BufferGeometry;
  cyl8: THREE.BufferGeometry;
  cyl12: THREE.BufferGeometry;
  taperCoat: THREE.BufferGeometry;
  taperSkirt: THREE.BufferGeometry;
  cone8: THREE.BufferGeometry;
  torusThick: THREE.BufferGeometry;
  torusThin: THREE.BufferGeometry;
  box: THREE.BufferGeometry;
  capsule8: THREE.BufferGeometry;
  sleighRunner: THREE.BufferGeometry;
  sleighSidePanel: THREE.BufferGeometry;
  all: THREE.BufferGeometry[];
}

function toNonIndexedClean(src: THREE.BufferGeometry): THREE.BufferGeometry {
  const geo = src.index ? src.toNonIndexed() : src;
  if (geo !== src) {
    src.dispose();
  }
  if (!geo.getAttribute('normal')) {
    geo.computeVertexNormals();
  }
  return geo;
}

function createSharedGeometries(): SharedGeometries {
  const sphere6 = toNonIndexedClean(new THREE.SphereGeometry(1, 6, 4));
  const sphere8 = toNonIndexedClean(new THREE.SphereGeometry(1, 8, 6));
  const sphere12 = toNonIndexedClean(new THREE.SphereGeometry(1, 12, 8));
  const hemi10 = toNonIndexedClean(
    new THREE.SphereGeometry(1, 10, 5, 0, Math.PI * 2, 0, Math.PI * 0.5),
  );
  const cyl8 = toNonIndexedClean(new THREE.CylinderGeometry(1, 1, 1, 8));
  const cyl12 = toNonIndexedClean(new THREE.CylinderGeometry(1, 1, 1, 12));
  const taperCoat = toNonIndexedClean(new THREE.CylinderGeometry(0.66, 1.0, 1, 10));
  const taperSkirt = toNonIndexedClean(new THREE.CylinderGeometry(0.42, 1.0, 1, 10));
  const cone8 = toNonIndexedClean(new THREE.ConeGeometry(1, 1, 8));
  const torusThick = toNonIndexedClean(new THREE.TorusGeometry(1, 0.28, 5, 10));
  const torusThin = toNonIndexedClean(new THREE.TorusGeometry(1, 0.13, 4, 10));
  const box = toNonIndexedClean(new THREE.BoxGeometry(1, 1, 1));
  const capsule8 = toNonIndexedClean(new THREE.CapsuleGeometry(0.5, 1.0, 2, 8));

  // Curved vintage 1898 sleigh runner with upturned scroll curl in front (+Z)
  const runnerCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.18, -0.96),
    new THREE.Vector3(0, 0.04, -0.78),
    new THREE.Vector3(0, 0.03, 0.0),
    new THREE.Vector3(0, 0.05, 0.68),
    new THREE.Vector3(0, 0.24, 0.96),
    new THREE.Vector3(0, 0.52, 1.05),
    new THREE.Vector3(0, 0.64, 0.92),
    new THREE.Vector3(0, 0.54, 0.8),
  ]);
  const sleighRunner = toNonIndexedClean(
    new THREE.TubeGeometry(runnerCurve, 20, 0.028, 6, false),
  );

  // Scrolled Victorian sleigh side panel silhouette in XY (extruded along thin thickness, then rotated onto YZ)
  const sideShape = new THREE.Shape();
  sideShape.moveTo(-0.82, 0.0);
  sideShape.lineTo(0.74, 0.0);
  sideShape.quadraticCurveTo(0.92, 0.18, 0.88, 0.62); // swan-neck front prow
  sideShape.quadraticCurveTo(0.84, 0.72, 0.72, 0.66);
  sideShape.quadraticCurveTo(0.42, 0.44, 0.16, 0.36); // graceful dipped cockpit waist
  sideShape.quadraticCurveTo(-0.18, 0.34, -0.46, 0.62); // rising curved side rail
  sideShape.quadraticCurveTo(-0.68, 0.84, -0.84, 0.82); // high scrolled backrest
  sideShape.quadraticCurveTo(-0.92, 0.78, -0.88, 0.58);
  sideShape.lineTo(-0.82, 0.0);
  const sleighSideRaw = new THREE.ExtrudeGeometry(sideShape, {
    depth: 0.055,
    bevelEnabled: false,
    curveSegments: 8,
  });
  sleighSideRaw.translate(0, 0, -0.0275);
  sleighSideRaw.rotateY(-Math.PI * 0.5); // map shape +X -> +Z forward, extrusion depth -> X
  const sleighSidePanel = toNonIndexedClean(sleighSideRaw);

  const all = [
    sphere6,
    sphere8,
    sphere12,
    hemi10,
    cyl8,
    cyl12,
    taperCoat,
    taperSkirt,
    cone8,
    torusThick,
    torusThin,
    box,
    capsule8,
    sleighRunner,
    sleighSidePanel,
  ];

  return {
    sphere6,
    sphere8,
    sphere12,
    hemi10,
    cyl8,
    cyl12,
    taperCoat,
    taperSkirt,
    cone8,
    torusThick,
    torusThin,
    box,
    capsule8,
    sleighRunner,
    sleighSidePanel,
    all,
  };
}

// ---------------------------------------------------------------------------
// Zero-Waste Per-Bone Geometry Builders (reusing SharedGeometries directly)
// ---------------------------------------------------------------------------

const _buildPos = new THREE.Vector3();
const _buildEuler = new THREE.Euler();
const _buildQuat = new THREE.Quaternion();
const _buildScale = new THREE.Vector3();
const _buildMat = new THREE.Matrix4();
const _buildNormMat = new THREE.Matrix3();
const _buildVec = new THREE.Vector3();
const _buildCol = new THREE.Color();

interface GeoPart {
  geo: THREE.BufferGeometry;
  matrix: THREE.Matrix4;
  r: number;
  g: number;
  b: number;
}

class SculptBucket {
  private readonly parts: GeoPart[] = [];
  private totalVerts = 0;

  public add(
    geo: THREE.BufferGeometry,
    x: number,
    y: number,
    z: number,
    sx = 1,
    sy = 1,
    sz = 1,
    rx = 0,
    ry = 0,
    rz = 0,
    hexColor = 0xffffff,
  ): void {
    const pos = geo.getAttribute('position');
    if (!pos || pos.count === 0) return;

    _buildPos.set(x, y, z);
    _buildEuler.set(rx, ry, rz, 'YXZ');
    _buildQuat.setFromEuler(_buildEuler);
    _buildScale.set(sx, sy, sz);
    const m = new THREE.Matrix4().compose(_buildPos, _buildQuat, _buildScale);

    _buildCol.setHex(hexColor);
    this.parts.push({
      geo,
      matrix: m,
      r: _buildCol.r,
      g: _buildCol.g,
      b: _buildCol.b,
    });
    this.totalVerts += pos.count;
  }

  public build(withVertexColors: boolean): THREE.BufferGeometry | null {
    if (this.totalVerts === 0) return null;

    const positions = new Float32Array(this.totalVerts * 3);
    const normals = new Float32Array(this.totalVerts * 3);
    const uvs = new Float32Array(this.totalVerts * 2);
    const colors = withVertexColors ? new Float32Array(this.totalVerts * 3) : null;

    let vCursor = 0;
    for (let pIdx = 0; pIdx < this.parts.length; pIdx++) {
      const part = this.parts[pIdx];
      const posAttr = part.geo.getAttribute('position');
      const normAttr = part.geo.getAttribute('normal');
      const uvAttr = part.geo.getAttribute('uv');
      const count = posAttr.count;

      _buildMat.copy(part.matrix);
      _buildNormMat.getNormalMatrix(_buildMat);

      for (let i = 0; i < count; i++) {
        const out3 = (vCursor + i) * 3;
        const out2 = (vCursor + i) * 2;

        _buildVec.set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)).applyMatrix4(_buildMat);
        positions[out3] = _buildVec.x;
        positions[out3 + 1] = _buildVec.y;
        positions[out3 + 2] = _buildVec.z;

        if (normAttr) {
          _buildVec
            .set(normAttr.getX(i), normAttr.getY(i), normAttr.getZ(i))
            .applyMatrix3(_buildNormMat);
          const lenSq = _buildVec.lengthSq();
          if (lenSq > 1e-10) {
            _buildVec.divideScalar(Math.sqrt(lenSq));
          } else {
            _buildVec.set(0, 1, 0);
          }
        } else {
          _buildVec.set(0, 1, 0);
        }
        normals[out3] = _buildVec.x;
        normals[out3 + 1] = _buildVec.y;
        normals[out3 + 2] = _buildVec.z;

        if (uvAttr) {
          uvs[out2] = uvAttr.getX(i);
          uvs[out2 + 1] = uvAttr.getY(i);
        }

        if (colors) {
          colors[out3] = part.r;
          colors[out3 + 1] = part.g;
          colors[out3 + 2] = part.b;
        }
      }

      vCursor += count;
    }

    const merged = new THREE.BufferGeometry();
    merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    merged.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    if (colors) {
      merged.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    }
    merged.computeBoundingBox();
    merged.computeBoundingSphere();
    return merged;
  }
}

// ---------------------------------------------------------------------------
// Shared Victorian Winter Material Palette (MeshStandardNodeMaterial)
// ---------------------------------------------------------------------------

interface VictorianMaterials {
  victorianVertex: THREE.MeshStandardNodeMaterial;
  skin: THREE.MeshStandardNodeMaterial;
  rosyCheek: THREE.MeshStandardNodeMaterial;
  santaVelvet: THREE.MeshStandardNodeMaterial;
  fauxFur: THREE.MeshStandardNodeMaterial;
  coatBurgundy: THREE.MeshStandardNodeMaterial;
  coatForest: THREE.MeshStandardNodeMaterial;
  coatNavy: THREE.MeshStandardNodeMaterial;
  coatCamel: THREE.MeshStandardNodeMaterial;
  coatCharcoal: THREE.MeshStandardNodeMaterial;
  coatPlum: THREE.MeshStandardNodeMaterial;
  scarfCrimson: THREE.MeshStandardNodeMaterial;
  scarfCreamGold: THREE.MeshStandardNodeMaterial;
  scarfEmerald: THREE.MeshStandardNodeMaterial;
  scarfSapphire: THREE.MeshStandardNodeMaterial;
  carrotOrange: THREE.MeshStandardNodeMaterial;
  hairGolden: THREE.MeshStandardNodeMaterial;
  beardWhite: THREE.MeshStandardNodeMaterial;
  parchment: THREE.MeshStandardNodeMaterial;
  darkLeather: THREE.MeshStandardNodeMaterial;
  burlap: THREE.MeshStandardNodeMaterial;
  pretzelGold: THREE.MeshStandardNodeMaterial;
  paddleWhite: THREE.MeshStandardNodeMaterial;
  all: THREE.Material[];
}

function createWinterNodeMaterial(
  name: string,
  hexColor: number,
  roughness: number,
  metalness: number,
  shaders: TSLShaderBundle,
  rimStrength = 0.08,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = name;
  mat.color = new THREE.Color(hexColor);
  mat.roughness = roughness;
  mat.metalness = metalness;
  mat.side = THREE.FrontSide;

  if (rimStrength > 0) {
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    mat.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
  }

  return mat;
}

function createVictorianMaterials(shaders: TSLShaderBundle): VictorianMaterials {
  // Shared vertex-colored wool/winter fabric/skin NodeMaterial for articulated Victorian townsfolk
  const victorianVertex = new THREE.MeshStandardNodeMaterial();
  victorianVertex.name = 'LivingMarketVictorianVertex';
  victorianVertex.roughness = 0.78;
  victorianVertex.metalness = 0.02;
  victorianVertex.side = THREE.FrontSide;
  victorianVertex.colorNode = vertexColor().rgb;
  {
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    victorianVertex.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.085);
  }

  const skin = createWinterNodeMaterial('Living_WarmSkin', 0xf2bfa0, 0.64, 0.0, shaders, 0.05);
  const rosyCheek = createWinterNodeMaterial('Living_RosyCheek', 0xe57c7a, 0.68, 0.0, shaders, 0.04);
  const santaVelvet = createWinterNodeMaterial('Living_SantaVelvet', 0xb91829, 0.78, 0.02, shaders, 0.14);
  const fauxFur = createWinterNodeMaterial('Living_FauxFur', 0xf4f7fc, 0.92, 0.0, shaders, 0.12);
  const coatBurgundy = createWinterNodeMaterial('Living_CoatBurgundy', 0x6e1c2b, 0.82, 0.02, shaders, 0.09);
  const coatForest = createWinterNodeMaterial('Living_CoatForest', 0x1e4a35, 0.82, 0.02, shaders, 0.09);
  const coatNavy = createWinterNodeMaterial('Living_CoatNavy', 0x1c2d4a, 0.80, 0.02, shaders, 0.09);
  const coatCamel = createWinterNodeMaterial('Living_CoatCamel', 0xa0703e, 0.84, 0.01, shaders, 0.08);
  const coatCharcoal = createWinterNodeMaterial('Living_CoatCharcoal', 0x2a2d34, 0.82, 0.03, shaders, 0.08);
  const coatPlum = createWinterNodeMaterial('Living_CoatPlum', 0x51244a, 0.82, 0.02, shaders, 0.09);
  const scarfCrimson = createWinterNodeMaterial('Living_ScarfCrimson', 0xc42536, 0.88, 0.0, shaders, 0.09);
  const scarfCreamGold = createWinterNodeMaterial('Living_ScarfCreamGold', 0xecd59e, 0.86, 0.0, shaders, 0.08);
  const scarfEmerald = createWinterNodeMaterial('Living_ScarfEmerald', 0x1f6e48, 0.86, 0.0, shaders, 0.08);
  const scarfSapphire = createWinterNodeMaterial('Living_ScarfSapphire', 0x265ca3, 0.86, 0.0, shaders, 0.08);
  const carrotOrange = createWinterNodeMaterial('Living_CarrotOrange', 0xeb6e1a, 0.62, 0.0, shaders, 0.06);
  const hairGolden = createWinterNodeMaterial('Living_HairGolden', 0xd1a45c, 0.68, 0.04, shaders, 0.06);
  const beardWhite = createWinterNodeMaterial('Living_BeardWhite', 0xf1f4fa, 0.86, 0.0, shaders, 0.11);
  const parchment = createWinterNodeMaterial('Living_Parchment', 0xf4e8cb, 0.85, 0.0, shaders, 0.05);
  const darkLeather = createWinterNodeMaterial('Living_DarkLeather', 0x1c1919, 0.42, 0.08, shaders, 0.07);
  const burlap = createWinterNodeMaterial('Living_BurlapSack', 0x9b774c, 0.94, 0.0, shaders, 0.06);
  const pretzelGold = createWinterNodeMaterial('Living_PretzelGold', 0xc97f26, 0.44, 0.02, shaders, 0.05);
  const paddleWhite = createWinterNodeMaterial('Living_PaddleWhite', 0xf3f6fb, 0.72, 0.0, shaders, 0.09);

  const all: THREE.Material[] = [
    victorianVertex,
    skin,
    rosyCheek,
    santaVelvet,
    fauxFur,
    coatBurgundy,
    coatForest,
    coatNavy,
    coatCamel,
    coatCharcoal,
    coatPlum,
    scarfCrimson,
    scarfCreamGold,
    scarfEmerald,
    scarfSapphire,
    carrotOrange,
    hairGolden,
    beardWhite,
    parchment,
    darkLeather,
    burlap,
    pretzelGold,
    paddleWhite,
  ];

  return {
    victorianVertex,
    skin,
    rosyCheek,
    santaVelvet,
    fauxFur,
    coatBurgundy,
    coatForest,
    coatNavy,
    coatCamel,
    coatCharcoal,
    coatPlum,
    scarfCrimson,
    scarfCreamGold,
    scarfEmerald,
    scarfSapphire,
    carrotOrange,
    hairGolden,
    beardWhite,
    parchment,
    darkLeather,
    burlap,
    pretzelGold,
    paddleWhite,
    all,
  };
}

// ---------------------------------------------------------------------------
// Internal Actor Interfaces
// ---------------------------------------------------------------------------

type PersonArchetype = 'gentleman' | 'lady' | 'child' | 'artisan' | 'conductor';
type HatStyle =
  | 'top-hat'
  | 'bonnet'
  | 'beanie'
  | 'tyrolean'
  | 'fur-cap'
  | 'conductor-cap'
  | 'chef-cap'
  | 'bowler';
type HeldPropKind =
  | 'none'
  | 'lantern'
  | 'mug'
  | 'gift'
  | 'songbook'
  | 'ladle'
  | 'bauble'
  | 'toy'
  | 'pretzel'
  | 'signal-lantern'
  | 'pole-lantern';

interface VictorianPersonOptions {
  name: string;
  archetype: PersonArchetype;
  coatColor: number;
  scarfColor: number;
  hatStyle: HatStyle;
  hatColor: number;
  hairColor: number;
  skinColor?: number;
  furTrim?: boolean;
  apronColor?: number;
  beardColor?: number;
  spectacles?: boolean;
  scale?: number;
  articulateLegs: boolean;
  prop: HeldPropKind;
  giftIndex?: number;
}

interface PersonRig {
  root: THREE.Group;
  torsoPivot: THREE.Group;
  headPivot: THREE.Group;
  armL: THREE.Group;
  armR: THREE.Group;
  legL: THREE.Group | null;
  legR: THREE.Group | null;
  mouthLocalY: number;
  mouthLocalZ: number;
  scale: number;
  prop: HeldPropKind;
  baseArmLX: number;
  baseArmLZ: number;
  baseArmRX: number;
  baseArmRZ: number;
}

interface SantaActor {
  root: THREE.Group;
  torsoPivot: THREE.Group;
  headPivot: THREE.Group;
  armL: THREE.Group;
  armR: THREE.Group;
  position: THREE.Vector3;
  baseYaw: number;
  headYaw: number;
  headPitch: number;
  laughTimer: number;
  breathTimer: number;
  giftIndex: number;
}

interface SnowmanActor {
  id: string;
  name: string;
  root: THREE.Group;
  torsoGroup: THREE.Group;
  headPivot: THREE.Group;
  hatPivot: THREE.Group;
  armL: THREE.Group;
  armR: THREE.Group;
  scarfTailPivot: THREE.Group;
  position: THREE.Vector3;
  height: number;
  hatBaseY: number;
  baseYaw: number;
  phase: number;
  cheerTimer: number;
  isStationmaster: boolean;
}

interface ShopkeeperActor {
  rig: PersonRig;
  position: THREE.Vector3;
  baseYaw: number;
  phase: number;
  headYaw: number;
  breathTimer: number;
  role: 'gluhwein' | 'ornaments' | 'toys' | 'bakery' | 'lanterns' | 'station';
}

interface CarolerActor {
  rig: PersonRig;
  position: THREE.Vector3;
  baseYaw: number;
  phase: number;
  breathTimer: number;
  isLanternHolder: boolean;
}

interface PassengerActor {
  rig: PersonRig;
  position: THREE.Vector3;
  baseYaw: number;
  chatTargetYaw: number;
  phase: number;
  breathTimer: number;
}

type PauseActivity = 'browse' | 'warm-hands' | 'admire-tree';

interface LoopPoi {
  s: number; // normalized spline parameter [0, 1)
  lookX: number;
  lookZ: number;
  activity: PauseActivity;
}

interface PreSampledLoop {
  length: number;
  /** Interleaved [x, z, tx, tz, y] * SPLINE_SAMPLES */
  table: Float32Array;
  pois: LoopPoi[];
}

interface StrollingVisitor {
  index: number;
  rig: PersonRig;
  loopIndex: number;
  s: number;
  direction: 1 | -1;
  walkSpeed: number; // meters/sec
  lateralOffset: number; // signed offset perpendicular to tangent (for couples)
  partnerIndex: number; // -1 if leader/solo, else index of partner to walk beside
  isChild: boolean;
  phase: number;
  stridePhase: number;
  pauseTimer: number;
  pauseCooldown: number;
  pauseActivity: PauseActivity;
  pauseLookX: number;
  pauseLookZ: number;
  avoidOffset: number;
  currentYaw: number;
  headYaw: number;
  headPitch: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  breathTimer: number;
  accumDt: number;
}

type ParticleKind = 0 | 1 | 2; // 0 = breath wisp, 1 = powder snow puff, 2 = golden holiday sparkle

interface ParticleSlot {
  active: boolean;
  kind: ParticleKind;
  age: number;
  maxAge: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  startSize: number;
  endSize: number;
  rotation: number;
  rotSpeed: number;
  r: number;
  g: number;
  b: number;
  baseAlpha: number;
  boost: number;
  gravity: number;
  drag: number;
}

// ---------------------------------------------------------------------------
// Pre-sampled Promenade Loop Helper
// ---------------------------------------------------------------------------

function buildPreSampledLoop(
  waypoints: [number, number][],
  groundSampler: LoadedWorld['groundSampler'],
  staticPois: Array<{ x: number; z: number; lookX: number; lookZ: number; activity: PauseActivity }>,
  firePitPositions: THREE.Vector3[],
): PreSampledLoop {
  const pts3 = waypoints.map(([x, z]) => new THREE.Vector3(x, 0, z));
  const curve = new THREE.CatmullRomCurve3(pts3, true, 'centripetal', 0.5);
  const length = curve.getLength();

  const table = new Float32Array(SPLINE_SAMPLES * 5);
  const p = new THREE.Vector3();
  const tan = new THREE.Vector3();

  for (let i = 0; i < SPLINE_SAMPLES; i++) {
    const u = i / SPLINE_SAMPLES;
    curve.getPointAt(u, p);
    curve.getTangentAt(u, tan);
    const tLen = Math.hypot(tan.x, tan.z) || 1;
    const base = i * 5;
    table[base] = p.x;
    table[base + 1] = p.z;
    table[base + 2] = tan.x / tLen;
    table[base + 3] = tan.z / tLen;
    table[base + 4] = groundSampler(p.x, p.z).height;
  }

  const findNearestS = (qx: number, qz: number): { s: number; distSq: number } => {
    let bestI = 0;
    let bestDSq = Infinity;
    for (let i = 0; i < SPLINE_SAMPLES; i++) {
      const dx = table[i * 5] - qx;
      const dz = table[i * 5 + 1] - qz;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDSq) {
        bestDSq = dSq;
        bestI = i;
      }
    }
    return { s: bestI / SPLINE_SAMPLES, distSq: bestDSq };
  };

  const pois: LoopPoi[] = [];
  for (const poi of staticPois) {
    const nearest = findNearestS(poi.x, poi.z);
    pois.push({
      s: nearest.s,
      lookX: poi.lookX,
      lookZ: poi.lookZ,
      activity: poi.activity,
    });
  }

  // Dynamically attach 'warm-hands' POIs next to whichever real fire baskets sit near this loop
  // (works seamlessly in BOTH Blender GLB mode & Procedural fallback mode!)
  for (const pit of firePitPositions) {
    if (pit.x * pit.x + pit.z * pit.z > 121) continue; // ignore distant non-plaza embers
    const nearest = findNearestS(pit.x, pit.z);
    if (nearest.distSq > 0.85 * 0.85 && nearest.distSq < 2.85 * 2.85) {
      pois.push({
        s: nearest.s,
        lookX: pit.x,
        lookZ: pit.z,
        activity: 'warm-hands',
      });
    }
  }

  return { length, table, pois };
}

function initIdentityMatrices(mesh: THREE.InstancedMesh, count: number): void {
  const identity = new THREE.Matrix4();
  for (let i = 0; i < count; i++) {
    mesh.setMatrixAt(i, identity);
  }
  mesh.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// LivingMarketSystem
// ---------------------------------------------------------------------------

export class LivingMarketSystem {
  public readonly group = new THREE.Group();
  public readonly colliders: StaticCollider[] = [];
  public readonly interactables: InteractableTarget[] = [];

  private readonly world: LoadedWorld;
  private readonly shaders: TSLShaderBundle;
  private readonly geos: SharedGeometries;
  private readonly mats: VictorianMaterials;
  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly rng = createRng(18981225);

  // Cached ground height grid for zero-alloc ground sampling during strolling
  private readonly heightGrid = new Float32Array(HEIGHT_GRID_SIZE * HEIGHT_GRID_SIZE);

  // Pre-baked flat obstacle table [cx, cz, radius] for zero-alloc strolling clearance
  private obstacleData = new Float32Array(0);
  private obstacleCount = 0;

  // Actors
  private santa!: SantaActor;
  private readonly snowmen: SnowmanActor[] = [];
  private readonly snowmenById = new Map<string, SnowmanActor>();
  private readonly shopkeepers: ShopkeeperActor[] = [];
  private readonly carolers: CarolerActor[] = [];
  private readonly carolerCenter = new THREE.Vector3();
  private carolerApplauseTimer = 0;
  private readonly passengers: PassengerActor[] = [];
  private engineerRig!: PersonRig;
  private engineerBaseY = 1.02;
  private readonly loops: PreSampledLoop[] = [];
  private readonly visitors: StrollingVisitor[] = [];

  // Single-draw-call InstancedMesh for cold-air breath wisps, powder snow & golden sparkles
  private readonly uCamRight = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uCamUp = uniform(new THREE.Vector3(0, 1, 0));
  private readonly particleGeo: THREE.PlaneGeometry;
  private readonly particleMat: THREE.MeshBasicNodeMaterial;
  private readonly particleMesh: THREE.InstancedMesh;
  private readonly particlePosArray = new Float32Array(PARTICLE_COUNT * 3);
  private readonly particleColorAlphaArray = new Float32Array(PARTICLE_COUNT * 4);
  private readonly particleMetaArray = new Float32Array(PARTICLE_COUNT * 4);
  private readonly particlePosAttr: THREE.InstancedBufferAttribute;
  private readonly particleColorAlphaAttr: THREE.InstancedBufferAttribute;
  private readonly particleMetaAttr: THREE.InstancedBufferAttribute;
  private readonly particlePool: ParticleSlot[] = [];
  private particleCursor = 0;

  // Frame counter & reusable zero-alloc scratch math objects
  private frameIndex = 0;
  private disposed = false;
  private readonly tmpCamRight = new THREE.Vector3();
  private readonly tmpCamUp = new THREE.Vector3();
  private readonly tmpCamBack = new THREE.Vector3();
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpLocoWorld = new THREE.Vector3();

  constructor(config: LivingMarketConfig) {
    this.group.name = 'LivingMarketRoot';
    this.world = config.world;
    this.shaders = config.shaders;

    this.geos = createSharedGeometries();
    this.mats = createVictorianMaterials(this.shaders);

    // 1. Pre-cache plaza terrain heights for literal zero-alloc update() sampling
    this.buildHeightGrid();

    // 2. Build Hero Santa Claus ("Weihnachtsmann") & Ornate Vintage Gift Sleigh
    this.buildSantaClaus();
    this.buildSantaSleigh();

    // 3. Build 7 Handcrafted Lively Interactive Snowmen
    this.buildAllSevenSnowmen();

    // 4. Build 27 Articulated Victorian Market People
    this.buildSixShopkeepers();
    this.buildFourCarolers();
    this.buildTwoPlatformPassengers();
    this.buildLocomotiveEngineer();

    // 5. Bake combined static obstacle circles (existing world + our new static actors)
    this.bakeStaticObstacleTable();

    // 6. Build 3 Collision-Safe Promenade Loops + 14 Strolling Market Visitors
    this.buildPromenadeLoops();
    this.buildFourteenVisitors();

    // 7. Build Single-Draw-Call Cold-Air Breath Wisps & Holiday Magic Sparkles
    this.particlePosAttr = new THREE.InstancedBufferAttribute(this.particlePosArray, 3);
    this.particleColorAlphaAttr = new THREE.InstancedBufferAttribute(this.particleColorAlphaArray, 4);
    this.particleMetaAttr = new THREE.InstancedBufferAttribute(this.particleMetaArray, 4);
    this.particlePosAttr.setUsage(THREE.DynamicDrawUsage);
    this.particleColorAlphaAttr.setUsage(THREE.DynamicDrawUsage);
    this.particleMetaAttr.setUsage(THREE.DynamicDrawUsage);

    const builtParticles = this.buildParticleSystem();
    this.particleGeo = builtParticles.geo;
    this.particleMat = builtParticles.mat;
    this.particleMesh = builtParticles.mesh;
    this.group.add(this.particleMesh);
  }

  // -------------------------------------------------------------------------
  // Public Interaction Triggers
  // -------------------------------------------------------------------------

  public triggerSantaGreeting(): SantaGreetingResult {
    const giftName = SANTA_GIFTS[this.santa.giftIndex];
    this.santa.giftIndex = (this.santa.giftIndex + 1) % SANTA_GIFTS.length;
    this.santa.laughTimer = 3.2;

    const px = this.santa.position.x;
    const py = this.santa.position.y + 1.42;
    const pz = this.santa.position.z;

    if (!this.disposed) {
      // Festive radiant burst of golden holiday magic sparkles around Santa & gift sack
      this.spawnHolidaySparkleBurst(px, py, pz, 26, 0.42, 1.55);
      // Warm jolly Ho-Ho-Ho frosty breath puffs
      const fx = Math.sin(this.santa.baseYaw);
      const fz = Math.cos(this.santa.baseYaw);
      for (let i = 0; i < 3; i++) {
        this.spawnBreathWisp(
          px + fx * 0.24,
          this.santa.position.y + 1.52,
          pz + fz * 0.24,
          fx * (0.28 + i * 0.08),
          fz * (0.28 + i * 0.08),
          0.34,
        );
      }
    }

    return {
      giftName,
      position: new THREE.Vector3(px, this.santa.position.y + 1.35, pz),
    };
  }

  public triggerSnowmanCheer(interactableId: string): SnowmanCheerResult | null {
    const snowman = this.snowmenById.get(interactableId);
    if (!snowman) return null;

    snowman.cheerTimer = 2.4;

    const sx = snowman.position.x;
    const sy = snowman.position.y + snowman.height * 0.82;
    const sz = snowman.position.z;

    if (!this.disposed) {
      this.spawnSnowPoofBurst(sx, sy, sz, 18, snowman.height < 1.4 ? 0.28 : 0.42);
    }

    return {
      name: snowman.name,
      position: new THREE.Vector3(sx, snowman.position.y + snowman.height * 0.65, sz),
    };
  }

  public triggerCarolerApplause(): THREE.Vector3 {
    this.carolerApplauseTimer = 3.2;
    const cx = this.carolerCenter.x;
    const cy = this.carolerCenter.y + 1.45;
    const cz = this.carolerCenter.z;

    if (!this.disposed) {
      this.spawnHolidaySparkleBurst(cx, cy, cz, 22, 0.72, 1.35);
    }

    return new THREE.Vector3(cx, this.carolerCenter.y + 1.35, cz);
  }

  // -------------------------------------------------------------------------
  // Main Zero-Alloc Per-Frame Update
  // -------------------------------------------------------------------------

  public update(input: LivingMarketUpdateInput): void {
    if (this.disposed) return;

    const dt = Math.min(Math.max(input.dt, 0), MAX_DT);
    const { elapsed, camera, playerPosition, trainEvent } = input;
    this.frameIndex++;

    // Extract camera basis once for billboarded breath & sparkle particles (zero-alloc)
    camera.updateMatrixWorld();
    camera.matrixWorld.extractBasis(this.tmpCamRight, this.tmpCamUp, this.tmpCamBack);
    if (this.tmpCamRight.lengthSq() > 1e-6) {
      this.uCamRight.value.copy(this.tmpCamRight).normalize();
    }
    if (this.tmpCamUp.lengthSq() > 1e-6) {
      this.uCamUp.value.copy(this.tmpCamUp).normalize();
    }
    camera.getWorldPosition(this.tmpCamPos);

    const windStrength = this.shaders.uniforms.windStrength.value;
    const windDirX = this.shaders.uniforms.windDirection.value.x;
    const windDirZ = this.shaders.uniforms.windDirection.value.y;

    this.updateSanta(dt, elapsed, playerPosition);
    this.updateSnowmen(dt, elapsed, playerPosition, trainEvent, windStrength);
    this.updateShopkeepers(dt, elapsed, playerPosition, trainEvent);
    this.updateCarolers(dt, elapsed, playerPosition);
    this.updatePlatformPassengers(dt, elapsed, playerPosition, trainEvent);
    this.updateLocomotiveEngineer(elapsed, playerPosition, trainEvent);
    this.updateStrollingVisitors(dt, elapsed, playerPosition, trainEvent);
    this.updateParticles(dt, elapsed, windDirX * windStrength, windDirZ * windStrength);
  }

  // -------------------------------------------------------------------------
  // Clean Resource Disposal
  // -------------------------------------------------------------------------

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    // Detach engineer from locomotive without disturbing train sockets
    if (this.engineerRig?.root?.parent) {
      this.engineerRig.root.parent.remove(this.engineerRig.root);
    }

    for (let i = 0; i < this.ownedGeometries.length; i++) {
      this.ownedGeometries[i].dispose();
    }
    this.ownedGeometries.length = 0;

    for (let i = 0; i < this.geos.all.length; i++) {
      this.geos.all[i].dispose();
    }

    for (let i = 0; i < this.mats.all.length; i++) {
      this.mats.all[i].dispose();
    }

    this.particleGeo.dispose();
    this.particleMat.dispose();

    this.group.clear();
  }

  // -------------------------------------------------------------------------
  // Terrain Grid & Obstacle Table Setup
  // -------------------------------------------------------------------------

  private buildHeightGrid(): void {
    for (let gz = 0; gz < HEIGHT_GRID_SIZE; gz++) {
      const wz = HEIGHT_GRID_MIN + gz;
      for (let gx = 0; gx < HEIGHT_GRID_SIZE; gx++) {
        const wx = HEIGHT_GRID_MIN + gx;
        this.heightGrid[gz * HEIGHT_GRID_SIZE + gx] = this.world.groundSampler(wx, wz).height;
      }
    }
  }

  private sampleCachedGroundY(x: number, z: number): number {
    const fx = THREE.MathUtils.clamp(x - HEIGHT_GRID_MIN, 0, HEIGHT_GRID_SIZE - 1.001);
    const fz = THREE.MathUtils.clamp(z - HEIGHT_GRID_MIN, 0, HEIGHT_GRID_SIZE - 1.001);
    const x0 = Math.floor(fx);
    const z0 = Math.floor(fz);
    const tx = fx - x0;
    const tz = fz - z0;
    const row0 = z0 * HEIGHT_GRID_SIZE;
    const row1 = (z0 + 1) * HEIGHT_GRID_SIZE;
    const h00 = this.heightGrid[row0 + x0];
    const h10 = this.heightGrid[row0 + x0 + 1];
    const h01 = this.heightGrid[row1 + x0];
    const h11 = this.heightGrid[row1 + x0 + 1];
    const h0 = h00 + (h10 - h00) * tx;
    const h1 = h01 + (h11 - h01) * tx;
    return h0 + (h1 - h0) * tz;
  }

  private bakeStaticObstacleTable(): void {
    const circles: number[] = [];

    const ingest = (list: StaticCollider[]): void => {
      for (let i = 0; i < list.length; i++) {
        const c = list[i];
        if (c.kind === 'cylinder' && c.center && c.radius && c.radius > 0) {
          // Skip huge outer perimeter walls far outside strolling area
          if (Math.abs(c.center.x) > 17 || Math.abs(c.center.z) > 17) continue;
          circles.push(c.center.x, c.center.z, c.radius + 0.36);
        } else if (c.kind === 'box' && c.min && c.max) {
          const cx = (c.min.x + c.max.x) * 0.5;
          const cz = (c.min.z + c.max.z) * 0.5;
          if (Math.abs(cx) > 17 || Math.abs(cz) > 17) continue;
          const hx = (c.max.x - c.min.x) * 0.5;
          const hz = (c.max.z - c.min.z) * 0.5;
          const r = Math.hypot(hx, hz);
          if (r > 0.05 && r < 6.0) {
            circles.push(cx, cz, r + 0.32);
          }
        }
      }
    };

    ingest(this.world.colliders);
    ingest(this.colliders);

    // Ensure Hero Tree fence & switchbox always have clean strolling margin
    circles.push(0, 0, 3.95);
    circles.push(0, 3.6, 0.72);

    this.obstacleData = new Float32Array(circles);
    this.obstacleCount = circles.length / 3;
  }

  private createTrackedMesh(
    bucket: SculptBucket,
    material: THREE.Material,
    name: string,
    withVertexColors: boolean,
    castShadow = false,
    receiveShadow = true,
  ): THREE.Mesh | null {
    const geo = bucket.build(withVertexColors);
    if (!geo) return null;
    this.ownedGeometries.push(geo);
    const mesh = new THREE.Mesh(geo, material);
    mesh.name = name;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = receiveShadow;
    return mesh;
  }

  // -------------------------------------------------------------------------
  // 1. Hero Santa Claus ("Weihnachtsmann") at (-4.2, groundY, 7.6)
  // -------------------------------------------------------------------------

  private buildSantaClaus(): void {
    const sx = -4.2;
    const sz = 7.6;
    const sy = this.world.groundSampler(sx, sz).height;
    const baseYaw = Math.atan2(0 - sx, 11.5 - sz); // facing South-East toward (0, 11.5)

    const root = new THREE.Group();
    root.name = 'Hero_SantaClaus';
    root.position.set(sx, sy, sz);
    root.rotation.y = baseYaw;
    this.group.add(root);

    const torsoPivot = new THREE.Group();
    torsoPivot.name = 'Santa_Torso';
    root.add(torsoPivot);

    const velvetB = new SculptBucket();
    const furB = new SculptBucket();
    const leatherB = new SculptBucket();
    const brassB = new SculptBucket();

    // Sturdy polished black winter boots
    for (const side of [-1, 1]) {
      leatherB.add(this.geos.cyl8, side * 0.145, 0.16, 0.0, 0.082, 0.32, 0.088);
      leatherB.add(this.geos.sphere8, side * 0.145, 0.06, 0.075, 0.082, 0.058, 0.115);
      // Warm crimson trousers tucked into boot tops
      velvetB.add(this.geos.cyl8, side * 0.145, 0.36, 0.0, 0.095, 0.2, 0.095);
    }

    // Plush flared crimson velvet winter coat + jolly round belly + broad shoulders
    velvetB.add(this.geos.taperCoat, 0, 0.62, 0, 0.36, 0.68, 0.34);
    velvetB.add(this.geos.sphere12, 0, 0.88, 0.09, 0.33, 0.3, 0.31); // jolly round belly
    velvetB.add(this.geos.sphere12, 0, 1.18, 0.01, 0.31, 0.25, 0.25); // chest & shoulders
    velvetB.add(this.geos.taperCoat, 0, 1.32, 0, 0.35, 0.18, 0.28); // winter shoulder capelet

    // Snowy faux-fur hem, belly-hugging center lapel strip, and plush shoulder collar
    furB.add(this.geos.torusThick, 0, 0.30, 0, 0.35, 0.33, 0.24, Math.PI * 0.5, 0, 0);
    furB.add(this.geos.capsule8, 0, 0.56, 0.35, 0.095, 0.24, 0.07, -0.18, 0, 0);
    furB.add(this.geos.capsule8, 0, 0.94, 0.39, 0.095, 0.22, 0.07, 0.05, 0, 0);
    furB.add(this.geos.capsule8, 0, 1.22, 0.30, 0.095, 0.16, 0.07, 0.35, 0, 0);
    furB.add(this.geos.torusThick, 0, 1.38, 0.02, 0.25, 0.23, 0.22, Math.PI * 0.5, 0, 0);

    // Broad black leather belt + proud gleaming golden brass buckle
    leatherB.add(this.geos.torusThick, 0, 0.86, 0.06, 0.31, 0.29, 0.24, Math.PI * 0.5, 0, 0);
    brassB.add(this.geos.box, 0, 0.86, 0.435, 0.155, 0.135, 0.032);
    leatherB.add(this.geos.box, 0, 0.86, 0.442, 0.09, 0.074, 0.024);
    brassB.add(this.geos.box, 0.02, 0.86, 0.452, 0.058, 0.018, 0.014); // buckle prong

    const velvetMesh = this.createTrackedMesh(
      velvetB,
      this.mats.santaVelvet,
      'Santa_CoatBody',
      false,
      true, // Main hero torso casts shadow
      true,
    );
    const furMesh = this.createTrackedMesh(furB, this.mats.fauxFur, 'Santa_FurTrim', false, false, true);
    const leatherMesh = this.createTrackedMesh(leatherB, this.mats.darkLeather, 'Santa_BootsBelt', false, false, true);
    const brassMesh = this.createTrackedMesh(brassB, this.shaders.materials.brushedBrass, 'Santa_Buckle', false, false, true);
    if (velvetMesh) torsoPivot.add(velvetMesh);
    if (furMesh) torsoPivot.add(furMesh);
    if (leatherMesh) torsoPivot.add(leatherMesh);
    if (brassMesh) torsoPivot.add(brassMesh);

    // --- Articulated Santa Head (rosy face, spectacles, full multi-lobed flowing beard, drooping pom-pom cap) ---
    const headPivot = new THREE.Group();
    headPivot.name = 'Santa_Head';
    headPivot.position.set(0, 1.44, 0.02);
    torsoPivot.add(headPivot);

    const hSkinB = new SculptBucket();
    const hCheekB = new SculptBucket();
    const hCoalB = new SculptBucket();
    const hBrassB = new SculptBucket();
    const hBeardB = new SculptBucket();
    const hVelvetB = new SculptBucket();
    const hFurB = new SculptBucket();

    // Rosy face & cheerful button nose
    hSkinB.add(this.geos.sphere12, 0, 0.14, 0, 0.168, 0.178, 0.165);
    hSkinB.add(this.geos.sphere8, 0, 0.125, 0.162, 0.036, 0.032, 0.036); // button nose
    // Rosy winter apple cheeks
    hCheekB.add(this.geos.sphere8, -0.088, 0.105, 0.135, 0.042, 0.032, 0.028);
    hCheekB.add(this.geos.sphere8, 0.088, 0.105, 0.135, 0.042, 0.032, 0.028);
    // Twinkling dark eyes
    hCoalB.add(this.geos.sphere8, -0.056, 0.165, 0.142, 0.018, 0.02, 0.016);
    hCoalB.add(this.geos.sphere8, 0.056, 0.165, 0.142, 0.018, 0.02, 0.016);
    // Round golden spectacles
    hBrassB.add(this.geos.torusThin, -0.058, 0.164, 0.166, 0.034, 0.034, 0.034);
    hBrassB.add(this.geos.torusThin, 0.058, 0.164, 0.166, 0.034, 0.034, 0.034);
    hBrassB.add(this.geos.box, 0, 0.168, 0.168, 0.048, 0.008, 0.008);

    // Full multi-lobed flowing snow-white beard, curly mustache & bushy eyebrows
    hBeardB.add(this.geos.sphere12, 0, 0.01, 0.125, 0.145, 0.155, 0.11); // main beard body
    hBeardB.add(this.geos.sphere8, -0.105, 0.045, 0.095, 0.095, 0.11, 0.085); // left beard lobe
    hBeardB.add(this.geos.sphere8, 0.105, 0.045, 0.095, 0.095, 0.11, 0.085); // right beard lobe
    hBeardB.add(this.geos.sphere8, 0, -0.115, 0.135, 0.105, 0.115, 0.08); // lower cascading beard tip
    hBeardB.add(this.geos.sphere8, -0.058, -0.075, 0.128, 0.072, 0.085, 0.068);
    hBeardB.add(this.geos.sphere8, 0.058, -0.075, 0.128, 0.072, 0.085, 0.068);
    // Curly twin mustache
    hBeardB.add(this.geos.capsule8, -0.068, 0.092, 0.166, 0.036, 0.052, 0.032, 0, 0.18, 1.25);
    hBeardB.add(this.geos.capsule8, 0.068, 0.092, 0.166, 0.036, 0.052, 0.032, 0, -0.18, -1.25);
    // Fluffy white eyebrows + rear silver hair curls
    hBeardB.add(this.geos.box, -0.058, 0.205, 0.145, 0.058, 0.02, 0.022, 0, 0, 0.12);
    hBeardB.add(this.geos.box, 0.058, 0.205, 0.145, 0.058, 0.02, 0.022, 0, 0, -0.12);
    hBeardB.add(this.geos.sphere8, 0, 0.10, -0.11, 0.155, 0.11, 0.095);

    // Tall fur-trimmed crimson Santa cap with drooping snow-white pom-pom
    hFurB.add(this.geos.torusThick, 0, 0.255, -0.005, 0.165, 0.165, 0.155, Math.PI * 0.5, 0, 0);
    hVelvetB.add(this.geos.hemi10, 0, 0.26, -0.008, 0.165, 0.16, 0.165);
    hVelvetB.add(this.geos.cone8, 0.06, 0.42, -0.08, 0.135, 0.30, 0.135, -0.45, 0, -0.35);
    hVelvetB.add(this.geos.cone8, 0.18, 0.37, -0.17, 0.068, 0.18, 0.068, -1.35, 0, -0.85);
    hFurB.add(this.geos.sphere8, 0.23, 0.28, -0.21, 0.062, 0.062, 0.062); // fluffy snow pom-pom

    const headParts: Array<THREE.Mesh | null> = [
      this.createTrackedMesh(hSkinB, this.mats.skin, 'Santa_HeadSkin', false, false, true),
      this.createTrackedMesh(hCheekB, this.mats.rosyCheek, 'Santa_Cheeks', false, false, true),
      this.createTrackedMesh(hCoalB, this.shaders.materials.coal, 'Santa_Eyes', false, false, false),
      this.createTrackedMesh(hBrassB, this.shaders.materials.brushedBrass, 'Santa_Spectacles', false, false, false),
      this.createTrackedMesh(hBeardB, this.mats.beardWhite, 'Santa_Beard', false, false, true),
      this.createTrackedMesh(hVelvetB, this.mats.santaVelvet, 'Santa_Hat', false, false, true),
      this.createTrackedMesh(hFurB, this.mats.fauxFur, 'Santa_HatFur', false, false, true),
    ];
    for (const m of headParts) {
      if (m) headPivot.add(m);
    }

    // --- Left Arm (+X side, warm gesturing arm) ---
    const armL = new THREE.Group();
    armL.name = 'Santa_ArmL';
    armL.position.set(0.32, 1.30, 0.01);
    torsoPivot.add(armL);
    {
      const aVelB = new SculptBucket();
      const aFurB = new SculptBucket();
      const aMitB = new SculptBucket();
      aVelB.add(this.geos.capsule8, 0.02, -0.22, 0, 0.145, 0.24, 0.145);
      aFurB.add(this.geos.torusThick, 0.02, -0.42, 0, 0.088, 0.088, 0.09, Math.PI * 0.5, 0, 0);
      aMitB.add(this.geos.sphere8, 0.02, -0.50, 0.01, 0.072, 0.082, 0.068);
      const m1 = this.createTrackedMesh(aVelB, this.mats.santaVelvet, 'Santa_ArmL_Sleeve', false, false, true);
      const m2 = this.createTrackedMesh(aFurB, this.mats.fauxFur, 'Santa_ArmL_Cuff', false, false, true);
      const m3 = this.createTrackedMesh(aMitB, this.mats.coatCharcoal, 'Santa_ArmL_Mitten', false, false, true);
      if (m1) armL.add(m1);
      if (m2) armL.add(m2);
      if (m3) armL.add(m3);
    }

    // --- Right Arm (-X side, gripping gleaming brass sleigh-bell handbell!) ---
    const armR = new THREE.Group();
    armR.name = 'Santa_ArmR';
    armR.position.set(-0.32, 1.30, 0.01);
    torsoPivot.add(armR);
    {
      const aVelB = new SculptBucket();
      const aFurB = new SculptBucket();
      const aMitB = new SculptBucket();
      const bellWoodB = new SculptBucket();
      const bellBrassB = new SculptBucket();

      aVelB.add(this.geos.capsule8, -0.02, -0.22, 0, 0.145, 0.24, 0.145);
      aFurB.add(this.geos.torusThick, -0.02, -0.42, 0, 0.088, 0.088, 0.09, Math.PI * 0.5, 0, 0);
      aMitB.add(this.geos.sphere8, -0.02, -0.50, 0.02, 0.072, 0.082, 0.068);

      // Gleaming brass sleigh-bell handbell extending forward/up from Santa's right mitten
      bellWoodB.add(this.geos.cyl8, -0.02, -0.53, 0.09, 0.018, 0.13, 0.018, Math.PI * 0.45, 0, 0);
      bellBrassB.add(this.geos.taperSkirt, -0.02, -0.56, 0.21, 0.082, 0.14, 0.082, -Math.PI * 0.55, 0, 0);
      bellBrassB.add(this.geos.torusThin, -0.02, -0.57, 0.275, 0.078, 0.078, 0.078, -0.05, 0, 0);
      bellBrassB.add(this.geos.sphere8, -0.02, -0.57, 0.26, 0.022, 0.022, 0.022); // clapper

      const m1 = this.createTrackedMesh(aVelB, this.mats.santaVelvet, 'Santa_ArmR_Sleeve', false, false, true);
      const m2 = this.createTrackedMesh(aFurB, this.mats.fauxFur, 'Santa_ArmR_Cuff', false, false, true);
      const m3 = this.createTrackedMesh(aMitB, this.mats.coatCharcoal, 'Santa_ArmR_Mitten', false, false, true);
      const m4 = this.createTrackedMesh(bellWoodB, this.mats.darkLeather, 'Santa_BellHandle', false, false, true);
      const m5 = this.createTrackedMesh(bellBrassB, this.shaders.materials.brushedBrass, 'Santa_BrassBell', false, false, true);
      if (m1) armR.add(m1);
      if (m2) armR.add(m2);
      if (m3) armR.add(m3);
      if (m4) armR.add(m4);
      if (m5) armR.add(m5);
    }

    // --- Overstuffed Burlap Gift Sack right beside Santa's boot ---
    const sackGroup = new THREE.Group();
    sackGroup.name = 'Santa_GiftSack';
    sackGroup.position.set(0.62, 0, 0.22);
    sackGroup.rotation.y = -0.35;
    root.add(sackGroup);

    const sackB = new SculptBucket();
    const sackRopeB = new SculptBucket();
    const sackRibbonB = new SculptBucket();
    sackB.add(this.geos.sphere12, 0, 0.34, 0, 0.36, 0.38, 0.33);
    sackB.add(this.geos.taperCoat, 0, 0.62, 0, 0.26, 0.24, 0.24);
    sackB.add(this.geos.taperSkirt, 0, 0.78, 0, 0.28, 0.16, 0.26, Math.PI, 0, 0); // ruffled open lip
    sackRopeB.add(this.geos.torusThick, 0, 0.71, 0, 0.19, 0.19, 0.14, Math.PI * 0.5, 0, 0);

    const sackMesh = this.createTrackedMesh(sackB, this.mats.burlap, 'Santa_SackBody', false, false, true);
    const ropeMesh = this.createTrackedMesh(sackRopeB, this.mats.santaVelvet, 'Santa_SackRope', false, false, true);
    if (sackMesh) sackGroup.add(sackMesh);
    if (ropeMesh) sackGroup.add(ropeMesh);

    // 5 colorful wrapped Christmas presents overflowing out of Santa's sack!
    const palette = this.shaders.materials.giftWrapPalette;
    const sackGifts: Array<[number, number, number, number, number, number, number, number]> = [
      [-0.08, 0.86, 0.04, 0.21, 0.20, 0.19, 0.18, 0.28],
      [0.12, 0.84, -0.03, 0.19, 0.22, 0.18, -0.22, -0.24],
      [0.02, 0.94, -0.06, 0.17, 0.16, 0.17, 0.12, -0.15],
      [0.34, 0.13, 0.18, 0.26, 0.24, 0.22, 0, 0.42], // extra wrapped parcel resting beside sack
      [-0.28, 0.11, 0.24, 0.22, 0.20, 0.20, 0, -0.35],
    ];
    for (let gi = 0; gi < sackGifts.length; gi++) {
      const [gx, gy, gz, gw, gh, gd, rx, ry] = sackGifts[gi];
      const mat = palette.length > 0 ? palette[gi % palette.length] : this.mats.santaVelvet;
      const gMesh = new THREE.Mesh(this.geos.box, mat);
      gMesh.name = `Santa_SackGift_${gi + 1}`;
      gMesh.position.set(gx, gy, gz);
      gMesh.scale.set(gw, gh, gd);
      gMesh.rotation.set(rx, ry, 0, 'YXZ');
      gMesh.castShadow = false;
      gMesh.receiveShadow = true;
      gMesh.updateMatrix();
      gMesh.matrixAutoUpdate = false;
      sackGroup.add(gMesh);

      sackRibbonB.add(this.geos.box, gx, gy, gz, gw + 0.012, gh + 0.012, 0.028, rx, ry, 0);
      sackRibbonB.add(this.geos.box, gx, gy, gz, 0.028, gh + 0.012, gd + 0.012, rx, ry, 0);
      sackRibbonB.add(this.geos.sphere8, gx, gy + gh * 0.52, gz, 0.036, 0.024, 0.036, rx, ry, 0);
    }
    const sackRibbonMesh = this.createTrackedMesh(
      sackRibbonB,
      this.shaders.materials.brushedBrass,
      'Santa_SackRibbons',
      false,
      false,
      true,
    );
    if (sackRibbonMesh) {
      sackRibbonMesh.updateMatrix();
      sackRibbonMesh.matrixAutoUpdate = false;
      sackGroup.add(sackRibbonMesh);
    }
    sackGroup.updateMatrix();
    sackGroup.matrixAutoUpdate = false;

    this.santa = {
      root,
      torsoPivot,
      headPivot,
      armL,
      armR,
      position: new THREE.Vector3(sx, sy, sz),
      baseYaw,
      headYaw: 0,
      headPitch: 0,
      laughTimer: 0,
      breathTimer: 0.9,
      giftIndex: 0,
    };

    // Register Santa Collider & Interactable
    this.colliders.push({
      id: 'UCX_SantaClaus',
      kind: 'cylinder',
      center: new THREE.Vector3(sx, sy + 0.95, sz),
      radius: 0.62,
      halfHeight: 1.0,
    });

    this.interactables.push({
      id: 'Interact_SantaClaus',
      kind: 'santa',
      label: 'Santa Claus (Weihnachtsmann)',
      prompt: 'Press E to greet Santa Claus & receive a holiday gift',
      position: new THREE.Vector3(sx, sy + 1.18, sz),
      radius: 3.4,
      object: root,
    });
  }

  // -------------------------------------------------------------------------
  // 2. Ornate Vintage Wooden Santa Sleigh at (-6.3, groundY, 8.7), yaw ≈ 0.55
  // -------------------------------------------------------------------------

  private buildSantaSleigh(): void {
    const sx = -6.3;
    const sz = 8.7;
    const sy = this.world.groundSampler(sx, sz).height;
    const yaw = 0.55;

    const sleigh = new THREE.Group();
    sleigh.name = 'Hero_SantaSleigh';
    sleigh.position.set(sx, sy, sz);
    sleigh.rotation.y = yaw;
    this.group.add(sleigh);

    const crimsonBodyB = new SculptBucket();
    const timberB = new SculptBucket();
    const cushionB = new SculptBucket();
    const brassB = new SculptBucket();
    const garlandB = new SculptBucket();
    const bowB = new SculptBucket();
    const glowB = new SculptBucket();

    // Left & right scrolled crimson wooden side walls + curved front dashboard prow + high scrolled backrest
    for (const side of [-1, 1]) {
      const px = side * 0.44;
      crimsonBodyB.add(this.geos.sleighSidePanel, px, 0.30, 0.0, 1, 1, 1);

      // Curved golden-brass sleigh runners with front spirals + stanchions supporting the body
      brassB.add(this.geos.sleighRunner, px, 0.0, 0.0, 1, 1, 1);
      brassB.add(this.geos.cyl8, px, 0.17, -0.62, 0.022, 0.28, 0.022);
      brassB.add(this.geos.cyl8, px, 0.17, 0.0, 0.022, 0.28, 0.022);
      brassB.add(this.geos.cyl8, px, 0.18, 0.56, 0.022, 0.28, 0.022, -0.18, 0, 0);

      // Golden brass rail piping tracing upper scrolled side edge
      brassB.add(this.geos.capsule8, px + side * 0.028, 0.72, -0.62, 0.032, 0.36, 0.032, 0.95, 0, 0);
      brassB.add(this.geos.capsule8, px + side * 0.028, 0.78, 0.58, 0.032, 0.42, 0.032, -0.82, 0, 0);

      // Festive evergreen pine garland swag draped along each outer side rail + crimson bow
      for (let gi = 0; gi < 7; gi++) {
        const f = gi / 6;
        const gz = -0.64 + f * 1.28;
        const sag = Math.sin(f * Math.PI) * 0.12;
        const gy = 0.62 - sag;
        garlandB.add(this.geos.sphere8, px + side * 0.065, gy, gz, 0.068, 0.056, 0.11);
      }
      bowB.add(this.geos.sphere8, px + side * 0.11, 0.51, 0.0, 0.042, 0.042, 0.042);
      bowB.add(this.geos.cone8, px + side * 0.11, 0.51, -0.075, 0.045, 0.10, 0.025, Math.PI * 0.5, 0, 0);
      bowB.add(this.geos.cone8, px + side * 0.11, 0.51, 0.075, 0.045, 0.10, 0.025, -Math.PI * 0.5, 0, 0);
    }

    // Front brass crossbar tying the curled runner tips together
    brassB.add(this.geos.cyl8, 0, 0.56, 0.98, 0.022, 0.94, 0.022, 0, 0, Math.PI * 0.5);
    brassB.add(this.geos.cyl8, 0, 0.10, -0.62, 0.02, 0.9, 0.02, 0, 0, Math.PI * 0.5);
    brassB.add(this.geos.cyl8, 0, 0.10, 0.52, 0.02, 0.9, 0.02, 0, 0, Math.PI * 0.5);

    // Sleigh floor deck, curved front dashboard, rear cargo panel & tall scrolled backrest
    timberB.add(this.geos.box, 0, 0.32, -0.04, 0.86, 0.07, 1.56);
    crimsonBodyB.add(this.geos.box, 0, 0.64, 0.78, 0.90, 0.62, 0.065, -0.24, 0, 0); // front dash
    crimsonBodyB.add(this.geos.box, 0, 0.76, -0.82, 0.90, 0.86, 0.075, -0.14, 0, 0); // scrolled high backrest
    brassB.add(this.geos.cyl8, 0, 1.18, -0.88, 0.036, 0.94, 0.036, 0, 0, Math.PI * 0.5); // backrest brass scroll crest
    brassB.add(this.geos.cyl8, 0, 0.94, 0.85, 0.028, 0.92, 0.028, 0, 0, Math.PI * 0.5); // dashboard brass crest

    // Plush burgundy velvet bench cushion + tufted backrest bolster
    cushionB.add(this.geos.box, 0, 0.50, 0.04, 0.80, 0.16, 0.48);
    cushionB.add(this.geos.cyl12, 0, 0.55, 0.27, 0.075, 0.80, 0.075, 0, 0, Math.PI * 0.5);
    cushionB.add(this.geos.box, 0, 0.76, -0.22, 0.80, 0.36, 0.12, -0.18, 0, 0);

    // Warm Glowing Brass Dash Lantern mounted proudly on the front dashboard
    brassB.add(this.geos.cyl8, 0, 0.98, 0.87, 0.016, 0.12, 0.016);
    brassB.add(this.geos.cyl8, 0, 1.04, 0.87, 0.068, 0.028, 0.068);
    brassB.add(this.geos.cone8, 0, 1.22, 0.87, 0.088, 0.085, 0.088);
    brassB.add(this.geos.torusThin, 0, 1.27, 0.87, 0.028, 0.028, 0.028);
    glowB.add(this.geos.cyl8, 0, 1.12, 0.87, 0.056, 0.13, 0.056);

    // Heaped colorful wrapped gift parcels inside the rear sleigh cargo bay!
    const palette = this.shaders.materials.giftWrapPalette;
    const sleighGifts: Array<[number, number, number, number, number, number, number, number]> = [
      [-0.20, 0.52, -0.52, 0.34, 0.32, 0.30, 0.06, 0.18],
      [0.18, 0.54, -0.50, 0.32, 0.36, 0.32, -0.05, -0.22],
      [0.0, 0.80, -0.54, 0.36, 0.28, 0.28, 0.08, 0.34],
      [-0.24, 0.82, -0.46, 0.24, 0.26, 0.24, -0.14, -0.12],
      [0.24, 0.84, -0.48, 0.24, 0.24, 0.22, 0.15, 0.42],
      [0.04, 1.02, -0.56, 0.22, 0.22, 0.20, -0.10, 0.16],
      [-0.18, 0.68, 0.06, 0.26, 0.20, 0.24, 0.04, 0.52], // gift perched on velvet bench!
      [0.22, 0.66, 0.10, 0.20, 0.18, 0.22, -0.06, -0.28],
    ];
    for (let gi = 0; gi < sleighGifts.length; gi++) {
      const [gx, gy, gz, gw, gh, gd, rx, ry] = sleighGifts[gi];
      const mat = palette.length > 0 ? palette[gi % palette.length] : this.mats.scarfEmerald;
      const gMesh = new THREE.Mesh(this.geos.box, mat);
      gMesh.name = `Sleigh_Gift_${gi + 1}`;
      gMesh.position.set(gx, gy, gz);
      gMesh.scale.set(gw, gh, gd);
      gMesh.rotation.set(rx, ry, 0, 'YXZ');
      gMesh.castShadow = false;
      gMesh.receiveShadow = true;
      gMesh.updateMatrix();
      gMesh.matrixAutoUpdate = false;
      sleigh.add(gMesh);

      brassB.add(this.geos.box, gx, gy, gz, gw + 0.012, gh + 0.012, 0.032, rx, ry, 0);
      brassB.add(this.geos.box, gx, gy, gz, 0.032, gh + 0.012, gd + 0.012, rx, ry, 0);
      bowB.add(this.geos.sphere8, gx, gy + gh * 0.52, gz, 0.042, 0.028, 0.042, rx, ry, 0);
    }

    const sleighParts: Array<THREE.Mesh | null> = [
      this.createTrackedMesh(crimsonBodyB, this.mats.santaVelvet, 'Sleigh_Body', false, true, true), // Main sleigh casts shadow
      this.createTrackedMesh(timberB, this.shaders.materials.spruceTimber, 'Sleigh_Deck', false, false, true),
      this.createTrackedMesh(cushionB, this.mats.coatBurgundy, 'Sleigh_Cushion', false, false, true),
      this.createTrackedMesh(brassB, this.shaders.materials.brushedBrass, 'Sleigh_BrassRunnersTrim', false, false, true),
      this.createTrackedMesh(garlandB, this.shaders.materials.firNeedles, 'Sleigh_Garland', false, false, true),
      this.createTrackedMesh(bowB, this.mats.scarfCrimson, 'Sleigh_RibbonBows', false, false, true),
      this.createTrackedMesh(glowB, this.shaders.materials.goldStar, 'Sleigh_DashLanternGlow', false, false, false),
    ];
    for (const m of sleighParts) {
      if (m) {
        m.updateMatrix();
        m.matrixAutoUpdate = false;
        sleigh.add(m);
      }
    }
    sleigh.updateMatrix();
    sleigh.matrixAutoUpdate = false;

    this.colliders.push({
      id: 'UCX_SantaSleigh',
      kind: 'cylinder',
      center: new THREE.Vector3(sx, sy + 0.9, sz),
      radius: 1.35,
      halfHeight: 0.95,
    });
  }

  // -------------------------------------------------------------------------
  // 3. 7 Handcrafted Lively Interactive Snowmen
  // -------------------------------------------------------------------------

  private buildAllSevenSnowmen(): void {
    type SnowmanStyle =
      | 'papa'
      | 'mama'
      | 'baby'
      | 'stationmaster'
      | 'baker'
      | 'caroler'
      | 'tyrolean';

    const specs: Array<{
      id: string;
      name: string;
      style: SnowmanStyle;
      x: number;
      z: number;
      lookX: number;
      lookZ: number;
      scale: number;
      colliderRadius: number;
    }> = [
      {
        id: 'Interact_Snowman_Papa',
        name: 'Papa Snowman',
        style: 'papa',
        x: 4.4,
        z: 9.4,
        lookX: 0.0,
        lookZ: 12.2,
        scale: 1.05,
        colliderRadius: 0.58,
      },
      {
        id: 'Interact_Snowman_Mama',
        name: 'Mama Snowman',
        style: 'mama',
        x: 5.6,
        z: 9.9,
        lookX: 0.5,
        lookZ: 12.0,
        scale: 0.95,
        colliderRadius: 0.58,
      },
      {
        id: 'Interact_Snowman_Baby',
        name: 'Baby Snowman',
        style: 'baby',
        x: 5.0,
        z: 8.7,
        lookX: 0.0,
        lookZ: 11.8,
        scale: 0.86,
        colliderRadius: 0.38,
      },
      {
        id: 'Interact_Snowman_Stationmaster',
        name: 'Stationmaster Snowman',
        style: 'stationmaster',
        x: 6.4,
        z: 14.9,
        lookX: 12.5,
        lookZ: 17.5,
        scale: 0.98,
        colliderRadius: 0.58,
      },
      {
        id: 'Interact_Snowman_Baker',
        name: "Baker's Snowman",
        style: 'baker',
        x: 9.8,
        z: -1.5,
        lookX: 4.0,
        lookZ: 0.5,
        scale: 0.98,
        colliderRadius: 0.58,
      },
      {
        id: 'Interact_Snowman_Caroler',
        name: 'Caroler Snowman',
        style: 'caroler',
        x: -9.4,
        z: 2.2,
        lookX: -2.0,
        lookZ: 2.0,
        scale: 0.96,
        colliderRadius: 0.58,
      },
      {
        id: 'Interact_Snowman_Tyrolean',
        name: 'Alpine Tyrolean Snowman',
        style: 'tyrolean',
        x: -1.4,
        z: -11.4,
        lookX: 0.0,
        lookZ: -4.0,
        scale: 1.0,
        colliderRadius: 0.58,
      },
    ];

    for (let i = 0; i < specs.length; i++) {
      const sp = specs[i];
      const gy = this.world.groundSampler(sp.x, sp.z).height;
      const baseYaw = Math.atan2(sp.lookX - sp.x, sp.lookZ - sp.z);
      const isBaby = sp.style === 'baby';

      const root = new THREE.Group();
      root.name = sp.id;
      root.position.set(sp.x, gy, sp.z);
      root.rotation.y = baseYaw;
      root.scale.setScalar(sp.scale);
      this.group.add(root);

      const torsoGroup = new THREE.Group();
      torsoGroup.name = `${sp.id}_Torso`;
      root.add(torsoGroup);

      const snowBodyB = new SculptBucket();
      const coalBodyB = new SculptBucket();
      const scarfCollarB = new SculptBucket();

      // Subtle blended ground snow mound so snowman never floats or shows hard seam
      snowBodyB.add(this.geos.hemi10, 0, -0.02, 0, isBaby ? 0.50 : 0.66, 0.16, isBaby ? 0.50 : 0.66);

      let neckY = 1.38;
      let armY = 1.12;
      let armX = 0.34;
      let headR = 0.245;

      if (isBaby) {
        // Adorable 2-tier mini snowman (~1.18m total height with scale 0.86)
        snowBodyB.add(this.geos.sphere12, 0, 0.38, 0, 0.40, 0.36, 0.40);
        neckY = 0.72;
        armY = 0.54;
        armX = 0.34;
        headR = 0.255;
        // 2 cozy coal vest buttons
        coalBodyB.add(this.geos.sphere8, 0, 0.50, 0.365, 0.036, 0.036, 0.032);
        coalBodyB.add(this.geos.sphere8, 0, 0.35, 0.385, 0.036, 0.036, 0.032);
      } else {
        // Classic 3-tier plump snow spheres
        snowBodyB.add(this.geos.sphere12, 0, 0.44, 0, 0.50, 0.45, 0.50);
        snowBodyB.add(this.geos.sphere12, 0, 1.06, 0, 0.37, 0.35, 0.37);
        neckY = 1.38;
        armY = 1.14;
        armX = 0.34;
        headR = 0.245;
        // 3 vest coal buttons
        coalBodyB.add(this.geos.sphere8, 0, 1.22, 0.335, 0.036, 0.036, 0.03);
        coalBodyB.add(this.geos.sphere8, 0, 1.06, 0.365, 0.038, 0.038, 0.03);
        coalBodyB.add(this.geos.sphere8, 0, 0.90, 0.345, 0.036, 0.036, 0.03);
      }

      // Snowman trunk casts crisp soft shadow
      const snowBodyMesh = this.createTrackedMesh(
        snowBodyB,
        this.shaders.materials.snow,
        `${sp.id}_SnowBody`,
        false,
        true,
        true,
      );
      const coalBodyMesh = this.createTrackedMesh(
        coalBodyB,
        this.shaders.materials.coal,
        `${sp.id}_CoalButtons`,
        false,
        false,
        true,
      );
      if (snowBodyMesh) torsoGroup.add(snowBodyMesh);
      if (coalBodyMesh) torsoGroup.add(coalBodyMesh);

      // Knitted scarf collar + articulated wind-fluttering scarf tail
      const scarfMat =
        sp.style === 'mama'
          ? this.mats.scarfCreamGold
          : sp.style === 'caroler'
            ? this.mats.scarfEmerald
            : sp.style === 'tyrolean'
              ? this.mats.coatBurgundy
              : this.mats.scarfCrimson;
      scarfCollarB.add(
        this.geos.torusThick,
        0,
        neckY - 0.02,
        0,
        isBaby ? 0.25 : 0.24,
        isBaby ? 0.25 : 0.24,
        0.24,
        Math.PI * 0.5,
        0,
        0,
      );
      if (sp.style === 'mama') {
        // Cream-gold knitted shawl wrap across Mama's shoulders + pine brooch
        scarfCollarB.add(this.geos.taperCoat, 0, neckY - 0.14, 0, 0.38, 0.24, 0.38);
        const broochB = new SculptBucket();
        broochB.add(this.geos.sphere8, 0, neckY - 0.12, 0.34, 0.055, 0.055, 0.03);
        const broochMesh = this.createTrackedMesh(
          broochB,
          this.shaders.materials.firNeedles,
          `${sp.id}_PineBrooch`,
          false,
          false,
          true,
        );
        if (broochMesh) torsoGroup.add(broochMesh);
      }
      const scarfCollarMesh = this.createTrackedMesh(
        scarfCollarB,
        scarfMat,
        `${sp.id}_ScarfCollar`,
        false,
        false,
        true,
      );
      if (scarfCollarMesh) torsoGroup.add(scarfCollarMesh);

      const scarfTailPivot = new THREE.Group();
      scarfTailPivot.name = `${sp.id}_ScarfTail`;
      scarfTailPivot.position.set(0.18, neckY - 0.05, 0.18);
      torsoGroup.add(scarfTailPivot);
      {
        const tailB = new SculptBucket();
        tailB.add(this.geos.box, 0.02, -0.18, 0.02, 0.105, 0.36, 0.042, 0.12, 0.25, -0.18);
        const tailMesh = this.createTrackedMesh(tailB, scarfMat, `${sp.id}_ScarfTailMesh`, false, false, true);
        if (tailMesh) scarfTailPivot.add(tailMesh);
        if (sp.style === 'caroler' || sp.style === 'stationmaster') {
          const stripeB = new SculptBucket();
          stripeB.add(this.geos.box, 0.03, -0.27, 0.035, 0.108, 0.065, 0.048, 0.12, 0.25, -0.18);
          const stripeMesh = this.createTrackedMesh(
            stripeB,
            this.mats.scarfCreamGold,
            `${sp.id}_ScarfStripe`,
            false,
            false,
            true,
          );
          if (stripeMesh) scarfTailPivot.add(stripeMesh);
        }
      }

      // --- Articulated Branched Birch-Twig Arms (+ bespoke props!) ---
      const armL = new THREE.Group();
      armL.name = `${sp.id}_ArmL`;
      armL.position.set(armX, armY, 0.02);
      torsoGroup.add(armL);

      const armR = new THREE.Group();
      armR.name = `${sp.id}_ArmR`;
      armR.position.set(-armX, armY, 0.02);
      torsoGroup.add(armR);

      const armLen = isBaby ? 0.38 : 0.56;
      const buildTwigArm = (side: 1 | -1, target: THREE.Group): void => {
        const twigB = new SculptBucket();
        twigB.add(
          this.geos.cyl8,
          side * armLen * 0.45,
          0.06,
          0.02,
          0.017,
          armLen,
          0.017,
          0,
          0,
          -side * 1.32,
        );
        // Forked twig fingers
        twigB.add(
          this.geos.cyl8,
          side * (armLen * 0.88),
          0.17,
          0.03,
          0.01,
          0.16,
          0.01,
          0.12,
          0,
          -side * 0.72,
        );
        twigB.add(
          this.geos.cyl8,
          side * (armLen * 0.9),
          0.06,
          0.05,
          0.01,
          0.14,
          0.01,
          0.25,
          0,
          -side * 1.55,
        );
        const twigMesh = this.createTrackedMesh(
          twigB,
          this.shaders.materials.firBark,
          `${sp.id}_Twig${side > 0 ? 'L' : 'R'}`,
          false,
          false,
          true,
        );
        if (twigMesh) target.add(twigMesh);

        if (isBaby) {
          // Striped knitted mittens perched on Baby's twig hands
          const mitB = new SculptBucket();
          const cuffB = new SculptBucket();
          mitB.add(this.geos.sphere8, side * (armLen * 0.92), 0.11, 0.03, 0.068, 0.064, 0.058);
          cuffB.add(this.geos.torusThick, side * (armLen * 0.78), 0.09, 0.03, 0.048, 0.048, 0.045, 0, Math.PI * 0.5, 0);
          const m1 = this.createTrackedMesh(mitB, this.mats.scarfCrimson, `${sp.id}_Mitten`, false, false, true);
          const m2 = this.createTrackedMesh(cuffB, this.mats.scarfCreamGold, `${sp.id}_MittenCuff`, false, false, true);
          if (m1) target.add(m1);
          if (m2) target.add(m2);
        }
      };

      buildTwigArm(1, armL);
      buildTwigArm(-1, armR);

      // Bespoke Snowman Arm Props
      if (sp.style === 'papa' || sp.style === 'caroler') {
        // Tiny glowing brass lantern dangling from right twig arm (-X)
        const lanBrassB = new SculptBucket();
        const lanGlowB = new SculptBucket();
        const lx = -armLen * 0.88;
        const ly = -0.08;
        lanBrassB.add(this.geos.torusThin, lx, ly + 0.16, 0.03, 0.04, 0.04, 0.04);
        lanBrassB.add(this.geos.cone8, lx, ly + 0.10, 0.03, 0.082, 0.065, 0.082);
        lanBrassB.add(this.geos.cyl8, lx, ly - 0.06, 0.03, 0.072, 0.025, 0.072);
        lanGlowB.add(this.geos.cyl8, lx, ly + 0.015, 0.03, 0.052, 0.125, 0.052);
        const m1 = this.createTrackedMesh(lanBrassB, this.shaders.materials.brushedBrass, `${sp.id}_LanternFrame`, false, false, true);
        const m2 = this.createTrackedMesh(lanGlowB, this.shaders.materials.goldStar, `${sp.id}_LanternGlow`, false, false, false);
        if (m1) armR.add(m1);
        if (m2) armR.add(m2);
      } else if (sp.style === 'mama') {
        // Rustic wooden winter broom held in Mama's left twig arm (+X)
        const handleB = new SculptBucket();
        const strawB = new SculptBucket();
        const bx = armLen * 0.72;
        handleB.add(this.geos.cyl8, bx, 0.05, 0.08, 0.022, 1.48, 0.022, 0.06, 0, -0.14);
        strawB.add(this.geos.taperSkirt, bx + 0.08, -0.68, 0.04, 0.16, 0.36, 0.14, 0.06, 0, -0.14);
        const m1 = this.createTrackedMesh(handleB, this.shaders.materials.firBark, `${sp.id}_BroomHandle`, false, false, true);
        const m2 = this.createTrackedMesh(strawB, this.mats.coatCamel, `${sp.id}_BroomBristles`, false, false, true);
        if (m1) armL.add(m1);
        if (m2) armL.add(m2);
      } else if (sp.style === 'stationmaster') {
        // Red & white circular 1898 train departure paddle in right twig arm (-X)
        const handleB = new SculptBucket();
        const discRedB = new SculptBucket();
        const discWhiteB = new SculptBucket();
        const px = -armLen * 0.84;
        handleB.add(this.geos.cyl8, px, 0.24, 0.05, 0.016, 0.38, 0.016);
        discWhiteB.add(this.geos.cyl12, px, 0.50, 0.05, 0.155, 0.024, 0.155, Math.PI * 0.5, 0, 0);
        discRedB.add(this.geos.cyl12, px, 0.50, 0.05, 0.105, 0.03, 0.105, Math.PI * 0.5, 0, 0);
        const m1 = this.createTrackedMesh(handleB, this.shaders.materials.firBark, `${sp.id}_PaddleHandle`, false, false, true);
        const m2 = this.createTrackedMesh(discWhiteB, this.mats.paddleWhite, `${sp.id}_PaddleRim`, false, false, true);
        const m3 = this.createTrackedMesh(discRedB, this.mats.santaVelvet, `${sp.id}_PaddleCenter`, false, false, true);
        if (m1) armR.add(m1);
        if (m2) armR.add(m2);
        if (m3) armR.add(m3);
      } else if (sp.style === 'baker') {
        // Golden baked Bavarian pretzel ring on Baker Snowman's right twig arm (-X)
        const pretzelB = new SculptBucket();
        const px = -armLen * 0.86;
        pretzelB.add(this.geos.torusThick, px, 0.18, 0.06, 0.135, 0.12, 0.08);
        pretzelB.add(this.geos.capsule8, px - 0.03, 0.17, 0.075, 0.026, 0.14, 0.026, 0, 0, 0.58);
        pretzelB.add(this.geos.capsule8, px + 0.03, 0.17, 0.075, 0.026, 0.14, 0.026, 0, 0, -0.58);
        const m1 = this.createTrackedMesh(pretzelB, this.mats.pretzelGold, `${sp.id}_Pretzel`, false, false, true);
        if (m1) armR.add(m1);
      }

      // --- Articulated Head & Pivoted Hat Assembly ---
      const headPivot = new THREE.Group();
      headPivot.name = `${sp.id}_Head`;
      headPivot.position.set(0, neckY, 0);
      torsoGroup.add(headPivot);

      const hSnowB = new SculptBucket();
      const hCoalB = new SculptBucket();
      const hCarrotB = new SculptBucket();
      const hCheekB = new SculptBucket();

      hSnowB.add(this.geos.sphere12, 0, headR * 0.82, 0, headR, headR * 0.96, headR);

      // Shiny coal eyes + curved 5-pebble coal smile
      const faceY = headR * 0.82;
      hCoalB.add(this.geos.sphere6, -0.085, faceY + 0.055, headR * 0.86, 0.026, 0.026, 0.024);
      hCoalB.add(this.geos.sphere6, 0.085, faceY + 0.055, headR * 0.86, 0.026, 0.026, 0.024);
      for (let si = -2; si <= 2; si++) {
        const ang = si * 0.24;
        const smX = Math.sin(ang) * 0.115;
        const smY = faceY - 0.085 + si * si * 0.011;
        const smZ = Math.cos(ang) * headR * 0.90;
        hCoalB.add(this.geos.sphere6, smX, smY, smZ, 0.018, 0.018, 0.018);
      }

      // Bright orange carrot nose (oversized for Baby Snowman!)
      const noseLen = isBaby ? 0.25 : 0.21;
      const noseRad = isBaby ? 0.048 : 0.038;
      hCarrotB.add(
        this.geos.cone8,
        0,
        faceY - 0.005,
        headR + noseLen * 0.42,
        noseRad,
        noseLen,
        noseRad,
        Math.PI * 0.5,
        0,
        0,
      );

      // Cute rosy painted cheeks
      hCheekB.add(this.geos.sphere8, -0.125, faceY - 0.015, headR * 0.74, 0.036, 0.028, 0.022);
      hCheekB.add(this.geos.sphere8, 0.125, faceY - 0.015, headR * 0.74, 0.036, 0.028, 0.022);

      const hm1 = this.createTrackedMesh(hSnowB, this.shaders.materials.snow, `${sp.id}_HeadSnow`, false, false, true);
      const hm2 = this.createTrackedMesh(hCoalB, this.shaders.materials.coal, `${sp.id}_FaceCoal`, false, false, false);
      const hm3 = this.createTrackedMesh(hCarrotB, this.mats.carrotOrange, `${sp.id}_CarrotNose`, false, false, true);
      const hm4 = this.createTrackedMesh(hCheekB, this.mats.rosyCheek, `${sp.id}_RosyCheeks`, false, false, true);
      if (hm1) headPivot.add(hm1);
      if (hm2) headPivot.add(hm2);
      if (hm3) headPivot.add(hm3);
      if (hm4) headPivot.add(hm4);

      // Pivoted Hat Assembly (tips playfully forward/upward when cheered!)
      const hatBaseY = faceY + headR * 0.78;
      const hatPivot = new THREE.Group();
      hatPivot.name = `${sp.id}_HatPivot`;
      hatPivot.position.set(0, hatBaseY, 0);
      headPivot.add(hatPivot);

      let hatExtraHeight = 0.28;
      if (sp.style === 'papa') {
        // Classic black felt top hat with crimson ribbon & holly sprig
        const hatB = new SculptBucket();
        const ribB = new SculptBucket();
        const hollyB = new SculptBucket();
        hatB.add(this.geos.cyl12, 0, 0.02, 0, 0.31, 0.036, 0.31, -0.04, 0, 0.06);
        hatB.add(this.geos.cyl12, -0.01, 0.18, -0.01, 0.21, 0.32, 0.21, -0.04, 0, 0.06);
        ribB.add(this.geos.cyl12, -0.005, 0.065, -0.005, 0.218, 0.058, 0.218, -0.04, 0, 0.06);
        hollyB.add(this.geos.cone8, 0.16, 0.09, 0.15, 0.04, 0.11, 0.02, 0.4, 0.5, -0.4);
        hollyB.add(this.geos.cone8, 0.12, 0.11, 0.17, 0.04, 0.10, 0.02, 0.2, 0.2, 0.3);
        ribB.add(this.geos.sphere8, 0.145, 0.078, 0.175, 0.022, 0.022, 0.022);
        const m1 = this.createTrackedMesh(hatB, this.mats.darkLeather, `${sp.id}_TopHat`, false, false, true);
        const m2 = this.createTrackedMesh(ribB, this.mats.scarfCrimson, `${sp.id}_HatRibbon`, false, false, true);
        const m3 = this.createTrackedMesh(hollyB, this.shaders.materials.firNeedles, `${sp.id}_HatHolly`, false, false, true);
        if (m1) hatPivot.add(m1);
        if (m2) hatPivot.add(m2);
        if (m3) hatPivot.add(m3);
        hatExtraHeight = 0.36;
      } else if (sp.style === 'mama' || sp.style === 'caroler') {
        // Knitted sapphire (Mama) or emerald (Caroler) pom-pom beanie
        const beanieMat = sp.style === 'mama' ? this.mats.scarfSapphire : this.mats.scarfEmerald;
        const trimMat = sp.style === 'mama' ? this.mats.fauxFur : this.mats.scarfCreamGold;
        const capB = new SculptBucket();
        const pomB = new SculptBucket();
        capB.add(this.geos.hemi10, 0, -0.02, 0, 0.245, 0.24, 0.245);
        pomB.add(this.geos.torusThick, 0, -0.01, 0, 0.23, 0.23, 0.18, Math.PI * 0.5, 0, 0);
        pomB.add(this.geos.sphere8, 0.02, 0.24, -0.02, 0.075, 0.075, 0.075);
        const m1 = this.createTrackedMesh(capB, beanieMat, `${sp.id}_Beanie`, false, false, true);
        const m2 = this.createTrackedMesh(pomB, trimMat, `${sp.id}_BeanieTrim`, false, false, true);
        if (m1) hatPivot.add(m1);
        if (m2) hatPivot.add(m2);
        hatExtraHeight = 0.28;
      } else if (sp.style === 'baby') {
        // Bright crimson earmuffs with sculpted upper brass headband arch (cleanly above chin!)
        const bandB = new SculptBucket();
        const muffB = new SculptBucket();
        bandB.add(this.geos.capsule8, -0.21, -0.04, 0, 0.032, 0.14, 0.032, 0, 0, -0.45);
        bandB.add(this.geos.capsule8, 0.21, -0.04, 0, 0.032, 0.14, 0.032, 0, 0, 0.45);
        bandB.add(this.geos.capsule8, 0, 0.065, 0, 0.034, 0.22, 0.034, 0, 0, Math.PI * 0.5);
        muffB.add(this.geos.sphere8, -0.255, -0.15, 0, 0.078, 0.092, 0.088);
        muffB.add(this.geos.sphere8, 0.255, -0.15, 0, 0.078, 0.092, 0.088);
        const m1 = this.createTrackedMesh(bandB, this.shaders.materials.brushedBrass, `${sp.id}_EarmuffBand`, false, false, true);
        const m2 = this.createTrackedMesh(muffB, this.mats.scarfCrimson, `${sp.id}_Earmuffs`, false, false, true);
        if (m1) hatPivot.add(m1);
        if (m2) hatPivot.add(m2);
        hatExtraHeight = 0.18;
      } else if (sp.style === 'stationmaster') {
        // Navy 1898 railway conductor cap with black visor & brass badge
        const capB = new SculptBucket();
        const visorB = new SculptBucket();
        const badgeB = new SculptBucket();
        capB.add(this.geos.cyl12, 0, 0.07, 0, 0.245, 0.14, 0.245);
        capB.add(this.geos.cyl12, 0, 0.14, -0.01, 0.275, 0.075, 0.275, -0.06, 0, 0);
        visorB.add(this.geos.box, 0, 0.01, 0.22, 0.28, 0.025, 0.18, 0.22, 0, 0);
        badgeB.add(this.geos.sphere8, 0, 0.10, 0.255, 0.044, 0.036, 0.02);
        const m1 = this.createTrackedMesh(capB, this.mats.coatNavy, `${sp.id}_ConductorCap`, false, false, true);
        const m2 = this.createTrackedMesh(visorB, this.mats.darkLeather, `${sp.id}_CapVisor`, false, false, true);
        const m3 = this.createTrackedMesh(badgeB, this.shaders.materials.brushedBrass, `${sp.id}_CapBadge`, false, false, true);
        if (m1) hatPivot.add(m1);
        if (m2) hatPivot.add(m2);
        if (m3) hatPivot.add(m3);
        hatExtraHeight = 0.24;
      } else if (sp.style === 'baker') {
        // Tall white pleated chef toque
        const toqueB = new SculptBucket();
        toqueB.add(this.geos.cyl12, 0, 0.09, 0, 0.22, 0.18, 0.22);
        for (let pi = 0; pi < 5; pi++) {
          const ang = (pi / 5) * Math.PI * 2;
          toqueB.add(this.geos.sphere8, Math.cos(ang) * 0.11, 0.24, Math.sin(ang) * 0.11, 0.135, 0.13, 0.135);
        }
        toqueB.add(this.geos.sphere8, 0, 0.29, 0, 0.155, 0.125, 0.155);
        const m1 = this.createTrackedMesh(toqueB, this.mats.paddleWhite, `${sp.id}_ChefToque`, false, false, true);
        if (m1) hatPivot.add(m1);
        hatExtraHeight = 0.38;
      } else if (sp.style === 'tyrolean') {
        // Classic green Alpine felt Tyrolean hat with gold hatband & jaunty feather
        const hatB = new SculptBucket();
        const bandB = new SculptBucket();
        const featherB = new SculptBucket();
        hatB.add(this.geos.cyl12, 0, 0.015, 0, 0.33, 0.032, 0.29, -0.05, 0, -0.08);
        hatB.add(this.geos.taperSkirt, 0, 0.14, 0, 0.23, 0.24, 0.22, -0.05, 0, -0.08);
        bandB.add(this.geos.torusThin, 0, 0.048, 0, 0.225, 0.215, 0.18, Math.PI * 0.5 - 0.05, 0, -0.08);
        featherB.add(this.geos.cone8, 0.21, 0.22, -0.02, 0.032, 0.28, 0.014, -0.15, 0.2, -0.45);
        const m1 = this.createTrackedMesh(hatB, this.mats.coatForest, `${sp.id}_TyroleanHat`, false, false, true);
        const m2 = this.createTrackedMesh(bandB, this.mats.scarfCreamGold, `${sp.id}_HatBand`, false, false, true);
        const m3 = this.createTrackedMesh(featherB, this.mats.scarfCrimson, `${sp.id}_HatFeather`, false, false, true);
        if (m1) hatPivot.add(m1);
        if (m2) hatPivot.add(m2);
        if (m3) hatPivot.add(m3);
        hatExtraHeight = 0.32;
      }

      const totalHeight = (neckY + faceY + headR + hatExtraHeight) * sp.scale;

      const actor: SnowmanActor = {
        id: sp.id,
        name: sp.name,
        root,
        torsoGroup,
        headPivot,
        hatPivot,
        armL,
        armR,
        scarfTailPivot,
        position: new THREE.Vector3(sp.x, gy, sp.z),
        height: totalHeight,
        hatBaseY,
        baseYaw,
        phase: i * 1.13 + 0.4,
        cheerTimer: 0,
        isStationmaster: sp.style === 'stationmaster',
      };
      this.snowmen.push(actor);
      this.snowmenById.set(sp.id, actor);

      this.colliders.push({
        id: `UCX_${sp.id}`,
        kind: 'cylinder',
        center: new THREE.Vector3(sp.x, gy + totalHeight * 0.5, sp.z),
        radius: sp.colliderRadius,
        halfHeight: totalHeight * 0.52,
      });

      this.interactables.push({
        id: sp.id,
        kind: 'snowman',
        label: sp.name,
        prompt: `Press E to tip ${sp.name}'s hat & cheer`,
        position: new THREE.Vector3(sp.x, gy + (isBaby ? 0.72 : 1.05), sp.z),
        radius: 3.1,
        object: root,
      });
    }
  }

  // -------------------------------------------------------------------------
  // Articulated 1898 Victorian Character Builder (4-6 draw calls per person!)
  // -------------------------------------------------------------------------

  private createVictorianPerson(opts: VictorianPersonOptions): PersonRig {
    const scale = opts.scale ?? 1.0;
    const skinHex = opts.skinColor ?? 0xf0be9f;
    const bootHex = 0x221d1c;
    const trouserHex = opts.archetype === 'lady' ? opts.coatColor : 0x262930;
    const furHex = 0xf2f5fb;
    const cheekHex = 0xe38482;
    const eyeHex = 0x1c1818;
    const brassHex = 0xd6ae54;

    const root = new THREE.Group();
    root.name = opts.name;
    root.scale.setScalar(scale);

    const torsoPivot = new THREE.Group();
    torsoPivot.name = `${opts.name}_Torso`;
    root.add(torsoPivot);

    const torsoB = new SculptBucket();

    // Optional legs baked into torso for standing characters (saves 2 draw calls each!)
    let legL: THREE.Group | null = null;
    let legR: THREE.Group | null = null;

    if (opts.articulateLegs) {
      const buildLeg = (side: 1 | -1): THREE.Group => {
        const legPivot = new THREE.Group();
        legPivot.position.set(side * 0.105, 0.66, 0);
        const legB = new SculptBucket();
        legB.add(this.geos.cyl8, 0, -0.25, 0, 0.068, 0.44, 0.068, 0, 0, 0, trouserHex);
        legB.add(this.geos.cyl8, 0, -0.53, 0, 0.064, 0.24, 0.07, 0, 0, 0, bootHex);
        legB.add(this.geos.sphere8, 0, -0.61, 0.055, 0.064, 0.048, 0.092, 0, 0, 0, bootHex);
        const m = this.createTrackedMesh(
          legB,
          this.mats.victorianVertex,
          `${opts.name}_Leg${side > 0 ? 'L' : 'R'}`,
          true,
          false,
          true,
        );
        if (m) legPivot.add(m);
        root.add(legPivot);
        return legPivot;
      };
      legL = buildLeg(1);
      legR = buildLeg(-1);
    } else {
      for (const side of [-1, 1]) {
        torsoB.add(this.geos.cyl8, side * 0.105, 0.36, 0, 0.068, 0.46, 0.068, 0, 0, 0, trouserHex);
        torsoB.add(this.geos.cyl8, side * 0.105, 0.13, 0, 0.064, 0.24, 0.07, 0, 0, 0, bootHex);
        torsoB.add(this.geos.sphere8, side * 0.105, 0.05, 0.055, 0.064, 0.048, 0.092, 0, 0, 0, bootHex);
      }
    }

    // Tailored Victorian winter overcoat / bell-flared dress cloak
    if (opts.archetype === 'lady') {
      torsoB.add(this.geos.taperSkirt, 0, 0.56, 0, 0.34, 0.72, 0.32, 0, 0, 0, opts.coatColor);
      torsoB.add(this.geos.taperCoat, 0, 1.08, 0, 0.22, 0.42, 0.19, 0, 0, 0, opts.coatColor);
      // Graceful layered Victorian shoulder capelet
      torsoB.add(this.geos.taperCoat, 0, 1.24, 0, 0.28, 0.22, 0.24, 0, 0, 0, opts.coatColor);
      if (opts.furTrim) {
        torsoB.add(this.geos.torusThick, 0, 0.22, 0, 0.33, 0.31, 0.14, Math.PI * 0.5, 0, 0, furHex);
        torsoB.add(this.geos.torusThick, 0, 1.14, 0, 0.27, 0.23, 0.12, Math.PI * 0.5, 0, 0, furHex);
      }
    } else if (opts.archetype === 'child') {
      // Bundled puffy winter coat
      torsoB.add(this.geos.taperCoat, 0, 0.80, 0, 0.28, 0.72, 0.25, 0, 0, 0, opts.coatColor);
      torsoB.add(this.geos.sphere12, 0, 1.14, 0, 0.24, 0.22, 0.21, 0, 0, 0, opts.coatColor);
      if (opts.furTrim) {
        torsoB.add(this.geos.torusThick, 0, 0.46, 0, 0.27, 0.24, 0.14, Math.PI * 0.5, 0, 0, furHex);
      }
    } else {
      // Gentleman / Artisan / Conductor tailored Victorian winter greatcoat
      torsoB.add(this.geos.taperCoat, 0, 0.74, 0, 0.27, 0.78, 0.24, 0, 0, 0, opts.coatColor);
      torsoB.add(this.geos.sphere12, 0, 1.16, 0, 0.24, 0.22, 0.20, 0, 0, 0, opts.coatColor);
      torsoB.add(this.geos.taperCoat, 0, 1.28, 0, 0.27, 0.16, 0.22, 0, 0, 0, opts.coatColor); // double-breasted cape shoulder
      // Double-breasted brass buttons
      const btnHex = opts.archetype === 'conductor' ? brassHex : 0x3b3026;
      for (const by of [0.92, 1.06, 1.19]) {
        torsoB.add(this.geos.sphere6, -0.06, by, 0.205, 0.017, 0.017, 0.015, 0, 0, 0, btnHex);
        torsoB.add(this.geos.sphere6, 0.06, by, 0.205, 0.017, 0.017, 0.015, 0, 0, 0, btnHex);
      }
      if (opts.furTrim) {
        torsoB.add(this.geos.torusThick, 0, 1.33, 0.01, 0.19, 0.18, 0.16, Math.PI * 0.5, 0, 0, furHex);
      }
    }

    // Merchant apron for stall artisans
    if (opts.apronColor !== undefined) {
      torsoB.add(this.geos.box, 0, 0.76, 0.22, 0.34, 0.62, 0.04, 0, 0, 0, opts.apronColor);
      torsoB.add(this.geos.box, 0, 1.15, 0.21, 0.22, 0.22, 0.035, 0, 0, 0, opts.apronColor);
    }

    // Cozy knitted scarf collar + draped scarf end
    torsoB.add(this.geos.torusThick, 0, 1.34, 0.01, 0.165, 0.16, 0.17, Math.PI * 0.5, 0, 0, opts.scarfColor);
    torsoB.add(this.geos.box, 0.10, 1.14, 0.215, 0.088, 0.32, 0.038, 0.08, 0.16, -0.14, opts.scarfColor);

    const torsoMesh = this.createTrackedMesh(
      torsoB,
      this.mats.victorianVertex,
      `${opts.name}_TorsoMesh`,
      true,
      false,
      true,
    );
    if (torsoMesh) torsoPivot.add(torsoMesh);

    // --- Articulated Head Pivot ---
    const headPivot = new THREE.Group();
    headPivot.name = `${opts.name}_Head`;
    headPivot.position.set(0, 1.38, 0.01);
    torsoPivot.add(headPivot);

    const headB = new SculptBucket();
    // Rosy head, button nose, cold-air cheeks, dark eyes
    headB.add(this.geos.sphere12, 0, 0.14, 0, 0.138, 0.152, 0.136, 0, 0, 0, skinHex);
    headB.add(this.geos.sphere6, 0, 0.128, 0.134, 0.024, 0.022, 0.026, 0, 0, 0, skinHex);
    headB.add(this.geos.sphere6, -0.072, 0.112, 0.112, 0.032, 0.024, 0.018, 0, 0, 0, cheekHex);
    headB.add(this.geos.sphere6, 0.072, 0.112, 0.112, 0.032, 0.024, 0.018, 0, 0, 0, cheekHex);
    headB.add(this.geos.sphere6, -0.048, 0.162, 0.118, 0.015, 0.016, 0.014, 0, 0, 0, eyeHex);
    headB.add(this.geos.sphere6, 0.048, 0.162, 0.118, 0.015, 0.016, 0.014, 0, 0, 0, eyeHex);

    // Hair / Victorian chignon bun / side hair
    headB.add(this.geos.sphere8, 0, 0.155, -0.055, 0.142, 0.135, 0.115, 0, 0, 0, opts.hairColor);
    if (opts.archetype === 'lady') {
      headB.add(this.geos.sphere8, 0, 0.125, -0.155, 0.068, 0.064, 0.062, 0, 0, 0, opts.hairColor); // chignon bun
    }

    // Optional beard & spectacles (e.g. Toymaker, older gentleman)
    if (opts.beardColor !== undefined) {
      headB.add(this.geos.sphere8, 0, 0.055, 0.095, 0.092, 0.088, 0.075, 0, 0, 0, opts.beardColor);
      headB.add(this.geos.capsule8, -0.045, 0.102, 0.132, 0.024, 0.032, 0.022, 0, 0.15, 1.3, opts.beardColor);
      headB.add(this.geos.capsule8, 0.045, 0.102, 0.132, 0.024, 0.032, 0.022, 0, -0.15, -1.3, opts.beardColor);
    }
    if (opts.spectacles) {
      headB.add(this.geos.torusThin, -0.048, 0.162, 0.136, 0.026, 0.026, 0.026, 0, 0, 0, brassHex);
      headB.add(this.geos.torusThin, 0.048, 0.162, 0.136, 0.026, 0.026, 0.026, 0, 0, 0, brassHex);
    }

    // Bespoke 1898 Victorian Hat
    switch (opts.hatStyle) {
      case 'top-hat':
        headB.add(this.geos.cyl12, 0, 0.255, 0, 0.205, 0.024, 0.205, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.375, -0.005, 0.138, 0.23, 0.138, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.285, -0.002, 0.144, 0.042, 0.144, -0.04, 0, 0, opts.scarfColor);
        break;
      case 'bowler':
        headB.add(this.geos.cyl12, 0, 0.245, 0, 0.19, 0.022, 0.195, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.hemi10, 0, 0.24, 0, 0.148, 0.14, 0.152, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThin, 0, 0.258, 0, 0.146, 0.148, 0.10, Math.PI * 0.5, 0, 0, opts.scarfColor);
        break;
      case 'bonnet':
        headB.add(this.geos.hemi10, 0, 0.21, -0.02, 0.162, 0.148, 0.165, -0.18, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThick, 0, 0.22, 0.03, 0.158, 0.158, 0.13, 0.25, 0, 0, furHex);
        headB.add(this.geos.sphere8, 0.135, 0.24, 0.06, 0.038, 0.038, 0.025, 0, 0, 0, opts.scarfColor);
        break;
      case 'beanie':
        headB.add(this.geos.hemi10, 0, 0.215, -0.005, 0.148, 0.155, 0.148, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThick, 0, 0.225, 0, 0.142, 0.142, 0.14, Math.PI * 0.5, 0, 0, furHex);
        headB.add(this.geos.sphere8, 0, 0.385, -0.015, 0.052, 0.052, 0.052, 0, 0, 0, furHex);
        break;
      case 'tyrolean':
        headB.add(this.geos.cyl12, 0, 0.245, 0, 0.21, 0.022, 0.185, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.taperSkirt, 0, 0.33, 0, 0.145, 0.16, 0.14, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.cone8, 0.13, 0.37, -0.02, 0.02, 0.16, 0.01, -0.1, 0, -0.42, opts.scarfColor);
        break;
      case 'fur-cap':
        headB.add(this.geos.cyl12, 0, 0.265, 0, 0.155, 0.14, 0.155, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThick, 0, 0.23, 0, 0.15, 0.15, 0.15, Math.PI * 0.5, 0, 0, furHex);
        break;
      case 'conductor-cap':
        headB.add(this.geos.cyl12, 0, 0.265, 0, 0.148, 0.095, 0.148, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.315, -0.006, 0.166, 0.052, 0.166, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.box, 0, 0.228, 0.145, 0.175, 0.018, 0.11, 0.22, 0, 0, bootHex);
        headB.add(this.geos.sphere8, 0, 0.285, 0.158, 0.028, 0.024, 0.014, 0, 0, 0, brassHex);
        break;
      case 'chef-cap':
        headB.add(this.geos.cyl12, 0, 0.27, 0, 0.142, 0.12, 0.142, 0, 0, 0, furHex);
        headB.add(this.geos.sphere8, 0, 0.365, 0, 0.155, 0.105, 0.155, 0, 0, 0, furHex);
        break;
    }

    const headMesh = this.createTrackedMesh(
      headB,
      this.mats.victorianVertex,
      `${opts.name}_HeadMesh`,
      true,
      false,
      true,
    );
    if (headMesh) headPivot.add(headMesh);

    // --- Articulated Arms (+ held props!) ---
    const armL = new THREE.Group();
    armL.name = `${opts.name}_ArmL`;
    armL.position.set(0.24, 1.25, 0);
    torsoPivot.add(armL);

    const armR = new THREE.Group();
    armR.name = `${opts.name}_ArmR`;
    armR.position.set(-0.24, 1.25, 0);
    torsoPivot.add(armR);

    const armLB = new SculptBucket();
    const armRB = new SculptBucket();
    const mittenHex = opts.scarfColor;

    // Sleeves, fur cuffs & mittens
    armLB.add(this.geos.capsule8, 0.015, -0.21, 0, 0.105, 0.22, 0.105, 0, 0, 0, opts.coatColor);
    armLB.add(this.geos.torusThick, 0.015, -0.39, 0, 0.062, 0.062, 0.065, Math.PI * 0.5, 0, 0, opts.furTrim ? furHex : opts.coatColor);
    armLB.add(this.geos.sphere6, 0.015, -0.455, 0.01, 0.054, 0.062, 0.052, 0, 0, 0, mittenHex);

    armRB.add(this.geos.capsule8, -0.015, -0.21, 0, 0.105, 0.22, 0.105, 0, 0, 0, opts.coatColor);
    armRB.add(this.geos.torusThick, -0.015, -0.39, 0, 0.062, 0.062, 0.065, Math.PI * 0.5, 0, 0, opts.furTrim ? furHex : opts.coatColor);
    armRB.add(this.geos.sphere6, -0.015, -0.455, 0.01, 0.054, 0.062, 0.052, 0, 0, 0, mittenHex);

    let baseArmLX = 0;
    let baseArmLZ = 0.06;
    let baseArmRX = 0;
    let baseArmRZ = -0.06;

    // Attach prop cleanly to arm(s)
    if (opts.prop === 'mug') {
      baseArmRX = -0.82;
      baseArmRZ = 0.18;
      armRB.add(this.geos.cyl8, -0.015, -0.47, 0.075, 0.048, 0.10, 0.048, 0.82, 0, 0, 0xb62735);
      armRB.add(this.geos.torusThin, 0.032, -0.47, 0.075, 0.028, 0.028, 0.028, 0.82, 0, 0, 0xe8d5a8);
    } else if (opts.prop === 'songbook') {
      baseArmLX = -0.78;
      baseArmLZ = -0.22;
      baseArmRX = -0.78;
      baseArmRZ = 0.22;
      // Open leather-bound cream parchment carol songbook
      armRB.add(this.geos.box, 0.09, -0.46, 0.09, 0.16, 0.018, 0.22, 0.55, 0, 0.18, 0x3b2218);
      armRB.add(this.geos.box, 0.08, -0.445, 0.095, 0.145, 0.016, 0.20, 0.55, 0, 0.18, 0xf3e6c8);
      armRB.add(this.geos.box, 0.22, -0.46, 0.09, 0.16, 0.018, 0.22, 0.55, 0, -0.18, 0x3b2218);
      armRB.add(this.geos.box, 0.23, -0.445, 0.095, 0.145, 0.016, 0.20, 0.55, 0, -0.18, 0xf3e6c8);
    } else if (opts.prop === 'ladle') {
      baseArmRX = -0.72;
      baseArmRZ = 0.12;
      armRB.add(this.geos.cyl8, -0.015, -0.49, 0.18, 0.014, 0.44, 0.014, Math.PI * 0.48, 0, 0, brassHex);
      armRB.add(this.geos.hemi10, -0.015, -0.52, 0.39, 0.068, 0.055, 0.068, Math.PI, 0, 0, brassHex);
    } else if (opts.prop === 'pretzel') {
      baseArmRX = -0.76;
      baseArmRZ = 0.12;
      armRB.add(this.geos.cyl12, -0.015, -0.47, 0.14, 0.14, 0.02, 0.14, 0.76, 0, 0, 0x6b4528);
      armRB.add(this.geos.torusThick, -0.015, -0.44, 0.16, 0.075, 0.065, 0.045, 0.76, 0, 0, 0xc97f26);
    } else if (opts.prop === 'toy') {
      baseArmRX = -0.78;
      baseArmRZ = 0.14;
      // Miniature painted Erzgebirge nutcracker soldier in hand
      armRB.add(this.geos.cyl8, -0.015, -0.48, 0.11, 0.042, 0.16, 0.042, 0.78, 0, 0, 0xc22232);
      armRB.add(this.geos.sphere8, -0.015, -0.39, 0.18, 0.042, 0.042, 0.042, 0, 0, 0, skinHex);
      armRB.add(this.geos.cyl8, -0.015, -0.33, 0.22, 0.038, 0.08, 0.038, 0.78, 0, 0, 0x1d1b1b);
    } else if (opts.prop === 'bauble') {
      baseArmRX = -0.82;
      baseArmRZ = 0.15;
      const baubleMesh = new THREE.Mesh(this.geos.sphere8, this.shaders.materials.goldStar);
      baubleMesh.position.set(-0.015, -0.48, 0.11);
      baubleMesh.scale.setScalar(0.068);
      baubleMesh.castShadow = false;
      baubleMesh.receiveShadow = false;
      armR.add(baubleMesh);
    } else if (opts.prop === 'gift') {
      baseArmRX = -0.74;
      baseArmRZ = 0.16;
      const palette = this.shaders.materials.giftWrapPalette;
      const gMat = palette.length > 0 ? palette[(opts.giftIndex ?? 0) % palette.length] : this.mats.santaVelvet;
      const giftMesh = new THREE.Mesh(this.geos.box, gMat);
      giftMesh.position.set(0.02, -0.48, 0.12);
      giftMesh.scale.set(0.22, 0.18, 0.18);
      giftMesh.rotation.set(0.74, 0.15, 0, 'YXZ');
      giftMesh.castShadow = false;
      giftMesh.receiveShadow = true;
      armR.add(giftMesh);
      armRB.add(this.geos.box, 0.02, -0.48, 0.12, 0.23, 0.19, 0.026, 0.74, 0.15, 0, brassHex);
    } else if (opts.prop === 'lantern' || opts.prop === 'signal-lantern') {
      baseArmRX = -0.68;
      baseArmRZ = -0.05;
      // Glowing brass hurricane lantern dangling upright below mitten
      const lanternPivot = new THREE.Group();
      lanternPivot.position.set(-0.015, -0.48, 0.05);
      lanternPivot.rotation.x = 0.68; // keeps lantern hanging plumb vertically!
      armR.add(lanternPivot);

      const frameB = new SculptBucket();
      frameB.add(this.geos.torusThin, 0, -0.02, 0, 0.04, 0.04, 0.04);
      frameB.add(this.geos.cone8, 0, -0.08, 0, 0.08, 0.06, 0.08);
      frameB.add(this.geos.cyl8, 0, -0.23, 0, 0.072, 0.024, 0.072);
      const frameMesh = this.createTrackedMesh(
        frameB,
        this.shaders.materials.brushedBrass,
        `${opts.name}_LanternBrass`,
        false,
        false,
        true,
      );
      if (frameMesh) lanternPivot.add(frameMesh);

      const glowMesh = new THREE.Mesh(this.geos.cyl8, this.shaders.materials.goldStar);
      glowMesh.position.set(0, -0.155, 0);
      glowMesh.scale.set(0.052, 0.13, 0.052);
      glowMesh.castShadow = false;
      glowMesh.receiveShadow = false;
      lanternPivot.add(glowMesh);
    } else if (opts.prop === 'pole-lantern') {
      // Tall Victorian caroler brass pole lantern held upright in right hand!
      baseArmRX = -0.62;
      baseArmRZ = -0.06;
      const polePivot = new THREE.Group();
      polePivot.position.set(-0.02, -0.46, 0.06);
      polePivot.rotation.x = 0.62;
      armR.add(polePivot);

      const poleB = new SculptBucket();
      poleB.add(this.geos.cyl8, 0, 0.34, 0, 0.018, 1.95, 0.018);
      poleB.add(this.geos.cone8, 0, 1.44, 0, 0.125, 0.11, 0.125);
      poleB.add(this.geos.cyl8, 0, 1.20, 0, 0.10, 0.03, 0.10);
      const poleMesh = this.createTrackedMesh(
        poleB,
        this.shaders.materials.brushedBrass,
        `${opts.name}_PoleLanternBrass`,
        false,
        false,
        true,
      );
      if (poleMesh) polePivot.add(poleMesh);

      const glowMesh = new THREE.Mesh(this.geos.cyl8, this.shaders.materials.goldStar);
      glowMesh.position.set(0, 1.31, 0);
      glowMesh.scale.set(0.082, 0.19, 0.082);
      glowMesh.castShadow = false;
      glowMesh.receiveShadow = false;
      polePivot.add(glowMesh);
    }

    const armLMesh = this.createTrackedMesh(
      armLB,
      this.mats.victorianVertex,
      `${opts.name}_ArmLMesh`,
      true,
      false,
      true,
    );
    const armRMesh = this.createTrackedMesh(
      armRB,
      this.mats.victorianVertex,
      `${opts.name}_ArmRMesh`,
      true,
      false,
      true,
    );
    if (armLMesh) armL.add(armLMesh);
    if (armRMesh) armR.add(armRMesh);

    armL.rotation.set(baseArmLX, 0, baseArmLZ);
    armR.rotation.set(baseArmRX, 0, baseArmRZ);

    return {
      root,
      torsoPivot,
      headPivot,
      armL,
      armR,
      legL,
      legR,
      mouthLocalY: 1.48 * scale,
      mouthLocalZ: 0.17 * scale,
      scale,
      prop: opts.prop,
      baseArmLX,
      baseArmLZ,
      baseArmRX,
      baseArmRZ,
    };
  }

  // -------------------------------------------------------------------------
  // 4A. 6 Animated Stall Shopkeepers
  // -------------------------------------------------------------------------

  private buildSixShopkeepers(): void {
    const specs: Array<{
      role: ShopkeeperActor['role'];
      x: number;
      z: number;
      yaw: number;
      person: VictorianPersonOptions;
    }> = [
      {
        role: 'gluhwein',
        x: -11.8,
        z: -5.7,
        yaw: Math.atan2(11.5, 5.5),
        person: {
          name: 'Shopkeeper_Stall1_Gluhwein',
          archetype: 'artisan',
          coatColor: 0x6e1c2b,
          scarfColor: 0xecd59e,
          hatStyle: 'fur-cap',
          hatColor: 0x4b2e1b,
          hairColor: 0x4a2f1d,
          apronColor: 0xe9dfc8,
          furTrim: true,
          articulateLegs: false,
          prop: 'ladle',
        },
      },
      {
        role: 'ornaments',
        x: -7.7,
        z: -12.9,
        yaw: Math.atan2(7.5, 12.5),
        person: {
          name: 'Shopkeeper_Stall2_Glasblaserei',
          archetype: 'lady',
          coatColor: 0x51244a,
          scarfColor: 0xecd59e,
          hatStyle: 'bonnet',
          hatColor: 0x3b1838,
          hairColor: 0x6b3a22,
          furTrim: true,
          articulateLegs: false,
          prop: 'bauble',
        },
      },
      {
        role: 'toys',
        x: 7.7,
        z: -12.9,
        yaw: Math.atan2(-7.5, 12.5),
        person: {
          name: 'Shopkeeper_Stall3_Toymaker',
          archetype: 'artisan',
          coatColor: 0x1e4a35,
          scarfColor: 0xc42536,
          hatStyle: 'tyrolean',
          hatColor: 0x193c2a,
          hairColor: 0xd0d4dc,
          beardColor: 0xd6dae2,
          apronColor: 0x9b6d3b,
          spectacles: true,
          articulateLegs: false,
          prop: 'toy',
        },
      },
      {
        role: 'bakery',
        x: 11.8,
        z: -5.7,
        yaw: Math.atan2(-11.5, 5.5),
        person: {
          name: 'Shopkeeper_Stall4_Baker',
          archetype: 'artisan',
          coatColor: 0xa0703e,
          scarfColor: 0xc42536,
          hatStyle: 'chef-cap',
          hatColor: 0xf4f6fa,
          hairColor: 0x4e301d,
          apronColor: 0xf3f1ea,
          articulateLegs: false,
          prop: 'pretzel',
        },
      },
      {
        role: 'lanterns',
        x: -11.3,
        z: 7.2,
        yaw: Math.atan2(11.0, -7.0),
        person: {
          name: 'Shopkeeper_Stall5_Lanterns',
          archetype: 'lady',
          coatColor: 0x1c2d4a,
          scarfColor: 0xecd59e,
          hatStyle: 'bonnet',
          hatColor: 0x1a2740,
          hairColor: 0xc99c58,
          furTrim: true,
          articulateLegs: false,
          prop: 'lantern',
        },
      },
      {
        role: 'station',
        x: 12.5,
        z: 13.8,
        yaw: 0, // facing +Z toward Winterbahn platform & rails
        person: {
          name: 'Shopkeeper_Stall6_TicketMaster',
          archetype: 'conductor',
          coatColor: 0x1b2b49,
          scarfColor: 0xc42536,
          hatStyle: 'conductor-cap',
          hatColor: 0x17243e,
          hairColor: 0x3b281c,
          beardColor: 0x5c4636,
          articulateLegs: false,
          prop: 'signal-lantern',
        },
      },
    ];

    for (let i = 0; i < specs.length; i++) {
      const sp = specs[i];
      // Stand cleanly on the interior chalet timber deck (~0.14m above plaza base)
      const gy = this.world.groundSampler(sp.x, sp.z).height + 0.14;
      const rig = this.createVictorianPerson(sp.person);
      rig.root.position.set(sp.x, gy, sp.z);
      rig.root.rotation.y = sp.yaw;
      this.group.add(rig.root);

      this.shopkeepers.push({
        rig,
        position: new THREE.Vector3(sp.x, gy, sp.z),
        baseYaw: sp.yaw,
        phase: i * 1.17 + 0.3,
        headYaw: 0,
        breathTimer: 1.5 + i * 0.45,
        role: sp.role,
      });
    }
  }

  // -------------------------------------------------------------------------
  // 4B. 4 Festive Victorian Carolers at (2.9, groundY, 4.4)
  // -------------------------------------------------------------------------

  private buildFourCarolers(): void {
    const cx = 2.9;
    const cz = 4.4;
    const cy = this.world.groundSampler(cx, cz).height;
    this.carolerCenter.set(cx, cy, cz);

    const group = new THREE.Group();
    group.name = 'Interact_Carolers';
    this.group.add(group);

    // Semicircle facing West-Southwest toward arriving guests (-1.2, 7.6)
    const centerYaw = Math.atan2(-1.2 - cx, 7.6 - cz);
    const carolerSpecs: Array<{
      arcOffset: number;
      person: VictorianPersonOptions;
    }> = [
      {
        arcOffset: -0.92,
        person: {
          name: 'Caroler_1_Tenor',
          archetype: 'gentleman',
          coatColor: 0x2b2e36,
          scarfColor: 0xc42536,
          hatStyle: 'top-hat',
          hatColor: 0x1a181a,
          hairColor: 0x3b2618,
          furTrim: true,
          articulateLegs: false,
          prop: 'songbook',
        },
      },
      {
        arcOffset: -0.32,
        person: {
          name: 'Caroler_2_Soprano',
          archetype: 'lady',
          coatColor: 0x6e1c2b,
          scarfColor: 0xecd59e,
          hatStyle: 'bonnet',
          hatColor: 0x5c1423,
          hairColor: 0xc99c58,
          furTrim: true,
          articulateLegs: false,
          prop: 'songbook',
        },
      },
      {
        arcOffset: 0.32,
        person: {
          name: 'Caroler_3_Alto',
          archetype: 'lady',
          coatColor: 0x1e4a35,
          scarfColor: 0xc42536,
          hatStyle: 'bonnet',
          hatColor: 0x265ca3,
          hairColor: 0x4b2b18,
          furTrim: true,
          articulateLegs: false,
          prop: 'songbook',
        },
      },
      {
        arcOffset: 0.92,
        person: {
          name: 'Caroler_4_LanternHolder',
          archetype: 'gentleman',
          coatColor: 0xa0703e,
          scarfColor: 0x1f6e48,
          hatStyle: 'bowler',
          hatColor: 0x2b221e,
          hairColor: 0x5b3720,
          scale: 0.92,
          articulateLegs: false,
          prop: 'pole-lantern',
        },
      },
    ];

    const arcRadius = 0.72;
    for (let i = 0; i < carolerSpecs.length; i++) {
      const sp = carolerSpecs[i];
      const ang = centerYaw + Math.PI + sp.arcOffset; // semicircle curving behind center facing outward
      const px = cx + Math.sin(ang) * arcRadius;
      const pz = cz + Math.cos(ang) * arcRadius;
      const py = this.world.groundSampler(px, pz).height;
      const yaw = centerYaw - sp.arcOffset * 0.42;

      const rig = this.createVictorianPerson(sp.person);
      rig.root.position.set(px, py, pz);
      rig.root.rotation.y = yaw;
      group.add(rig.root);

      this.carolers.push({
        rig,
        position: new THREE.Vector3(px, py, pz),
        baseYaw: yaw,
        phase: i * 0.52,
        breathTimer: 0.6 + i * 0.65,
        isLanternHolder: sp.person.prop === 'pole-lantern',
      });
    }

    this.colliders.push({
      id: 'UCX_VictorianCarolers',
      kind: 'cylinder',
      center: new THREE.Vector3(cx, cy + 0.9, cz),
      radius: 1.05,
      halfHeight: 1.0,
    });

    this.interactables.push({
      id: 'Interact_Carolers',
      kind: 'carolers',
      label: 'Victorian Carolers',
      prompt: 'Press E to applaud the Victorian Carolers',
      position: new THREE.Vector3(cx, cy + 1.15, cz),
      radius: 3.6,
      object: group,
    });
  }

  // -------------------------------------------------------------------------
  // 4C. 2 Waiting Winterbahn Platform Passengers at (9.2, 0.34, 16.0) & (15.2, 0.34, 16.0)
  // -------------------------------------------------------------------------

  private buildTwoPlatformPassengers(): void {
    const specs: Array<{
      x: number;
      z: number;
      baseYaw: number;
      chatYaw: number;
      person: VictorianPersonOptions;
    }> = [
      {
        x: 9.2,
        z: 16.0,
        baseYaw: 0.14, // facing +Z rails, angled slightly east
        chatYaw: 0.38,
        person: {
          name: 'Platform_Passenger_West',
          archetype: 'lady',
          coatColor: 0x51244a,
          scarfColor: 0xecd59e,
          hatStyle: 'bonnet',
          hatColor: 0x6e1c2b,
          hairColor: 0x4b2b18,
          furTrim: true,
          articulateLegs: false,
          prop: 'gift',
          giftIndex: 2,
        },
      },
      {
        x: 15.2,
        z: 16.0,
        baseYaw: -0.14, // facing +Z rails, angled slightly west
        chatYaw: -0.38,
        person: {
          name: 'Platform_Passenger_East',
          archetype: 'gentleman',
          coatColor: 0x1e4a35,
          scarfColor: 0xc42536,
          hatStyle: 'top-hat',
          hatColor: 0x1c1b1d,
          hairColor: 0xc2c8d2,
          beardColor: 0xc2c8d2,
          furTrim: true,
          articulateLegs: false,
          prop: 'lantern',
        },
      },
    ];

    for (let i = 0; i < specs.length; i++) {
      const sp = specs[i];
      const py = this.world.groundSampler(sp.x, sp.z).height;
      const rig = this.createVictorianPerson(sp.person);
      rig.root.position.set(sp.x, py, sp.z);
      rig.root.rotation.y = sp.baseYaw;
      this.group.add(rig.root);

      this.passengers.push({
        rig,
        position: new THREE.Vector3(sp.x, py, sp.z),
        baseYaw: sp.baseYaw,
        chatTargetYaw: sp.chatYaw,
        phase: i * 1.9 + 0.5,
        breathTimer: 1.2 + i * 0.9,
      });
    }
  }

  // -------------------------------------------------------------------------
  // 4D. 1 Animated Steam Locomotive Engineer inside trainSockets.locomotive
  // -------------------------------------------------------------------------

  private buildLocomotiveEngineer(): void {
    // Positioned at local (0.28, 1.02, -0.92) inside open cab:
    // scale 0.80 -> top of cap sits at ~2.40m (cleanly below 2.48m cab roof arch,
    // head & waving left arm prominently visible in the plaza-facing +X cab window!)
    this.engineerRig = this.createVictorianPerson({
      name: 'Winterbahn_LocomotiveEngineer',
      archetype: 'conductor',
      coatColor: 0x1c2b48,
      scarfColor: 0xc42536,
      hatStyle: 'conductor-cap',
      hatColor: 0x16223a,
      hairColor: 0x452d1d,
      beardColor: 0x452d1d,
      scale: 0.80,
      articulateLegs: false,
      prop: 'none',
    });

    this.engineerBaseY = 1.02;
    this.engineerRig.root.position.set(0.28, this.engineerBaseY, -0.92);
    this.engineerRig.root.rotation.y = 0.24; // facing forward +Z & glancing toward plaza side (+X)
    this.world.trainSockets.locomotive.add(this.engineerRig.root);
  }

  // -------------------------------------------------------------------------
  // 4E. 3 Collision-Safe Promenade Loops & 14 Strolling Market Visitors
  // -------------------------------------------------------------------------

  private buildPromenadeLoops(): void {
    const gs = this.world.groundSampler;
    const pits = this.world.firePitPositions;

    // Loop 0: Inner Hero Christmas Tree Promenade (r ≈ 4.7–6.7m, clear of fence, switchbox, Santa, Carolers & fire baskets)
    this.loops.push(
      buildPreSampledLoop(
        [
          [0.0, 5.6],
          [-2.2, 4.8],
          [-4.5, 2.4],
          [-4.6, -1.2],
          [-3.3, -4.1],
          [0.0, -5.0],
          [3.3, -4.1],
          [4.6, -1.2],
          [4.7, 2.2],
          [4.8, 5.6],
          [2.0, 6.6],
        ],
        gs,
        [
          { x: 0.0, z: 5.6, lookX: 0, lookZ: 0, activity: 'admire-tree' },
          { x: -4.6, z: -1.2, lookX: 0, lookZ: 0, activity: 'admire-tree' },
          { x: 0.0, z: -5.0, lookX: 0, lookZ: 0, activity: 'admire-tree' },
          { x: 4.6, z: -1.2, lookX: 0, lookZ: 0, activity: 'admire-tree' },
        ],
        pits,
      ),
    );

    // Loop 1: Grand Market Stall Promenade (visits all 5 main plaza stalls & passes Santa + South Plaza corridor)
    this.loops.push(
      buildPreSampledLoop(
        [
          [0.0, 8.4],
          [-2.2, 7.4],
          [-6.8, 3.6],
          [-8.0, -1.2],
          [-8.2, -4.6],
          [-6.4, -8.8],
          [-2.4, -9.4],
          [2.4, -9.4],
          [6.4, -8.8],
          [7.8, -4.8],
          [7.8, 0.6],
          [7.4, 5.2],
          [2.2, 8.6],
        ],
        gs,
        [
          { x: -8.2, z: -4.6, lookX: -11.5, lookZ: -5.5, activity: 'browse' }, // Stall 1 Glühwein
          { x: -6.4, z: -8.8, lookX: -7.5, lookZ: -12.5, activity: 'browse' }, // Stall 2 Glasbläserei
          { x: 6.4, z: -8.8, lookX: 7.5, lookZ: -12.5, activity: 'browse' }, // Stall 3 Holzspielzeug
          { x: 7.8, z: -4.8, lookX: 11.5, lookZ: -5.5, activity: 'browse' }, // Stall 4 Bakery
          { x: -6.8, z: 3.6, lookX: -11.0, lookZ: 7.0, activity: 'browse' }, // Stall 5 Lanterns
          { x: -2.2, z: 7.4, lookX: -4.2, lookZ: 7.6, activity: 'browse' }, // Admiring Santa Claus
        ],
        pits,
      ),
    );

    // Loop 2: East Plaza & Winterbahn Scenic Loop (connects South Entrance, Station vista, Bakery & North Plaza)
    this.loops.push(
      buildPreSampledLoop(
        [
          [1.6, 10.6],
          [3.6, 12.2],
          [7.2, 11.4],
          [8.8, 8.4],
          [8.6, 3.4],
          [7.6, -1.6],
          [4.6, -4.6],
          [0.0, -6.2],
          [-4.8, -3.6],
          [-4.8, 2.8],
          [-1.6, 7.6],
          [0.8, 9.6],
        ],
        gs,
        [
          { x: 7.2, z: 11.4, lookX: 12.5, lookZ: 16.0, activity: 'browse' }, // Watching Winterbahn Station
          { x: 7.6, z: -1.6, lookX: 11.5, lookZ: -5.5, activity: 'browse' }, // Stall 4 & Baker Snowman
          { x: 0.0, z: -6.2, lookX: 0, lookZ: 0, activity: 'admire-tree' },
          { x: -1.6, z: 7.6, lookX: -4.2, lookZ: 7.6, activity: 'browse' }, // Greeting Santa
        ],
        pits,
      ),
    );
  }

  private buildFourteenVisitors(): void {
    // Exact 14 Strolling Market Visitors:
    // - 2 cozy couples strolling side-by-side (indices 0+1, 5+6) = 4
    // - 3 excited children (indices 2, 7, 10) = 3
    // - 7 solo winter shoppers carrying lanterns, steaming mugs, or wrapped presents = 7
    const specs: Array<{
      loopIndex: number;
      s: number;
      direction: 1 | -1;
      walkSpeed: number;
      lateralOffset: number;
      partnerIndex: number;
      isChild: boolean;
      person: VictorianPersonOptions;
    }> = [
      // --- Loop 0: Inner Hero Tree Promenade (5 visitors) ---
      // 0 & 1: Cozy Couple A
      {
        loopIndex: 0,
        s: 0.08,
        direction: 1,
        walkSpeed: 0.96,
        lateralOffset: 0.42,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_01_CoupleA_Gent',
          archetype: 'gentleman',
          coatColor: 0x2b2e35,
          scarfColor: 0xc42536,
          hatStyle: 'top-hat',
          hatColor: 0x19181b,
          hairColor: 0x452b1b,
          furTrim: true,
          articulateLegs: true,
          prop: 'lantern',
        },
      },
      {
        loopIndex: 0,
        s: 0.08,
        direction: 1,
        walkSpeed: 0.96,
        lateralOffset: -0.42,
        partnerIndex: 0,
        isChild: false,
        person: {
          name: 'Visitor_02_CoupleA_Lady',
          archetype: 'lady',
          coatColor: 0x6e1c2b,
          scarfColor: 0xecd59e,
          hatStyle: 'bonnet',
          hatColor: 0x5c1524,
          hairColor: 0xc99c58,
          furTrim: true,
          articulateLegs: true,
          prop: 'mug',
        },
      },
      // 2: Excited Child 1
      {
        loopIndex: 0,
        s: 0.36,
        direction: -1,
        walkSpeed: 1.32,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: true,
        person: {
          name: 'Visitor_03_Child1',
          archetype: 'child',
          coatColor: 0x1f6e48,
          scarfColor: 0xecd59e,
          hatStyle: 'beanie',
          hatColor: 0xc42536,
          hairColor: 0xc99c58,
          furTrim: true,
          scale: 0.68,
          articulateLegs: true,
          prop: 'none',
        },
      },
      // 3: Solo Shopper 1
      {
        loopIndex: 0,
        s: 0.62,
        direction: -1,
        walkSpeed: 1.08,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_04_Solo1',
          archetype: 'gentleman',
          coatColor: 0xa0703e,
          scarfColor: 0x1f6e48,
          hatStyle: 'tyrolean',
          hatColor: 0x1e4a35,
          hairColor: 0x5c3922,
          articulateLegs: true,
          prop: 'gift',
          giftIndex: 0,
        },
      },
      // 4: Solo Shopper 2
      {
        loopIndex: 0,
        s: 0.84,
        direction: 1,
        walkSpeed: 1.02,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_05_Solo2',
          archetype: 'lady',
          coatColor: 0x51244a,
          scarfColor: 0xecd59e,
          hatStyle: 'bonnet',
          hatColor: 0x3b1838,
          hairColor: 0x3b2416,
          furTrim: true,
          articulateLegs: true,
          prop: 'lantern',
        },
      },

      // --- Loop 1: Grand Market Stall Promenade (5 visitors) ---
      // 5 & 6: Cozy Couple B
      {
        loopIndex: 1,
        s: 0.14,
        direction: -1,
        walkSpeed: 0.94,
        lateralOffset: 0.42,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_06_CoupleB_Gent',
          archetype: 'gentleman',
          coatColor: 0x1e4a35,
          scarfColor: 0xecd59e,
          hatStyle: 'bowler',
          hatColor: 0x241e1b,
          hairColor: 0x4b2f1c,
          beardColor: 0x4b2f1c,
          articulateLegs: true,
          prop: 'gift',
          giftIndex: 1,
        },
      },
      {
        loopIndex: 1,
        s: 0.14,
        direction: -1,
        walkSpeed: 0.94,
        lateralOffset: -0.42,
        partnerIndex: 5,
        isChild: false,
        person: {
          name: 'Visitor_07_CoupleB_Lady',
          archetype: 'lady',
          coatColor: 0x1c2d4a,
          scarfColor: 0xc42536,
          hatStyle: 'fur-cap',
          hatColor: 0x2a2422,
          hairColor: 0x7a3a1e,
          furTrim: true,
          articulateLegs: true,
          prop: 'lantern',
        },
      },
      // 7: Excited Child 2
      {
        loopIndex: 1,
        s: 0.42,
        direction: 1,
        walkSpeed: 1.36,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: true,
        person: {
          name: 'Visitor_08_Child2',
          archetype: 'child',
          coatColor: 0x265ca3,
          scarfColor: 0xc42536,
          hatStyle: 'beanie',
          hatColor: 0xecd59e,
          hairColor: 0x4a2c18,
          furTrim: true,
          scale: 0.70,
          articulateLegs: true,
          prop: 'gift',
          giftIndex: 3,
        },
      },
      // 8: Solo Shopper 3
      {
        loopIndex: 1,
        s: 0.66,
        direction: 1,
        walkSpeed: 1.04,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_09_Solo3',
          archetype: 'gentleman',
          coatColor: 0x593622,
          scarfColor: 0xecd59e,
          hatStyle: 'fur-cap',
          hatColor: 0x3b2618,
          hairColor: 0xc6cbd4,
          beardColor: 0xc6cbd4,
          articulateLegs: true,
          prop: 'mug',
        },
      },
      // 9: Solo Shopper 4
      {
        loopIndex: 1,
        s: 0.88,
        direction: -1,
        walkSpeed: 1.06,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_10_Solo4',
          archetype: 'lady',
          coatColor: 0x6e1c2b,
          scarfColor: 0x1f6e48,
          hatStyle: 'bonnet',
          hatColor: 0x2c2020,
          hairColor: 0x3b2618,
          furTrim: true,
          articulateLegs: true,
          prop: 'gift',
          giftIndex: 2,
        },
      },

      // --- Loop 2: East Plaza & Winterbahn Scenic Loop (4 visitors) ---
      // 10: Excited Child 3
      {
        loopIndex: 2,
        s: 0.16,
        direction: 1,
        walkSpeed: 1.38,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: true,
        person: {
          name: 'Visitor_11_Child3',
          archetype: 'child',
          coatColor: 0xa2243a,
          scarfColor: 0xecd59e,
          hatStyle: 'beanie',
          hatColor: 0x1f6e48,
          hairColor: 0x6b3a1e,
          furTrim: true,
          scale: 0.66,
          articulateLegs: true,
          prop: 'none',
        },
      },
      // 11: Solo Shopper 5
      {
        loopIndex: 2,
        s: 0.40,
        direction: -1,
        walkSpeed: 1.05,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_12_Solo5',
          archetype: 'gentleman',
          coatColor: 0x1c2d4a,
          scarfColor: 0xecd59e,
          hatStyle: 'top-hat',
          hatColor: 0x191a1d,
          hairColor: 0x3d281a,
          furTrim: true,
          articulateLegs: true,
          prop: 'lantern',
        },
      },
      // 12: Solo Shopper 6
      {
        loopIndex: 2,
        s: 0.64,
        direction: 1,
        walkSpeed: 0.98,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_13_Solo6',
          archetype: 'lady',
          coatColor: 0x244854,
          scarfColor: 0xc42536,
          hatStyle: 'bonnet',
          hatColor: 0x1c353e,
          hairColor: 0xc89a56,
          furTrim: true,
          articulateLegs: true,
          prop: 'gift',
          giftIndex: 0,
        },
      },
      // 13: Solo Shopper 7
      {
        loopIndex: 2,
        s: 0.88,
        direction: -1,
        walkSpeed: 1.10,
        lateralOffset: 0,
        partnerIndex: -1,
        isChild: false,
        person: {
          name: 'Visitor_14_Solo7',
          archetype: 'gentleman',
          coatColor: 0xa0703e,
          scarfColor: 0x1f6e48,
          hatStyle: 'bowler',
          hatColor: 0x2b221e,
          hairColor: 0x4b2f1c,
          articulateLegs: true,
          prop: 'mug',
        },
      },
    ];

    for (let i = 0; i < specs.length; i++) {
      const sp = specs[i];
      const rig = this.createVictorianPerson(sp.person);
      this.group.add(rig.root);

      const loop = this.loops[sp.loopIndex];
      const idx = Math.floor(sp.s * SPLINE_SAMPLES) % SPLINE_SAMPLES;
      const base = idx * 5;
      const tx = loop.table[base + 2] * sp.direction;
      const tz = loop.table[base + 3] * sp.direction;
      const rightX = tz;
      const rightZ = -tx;
      const wx = loop.table[base] + rightX * sp.lateralOffset;
      const wz = loop.table[base + 1] + rightZ * sp.lateralOffset;
      const wy = this.sampleCachedGroundY(wx, wz);
      const yaw = Math.atan2(tx, tz);

      rig.root.position.set(wx, wy, wz);
      rig.root.rotation.y = yaw;

      this.visitors.push({
        index: i,
        rig,
        loopIndex: sp.loopIndex,
        s: sp.s,
        direction: sp.direction,
        walkSpeed: sp.walkSpeed,
        lateralOffset: sp.lateralOffset,
        partnerIndex: sp.partnerIndex,
        isChild: sp.isChild,
        phase: i * 0.93 + 0.25,
        stridePhase: i * 1.4,
        pauseTimer: 0,
        pauseCooldown: 2.5 + (i % 4) * 1.6,
        pauseActivity: 'browse',
        pauseLookX: 0,
        pauseLookZ: 0,
        avoidOffset: 0,
        currentYaw: yaw,
        headYaw: 0,
        headPitch: 0,
        worldX: wx,
        worldY: wy,
        worldZ: wz,
        breathTimer: 1.0 + (i % 5) * 0.65,
        accumDt: 0,
      });
    }
  }

  // -------------------------------------------------------------------------
  // 5. Single-Draw-Call Cold-Air Breath Wisps & Holiday Magic Sparkles (TSL)
  // -------------------------------------------------------------------------

  private buildParticleSystem(): {
    geo: THREE.PlaneGeometry;
    mat: THREE.MeshBasicNodeMaterial;
    mesh: THREE.InstancedMesh;
  } {
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      this.particlePool.push({
        active: false,
        kind: 0,
        age: 0,
        maxAge: 1,
        x: 0,
        y: -50,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        startSize: 0.06,
        endSize: 0.2,
        rotation: 0,
        rotSpeed: 0,
        r: 0.9,
        g: 0.94,
        b: 1.0,
        baseAlpha: 0.24,
        boost: 1.0,
        gravity: 0,
        drag: 1.0,
      });
      this.particlePosArray[i * 3 + 1] = -50;
    }

    const geo = new THREE.PlaneGeometry(1, 1);
    geo.setAttribute('aPartPos', this.particlePosAttr);
    geo.setAttribute('aPartColA', this.particleColorAlphaAttr);
    geo.setAttribute('aPartMeta', this.particleMetaAttr);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'LivingMarketBreathAndSparklesTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.NormalBlending;
    mat.fog = true;
    mat.side = THREE.FrontSide;
    mat.lights = false;

    const aPartPos = attribute('aPartPos', 'vec3');
    const aPartColA = attribute('aPartColA', 'vec4');
    // x = size, y = kind (0 = breath, 0.5 = snow poof, 1.0 = holiday star), z = HDR boost, w = rotation rad
    const aPartMeta = attribute('aPartMeta', 'vec4');

    // Vertex-stage billboard rotation & camera-aligned expansion
    const cRot = cos(aPartMeta.w);
    const sRot = sin(aPartMeta.w);
    const rx = positionLocal.x.mul(cRot).sub(positionLocal.y.mul(sRot));
    const ry = positionLocal.x.mul(sRot).add(positionLocal.y.mul(cRot));

    const billboardOffset = this.uCamRight
      .mul(rx)
      .add(this.uCamUp.mul(ry))
      .mul(aPartMeta.x);

    mat.positionNode = aPartPos.add(billboardOffset);

    const vColor = varying(aPartColA.rgb.mul(aPartMeta.z), 'vLivePartColor');
    const vAlpha = varying(aPartColA.w, 'vLivePartAlpha');
    const vKind = varying(aPartMeta.y, 'vLivePartKind');

    // ULTRA-FAST FRAGMENT STAGE: squared radial falloff + 4-point diamond star
    // Strictly ZERO pow, ZERO trig, ZERO sqrt/length in fragment stage!
    const p = uv().sub(0.5).mul(2.0);
    const r2 = dot(p, p);
    const disc = max(float(0.0), float(1.0).sub(r2));
    const softPuff = disc.mul(disc);

    const ax = abs(p.x);
    const ay = abs(p.y);
    const spikeX = max(float(0.0), float(1.0).sub(ay.mul(5.2))).mul(
      max(float(0.0), float(1.0).sub(ax)),
    );
    const spikeY = max(float(0.0), float(1.0).sub(ax.mul(5.2))).mul(
      max(float(0.0), float(1.0).sub(ay)),
    );
    const core = softPuff.mul(softPuff);
    const starMask = clamp(
      core.mul(1.15).add(spikeX.mul(spikeX).mul(0.85)).add(spikeY.mul(spikeY).mul(0.85)),
      0.0,
      1.0,
    );

    const isStar = smoothstep(0.6, 0.95, vKind);
    const shapeMask = mix(softPuff, starMask, isStar);
    const finalColor = vColor.mul(mix(float(1.0), float(1.0).add(core.mul(0.8)), isStar));

    mat.colorNode = finalColor;
    mat.opacityNode = clamp(shapeMask.mul(vAlpha), 0.0, 0.94);

    const mesh = new THREE.InstancedMesh(geo, mat, PARTICLE_COUNT);
    mesh.name = 'LivingMarketBreathSparklesMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 5;
    initIdentityMatrices(mesh, PARTICLE_COUNT);
    mesh.count = 0;

    return { geo, mat, mesh };
  }

  private allocParticleSlot(): ParticleSlot {
    const slot = this.particlePool[this.particleCursor];
    this.particleCursor = (this.particleCursor + 1) % PARTICLE_COUNT;
    return slot;
  }

  private spawnBreathWisp(
    x: number,
    y: number,
    z: number,
    fwdX: number,
    fwdZ: number,
    alphaBoost = 0.25,
  ): void {
    const p = this.allocParticleSlot();
    p.active = true;
    p.kind = 0;
    p.age = 0;
    p.maxAge = 1.45 + this.rng() * 0.65;
    p.x = x;
    p.y = y;
    p.z = z;
    p.vx = fwdX + (this.rng() - 0.5) * 0.07;
    p.vy = 0.16 + this.rng() * 0.11;
    p.vz = fwdZ + (this.rng() - 0.5) * 0.07;
    p.startSize = 0.055 + this.rng() * 0.025;
    p.endSize = 0.22 + this.rng() * 0.09;
    p.rotation = this.rng() * Math.PI * 2;
    p.rotSpeed = (this.rng() - 0.5) * 0.45;
    p.r = 0.87;
    p.g = 0.92;
    p.b = 0.99;
    p.baseAlpha = alphaBoost;
    p.boost = 1.0;
    p.gravity = 0.04; // slight warm buoyancy
    p.drag = 1.45;
  }

  private spawnSnowPoofBurst(
    x: number,
    y: number,
    z: number,
    count: number,
    radius: number,
  ): void {
    for (let i = 0; i < count; i++) {
      const p = this.allocParticleSlot();
      const ang = this.rng() * Math.PI * 2;
      const spd = 0.42 + this.rng() * 0.78;
      p.active = true;
      p.kind = 1;
      p.age = 0;
      p.maxAge = 0.85 + this.rng() * 0.65;
      p.x = x + Math.cos(ang) * radius * (0.25 + this.rng() * 0.75);
      p.y = y + (this.rng() - 0.3) * 0.24;
      p.z = z + Math.sin(ang) * radius * (0.25 + this.rng() * 0.75);
      p.vx = Math.cos(ang) * spd;
      p.vy = 0.55 + this.rng() * 0.85;
      p.vz = Math.sin(ang) * spd;
      p.startSize = 0.08 + this.rng() * 0.05;
      p.endSize = 0.24 + this.rng() * 0.12;
      p.rotation = this.rng() * Math.PI * 2;
      p.rotSpeed = (this.rng() - 0.5) * 1.4;
      p.r = 0.94;
      p.g = 0.97;
      p.b = 1.0;
      p.baseAlpha = 0.58 + this.rng() * 0.16;
      p.boost = 1.06;
      p.gravity = -0.82;
      p.drag = 1.8;
    }
  }

  private spawnHolidaySparkleBurst(
    x: number,
    y: number,
    z: number,
    count: number,
    spread: number,
    upSpeed: number,
  ): void {
    for (let i = 0; i < count; i++) {
      const p = this.allocParticleSlot();
      const ang = this.rng() * Math.PI * 2;
      const radialSpd = 0.45 + this.rng() * 1.15;
      const warmChampagne = this.rng() > 0.35;
      p.active = true;
      p.kind = 2;
      p.age = 0;
      p.maxAge = 1.15 + this.rng() * 1.05;
      p.x = x + Math.cos(ang) * spread * this.rng();
      p.y = y + (this.rng() - 0.35) * 0.55;
      p.z = z + Math.sin(ang) * spread * this.rng();
      p.vx = Math.cos(ang) * radialSpd;
      p.vy = upSpeed * (0.55 + this.rng() * 0.85);
      p.vz = Math.sin(ang) * radialSpd;
      p.startSize = 0.09 + this.rng() * 0.07;
      p.endSize = 0.18 + this.rng() * 0.11;
      p.rotation = this.rng() * Math.PI * 2;
      p.rotSpeed = (this.rng() - 0.5) * 2.6;
      p.r = warmChampagne ? 1.0 : 1.0;
      p.g = warmChampagne ? 0.84 : 0.95;
      p.b = warmChampagne ? 0.38 : 0.72;
      p.baseAlpha = 0.88;
      p.boost = 2.75; // HDR golden holiday bloom sparkle!
      p.gravity = -0.32;
      p.drag = 1.25;
    }
  }

  private updateParticles(
    dt: number,
    elapsed: number,
    windX: number,
    windZ: number,
  ): void {
    let activeCount = 0;

    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const p = this.particlePool[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.maxAge) {
        p.active = false;
        continue;
      }

      const life = p.age / p.maxAge;
      const oneMinus = 1 - life;
      const dragFactor = Math.exp(-p.drag * dt);

      p.vx = p.vx * dragFactor + windX * (p.kind === 2 ? 0.25 : 0.65) * dt;
      p.vz = p.vz * dragFactor + windZ * (p.kind === 2 ? 0.25 : 0.65) * dt;
      p.vy = p.vy * Math.exp(-p.drag * 0.45 * dt) + p.gravity * dt;

      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;
      p.rotation += p.rotSpeed * dt;

      const fadeIn = life < 0.12 ? life / 0.12 : 1.0;
      const fadeOut = oneMinus * oneMinus;
      const twinkle =
        p.kind === 2 ? 0.68 + 0.32 * Math.sin(elapsed * 14.0 + i * 2.1) : 1.0;
      const size = p.startSize + (p.endSize - p.startSize) * (1 - oneMinus * oneMinus);
      const alpha = p.baseAlpha * fadeIn * fadeOut * twinkle;

      const pOff = activeCount * 3;
      const cOff = activeCount * 4;
      this.particlePosArray[pOff] = p.x;
      this.particlePosArray[pOff + 1] = p.y;
      this.particlePosArray[pOff + 2] = p.z;

      this.particleColorAlphaArray[cOff] = p.r;
      this.particleColorAlphaArray[cOff + 1] = p.g;
      this.particleColorAlphaArray[cOff + 2] = p.b;
      this.particleColorAlphaArray[cOff + 3] = alpha;

      this.particleMetaArray[cOff] = size;
      this.particleMetaArray[cOff + 1] = p.kind === 0 ? 0.0 : p.kind === 1 ? 0.5 : 1.0;
      this.particleMetaArray[cOff + 2] = p.boost;
      this.particleMetaArray[cOff + 3] = p.rotation;
      activeCount++;
    }

    this.particleMesh.count = activeCount;
    if (activeCount > 0) {
      this.particlePosAttr.clearUpdateRanges();
      this.particlePosAttr.addUpdateRange(0, activeCount * 3);
      this.particlePosAttr.needsUpdate = true;

      this.particleColorAlphaAttr.clearUpdateRanges();
      this.particleColorAlphaAttr.addUpdateRange(0, activeCount * 4);
      this.particleColorAlphaAttr.needsUpdate = true;

      this.particleMetaAttr.clearUpdateRanges();
      this.particleMetaAttr.addUpdateRange(0, activeCount * 4);
      this.particleMetaAttr.needsUpdate = true;
    }
  }

  // -------------------------------------------------------------------------
  // Per-Actor Animation Updates (Zero Allocations)
  // -------------------------------------------------------------------------

  private updateSanta(dt: number, elapsed: number, playerPosition: THREE.Vector3): void {
    const s = this.santa;
    if (s.laughTimer > 0) {
      s.laughTimer = Math.max(0, s.laughTimer - dt);
    }

    const dx = playerPosition.x - s.position.x;
    const dz = playerPosition.z - s.position.z;
    const distSq = dx * dx + dz * dz;

    const laughing = s.laughTimer > 0;
    const laughWeight = laughing ? Math.min(1, s.laughTimer / 0.45) : 0;
    const playerNear = distSq < 36; // 6m cheerful bell wave radius

    // Jolly breathing & belly laugh bounce
    const idleBreath = Math.sin(elapsed * 1.9);
    const laughBounce = laughing ? Math.abs(Math.sin(elapsed * 11.5)) * 0.055 * laughWeight : 0;
    s.torsoPivot.position.y = idleBreath * 0.012 + laughBounce;
    s.torsoPivot.rotation.z = Math.sin(elapsed * 1.15) * 0.025 + (laughing ? Math.sin(elapsed * 7.2) * 0.04 * laughWeight : 0);
    s.torsoPivot.rotation.x = laughing ? -0.05 * laughWeight + Math.sin(elapsed * 11.5) * 0.03 * laughWeight : idleBreath * 0.014;

    // Smooth head tracking toward player within 10m
    let targetHeadYaw = Math.sin(elapsed * 0.65) * 0.16;
    let targetHeadPitch = 0;
    if (distSq < 100 && distSq > 0.01) {
      const worldToPlayer = Math.atan2(dx, dz);
      const relYaw = wrapAnglePi(worldToPlayer - s.baseYaw);
      targetHeadYaw = THREE.MathUtils.clamp(relYaw, -0.68, 0.68);
      const dy = playerPosition.y + 1.55 - (s.position.y + 1.58);
      targetHeadPitch = THREE.MathUtils.clamp(-Math.atan2(dy, Math.sqrt(distSq)), -0.22, 0.22);
    }
    const headAlpha = 1 - Math.exp(-5.2 * dt);
    s.headYaw += (targetHeadYaw - s.headYaw) * headAlpha;
    s.headPitch += (targetHeadPitch - s.headPitch) * headAlpha;
    s.headPivot.rotation.y = s.headYaw;
    s.headPivot.rotation.x = s.headPitch + (laughing ? Math.sin(elapsed * 11.5) * 0.08 * laughWeight : 0);

    // Right arm brass sleigh-bell ringing & left arm warm welcome
    if (laughing) {
      s.armR.rotation.x = -1.65 + Math.sin(elapsed * 18.0) * 0.24 * laughWeight;
      s.armR.rotation.z = -0.58 + Math.cos(elapsed * 18.0) * 0.34 * laughWeight;
      s.armL.rotation.x = -0.85 - Math.sin(elapsed * 9.0) * 0.14 * laughWeight;
      s.armL.rotation.z = 0.42 + Math.sin(elapsed * 6.5) * 0.12 * laughWeight;
    } else if (playerNear) {
      s.armR.rotation.x = -1.32 + Math.sin(elapsed * 9.5) * 0.16;
      s.armR.rotation.z = -0.44 + Math.cos(elapsed * 9.5) * 0.24;
      s.armL.rotation.x = -0.32 + Math.sin(elapsed * 2.2) * 0.08;
      s.armL.rotation.z = 0.18 + Math.sin(elapsed * 1.9) * 0.06;
    } else {
      s.armR.rotation.x = -0.58 + Math.sin(elapsed * 2.1) * 0.10;
      s.armR.rotation.z = -0.14 + Math.sin(elapsed * 1.4) * 0.05;
      s.armL.rotation.x = -0.12 + Math.sin(elapsed * 1.6 + 1.0) * 0.05;
      s.armL.rotation.z = 0.10;
    }

    // Periodic frosty breath wisps when within 18m of player
    if (distSq < 324) {
      s.breathTimer -= dt;
      if (s.breathTimer <= 0) {
        s.breathTimer = laughing ? 0.65 : 2.5 + this.rng() * 1.2;
        const lookWorldYaw = s.baseYaw + s.headYaw;
        const fx = Math.sin(lookWorldYaw);
        const fz = Math.cos(lookWorldYaw);
        this.spawnBreathWisp(
          s.position.x + fx * 0.22,
          s.position.y + 1.54,
          s.position.z + fz * 0.22,
          fx * 0.26,
          fz * 0.26,
          laughing ? 0.32 : 0.24,
        );
      }
    }
  }

  private updateSnowmen(
    dt: number,
    elapsed: number,
    playerPosition: THREE.Vector3,
    trainEvent: TrainFrameEvent,
    windStrength: number,
  ): void {
    const trainAtOrNearStation =
      trainEvent.state === 'decelerating' || trainEvent.state === 'stopped';

    for (let i = 0; i < this.snowmen.length; i++) {
      const sm = this.snowmen[i];
      if (sm.cheerTimer > 0) {
        sm.cheerTimer = Math.max(0, sm.cheerTimer - dt);
      }

      const dx = playerPosition.x - sm.position.x;
      const dz = playerPosition.z - sm.position.z;
      const distSq = dx * dx + dz * dz;

      // Wind-fluttering knitted scarf tail
      const windAmp = 0.08 + windStrength * 0.22;
      sm.scarfTailPivot.rotation.z =
        -0.12 + Math.sin(elapsed * (3.1 + windStrength * 2.2) + sm.phase) * windAmp;
      sm.scarfTailPivot.rotation.x =
        0.10 + Math.cos(elapsed * (2.4 + windStrength * 1.8) + sm.phase) * windAmp * 0.65;

      if (sm.cheerTimer > 0) {
        // Joyful hat-tip + springy wobble bounce!
        const t = 1.0 - sm.cheerTimer / 2.4; // 0 -> 1
        const env = Math.sin(t * Math.PI);
        const hop = Math.abs(Math.sin(t * Math.PI * 3.0)) * env;

        sm.torsoGroup.position.y = hop * 0.16;
        sm.torsoGroup.scale.set(1 + hop * 0.05, 1 - hop * 0.04, 1 + hop * 0.05);
        sm.torsoGroup.rotation.z = Math.sin(t * Math.PI * 4.0) * 0.14 * env;

        // Playful hat-tip forward & upward
        sm.hatPivot.position.y = sm.hatBaseY + env * 0.14;
        sm.hatPivot.rotation.x = 0.48 * env;
        sm.hatPivot.rotation.z = Math.sin(t * Math.PI * 2.0) * 0.24 * env;

        sm.headPivot.rotation.y = Math.sin(t * Math.PI * 2.0) * 0.22 * env;
        sm.armL.rotation.z = 0.65 * env + Math.sin(elapsed * 13.0) * 0.22 * env;
        sm.armR.rotation.z = -0.65 * env - Math.sin(elapsed * 13.0) * 0.22 * env;
      } else {
        // Gentle idle life + Stationmaster paddle wave when train arrives!
        sm.torsoGroup.position.y = 0;
        sm.torsoGroup.scale.set(1, 1, 1);
        const nearWobble = distSq < 49 ? 1.0 : 0.35;
        sm.torsoGroup.rotation.z = Math.sin(elapsed * 1.35 + sm.phase) * 0.025 * nearWobble;

        sm.hatPivot.position.y = sm.hatBaseY;
        sm.hatPivot.rotation.x = 0;
        sm.hatPivot.rotation.z = Math.sin(elapsed * 1.8 + sm.phase) * 0.02;
        sm.headPivot.rotation.y = Math.sin(elapsed * 0.85 + sm.phase) * 0.08 * nearWobble;

        sm.armL.rotation.z = Math.sin(elapsed * 1.7 + sm.phase) * 0.05;
        if (sm.isStationmaster && trainAtOrNearStation) {
          sm.armR.rotation.z = -0.52 + Math.sin(elapsed * 7.8) * 0.28;
        } else {
          sm.armR.rotation.z = Math.cos(elapsed * 1.6 + sm.phase) * 0.05;
        }
      }
    }
  }

  private updateShopkeepers(
    dt: number,
    elapsed: number,
    playerPosition: THREE.Vector3,
    trainEvent: TrainFrameEvent,
  ): void {
    const trainSignaling =
      trainEvent.state === 'decelerating' || trainEvent.state === 'stopped';

    for (let i = 0; i < this.shopkeepers.length; i++) {
      const sk = this.shopkeepers[i];
      const rig = sk.rig;
      const dx = playerPosition.x - sk.position.x;
      const dz = playerPosition.z - sk.position.z;
      const distSq = dx * dx + dz * dz;
      const playerNear = distSq < 42.25; // 6.5m warm customer greeting

      // Gentle breathing & attentive torso lean
      rig.torsoPivot.position.y = Math.sin(elapsed * 2.0 + sk.phase) * 0.01;
      rig.torsoPivot.rotation.z = Math.sin(elapsed * 1.1 + sk.phase) * 0.025;

      // Smooth head glance toward player when approaching the counter
      let targetHeadYaw = Math.sin(elapsed * 0.75 + sk.phase) * 0.22;
      if (playerNear && distSq > 0.01) {
        const rel = wrapAnglePi(Math.atan2(dx, dz) - sk.baseYaw);
        targetHeadYaw = THREE.MathUtils.clamp(rel, -0.75, 0.75);
      }
      sk.headYaw += (targetHeadYaw - sk.headYaw) * (1 - Math.exp(-5.0 * dt));
      rig.headPivot.rotation.y = sk.headYaw;
      rig.headPivot.rotation.x = playerNear ? Math.sin(elapsed * 3.6 + sk.phase) * 0.07 : 0;

      // Free left arm waves warmly when player walks up; right arm performs artisan craft gesture!
      if (playerNear) {
        rig.armL.rotation.x = -1.35 + Math.sin(elapsed * 7.0 + sk.phase) * 0.16;
        rig.armL.rotation.z = 0.42 + Math.cos(elapsed * 7.0 + sk.phase) * 0.22;
      } else {
        rig.armL.rotation.x = rig.baseArmLX + Math.sin(elapsed * 1.6 + sk.phase) * 0.08;
        rig.armL.rotation.z = rig.baseArmLZ + Math.sin(elapsed * 1.2 + sk.phase) * 0.05;
      }

      if (sk.role === 'gluhwein') {
        // Gentle circular stirring motion with brass Glühwein ladle
        rig.armR.rotation.x = rig.baseArmRX + Math.sin(elapsed * 2.8) * 0.14;
        rig.armR.rotation.z = rig.baseArmRZ + Math.cos(elapsed * 2.8) * 0.14;
      } else if (sk.role === 'station' && trainSignaling) {
        // Hold railway brass signal lantern high as Winterbahn pulls into station
        rig.armR.rotation.x = -1.32 + Math.sin(elapsed * 4.8) * 0.14;
        rig.armR.rotation.z = -0.22 + Math.cos(elapsed * 4.8) * 0.12;
      } else {
        rig.armR.rotation.x = rig.baseArmRX + Math.sin(elapsed * 2.0 + sk.phase) * 0.08;
        rig.armR.rotation.z = rig.baseArmRZ + Math.cos(elapsed * 1.7 + sk.phase) * 0.06;
      }

      // Soft frosty breath wisps when customer is within 12m
      if (distSq < 144) {
        sk.breathTimer -= dt;
        if (sk.breathTimer <= 0) {
          sk.breathTimer = 2.8 + this.rng() * 1.8;
          const yaw = sk.baseYaw + sk.headYaw;
          const fx = Math.sin(yaw);
          const fz = Math.cos(yaw);
          this.spawnBreathWisp(
            sk.position.x + fx * rig.mouthLocalZ,
            sk.position.y + rig.mouthLocalY,
            sk.position.z + fz * rig.mouthLocalZ,
            fx * 0.22,
            fz * 0.22,
            0.22,
          );
        }
      }
    }
  }

  private updateCarolers(dt: number, elapsed: number, playerPosition: THREE.Vector3): void {
    if (this.carolerApplauseTimer > 0) {
      this.carolerApplauseTimer = Math.max(0, this.carolerApplauseTimer - dt);
    }

    const applauding = this.carolerApplauseTimer > 0;
    const applauseEnv = applauding
      ? Math.sin((1.0 - this.carolerApplauseTimer / 3.2) * Math.PI)
      : 0;

    // 3/4 waltz rhythm (~126 beats/min -> measure ~1.43s, smooth sway at 2.15 rad/s)
    const waltzSway = Math.sin(elapsed * 2.15);
    const waltzLift = Math.abs(Math.sin(elapsed * 2.15)) * 0.018;

    const cdx = playerPosition.x - this.carolerCenter.x;
    const cdz = playerPosition.z - this.carolerCenter.z;
    const nearCarolers = cdx * cdx + cdz * cdz < 256; // 16m for frosty singing breath wisps

    for (let i = 0; i < this.carolers.length; i++) {
      const c = this.carolers[i];
      const rig = c.rig;

      if (applauding) {
        // Warm coordinated Victorian bow & cheerful wave!
        rig.torsoPivot.rotation.x = 0.34 * applauseEnv;
        rig.torsoPivot.rotation.z = waltzSway * 0.04;
        rig.torsoPivot.position.y = 0.015 * applauseEnv;
        rig.headPivot.rotation.x = 0.16 * applauseEnv;
        rig.headPivot.rotation.y = Math.sin(elapsed * 3.5 + c.phase) * 0.15;

        rig.armL.rotation.x = -1.35 * applauseEnv + Math.sin(elapsed * 8.5 + c.phase) * 0.18 * applauseEnv;
        rig.armL.rotation.z = 0.45 * applauseEnv + Math.cos(elapsed * 8.5 + c.phase) * 0.22 * applauseEnv;
        if (!c.isLanternHolder) {
          rig.armR.rotation.x = rig.baseArmRX * (1 - applauseEnv * 0.4);
          rig.armR.rotation.z = rig.baseArmRZ;
        }
      } else {
        rig.torsoPivot.rotation.x = Math.sin(elapsed * 1.45 + c.phase) * 0.03;
        rig.torsoPivot.rotation.z = waltzSway * 0.068;
        rig.torsoPivot.position.y = waltzLift;

        rig.headPivot.rotation.y = Math.sin(elapsed * 1.07 + c.phase) * 0.14;
        rig.headPivot.rotation.x = -0.05 + Math.sin(elapsed * 2.15 + c.phase) * 0.05;

        if (c.isLanternHolder) {
          rig.armL.rotation.x = -0.35 + waltzSway * 0.12;
          rig.armL.rotation.z = 0.14 + Math.sin(elapsed * 2.15) * 0.06;
          rig.armR.rotation.x = rig.baseArmRX + waltzSway * 0.06;
          rig.armR.rotation.z = rig.baseArmRZ;
        } else {
          // Songbooks gently rising and swaying in 3/4 harmony
          rig.armL.rotation.x = rig.baseArmLX + Math.sin(elapsed * 2.15 + c.phase) * 0.08;
          rig.armL.rotation.z = rig.baseArmLZ;
          rig.armR.rotation.x = rig.baseArmRX + Math.sin(elapsed * 2.15 + c.phase) * 0.08;
          rig.armR.rotation.z = rig.baseArmRZ;
        }
      }

      // Rhythmic frosty singing breath wisps floating into the pole lantern light!
      if (nearCarolers) {
        c.breathTimer -= dt;
        if (c.breathTimer <= 0) {
          c.breathTimer = 1.9 + this.rng() * 1.1;
          const fx = Math.sin(c.baseYaw);
          const fz = Math.cos(c.baseYaw);
          this.spawnBreathWisp(
            c.position.x + fx * rig.mouthLocalZ,
            c.position.y + rig.mouthLocalY,
            c.position.z + fz * rig.mouthLocalZ,
            fx * 0.24,
            fz * 0.24,
            0.25,
          );
        }
      }
    }
  }

  private updatePlatformPassengers(
    dt: number,
    elapsed: number,
    playerPosition: THREE.Vector3,
    trainEvent: TrainFrameEvent,
  ): void {
    const trainExciting =
      trainEvent.state === 'decelerating' || trainEvent.state === 'stopped';

    for (let i = 0; i < this.passengers.length; i++) {
      const p = this.passengers[i];
      const rig = p.rig;

      const targetYaw = trainExciting ? p.baseYaw : p.chatTargetYaw;
      rig.root.rotation.y = lerpAngle(rig.root.rotation.y, targetYaw, 1 - Math.exp(-3.5 * dt));

      if (trainExciting) {
        // Eager joyful waving as the Winterbahn steam locomotive pulls into Platform 1!
        rig.torsoPivot.position.y = Math.abs(Math.sin(elapsed * 5.2 + p.phase)) * 0.024;
        rig.torsoPivot.rotation.z = Math.sin(elapsed * 3.2 + p.phase) * 0.04;
        rig.headPivot.rotation.y = Math.sin(elapsed * 2.0 + p.phase) * 0.14;
        rig.armL.rotation.x = -1.68 + Math.sin(elapsed * 9.5 + p.phase) * 0.22;
        rig.armL.rotation.z = 0.56 + Math.cos(elapsed * 9.5 + p.phase) * 0.28;
      } else {
        // Warm cozy waiting & chatting
        rig.torsoPivot.position.y = Math.sin(elapsed * 1.8 + p.phase) * 0.008;
        rig.torsoPivot.rotation.z = Math.sin(elapsed * 1.0 + p.phase) * 0.025;
        rig.headPivot.rotation.y = Math.sin(elapsed * 1.3 + p.phase) * 0.18;
        rig.armL.rotation.x = rig.baseArmLX - 0.18 + Math.sin(elapsed * 2.2 + p.phase) * 0.10;
        rig.armL.rotation.z = rig.baseArmLZ + 0.08;
      }
      rig.armR.rotation.x = rig.baseArmRX + Math.sin(elapsed * 1.7 + p.phase) * 0.06;

      // Occasional frosty breath wisps when player is near Winterbahn Station
      const dx = playerPosition.x - p.position.x;
      const dz = playerPosition.z - p.position.z;
      if (dx * dx + dz * dz < 225) {
        p.breathTimer -= dt;
        if (p.breathTimer <= 0) {
          p.breathTimer = 2.6 + this.rng() * 1.6;
          const yaw = rig.root.rotation.y;
          const fx = Math.sin(yaw);
          const fz = Math.cos(yaw);
          this.spawnBreathWisp(
            p.position.x + fx * rig.mouthLocalZ,
            p.position.y + rig.mouthLocalY,
            p.position.z + fz * rig.mouthLocalZ,
            fx * 0.22,
            fz * 0.22,
            0.22,
          );
        }
      }
    }
  }

  private updateLocomotiveEngineer(
    elapsed: number,
    playerPosition: THREE.Vector3,
    trainEvent: TrainFrameEvent,
  ): void {
    const rig = this.engineerRig;
    const speed = trainEvent.speed;

    // Subtle mechanical chug bob synced with steam locomotive wheel motion
    const chugBob = Math.sin(trainEvent.wheelPhase * 2.0) * Math.min(0.022, speed * 0.006);
    rig.root.position.y = this.engineerBaseY + chugBob;
    rig.torsoPivot.rotation.z = Math.sin(elapsed * 2.4) * 0.03;

    // Check distance from locomotive to player OR arriving/stopped at Winterbahn Station
    this.tmpLocoWorld.copy(trainEvent.locoPosition);
    const dx = playerPosition.x - this.tmpLocoWorld.x;
    const dz = playerPosition.z - this.tmpLocoWorld.z;
    const nearPlayer = dx * dx + dz * dz < 169; // within 13m
    const waving =
      nearPlayer ||
      trainEvent.state === 'decelerating' ||
      trainEvent.state === 'stopped' ||
      trainEvent.whistleEvent !== null;

    if (waving) {
      // Lean cheerily toward open plaza-side cab window (+X) and wave left hand warmly!
      rig.headPivot.rotation.y = 0.45 + Math.sin(elapsed * 2.6) * 0.14;
      rig.armL.rotation.x = -1.55 + Math.sin(elapsed * 8.8) * 0.22;
      rig.armL.rotation.z = 0.68 + Math.cos(elapsed * 8.8) * 0.26;
      // Right hand rests on brass throttle lever
      rig.armR.rotation.x = -0.82 + Math.sin(elapsed * 3.0) * 0.06;
      rig.armR.rotation.z = 0.08;
    } else {
      rig.headPivot.rotation.y = Math.sin(elapsed * 0.85) * 0.16;
      rig.armL.rotation.x = -0.45 + Math.sin(elapsed * 1.8) * 0.08;
      rig.armL.rotation.z = 0.16;
      rig.armR.rotation.x = -0.88 + Math.sin(trainEvent.wheelPhase) * 0.05;
      rig.armR.rotation.z = 0.05;
    }
  }

  private updateStrollingVisitors(
    dt: number,
    elapsed: number,
    playerPosition: THREE.Vector3,
    trainEvent: TrainFrameEvent,
  ): void {
    const camX = this.tmpCamPos.x;
    const camZ = this.tmpCamPos.z;
    const playerX = playerPosition.x;
    const playerZ = playerPosition.z;
    const locoX = trainEvent.locoPosition.x;
    const locoZ = trainEvent.locoPosition.z;

    for (let i = 0; i < this.visitors.length; i++) {
      const v = this.visitors[i];
      v.accumDt += dt;

      // Distance-throttle far visitors (> 26m from camera update every 2nd frame)
      const camDx = v.worldX - camX;
      const camDz = v.worldZ - camZ;
      const isFar = camDx * camDx + camDz * camDz > FAR_THROTTLE_DIST_SQ;
      if (isFar && ((this.frameIndex + v.index) & 1) === 1 && v.partnerIndex < 0) {
        continue;
      }

      const stepDt = Math.min(v.accumDt, MAX_DT * 2);
      v.accumDt = 0;

      const loop = this.loops[v.loopIndex];
      const partner = v.partnerIndex >= 0 ? this.visitors[v.partnerIndex] : null;

      let isPaused = false;
      let moveFactor = 1.0;

      if (partner) {
        // Couple partner stays neatly side-by-side with leader
        v.s = partner.s;
        isPaused = partner.pauseTimer > 0;
        v.pauseActivity = partner.pauseActivity;
        v.pauseLookX = partner.pauseLookX;
        v.pauseLookZ = partner.pauseLookZ;
        moveFactor = isPaused ? 0 : 1;
      } else {
        if (v.pauseTimer > 0) {
          v.pauseTimer -= stepDt;
          isPaused = v.pauseTimer > 0;
          moveFactor = 0;
        } else {
          if (v.pauseCooldown > 0) {
            v.pauseCooldown -= stepDt;
          }

          const ds = (v.walkSpeed * stepDt) / loop.length;
          const prevS = v.s;
          let nextS = prevS + ds * v.direction;
          if (nextS >= 1) nextS -= 1;
          else if (nextS < 0) nextS += 1;
          v.s = nextS;

          // Organic POI pause check (stalls, fire baskets, Hero Tree)
          if (v.pauseCooldown <= 0 && loop.pois.length > 0) {
            for (let pi = 0; pi < loop.pois.length; pi++) {
              const poi = loop.pois[pi];
              let delta = Math.abs(nextS - poi.s);
              if (delta > 0.5) delta = 1 - delta;
              if (delta < ds * 1.45) {
                if (this.rng() < 0.62) {
                  v.pauseTimer = 3.0 + this.rng() * 3.5; // 3.0–6.5s organic pause
                  v.pauseCooldown = 8.5 + this.rng() * 6.0;
                  v.pauseActivity = poi.activity;
                  v.pauseLookX = poi.lookX;
                  v.pauseLookZ = poi.lookZ;
                  isPaused = true;
                  moveFactor = 0;
                } else {
                  v.pauseCooldown = 2.6;
                }
                break;
              }
            }
          }
        }
      }

      // Sample pre-baked spline table (zero allocations!)
      const fIdx = v.s * SPLINE_SAMPLES;
      const i0 = Math.floor(fIdx) % SPLINE_SAMPLES;
      const i1 = (i0 + 1) % SPLINE_SAMPLES;
      const frac = fIdx - Math.floor(fIdx);
      const b0 = i0 * 5;
      const b1 = i1 * 5;

      const baseX = loop.table[b0] + (loop.table[b1] - loop.table[b0]) * frac;
      const baseZ = loop.table[b0 + 1] + (loop.table[b1 + 1] - loop.table[b0 + 1]) * frac;
      let tx = loop.table[b0 + 2] + (loop.table[b1 + 2] - loop.table[b0 + 2]) * frac;
      let tz = loop.table[b0 + 3] + (loop.table[b1 + 3] - loop.table[b0 + 3]) * frac;
      const tLen = Math.hypot(tx, tz) || 1;
      tx = (tx / tLen) * v.direction;
      tz = (tz / tLen) * v.direction;

      // Perpendicular lateral right vector (right-hand horizontal)
      const rightX = tz;
      const rightZ = -tx;

      // Smooth soft lateral avoidance around player so visitors politely walk around you!
      const rawX = baseX + rightX * v.lateralOffset;
      const rawZ = baseZ + rightZ * v.lateralOffset;
      const pdx = rawX - playerX;
      const pdz = rawZ - playerZ;
      const playerDistSq = pdx * pdx + pdz * pdz;

      let targetAvoid = 0;
      if (playerDistSq < 2.25 && playerDistSq > 1e-4) {
        const dist = Math.sqrt(playerDistSq);
        const sideDot = pdx * rightX + pdz * rightZ;
        const sideSign = sideDot >= 0 ? 1 : -1;
        targetAvoid = sideSign * (1.5 - dist) * 0.72;
      }
      v.avoidOffset += (targetAvoid - v.avoidOffset) * (1 - Math.exp(-5.0 * stepDt));

      let wx = baseX + rightX * (v.lateralOffset + v.avoidOffset);
      let wz = baseZ + rightZ * (v.lateralOffset + v.avoidOffset);

      // Fast zero-alloc clearance pass against baked static obstacle circles
      const obs = this.obstacleData;
      const obsN = this.obstacleCount;
      for (let oi = 0; oi < obsN; oi++) {
        const ox = obs[oi * 3];
        const oz = obs[oi * 3 + 1];
        const or = obs[oi * 3 + 2];
        const odx = wx - ox;
        if (odx > or || odx < -or) continue;
        const odz = wz - oz;
        if (odz > or || odz < -or) continue;
        const odSq = odx * odx + odz * odz;
        if (odSq < or * or && odSq > 1e-6) {
          const od = Math.sqrt(odSq);
          const push = (or - od) / od;
          wx += odx * push;
          wz += odz * push;
        }
      }

      const wy = this.sampleCachedGroundY(wx, wz);
      v.worldX = wx;
      v.worldY = wy;
      v.worldZ = wz;

      // Compute smooth body yaw (faces travel direction while strolling, or POI while paused)
      const desiredYaw = isPaused
        ? Math.atan2(v.pauseLookX - wx, v.pauseLookZ - wz)
        : Math.atan2(tx, tz);
      v.currentYaw = lerpAngle(v.currentYaw, desiredYaw, 1 - Math.exp(-5.5 * stepDt));

      const rig = v.rig;
      rig.root.position.set(wx, wy, wz);
      rig.root.rotation.y = v.currentYaw;

      // Check nearby train or player for lively head tracking & waves!
      const locoDx = locoX - wx;
      const locoDz = locoZ - wz;
      const nearTrain = locoDx * locoDx + locoDz * locoDz < 132.25; // 11.5m
      const nearPlayer = playerDistSq < 20.25; // 4.5m polite friendly glance

      let targetHeadYaw = Math.sin(elapsed * 0.8 + v.phase) * 0.14;
      let targetHeadPitch = 0;

      if (isPaused && v.pauseActivity === 'admire-tree') {
        targetHeadPitch = -0.38; // gazing up in wonder at 14m Hero Christmas Tree!
        targetHeadYaw = Math.sin(elapsed * 0.9 + v.phase) * 0.2;
      } else if (nearTrain) {
        const relTrain = wrapAnglePi(Math.atan2(locoDx, locoDz) - v.currentYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relTrain, -0.82, 0.82);
        targetHeadPitch = -0.08;
      } else if (nearPlayer) {
        const relPlayer = wrapAnglePi(Math.atan2(playerX - wx, playerZ - wz) - v.currentYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relPlayer, -0.72, 0.72);
      }

      const headAlpha = 1 - Math.exp(-5.5 * stepDt);
      v.headYaw += (targetHeadYaw - v.headYaw) * headAlpha;
      v.headPitch += (targetHeadPitch - v.headPitch) * headAlpha;
      rig.headPivot.rotation.y = v.headYaw;
      rig.headPivot.rotation.x = v.headPitch;

      // Full articulated walk cycle vs special pause gestures (hand-warming over fire baskets, browsing, waving at train!)
      if (!isPaused && moveFactor > 0.01) {
        const strideFreq = (v.isChild ? 5.6 : 3.9) * v.walkSpeed;
        v.stridePhase += stepDt * strideFreq;
        const swing = Math.sin(v.stridePhase);
        const legAmp = v.isChild ? 0.62 : 0.48;
        const bounce = Math.abs(Math.cos(v.stridePhase)) * (v.isChild ? 0.036 : 0.022);

        if (rig.legL) rig.legL.rotation.x = -swing * legAmp;
        if (rig.legR) rig.legR.rotation.x = swing * legAmp;

        rig.torsoPivot.position.y = bounce;
        rig.torsoPivot.rotation.z = swing * (v.isChild ? 0.045 : 0.026);
        rig.torsoPivot.rotation.x = v.isChild ? 0.05 : 0.025;

        // Left arm swings naturally (or excited wave for children when train passes!)
        if (v.isChild && nearTrain) {
          rig.armL.rotation.x = -1.65 + Math.sin(elapsed * 11.0 + v.phase) * 0.25;
          rig.armL.rotation.z = 0.52 + Math.cos(elapsed * 11.0 + v.phase) * 0.28;
        } else {
          rig.armL.rotation.x = rig.baseArmLX + swing * 0.42;
          rig.armL.rotation.z = rig.baseArmLZ;
        }

        // Right arm carries prop steady (lantern/mug/gift) or swings freely
        if (rig.prop === 'none') {
          rig.armR.rotation.x = rig.baseArmRX - swing * 0.42;
          rig.armR.rotation.z = rig.baseArmRZ;
        } else {
          rig.armR.rotation.x = rig.baseArmRX - swing * 0.07;
          rig.armR.rotation.z = rig.baseArmRZ;
        }
      } else {
        // Smooth return to standing posture
        const settleAlpha = 1 - Math.exp(-8.0 * stepDt);
        if (rig.legL) rig.legL.rotation.x *= 1 - settleAlpha;
        if (rig.legR) rig.legR.rotation.x *= 1 - settleAlpha;

        rig.torsoPivot.position.y = Math.sin(elapsed * 1.8 + v.phase) * 0.008;
        rig.torsoPivot.rotation.z = Math.sin(elapsed * 1.1 + v.phase) * 0.02;

        if (v.pauseActivity === 'warm-hands') {
          // Special animated hand-warming gesture over crackling wrought-iron fire baskets!
          const rub = Math.sin(elapsed * 6.8 + v.phase);
          rig.torsoPivot.rotation.x = 0.09; // gentle lean toward warm embers
          rig.armL.rotation.x = -1.08 + rub * 0.09;
          rig.armL.rotation.z = -0.22 + rub * 0.07;
          if (rig.prop === 'none' || rig.prop === 'mug') {
            rig.armR.rotation.x = -1.08 - rub * 0.09;
            rig.armR.rotation.z = 0.22 - rub * 0.07;
          } else {
            rig.armR.rotation.x = rig.baseArmRX + rub * 0.05;
            rig.armR.rotation.z = rig.baseArmRZ;
          }
        } else if (v.pauseActivity === 'admire-tree') {
          rig.torsoPivot.rotation.x = -0.05;
          rig.armL.rotation.x = -0.24 + Math.sin(elapsed * 1.6 + v.phase) * 0.06;
          rig.armL.rotation.z = 0.14;
          rig.armR.rotation.x = rig.baseArmRX + Math.sin(elapsed * 1.5 + v.phase) * 0.05;
          rig.armR.rotation.z = rig.baseArmRZ;
        } else {
          // Browsing market stall counter with lively appreciative nod & gesture
          rig.torsoPivot.rotation.x = 0.03;
          rig.armL.rotation.x = -0.52 + Math.sin(elapsed * 2.5 + v.phase) * 0.16;
          rig.armL.rotation.z = 0.12 + Math.cos(elapsed * 2.2 + v.phase) * 0.08;
          rig.armR.rotation.x = rig.baseArmRX + Math.sin(elapsed * 1.8 + v.phase) * 0.06;
          rig.armR.rotation.z = rig.baseArmRZ;
        }
      }

      // Soft -4°C breath wisps from nearby visitors within 14m of player
      if (playerDistSq < 196) {
        v.breathTimer -= stepDt;
        if (v.breathTimer <= 0) {
          v.breathTimer = 2.8 + this.rng() * 2.2;
          const lookYaw = v.currentYaw + v.headYaw;
          const fx = Math.sin(lookYaw);
          const fz = Math.cos(lookYaw);
          this.spawnBreathWisp(
            wx + fx * rig.mouthLocalZ,
            wy + rig.mouthLocalY,
            wz + fz * rig.mouthLocalZ,
            fx * 0.20,
            fz * 0.20,
            0.21,
          );
        }
      }
    }
  }
}
