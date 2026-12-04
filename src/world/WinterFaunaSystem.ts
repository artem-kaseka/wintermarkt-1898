import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  float,
  length,
  max,
  mix,
  normalWorld,
  normalize,
  positionLocal,
  positionWorld,
  sin,
  smoothstep,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vertexColor,
} from 'three/tsl';
import type {
  InteractableTarget,
  LoadedWorld,
  StaticCollider,
  TSLShaderBundle,
} from '../types/MarketTypes';

// ---------------------------------------------------------------------------
// Public API Types
// ---------------------------------------------------------------------------

export interface ReindeerPetResult {
  name: string;
  treatName: string;
  position: THREE.Vector3;
}

// ---------------------------------------------------------------------------
// Constants & Festive Reindeer Catalog
// ---------------------------------------------------------------------------

const MAX_DT = 0.08;
const PARTICLE_POOL_SIZE = 96;
const PET_DURATION = 2.8;
const HEAD_TRACK_RADIUS_SQ = 8.5 * 8.5;
const BREATH_VISIBLE_DIST_SQ = 18 * 18;
const ROBIN_TRACK_RADIUS_SQ = 6.5 * 6.5;

// Santa's Ornate Vintage Sleigh world anchor (mirrors LivingMarketSystem.ts)
const SLEIGH_X = -7.25;
const SLEIGH_Z = 9.80;
const SLEIGH_YAW = 1.38;
const SLEIGH_CROSSBAR_LOCAL_Z = 0.98;
const SLEIGH_CROSSBAR_LOCAL_Y = 0.56;

// Harnessed team frame ahead of Santa's Sleigh:
// Faces East-Southeast into the open entrance plaza, cleanly clear of
// GLB StreetLamp_08 (-5.60, 8.80), Snowman_3 (-5.80, 11.60), and ArchPost_L.
const HARNESS_FORWARD_OFFSET = 2.10;
const HARNESS_LATERAL_HALF_SPAN = 0.46;

const REINDEER_TREATS: readonly string[] = [
  'Spiced Gingerbread Apple',
  'Honey-Glazed Carrot',
  'Cinnamon Sugar Biscuit',
  'Sweet Alpine Clover Bundle',
];

// ---------------------------------------------------------------------------
// Deterministic PRNG & Angle Math Helpers
// ---------------------------------------------------------------------------

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2D(ix: number, iy: number, seed: number): number {
  let n =
    Math.imul(ix, 374761393) +
    Math.imul(iy, 668265263) +
    Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function wrapAnglePi(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

// ---------------------------------------------------------------------------
// Geometry Helpers & Vertex-Colored SculptBucket (build-time only)
// ---------------------------------------------------------------------------

const _bPos = new THREE.Vector3();
const _bEuler = new THREE.Euler();
const _bQuat = new THREE.Quaternion();
const _bScale = new THREE.Vector3();
const _bMat = new THREE.Matrix4();
const _bNormMat = new THREE.Matrix3();
const _bVec = new THREE.Vector3();
const _bCol = new THREE.Color();
const _bColA = new THREE.Color();
const _bColB = new THREE.Color();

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

/**
 * Builds a smooth tapered organic tube along a 3D Catmull-Rom spline with
 * outward-facing CCW vertex normals, UVs, and optional start->end vertex color gradient.
 */
function buildTaperedSplineTube(
  controlPoints: THREE.Vector3[],
  radiusStart: number,
  radiusEnd: number,
  tubularSegments: number,
  radialSegments: number,
  taperExponent = 1.0,
  hexStart?: number,
  hexEnd?: number,
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(controlPoints);
  const frames = curve.computeFrenetFrames(tubularSegments, false);
  const pts = curve.getPoints(tubularSegments);

  const positions: number[] = [];
  const uvs: number[] = [];
  const colors: number[] | null =
    hexStart !== undefined && hexEnd !== undefined ? [] : null;
  const indices: number[] = [];

  if (colors) {
    _bColA.setHex(hexStart!);
    _bColB.setHex(hexEnd!);
  }

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    const rad = Math.max(
      0.0025,
      radiusStart + (radiusEnd - radiusStart) * Math.pow(t, taperExponent),
    );
    const p = pts[i];
    const N = frames.normals[i];
    const B = frames.binormals[i];

    let cr = 1;
    let cg = 1;
    let cb = 1;
    if (colors) {
      cr = _bColA.r + (_bColB.r - _bColA.r) * t;
      cg = _bColA.g + (_bColB.g - _bColA.g) * t;
      cb = _bColA.b + (_bColB.b - _bColA.b) * t;
    }

    for (let j = 0; j <= radialSegments; j++) {
      const a = (j / radialSegments) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      positions.push(
        p.x + rad * (ca * N.x + sa * B.x),
        p.y + rad * (ca * N.y + sa * B.y),
        p.z + rad * (ca * N.z + sa * B.z),
      );
      uvs.push(j / radialSegments, t);
      if (colors) {
        colors.push(cr, cg, cb);
      }
    }
  }

  const stride = radialSegments + 1;
  for (let i = 0; i < tubularSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = (i + 1) * stride + j;
      const d = c + 1;
      // Frenet right-handed frame (T, N, B): (+B) x (+T) = +N outward CCW normals
      indices.push(a, b, c, b, d, c);
    }
  }

  const raw = new THREE.BufferGeometry();
  raw.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  raw.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  if (colors) {
    raw.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  }
  raw.setIndex(indices);
  raw.computeVertexNormals();
  return toNonIndexedClean(raw);
}

interface BucketPart {
  geo: THREE.BufferGeometry;
  matrix: THREE.Matrix4;
  r: number;
  g: number;
  b: number;
  useGeoColors: boolean;
  disposeAfterBuild: boolean;
}

class SculptBucket {
  private readonly parts: BucketPart[] = [];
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
    disposeAfterBuild = false,
  ): void {
    const pos = geo.getAttribute('position');
    if (!pos || pos.count === 0) return;

    _bPos.set(x, y, z);
    _bEuler.set(rx, ry, rz, 'YXZ');
    _bQuat.setFromEuler(_bEuler);
    _bScale.set(sx, sy, sz);
    const m = new THREE.Matrix4().compose(_bPos, _bQuat, _bScale);

    _bCol.setHex(hexColor);
    this.parts.push({
      geo,
      matrix: m,
      r: _bCol.r,
      g: _bCol.g,
      b: _bCol.b,
      useGeoColors: geo.getAttribute('color') !== undefined && hexColor === 0xffffff,
      disposeAfterBuild,
    });
    this.totalVerts += pos.count;
  }

  public build(withVertexColors: boolean): THREE.BufferGeometry | null {
    if (this.totalVerts === 0) return null;

    const positions = new Float32Array(this.totalVerts * 3);
    const normals = new Float32Array(this.totalVerts * 3);
    const uvs = new Float32Array(this.totalVerts * 2);
    const colors = withVertexColors ? new Float32Array(this.totalVerts * 3) : null;

    let cursor = 0;
    for (let pIdx = 0; pIdx < this.parts.length; pIdx++) {
      const part = this.parts[pIdx];
      const posAttr = part.geo.getAttribute('position');
      const normAttr = part.geo.getAttribute('normal');
      const uvAttr = part.geo.getAttribute('uv');
      const colAttr = part.useGeoColors ? part.geo.getAttribute('color') : null;
      const count = posAttr.count;

      _bMat.copy(part.matrix);
      _bNormMat.getNormalMatrix(_bMat);

      for (let i = 0; i < count; i++) {
        const out3 = (cursor + i) * 3;
        const out2 = (cursor + i) * 2;

        _bVec
          .set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i))
          .applyMatrix4(_bMat);
        positions[out3] = _bVec.x;
        positions[out3 + 1] = _bVec.y;
        positions[out3 + 2] = _bVec.z;

        if (normAttr) {
          _bVec
            .set(normAttr.getX(i), normAttr.getY(i), normAttr.getZ(i))
            .applyMatrix3(_bNormMat);
          const lenSq = _bVec.lengthSq();
          if (lenSq > 1e-10) {
            _bVec.divideScalar(Math.sqrt(lenSq));
          } else {
            _bVec.set(0, 1, 0);
          }
        } else {
          _bVec.set(0, 1, 0);
        }
        normals[out3] = _bVec.x;
        normals[out3 + 1] = _bVec.y;
        normals[out3 + 2] = _bVec.z;

        if (uvAttr) {
          uvs[out2] = uvAttr.getX(i);
          uvs[out2 + 1] = uvAttr.getY(i);
        }

        if (colors) {
          if (colAttr) {
            colors[out3] = colAttr.getX(i);
            colors[out3 + 1] = colAttr.getY(i);
            colors[out3 + 2] = colAttr.getZ(i);
          } else {
            colors[out3] = part.r;
            colors[out3 + 1] = part.g;
            colors[out3 + 2] = part.b;
          }
        }
      }

      cursor += count;
      if (part.disposeAfterBuild) {
        part.geo.dispose();
      }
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
// Shared Low-Poly Primitive Cache & Procedural Fur Normal/Grain Maps
// ---------------------------------------------------------------------------

interface FaunaPrimitives {
  sphere8: THREE.BufferGeometry;
  sphere12: THREE.BufferGeometry;
  cyl8: THREE.BufferGeometry;
  cyl10: THREE.BufferGeometry;
  taperCyl8: THREE.BufferGeometry;
  cone8: THREE.BufferGeometry;
  capsule8: THREE.BufferGeometry;
  torusThin: THREE.BufferGeometry;
  torusThick: THREE.BufferGeometry;
  box: THREE.BufferGeometry;
  all: THREE.BufferGeometry[];
}

function createFaunaPrimitives(): FaunaPrimitives {
  const sphere8 = toNonIndexedClean(new THREE.SphereGeometry(1, 8, 6));
  const sphere12 = toNonIndexedClean(new THREE.SphereGeometry(1, 12, 9));
  const cyl8 = toNonIndexedClean(new THREE.CylinderGeometry(1, 1, 1, 8));
  const cyl10 = toNonIndexedClean(new THREE.CylinderGeometry(1, 1, 1, 10));
  const taperCyl8 = toNonIndexedClean(new THREE.CylinderGeometry(0.62, 1.0, 1, 8));
  const cone8 = toNonIndexedClean(new THREE.ConeGeometry(1, 1, 8));
  const capsule8 = toNonIndexedClean(new THREE.CapsuleGeometry(0.5, 1.0, 3, 8));
  const torusThin = toNonIndexedClean(new THREE.TorusGeometry(1, 0.14, 5, 12));
  const torusThick = toNonIndexedClean(new THREE.TorusGeometry(1, 0.28, 6, 14));
  const box = toNonIndexedClean(new THREE.BoxGeometry(1, 1, 1));

  return {
    sphere8,
    sphere12,
    cyl8,
    cyl10,
    taperCyl8,
    cone8,
    capsule8,
    torusThin,
    torusThick,
    box,
    all: [
      sphere8,
      sphere12,
      cyl8,
      cyl10,
      taperCyl8,
      cone8,
      capsule8,
      torusThin,
      torusThick,
      box,
    ],
  };
}

function createCoatTextures(): {
  furNormal: THREE.DataTexture;
  furGrain: THREE.DataTexture;
  all: THREE.Texture[];
} {
  const size = 128;
  const heights = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const v = (y / size) * Math.PI * 2;
      // Soft directional winter fur strands with natural micro-tufts
      const strandA = Math.sin(u * 22 + Math.sin(v * 5) * 1.1) * 0.24;
      const strandB = Math.cos(u * 13 - v * 3 + Math.sin(u * 7) * 0.6) * 0.16;
      const tuft =
        (hash2D(x >> 1, y >> 1, 409) - 0.5) * 0.24 +
        (hash2D(x, y, 811) - 0.5) * 0.14;
      heights[y * size + x] = THREE.MathUtils.clamp(
        0.52 + strandA + strandB + tuft,
        0,
        1,
      );
    }
  }

  const normalData = new Uint8Array(size * size * 4);
  const grainData = new Uint8Array(size * size * 4);
  const mask = size - 1;
  const strength = 2.0;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1) & mask;
    const yp = (y + 1) & mask;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;

      const tl = heights[ym * size + xm];
      const t = heights[ym * size + x];
      const tr = heights[ym * size + xp];
      const l = heights[y * size + xm];
      const r = heights[y * size + xp];
      const bl = heights[yp * size + xm];
      const b = heights[yp * size + x];
      const br = heights[yp * size + xp];

      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.hypot(dx, dy, dz);

      const off = (y * size + x) * 4;
      normalData[off] = Math.round((-dx * invLen * 0.5 + 0.5) * 255);
      normalData[off + 1] = Math.round((-dy * invLen * 0.5 + 0.5) * 255);
      normalData[off + 2] = Math.round((dz * invLen * 0.5 + 0.5) * 255);
      normalData[off + 3] = 255;

      const gv = Math.round(heights[y * size + x] * 255);
      grainData[off] = gv;
      grainData[off + 1] = gv;
      grainData[off + 2] = gv;
      grainData[off + 3] = 255;
    }
  }

  const furNormal = new THREE.DataTexture(normalData, size, size, THREE.RGBAFormat);
  furNormal.colorSpace = THREE.NoColorSpace;
  furNormal.wrapS = THREE.RepeatWrapping;
  furNormal.wrapT = THREE.RepeatWrapping;
  furNormal.repeat.set(4, 4);
  furNormal.magFilter = THREE.LinearFilter;
  furNormal.minFilter = THREE.LinearMipmapLinearFilter;
  furNormal.generateMipmaps = true;
  furNormal.needsUpdate = true;

  const furGrain = new THREE.DataTexture(grainData, size, size, THREE.RGBAFormat);
  furGrain.colorSpace = THREE.NoColorSpace;
  furGrain.wrapS = THREE.RepeatWrapping;
  furGrain.wrapT = THREE.RepeatWrapping;
  furGrain.repeat.set(4, 4);
  furGrain.magFilter = THREE.LinearFilter;
  furGrain.minFilter = THREE.LinearMipmapLinearFilter;
  furGrain.generateMipmaps = true;
  furGrain.needsUpdate = true;

  return { furNormal, furGrain, all: [furNormal, furGrain] };
}

// ---------------------------------------------------------------------------
// Internal Actor & Particle Types
// ---------------------------------------------------------------------------

interface ReindeerCoatPalette {
  coatPrimary: number;
  coatDark: number;
  coatWarm: number;
  ruffCream: number;
  muzzlePale: number;
  hoofDark: number;
  antlerBase: number;
  antlerTip: number;
  saddleColor: number;
  saddleTrim: number;
}

interface ReindeerActor {
  id: string;
  name: string;
  isRudolph: boolean;
  pawLeftOnly: boolean;
  root: THREE.Group;
  bodyPivot: THREE.Group;
  torsoMesh: THREE.Mesh;
  neckPivot: THREE.Group;
  headPivot: THREE.Group;
  eyelidPivot: THREE.Group;
  earL: THREE.Group;
  earR: THREE.Group;
  tailPivot: THREE.Group;
  frontLegL: THREE.Group;
  frontShinL: THREE.Group;
  frontLegR: THREE.Group;
  frontShinR: THREE.Group;
  hindLegL: THREE.Group;
  hindLegR: THREE.Group;
  rudolphLight: THREE.PointLight | null;
  position: THREE.Vector3;
  interactPosition: THREE.Vector3;
  baseYaw: number;
  idleHeadYaw: number;
  phase: number;
  // Dynamic animation states (mutated in-place, zero allocations)
  headYaw: number;
  headPitch: number;
  neckYaw: number;
  neckPitch: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  blinkTimer: number;
  earTwitchL: number;
  earTwitchR: number;
  earCooldownL: number;
  earCooldownR: number;
  tailFlickTimer: number;
  tailCooldown: number;
  pawTimer: number;
  pawCooldown: number;
  pawUseLeft: boolean;
  pawPoofEmitted: boolean;
  breathTimer: number;
  petTimer: number;
  treatIndex: number;
}

interface RobinActor {
  name: string;
  root: THREE.Group;
  bodyPivot: THREE.Group;
  headPivot: THREE.Group;
  wingL: THREE.Group;
  wingR: THREE.Group;
  tailPivot: THREE.Group;
  position: THREE.Vector3;
  baseYaw: number;
  phase: number;
  // Dynamic animation states
  headYaw: number;
  headPitch: number;
  headRoll: number;
  targetHeadYaw: number;
  targetHeadPitch: number;
  targetHeadRoll: number;
  headHoldTimer: number;
  hopTimer: number;
  hopCooldown: number;
  hopYawOffset: number;
  currentYawOffset: number;
  wingTimer: number;
  wingCooldown: number;
  tailBobAmp: number;
}

interface FaunaParticle {
  active: boolean;
  /** 0 = cold-air breath wisp, 1 = snow hoof puff, 2 = golden holiday sparkle star */
  kind: 0 | 1 | 2;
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

function initIdentityMatrices(mesh: THREE.InstancedMesh, count: number): void {
  const m = new THREE.Matrix4();
  for (let i = 0; i < count; i++) {
    mesh.setMatrixAt(i, m);
  }
  mesh.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// WinterFaunaSystem
// ---------------------------------------------------------------------------

export class WinterFaunaSystem {
  public readonly group = new THREE.Group();
  public readonly colliders: StaticCollider[] = [];
  public readonly interactables: InteractableTarget[] = [];

  private readonly world: LoadedWorld;
  private readonly shaders: TSLShaderBundle;
  private readonly rng = createSeededRng(24121898);

  private readonly prims: FaunaPrimitives;
  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly ownedMaterials: THREE.Material[] = [];
  private readonly ownedTextures: THREE.Texture[] = [];

  // Owned NodeMaterials (never disposes shared shaders.materials)
  private readonly furVertexMat: THREE.MeshStandardNodeMaterial;
  private readonly smoothVertexMat: THREE.MeshStandardNodeMaterial;
  private readonly harnessVelvetMat: THREE.MeshStandardNodeMaterial;
  private readonly leatherMat: THREE.MeshStandardNodeMaterial;
  private readonly eyeGlossMat: THREE.MeshStandardNodeMaterial;
  private readonly rudolphNoseMat: THREE.MeshStandardNodeMaterial;
  private readonly uRudolphBoost = uniform(0.0);

  // Actors
  private readonly reindeer: ReindeerActor[] = [];
  private readonly reindeerById = new Map<string, ReindeerActor>();
  private readonly reindeerPositions: THREE.Vector3[] = [];
  private readonly robins: RobinActor[] = [];

  // Single-draw-call pooled TSL particle system (nostril breath wisps, hoof puffs & pet sparkles)
  private readonly particleGeo: THREE.PlaneGeometry;
  private readonly particleMat: THREE.MeshBasicNodeMaterial;
  private readonly particleMesh: THREE.InstancedMesh;
  private readonly particlePosArray = new Float32Array(PARTICLE_POOL_SIZE * 3);
  private readonly particleColAArray = new Float32Array(PARTICLE_POOL_SIZE * 4);
  private readonly particleMetaArray = new Float32Array(PARTICLE_POOL_SIZE * 4);
  private readonly particlePosAttr: THREE.InstancedBufferAttribute;
  private readonly particleColAAttr: THREE.InstancedBufferAttribute;
  private readonly particleMetaAttr: THREE.InstancedBufferAttribute;
  private readonly particlePool: FaunaParticle[] = [];
  private particleCursor = 0;

  // Pre-allocated zero-alloc scratch math objects for update()
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();
  private disposed = false;

  constructor(world: LoadedWorld, shaders: TSLShaderBundle) {
    this.group.name = 'WinterFaunaRoot';
    this.world = world;
    this.shaders = shaders;

    this.prims = createFaunaPrimitives();
    const coatTex = createCoatTextures();
    this.ownedTextures.push(...coatTex.all);

    // 1. Create owned TSL NodeMaterials matching LivingMarketSystem storybook craft
    this.furVertexMat = this.createFurVertexMaterial(coatTex.furNormal, coatTex.furGrain);
    this.smoothVertexMat = this.createSmoothVertexMaterial();
    this.harnessVelvetMat = this.createHarnessVelvetMaterial(coatTex.furNormal);
    this.leatherMat = this.createLeatherMaterial();
    this.eyeGlossMat = this.createEyeGlossMaterial();
    this.rudolphNoseMat = this.createRudolphNoseMaterial();
    this.ownedMaterials.push(
      this.furVertexMat,
      this.smoothVertexMat,
      this.harnessVelvetMat,
      this.leatherMat,
      this.eyeGlossMat,
      this.rudolphNoseMat,
    );

    // 2. Build Articulated Holiday Reindeer Pair ("Rudolph" & "Dasher") + Sleigh Harness Traces
    this.buildReindeerTeamAndHarness();

    // 3. Build 2 Cozy Alpine Winter Robins perched naturally around the square
    this.buildWinterRobins();

    // 4. Build single-draw-call pooled TSL particle system (breath puffs + pet sparkles)
    this.particlePosAttr = new THREE.InstancedBufferAttribute(this.particlePosArray, 3);
    this.particleColAAttr = new THREE.InstancedBufferAttribute(this.particleColAArray, 4);
    this.particleMetaAttr = new THREE.InstancedBufferAttribute(this.particleMetaArray, 4);
    this.particlePosAttr.setUsage(THREE.DynamicDrawUsage);
    this.particleColAAttr.setUsage(THREE.DynamicDrawUsage);
    this.particleMetaAttr.setUsage(THREE.DynamicDrawUsage);

    const builtParticles = this.buildParticleSystem();
    this.particleGeo = builtParticles.geo;
    this.particleMat = builtParticles.mat;
    this.particleMesh = builtParticles.mesh;
    this.group.add(this.particleMesh);
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  public getReindeerPositions(): readonly THREE.Vector3[] {
    return this.reindeerPositions;
  }

  public triggerReindeerPet(targetId: string): ReindeerPetResult | null {
    if (this.disposed) return null;
    const deer = this.reindeerById.get(targetId);
    if (!deer) return null;

    const treatName = REINDEER_TREATS[deer.treatIndex];
    deer.treatIndex = (deer.treatIndex + 1) % REINDEER_TREATS.length;
    deer.petTimer = PET_DURATION;
    deer.pawTimer = 0; // cancel idle paw so joyful prance takes over seamlessly

    // Burst golden holiday sparkles around brass-bell collar & branching antlers
    const cx = deer.position.x + Math.sin(deer.baseYaw) * 0.36;
    const cy = deer.position.y + 1.38;
    const cz = deer.position.z + Math.cos(deer.baseYaw) * 0.36;
    this.spawnSparkleBurst(cx, cy, cz, 22, 0.28, 1.25);

    // Happy twin frosty nostril breath wisps
    this.emitReindeerNostrilBreath(deer, 0.30);

    return {
      name: deer.name,
      treatName,
      position: deer.interactPosition.clone(),
    };
  }

  public update(
    dt: number,
    elapsed: number,
    playerPos: THREE.Vector3,
    windStrength: number,
  ): void {
    if (this.disposed) return;

    const stepDt = Math.min(Math.max(dt, 0), MAX_DT);
    const windDirX = this.shaders.uniforms.windDirection.value.x;
    const windDirZ = this.shaders.uniforms.windDirection.value.y;

    this.updateReindeer(stepDt, elapsed, playerPos, windStrength);
    this.updateRobins(stepDt, elapsed, playerPos, windStrength);
    this.updateParticles(
      stepDt,
      elapsed,
      windDirX * windStrength,
      windDirZ * windStrength,
    );
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (let i = 0; i < this.ownedGeometries.length; i++) {
      this.ownedGeometries[i].dispose();
    }
    this.ownedGeometries.length = 0;

    for (let i = 0; i < this.prims.all.length; i++) {
      this.prims.all[i].dispose();
    }

    for (let i = 0; i < this.ownedTextures.length; i++) {
      this.ownedTextures[i].dispose();
    }
    this.ownedTextures.length = 0;

    for (let i = 0; i < this.ownedMaterials.length; i++) {
      this.ownedMaterials[i].dispose();
    }
    this.ownedMaterials.length = 0;

    this.particleGeo.dispose();
    this.particleMat.dispose();
    this.reindeerById.clear();
    this.reindeer.length = 0;
    this.robins.length = 0;
    this.group.clear();
  }

  // -------------------------------------------------------------------------
  // TSL Material Builders (three/webgpu + three/tsl ONLY)
  // -------------------------------------------------------------------------

  private createFurVertexMaterial(
    furNormal: THREE.DataTexture,
    furGrain: THREE.DataTexture,
  ): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaFurVertex';
    mat.roughness = 0.84;
    mat.metalness = 0.01;
    mat.side = THREE.FrontSide;
    mat.normalMap = furNormal;
    mat.normalScale = new THREE.Vector2(0.28, 0.28);

    const grain = texture(furGrain, uv().mul(vec2(4.0, 4.0))).r.mul(0.18).add(0.91);
    const snowDust = smoothstep(0.78, 0.98, normalWorld.y)
      .mul(this.shaders.uniforms.snowCoverage)
      .mul(0.16);
    mat.colorNode = mix(vertexColor().rgb.mul(grain), vec3(0.93, 0.96, 1.0), snowDust);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    const warmCoatScatter = vertexColor().rgb.mul(vec3(0.065, 0.042, 0.025)).mul(ndotv);
    mat.emissiveNode = this.shaders.uniforms.ambientTint.rgb
      .mul(rim)
      .mul(0.09)
      .add(warmCoatScatter);

    return mat;
  }

  private createSmoothVertexMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaSmoothVertex';
    mat.roughness = 0.54;
    mat.metalness = 0.02;
    mat.side = THREE.FrontSide;

    const frostTip = smoothstep(0.84, 0.99, normalWorld.y)
      .mul(this.shaders.uniforms.snowCoverage)
      .mul(0.08);
    mat.colorNode = mix(vertexColor().rgb, vec3(0.94, 0.97, 1.0), frostTip);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    mat.emissiveNode = this.shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.08);

    return mat;
  }

  private createHarnessVelvetMaterial(
    furNormal: THREE.DataTexture,
  ): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaHarnessVelvet';
    mat.color = new THREE.Color(0xa61524);
    mat.roughness = 0.74;
    mat.metalness = 0.03;
    mat.side = THREE.FrontSide;
    mat.normalMap = furNormal;
    mat.normalScale = new THREE.Vector2(0.18, 0.18);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const velvetSheen = vec3(0.65, 0.12, 0.15).mul(oneMinus.mul(oneMinus)).mul(0.22);
    const ambientRim = this.shaders.uniforms.ambientTint.rgb
      .mul(oneMinus.mul(oneMinus).mul(oneMinus))
      .mul(0.09);
    mat.emissiveNode = ambientRim.add(velvetSheen);

    return mat;
  }

  private createLeatherMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaBurgundyLeather';
    mat.color = new THREE.Color(0x4e1920);
    mat.roughness = 0.54;
    mat.metalness = 0.05;
    mat.side = THREE.FrontSide;

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    mat.emissiveNode = this.shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.06);

    return mat;
  }

  private createEyeGlossMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaEyeGloss';
    mat.color = new THREE.Color(0x130e10);
    mat.roughness = 0.04;
    mat.metalness = 0.08;
    mat.side = THREE.FrontSide;

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const glintDir = normalize(viewDir.add(vec3(0.26, 0.44, 0.16)));
    const glint = smoothstep(0.90, 0.985, dot(normalWorld, glintDir));
    mat.emissiveNode = vec3(1.25, 1.15, 0.98).mul(glint);

    return mat;
  }

  private createRudolphNoseMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaRudolphRubyNose';
    mat.color = new THREE.Color(0xc91622);
    mat.roughness = 0.22;
    mat.metalness = 0.04;
    mat.side = THREE.FrontSide;

    // Warm pulsing ruby-gold glow calibrated to shimmer richly without harsh bloom blowout
    const slowPulse = sin(this.shaders.uniforms.time.mul(2.35)).mul(0.14).add(0.86);
    const shimmer = sin(this.shaders.uniforms.time.mul(5.8)).mul(0.04).add(0.96);
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const coreRuby = vec3(1.24, 0.15, 0.08).mul(ndotv.mul(0.55).add(0.45));
    const goldHalo = vec3(0.46, 0.20, 0.04).mul(float(1.0).sub(ndotv));
    const petBoost = float(1.0).add(this.uRudolphBoost.mul(0.52));
    mat.emissiveNode = coreRuby.add(goldHalo).mul(slowPulse).mul(shimmer).mul(petBoost);

    return mat;
  }

  private createTrackedMesh(
    bucket: SculptBucket,
    material: THREE.Material,
    name: string,
    withVertexColors: boolean,
    castShadow: boolean,
    receiveShadow: boolean,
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
  // 1. Articulated Holiday Reindeer Pair ("Rudolph" & "Dasher") + Sleigh Traces
  // -------------------------------------------------------------------------

  private buildReindeerTeamAndHarness(): void {
    const fwdX = Math.sin(SLEIGH_YAW);
    const fwdZ = Math.cos(SLEIGH_YAW);
    const rightX = Math.cos(SLEIGH_YAW);
    const rightZ = -Math.sin(SLEIGH_YAW);

    const sleighY = this.world.groundSampler(SLEIGH_X, SLEIGH_Z).height;

    const rudolphPalette: ReindeerCoatPalette = {
      coatPrimary: 0x723d23, // warmer mahogany chestnut
      coatDark: 0x522815,
      coatWarm: 0x8e5333,
      ruffCream: 0xf0e7d6,
      muzzlePale: 0xe6d6be,
      hoofDark: 0x221b17,
      antlerBase: 0x7a593a,
      antlerTip: 0xe8dac0,
      saddleColor: 0xa41626,
      saddleTrim: 0xdcb156,
    };

    const dasherPalette: ReindeerCoatPalette = {
      coatPrimary: 0x855533, // richer alpine fawn
      coatDark: 0x613a1f,
      coatWarm: 0xa3714a,
      ruffCream: 0xf3ecde,
      muzzlePale: 0xe9dcc6,
      hoofDark: 0x241d18,
      antlerBase: 0x6f5035,
      antlerTip: 0xe3d3b6,
      saddleColor: 0x1e4d36,
      saddleTrim: 0xdcb156,
    };

    const specs: Array<{
      id: string;
      name: string;
      label: string;
      prompt: string;
      isRudolph: boolean;
      sideSign: 1 | -1;
      idleHeadYaw: number;
      phase: number;
      palette: ReindeerCoatPalette;
    }> = [
      {
        id: 'Interact_Reindeer_Rudolph',
        name: 'Rudolph',
        label: 'Rudolph the Red-Nosed Reindeer',
        prompt: 'Press E to pet & feed Rudolph',
        isRudolph: true,
        sideSign: 1,
        idleHeadYaw: 0.24, // warm welcoming look toward South Entrance & Santa
        phase: 0.4,
        palette: rudolphPalette,
      },
      {
        id: 'Interact_Reindeer_Dasher',
        name: 'Dasher',
        label: 'Dasher the Holiday Reindeer',
        prompt: 'Press E to pet & feed Dasher',
        isRudolph: false,
        sideSign: -1,
        idleHeadYaw: 0.16, // friendly gentle glance toward Rudolph & arriving guests
        phase: 2.35,
        palette: dasherPalette,
      },
    ];

    const traceLeatherB = new SculptBucket();
    const traceBrassB = new SculptBucket();

    for (let i = 0; i < specs.length; i++) {
      const spec = specs[i];
      const lat = spec.sideSign * HARNESS_LATERAL_HALF_SPAN;
      const wx = SLEIGH_X + fwdX * HARNESS_FORWARD_OFFSET + rightX * lat;
      const wz = SLEIGH_Z + fwdZ * HARNESS_FORWARD_OFFSET + rightZ * lat;
      const wy = this.world.groundSampler(wx, wz).height;

      const actor = this.buildSingleReindeer(
        spec.id,
        spec.name,
        spec.isRudolph,
        spec.sideSign < 0, // Dasher paws with inner (+X) front leg for wide clearance
        wx,
        wy,
        wz,
        SLEIGH_YAW,
        spec.idleHeadYaw,
        spec.phase,
        spec.palette,
      );

      this.reindeer.push(actor);
      this.reindeerById.set(actor.id, actor);
      this.reindeerPositions.push(actor.position);

      this.colliders.push({
        id: `UCX_Reindeer_${spec.name}`,
        kind: 'cylinder',
        center: new THREE.Vector3(wx, wy + 0.9, wz),
        radius: 0.58,
        halfHeight: 0.95,
      });

      this.interactables.push({
        id: spec.id,
        kind: 'reindeer',
        label: spec.label,
        prompt: spec.prompt,
        position: actor.interactPosition,
        radius: 3.4,
        object: actor.root,
      });

      // Connect subtle taut burgundy leather harness traces + gleaming brass rings
      // neatly along each reindeer's outer & inner flanks (above legs!) back to
      // Santa's sleigh front crossbar at local (x in [-0.44..+0.44], y=0.56, z=0.98).
      this.addHarnessTracesForReindeer(
        traceLeatherB,
        traceBrassB,
        wx,
        wy,
        wz,
        sleighY,
        spec.sideSign,
        fwdX,
        fwdZ,
        rightX,
        rightZ,
      );
    }

    // Center brass ring coupling on the sleigh crossbar + merged trace meshes
    const cbCenterX = SLEIGH_X + fwdX * SLEIGH_CROSSBAR_LOCAL_Z;
    const cbCenterZ = SLEIGH_Z + fwdZ * SLEIGH_CROSSBAR_LOCAL_Z;
    traceBrassB.add(
      this.prims.torusThick,
      cbCenterX,
      sleighY + SLEIGH_CROSSBAR_LOCAL_Y,
      cbCenterZ,
      0.032,
      0.032,
      0.032,
      0,
      SLEIGH_YAW + Math.PI * 0.5,
      0,
    );

    const traceMesh = this.createTrackedMesh(
      traceLeatherB,
      this.leatherMat,
      'Reindeer_HarnessTraces',
      false,
      false,
      true,
    );
    const traceRingMesh = this.createTrackedMesh(
      traceBrassB,
      this.shaders.materials.brushedBrass,
      'Reindeer_HarnessBrassRings',
      false,
      false,
      true,
    );
    if (traceMesh) {
      traceMesh.updateMatrix();
      traceMesh.matrixAutoUpdate = false;
      this.group.add(traceMesh);
    }
    if (traceRingMesh) {
      traceRingMesh.updateMatrix();
      traceRingMesh.matrixAutoUpdate = false;
      this.group.add(traceRingMesh);
    }
  }

  private addHarnessTracesForReindeer(
    leatherB: SculptBucket,
    brassB: SculptBucket,
    deerX: number,
    deerY: number,
    deerZ: number,
    sleighY: number,
    sideSign: 1 | -1,
    fwdX: number,
    fwdZ: number,
    rightX: number,
    rightZ: number,
  ): void {
    // Two flank straps per reindeer: outer flank (+sideSign*0.205) & inner flank (-sideSign*0.205)
    // Mounted high along the barrel flank (y=0.98 -> 0.94 -> 0.56) completely clear of all 4 legs!
    const flankOffsets: Array<{ flankLocalX: number; crossbarLocalX: number }> = [
      {
        flankLocalX: sideSign * 0.205,
        crossbarLocalX: sideSign * 0.42,
      },
      {
        flankLocalX: -sideSign * 0.205,
        crossbarLocalX: sideSign * 0.16,
      },
    ];

    for (let i = 0; i < flankOffsets.length; i++) {
      const { flankLocalX, crossbarLocalX } = flankOffsets[i];

      // 1. Collar brass ring anchor (snug on crimson velvet collar flanks at z=+0.34, y=1.09)
      const collarSideX = flankLocalX > 0 ? 0.185 : -0.185;
      const p0 = new THREE.Vector3(
        deerX + fwdX * 0.34 + rightX * collarSideX,
        deerY + 1.09,
        deerZ + fwdZ * 0.34 + rightZ * collarSideX,
      );
      // 2. Mid-girth brass flank loop (snug on outer ribcage, z=-0.04, y=0.96)
      const p1 = new THREE.Vector3(
        deerX - fwdX * 0.04 + rightX * (flankLocalX * 1.03),
        deerY + 0.96,
        deerZ - fwdZ * 0.04 + rightZ * (flankLocalX * 1.03),
      );
      // 3. Rear flank breeching loop (behind hip & above hock, z=-0.34, y=0.91)
      const p2 = new THREE.Vector3(
        deerX - fwdX * 0.34 + rightX * (flankLocalX * 1.01),
        deerY + 0.91,
        deerZ - fwdZ * 0.34 + rightZ * (flankLocalX * 1.01),
      );
      // 5. Sleigh front brass crossbar hitch point
      const p4 = new THREE.Vector3(
        SLEIGH_X + fwdX * SLEIGH_CROSSBAR_LOCAL_Z + rightX * crossbarLocalX,
        sleighY + SLEIGH_CROSSBAR_LOCAL_Y,
        SLEIGH_Z + fwdZ * SLEIGH_CROSSBAR_LOCAL_Z + rightZ * crossbarLocalX,
      );
      // 4. Midpoint between rear flank & crossbar with natural gentle leather tension sag (-0.025m)
      const p3 = new THREE.Vector3(
        (p2.x + p4.x) * 0.5,
        (p2.y + p4.y) * 0.5 - 0.024,
        (p2.z + p4.z) * 0.5,
      );

      const strapGeo = buildTaperedSplineTube(
        [p0, p1, p2, p3, p4],
        0.0115,
        0.0105,
        14,
        5,
        1.0,
      );
      leatherB.add(strapGeo, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

      // Gleaming brass hitch rings at collar, flank guide loop, and sleigh crossbar
      brassB.add(
        this.prims.torusThin,
        p0.x,
        p0.y,
        p0.z,
        0.024,
        0.024,
        0.024,
        0,
        SLEIGH_YAW,
        0,
      );
      brassB.add(
        this.prims.torusThin,
        p1.x,
        p1.y,
        p1.z,
        0.022,
        0.022,
        0.022,
        0,
        SLEIGH_YAW,
        0,
      );
      brassB.add(
        this.prims.torusThick,
        p4.x,
        p4.y,
        p4.z,
        0.028,
        0.028,
        0.028,
        0,
        SLEIGH_YAW + Math.PI * 0.5,
        0,
      );
    }
  }

  private buildSingleReindeer(
    id: string,
    name: string,
    isRudolph: boolean,
    pawLeftOnly: boolean,
    x: number,
    y: number,
    z: number,
    baseYaw: number,
    idleHeadYaw: number,
    phase: number,
    pal: ReindeerCoatPalette,
  ): ReindeerActor {
    const root = new THREE.Group();
    root.name = `Reindeer_${name}`;
    root.position.set(x, y, z);
    root.rotation.y = baseYaw;
    this.group.add(root);

    // --- 1. Sculpted Torso / Barrel / Chest Ruff / Festive Saddle Blanket ---
    const bodyPivot = new THREE.Group();
    bodyPivot.name = `Reindeer_${name}_BodyPivot`;
    bodyPivot.position.set(0, 0.96, 0);
    root.add(bodyPivot);

    const torsoFurB = new SculptBucket();
    const torsoBrassB = new SculptBucket();
    const torsoLeatherB = new SculptBucket();

    // Deep muscular chest & brisket
    torsoFurB.add(this.prims.sphere12, 0, -0.01, 0.27, 0.178, 0.215, 0.23, 0, 0, 0, pal.coatPrimary);
    // Subtle reindeer withers shoulder arch
    torsoFurB.add(this.prims.sphere8, 0, 0.13, 0.23, 0.132, 0.118, 0.185, 0, 0, 0, pal.coatDark);
    // Main ribcage barrel (warm tawny flank tone + darker spine ridge)
    torsoFurB.add(this.prims.sphere12, 0, 0.01, -0.02, 0.172, 0.198, 0.295, 0, 0, 0, pal.coatWarm);
    torsoFurB.add(this.prims.capsule8, 0, 0.145, -0.02, 0.155, 0.42, 0.115, Math.PI * 0.5, 0, 0, pal.coatDark);
    // Sleek athletic flank transition into rounded hindquarters
    torsoFurB.add(this.prims.sphere8, 0, -0.03, -0.20, 0.152, 0.165, 0.19, 0, 0, 0, pal.coatPrimary);
    torsoFurB.add(this.prims.sphere12, 0, 0.035, -0.34, 0.170, 0.196, 0.215, 0, 0, 0, pal.coatPrimary);
    // Classic caribou creamy-snowy rump patch
    torsoFurB.add(this.prims.sphere8, 0, 0.015, -0.495, 0.118, 0.125, 0.085, 0, 0, 0, pal.ruffCream);
    // Soft creamy snowy underbelly & lush tufted brisket ruff
    torsoFurB.add(this.prims.sphere8, 0, -0.165, 0.02, 0.125, 0.068, 0.34, 0, 0, 0, pal.ruffCream);
    torsoFurB.add(this.prims.sphere12, 0, -0.04, 0.40, 0.145, 0.165, 0.125, 0, 0, 0, pal.ruffCream);
    torsoFurB.add(this.prims.sphere8, 0, -0.135, 0.36, 0.105, 0.095, 0.11, 0, 0, 0, pal.ruffCream);
    torsoFurB.add(this.prims.sphere8, 0.075, -0.03, 0.39, 0.078, 0.11, 0.088, 0, 0, -0.2, pal.ruffCream);
    torsoFurB.add(this.prims.sphere8, -0.075, -0.03, 0.39, 0.078, 0.11, 0.088, 0, 0, 0.2, pal.ruffCream);

    // Festive embroidered holiday saddle blanket draped neatly across mid-back
    torsoFurB.add(this.prims.cyl10, 0, 0.055, -0.04, 0.184, 0.38, 0.178, Math.PI * 0.5, 0, 0, pal.saddleColor);
    torsoFurB.add(this.prims.box, 0.178, -0.02, -0.04, 0.018, 0.17, 0.38, 0, 0, 0.14, pal.saddleColor);
    torsoFurB.add(this.prims.box, -0.178, -0.02, -0.04, 0.018, 0.17, 0.38, 0, 0, -0.14, pal.saddleColor);
    // Golden festive blanket trim piping
    torsoFurB.add(this.prims.box, 0.185, -0.105, -0.04, 0.016, 0.024, 0.39, 0, 0, 0.14, pal.saddleTrim);
    torsoFurB.add(this.prims.box, -0.185, -0.105, -0.04, 0.016, 0.024, 0.39, 0, 0, -0.14, pal.saddleTrim);

    // Burgundy leather belly girth & breeching harness straps wrapping cleanly around barrel
    torsoLeatherB.add(this.prims.torusThin, 0, 0.0, -0.04, 0.188, 0.205, 0.14, 0, 0, 0);
    torsoLeatherB.add(this.prims.torusThin, 0, 0.02, -0.34, 0.176, 0.196, 0.12, 0.18, 0, 0);
    // Tiny brass saddle-pad rosette studs on both flanks
    torsoBrassB.add(this.prims.sphere8, 0.192, 0.0, -0.04, 0.020, 0.020, 0.012);
    torsoBrassB.add(this.prims.sphere8, -0.192, 0.0, -0.04, 0.020, 0.020, 0.012);

    const torsoMesh = this.createTrackedMesh(
      torsoFurB,
      this.furVertexMat,
      `Reindeer_${name}_Torso`,
      true,
      true, // main reindeer body casts soft shadow!
      true,
    )!;
    bodyPivot.add(torsoMesh);

    const torsoLeatherMesh = this.createTrackedMesh(
      torsoLeatherB,
      this.leatherMat,
      `Reindeer_${name}_Girth`,
      false,
      false,
      true,
    );
    const torsoBrassMesh = this.createTrackedMesh(
      torsoBrassB,
      this.shaders.materials.brushedBrass,
      `Reindeer_${name}_SaddleStuds`,
      false,
      false,
      true,
    );
    if (torsoLeatherMesh) bodyPivot.add(torsoLeatherMesh);
    if (torsoBrassMesh) bodyPivot.add(torsoBrassMesh);

    // --- 2. Articulated Fluffy White-Tipped Tail ---
    const tailPivot = new THREE.Group();
    tailPivot.name = `Reindeer_${name}_TailPivot`;
    tailPivot.position.set(0, 0.10, -0.50);
    bodyPivot.add(tailPivot);
    {
      const tailB = new SculptBucket();
      tailB.add(this.prims.sphere8, 0, 0.02, -0.05, 0.044, 0.042, 0.068, 0.35, 0, 0, pal.coatPrimary);
      tailB.add(this.prims.sphere8, 0, 0.03, -0.105, 0.048, 0.046, 0.062, 0.42, 0, 0, pal.ruffCream);
      tailB.add(this.prims.cone8, 0, 0.045, -0.155, 0.036, 0.068, 0.036, -1.15, 0, 0, pal.ruffCream);
      const tailMesh = this.createTrackedMesh(
        tailB,
        this.furVertexMat,
        `Reindeer_${name}_Tail`,
        true,
        false,
        true,
      );
      if (tailMesh) tailPivot.add(tailMesh);
    }

    // --- 3. Four Articulated Legs (Root-mounted so planted hooves never slide/float) ---
    const frontLeft = this.buildFrontLeg(name, 'L', 0.114, 0.80, 0.285, pal);
    const frontRight = this.buildFrontLeg(name, 'R', -0.114, 0.80, 0.285, pal);
    root.add(frontLeft.upper);
    root.add(frontRight.upper);

    const hindLegL = this.buildHindLeg(name, 'L', 0.118, 0.82, -0.32, pal);
    const hindLegR = this.buildHindLeg(name, 'R', -0.118, 0.82, -0.32, pal);
    root.add(hindLegL);
    root.add(hindLegR);

    // --- 4. Articulated Arched Neck + Crimson Velvet Collar + 5 Brass Jingle Bells ---
    const neckPivot = new THREE.Group();
    neckPivot.name = `Reindeer_${name}_NeckPivot`;
    neckPivot.position.set(0, 0.10, 0.32);
    bodyPivot.add(neckPivot);
    {
      const neckFurB = new SculptBucket();
      const collarVelvetB = new SculptBucket();
      const collarBrassB = new SculptBucket();
      const collarLeatherB = new SculptBucket();

      // Gracefully arched muscular reindeer neck rising forward-up
      const neckTube = buildTaperedSplineTube(
        [
          new THREE.Vector3(0, -0.05, -0.04),
          new THREE.Vector3(0, 0.11, 0.05),
          new THREE.Vector3(0, 0.27, 0.13),
          new THREE.Vector3(0, 0.42, 0.20),
        ],
        0.118,
        0.072,
        10,
        10,
        0.95,
        pal.coatPrimary,
        pal.coatWarm,
      );
      neckFurB.add(neckTube, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

      // Lush cascading snowy-cream winter throat mane / ruff tufts
      neckFurB.add(this.prims.sphere12, 0, 0.06, 0.115, 0.115, 0.13, 0.095, 0.32, 0, 0, pal.ruffCream);
      neckFurB.add(this.prims.sphere8, 0, 0.175, 0.155, 0.088, 0.105, 0.078, 0.35, 0, 0, pal.ruffCream);
      neckFurB.add(this.prims.sphere8, 0, 0.285, 0.195, 0.066, 0.082, 0.062, 0.35, 0, 0, pal.ruffCream);

      // Festive crimson velvet harness collar encircling the lower neck cleanly
      const collarY = 0.085;
      const collarZ = 0.042;
      const collarTiltX = 0.56;
      collarVelvetB.add(
        this.prims.torusThick,
        0,
        collarY,
        collarZ,
        0.138,
        0.152,
        0.14,
        collarTiltX + Math.PI * 0.5,
        0,
        0,
      );
      // Burgundy leather reinforcement strap on collar crest
      collarLeatherB.add(
        this.prims.torusThin,
        0,
        collarY + 0.008,
        collarZ - 0.004,
        0.156,
        0.168,
        0.14,
        collarTiltX + Math.PI * 0.5,
        0,
        0,
      );
      // 5 gleaming shimmering brass jingle bells spaced cleanly along front & lower flanks of collar
      const bellAngles = [-1.18, -0.58, 0.0, 0.58, 1.18];
      for (let bi = 0; bi < bellAngles.length; bi++) {
        const ang = bellAngles[bi];
        const bx = Math.sin(ang) * 0.158;
        const fwdCos = Math.cos(ang);
        const by = collarY - 0.042 - fwdCos * 0.068;
        const bz = collarZ + 0.04 + fwdCos * 0.128;
        const bellR = bi === 2 ? 0.029 : 0.024; // slightly larger hero center bell
        collarBrassB.add(this.prims.sphere8, bx, by, bz, bellR, bellR * 1.04, bellR);
        collarBrassB.add(
          this.prims.torusThin,
          bx,
          by,
          bz,
          bellR * 1.04,
          bellR * 1.04,
          bellR * 0.85,
          Math.PI * 0.5,
          0,
          0,
        );
        // Tiny mounting loop connecting bell to velvet collar
        collarBrassB.add(
          this.prims.torusThin,
          bx,
          by + bellR * 1.15,
          bz - 0.008,
          0.010,
          0.010,
          0.010,
          0,
          ang,
          0,
        );
      }

      const neckMesh = this.createTrackedMesh(
        neckFurB,
        this.furVertexMat,
        `Reindeer_${name}_Neck`,
        true,
        false,
        true,
      );
      const collarMesh = this.createTrackedMesh(
        collarVelvetB,
        this.harnessVelvetMat,
        `Reindeer_${name}_Collar`,
        false,
        false,
        true,
      );
      const collarStrapMesh = this.createTrackedMesh(
        collarLeatherB,
        this.leatherMat,
        `Reindeer_${name}_CollarStrap`,
        false,
        false,
        true,
      );
      const bellsMesh = this.createTrackedMesh(
        collarBrassB,
        this.shaders.materials.brushedBrass,
        `Reindeer_${name}_JingleBells`,
        false,
        false,
        true,
      );
      if (neckMesh) neckPivot.add(neckMesh);
      if (collarMesh) neckPivot.add(collarMesh);
      if (collarStrapMesh) neckPivot.add(collarStrapMesh);
      if (bellsMesh) neckPivot.add(bellsMesh);
    }

    // --- 5. Articulated Head + Glossy Eyes + Twitching Ears + Branching Antlers + Rudolph Nose ---
    const headPivot = new THREE.Group();
    headPivot.name = `Reindeer_${name}_HeadPivot`;
    headPivot.position.set(0, 0.41, 0.195);
    neckPivot.add(headPivot);

    const headFurB = new SculptBucket();
    const headSmoothB = new SculptBucket();
    const headEyeB = new SculptBucket();
    const headLeatherB = new SculptBucket();
    const headBrassB = new SculptBucket();

    // Sculpted cranium, warm cheekbones & brow
    headFurB.add(this.prims.sphere12, 0, 0.045, 0.032, 0.092, 0.094, 0.112, 0, 0, 0, pal.coatPrimary);
    headFurB.add(this.prims.sphere8, 0, 0.072, 0.068, 0.072, 0.056, 0.082, 0.2, 0, 0, pal.coatWarm);
    headFurB.add(this.prims.sphere8, 0.052, 0.012, 0.088, 0.052, 0.054, 0.074, 0, 0, 0, pal.coatWarm);
    headFurB.add(this.prims.sphere8, -0.052, 0.012, 0.088, 0.052, 0.054, 0.074, 0, 0, 0, pal.coatWarm);

    // Graceful tapered deer snout / muzzle sloping gently downward-forward
    headFurB.add(this.prims.taperCyl8, 0, 0.008, 0.168, 0.066, 0.185, 0.058, 1.72, 0, 0, pal.coatWarm);
    headFurB.add(this.prims.sphere8, 0, -0.015, 0.245, 0.048, 0.044, 0.058, 0, 0, 0, pal.muzzlePale);
    // Soft pale lower jaw & creamy chin
    headFurB.add(this.prims.sphere8, 0, -0.038, 0.165, 0.046, 0.034, 0.095, 0.12, 0, 0, pal.muzzlePale);
    headFurB.add(this.prims.sphere8, 0, -0.034, 0.242, 0.034, 0.024, 0.042, 0, 0, 0, pal.ruffCream);

    // Subtle soft pale cream eye-ring highlights
    headFurB.add(this.prims.sphere8, 0.064, 0.046, 0.092, 0.025, 0.026, 0.020, 0, 0.3, 0, pal.muzzlePale);
    headFurB.add(this.prims.sphere8, -0.064, 0.046, 0.092, 0.025, 0.026, 0.020, 0, -0.3, 0, pal.muzzlePale);

    // Expressive large glossy dark deer eyes with warm lantern catchlights
    headEyeB.add(this.prims.sphere8, 0.069, 0.046, 0.098, 0.0205, 0.0215, 0.0185);
    headEyeB.add(this.prims.sphere8, -0.069, 0.046, 0.098, 0.0205, 0.0215, 0.0185);

    // Subtle dark nostrils on snout sides (exact origin of cold-air breath wisps!)
    headSmoothB.add(this.prims.sphere8, 0.024, -0.022, 0.272, 0.010, 0.008, 0.009, 0, 0, 0, pal.hoofDark);
    headSmoothB.add(this.prims.sphere8, -0.024, -0.022, 0.272, 0.010, 0.008, 0.009, 0, 0, 0, pal.hoofDark);

    // Elegant burgundy leather holiday halter headstall + tiny cheek brass rings
    headLeatherB.add(this.prims.torusThin, 0, -0.008, 0.195, 0.056, 0.054, 0.08, 0.18, 0, 0);
    headLeatherB.add(this.prims.torusThin, 0, 0.058, 0.042, 0.094, 0.096, 0.08, 1.15, 0, 0);
    headBrassB.add(this.prims.torusThin, 0.058, -0.006, 0.186, 0.014, 0.014, 0.014, 0, Math.PI * 0.5, 0);
    headBrassB.add(this.prims.torusThin, -0.058, -0.006, 0.186, 0.014, 0.014, 0.014, 0, Math.PI * 0.5, 0);

    // Sculpted Branching Ivory-Wood Antlers (main beam + 3 tines per side!)
    this.addBranchingAntlers(headSmoothB, pal, isRudolph ? 1.0 : 0.94);

    // Dasher's velvety dark deer nose (Rudolph gets his iconic glowing ruby nose mesh below!)
    if (!isRudolph) {
      headSmoothB.add(this.prims.sphere8, 0, -0.011, 0.283, 0.029, 0.024, 0.024, 0, 0, 0, 0x2a1c17);
    }

    const headParts: Array<THREE.Mesh | null> = [
      this.createTrackedMesh(headFurB, this.furVertexMat, `Reindeer_${name}_HeadFur`, true, false, true),
      this.createTrackedMesh(headSmoothB, this.smoothVertexMat, `Reindeer_${name}_Antlers`, true, false, true),
      this.createTrackedMesh(headEyeB, this.eyeGlossMat, `Reindeer_${name}_Eyes`, false, false, false),
      this.createTrackedMesh(headLeatherB, this.leatherMat, `Reindeer_${name}_Halter`, false, false, true),
      this.createTrackedMesh(headBrassB, this.shaders.materials.brushedBrass, `Reindeer_${name}_HalterRings`, false, false, true),
    ];
    for (let i = 0; i < headParts.length; i++) {
      const m = headParts[i];
      if (m) headPivot.add(m);
    }

    // Rudolph's Iconic Glowing Ruby Nose + subtle warm rosy snout light
    let rudolphLight: THREE.PointLight | null = null;
    if (isRudolph) {
      const noseB = new SculptBucket();
      noseB.add(this.prims.sphere12, 0, -0.009, 0.288, 0.036, 0.033, 0.034);
      const noseMesh = this.createTrackedMesh(
        noseB,
        this.rudolphNoseMat,
        'Reindeer_Rudolph_RubyNose',
        false,
        false,
        false,
      );
      if (noseMesh) headPivot.add(noseMesh);

      rudolphLight = new THREE.PointLight(0xff3e2a, 0.42, 2.2, 2.1);
      rudolphLight.name = 'Reindeer_Rudolph_NoseLight';
      rudolphLight.position.set(0, -0.006, 0.34);
      rudolphLight.castShadow = false;
      headPivot.add(rudolphLight);
    }

    // Blinking eyelids (hidden ~96% of frames -> near-zero draw overhead!)
    const eyelidPivot = new THREE.Group();
    eyelidPivot.name = `Reindeer_${name}_Eyelids`;
    eyelidPivot.position.set(0, 0.046, 0.098);
    eyelidPivot.visible = false;
    headPivot.add(eyelidPivot);
    {
      const lidB = new SculptBucket();
      lidB.add(this.prims.sphere8, 0.069, 0, 0, 0.0225, 0.022, 0.0205, 0, 0, 0, pal.coatWarm);
      lidB.add(this.prims.sphere8, -0.069, 0, 0, 0.0225, 0.022, 0.0205, 0, 0, 0, pal.coatWarm);
      const lidMesh = this.createTrackedMesh(
        lidB,
        this.furVertexMat,
        `Reindeer_${name}_EyelidMesh`,
        true,
        false,
        false,
      );
      if (lidMesh) eyelidPivot.add(lidMesh);
    }

    // Articulated Twitching Left & Right Ears
    const earL = this.buildReindeerEar(name, 'L', 1, pal);
    const earR = this.buildReindeerEar(name, 'R', -1, pal);
    headPivot.add(earL);
    headPivot.add(earR);

    return {
      id,
      name,
      isRudolph,
      pawLeftOnly,
      root,
      bodyPivot,
      torsoMesh,
      neckPivot,
      headPivot,
      eyelidPivot,
      earL,
      earR,
      tailPivot,
      frontLegL: frontLeft.upper,
      frontShinL: frontLeft.lower,
      frontLegR: frontRight.upper,
      frontShinR: frontRight.lower,
      hindLegL,
      hindLegR,
      rudolphLight,
      position: new THREE.Vector3(x, y, z),
      interactPosition: new THREE.Vector3(x, y + 1.25, z),
      baseYaw,
      idleHeadYaw,
      phase,
      headYaw: idleHeadYaw * 0.65,
      headPitch: 0.04,
      neckYaw: idleHeadYaw * 0.35,
      neckPitch: 0,
      gazeYaw: idleHeadYaw,
      gazePitch: 0.04,
      gazeHoldTimer: 2.2 + this.rng() * 2.4,
      blinkTimer: 1.4 + this.rng() * 2.8,
      earTwitchL: 0,
      earTwitchR: 0,
      earCooldownL: 1.8 + this.rng() * 2.6,
      earCooldownR: 2.4 + this.rng() * 2.8,
      tailFlickTimer: 0,
      tailCooldown: 2.2 + this.rng() * 3.0,
      pawTimer: 0,
      pawCooldown: isRudolph ? 4.2 : 7.8,
      pawUseLeft: pawLeftOnly || !isRudolph,
      pawPoofEmitted: false,
      breathTimer: isRudolph ? 1.1 : 2.5,
      petTimer: 0,
      treatIndex: isRudolph ? 0 : 1,
    };
  }

  private buildReindeerEar(
    name: string,
    sideLabel: 'L' | 'R',
    sideSign: 1 | -1,
    pal: ReindeerCoatPalette,
  ): THREE.Group {
    const ear = new THREE.Group();
    ear.name = `Reindeer_${name}_Ear${sideLabel}`;
    ear.position.set(sideSign * 0.072, 0.095, -0.012);
    ear.rotation.set(-0.18, sideSign * 0.25, -sideSign * 0.68);

    const earB = new SculptBucket();
    // Outer chestnut cupped leaf ear
    earB.add(this.prims.sphere8, 0, 0.068, -0.004, 0.032, 0.076, 0.018, 0, 0, 0, pal.coatPrimary);
    earB.add(this.prims.cone8, 0, 0.138, -0.004, 0.022, 0.044, 0.013, 0, 0, 0, pal.coatDark);
    // Warm pale inner-ear fur lining
    earB.add(this.prims.sphere8, 0, 0.064, 0.008, 0.021, 0.056, 0.010, 0, 0, 0, 0xe2cab8);

    const mesh = this.createTrackedMesh(
      earB,
      this.furVertexMat,
      `Reindeer_${name}_EarMesh${sideLabel}`,
      true,
      false,
      true,
    );
    if (mesh) ear.add(mesh);
    return ear;
  }

  private addBranchingAntlers(
    bucket: SculptBucket,
    pal: ReindeerCoatPalette,
    scale: number,
  ): void {
    for (const side of [-1, 1]) {
      const s = side * scale;
      const sy = scale;

      // Pedicle burr ring at crown base
      bucket.add(
        this.prims.torusThick,
        side * 0.038,
        0.116,
        0.004,
        0.020,
        0.020,
        0.018,
        Math.PI * 0.5,
        0,
        -side * 0.25,
        pal.antlerBase,
      );

      // Main sweeping antler beam: rises up, arches back/out, sweeps nobly forward at crown
      const mainBeam = buildTaperedSplineTube(
        [
          new THREE.Vector3(side * 0.038, 0.116, 0.004),
          new THREE.Vector3(s * 0.092, 0.215 * sy, -0.028 * sy),
          new THREE.Vector3(s * 0.185, 0.330 * sy, -0.052 * sy),
          new THREE.Vector3(s * 0.245, 0.455 * sy, 0.008 * sy),
          new THREE.Vector3(s * 0.215, 0.545 * sy, 0.105 * sy),
        ],
        0.0185,
        0.0065,
        12,
        6,
        0.85,
        pal.antlerBase,
        pal.antlerTip,
      );
      bucket.add(mainBeam, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

      // Tine 1: Brow tine sweeping forward above forehead
      const browTine = buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.080, 0.192 * sy, -0.018 * sy),
          new THREE.Vector3(s * 0.095, 0.238 * sy, 0.072 * sy),
          new THREE.Vector3(s * 0.068, 0.268 * sy, 0.155 * sy),
        ],
        0.013,
        0.0048,
        7,
        5,
        0.9,
        pal.antlerBase,
        pal.antlerTip,
      );
      bucket.add(browTine, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

      // Tine 2: Bez (mid-beam) tine curving gracefully forward & upward
      const bezTine = buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.172, 0.315 * sy, -0.048 * sy),
          new THREE.Vector3(s * 0.195, 0.392 * sy, 0.038 * sy),
          new THREE.Vector3(s * 0.165, 0.458 * sy, 0.125 * sy),
        ],
        0.0125,
        0.0045,
        7,
        5,
        0.9,
        pal.antlerBase,
        pal.antlerTip,
      );
      bucket.add(bezTine, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

      // Tine 3: Crown fork tine branching high off upper sweep
      const crownTine = buildTaperedSplineTube(
        [
          new THREE.Vector3(s * 0.235, 0.435 * sy, -0.005 * sy),
          new THREE.Vector3(s * 0.278, 0.515 * sy, -0.018 * sy),
          new THREE.Vector3(s * 0.292, 0.578 * sy, 0.026 * sy),
        ],
        0.011,
        0.0042,
        6,
        5,
        0.9,
        pal.antlerBase,
        pal.antlerTip,
      );
      bucket.add(crownTine, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
    }
  }

  private buildFrontLeg(
    name: string,
    sideLabel: 'L' | 'R',
    x: number,
    y: number,
    z: number,
    pal: ReindeerCoatPalette,
  ): { upper: THREE.Group; lower: THREE.Group } {
    const upper = new THREE.Group();
    upper.name = `Reindeer_${name}_FrontLeg${sideLabel}`;
    upper.position.set(x, y, z);

    // Upper shoulder + forearm extending y = 0 down to carpal knee at y = -0.38
    const upperB = new SculptBucket();
    upperB.add(this.prims.sphere8, 0, 0.0, 0, 0.068, 0.088, 0.072, 0, 0, 0, pal.coatPrimary);
    upperB.add(this.prims.taperCyl8, 0, -0.19, 0.004, 0.056, 0.38, 0.060, Math.PI, 0, 0, pal.coatPrimary);
    const upperMesh = this.createTrackedMesh(
      upperB,
      this.furVertexMat,
      `Reindeer_${name}_FrontUpper${sideLabel}`,
      true,
      false,
      true,
    );
    if (upperMesh) upper.add(upperMesh);

    // Articulated lower front leg (carpal knee -> cannon bone -> pale fetlock -> cloven hoof at y=-0.42)
    const lower = new THREE.Group();
    lower.name = `Reindeer_${name}_FrontShin${sideLabel}`;
    lower.position.set(0, -0.38, 0.004);
    upper.add(lower);

    const lowerFurB = new SculptBucket();
    const hoofB = new SculptBucket();
    lowerFurB.add(this.prims.sphere8, 0, 0, 0, 0.036, 0.038, 0.038, 0, 0, 0, pal.coatDark);
    lowerFurB.add(this.prims.taperCyl8, 0, -0.175, -0.002, 0.031, 0.34, 0.033, Math.PI, 0, 0, pal.coatDark);
    // Cozy pale snowy winter fetlock tuft above hoof
    lowerFurB.add(this.prims.sphere8, 0, -0.345, 0.006, 0.031, 0.030, 0.034, 0, 0, 0, pal.ruffCream);
    // Split cloven dark espresso-charcoal hooves resting flat at y = -0.42 (world y = 0.0)
    hoofB.add(this.prims.taperCyl8, -0.015, -0.392, 0.016, 0.018, 0.056, 0.029, 0.14, 0, 0, pal.hoofDark);
    hoofB.add(this.prims.taperCyl8, 0.015, -0.392, 0.016, 0.018, 0.056, 0.029, 0.14, 0, 0, pal.hoofDark);

    const lowerFurMesh = this.createTrackedMesh(
      lowerFurB,
      this.furVertexMat,
      `Reindeer_${name}_FrontLower${sideLabel}`,
      true,
      false,
      true,
    );
    const hoofMesh = this.createTrackedMesh(
      hoofB,
      this.smoothVertexMat,
      `Reindeer_${name}_FrontHoof${sideLabel}`,
      true,
      false,
      true,
    );
    if (lowerFurMesh) lower.add(lowerFurMesh);
    if (hoofMesh) lower.add(hoofMesh);

    return { upper, lower };
  }

  private buildHindLeg(
    name: string,
    sideLabel: 'L' | 'R',
    x: number,
    y: number,
    z: number,
    pal: ReindeerCoatPalette,
  ): THREE.Group {
    const leg = new THREE.Group();
    leg.name = `Reindeer_${name}_HindLeg${sideLabel}`;
    leg.position.set(x, y, z);

    const furB = new SculptBucket();
    const hoofB = new SculptBucket();

    // Sculpted deer hindquarters: muscular thigh -> backward-angled hock -> vertical cannon bone -> cloven hoof at y=-0.82
    furB.add(this.prims.sphere8, 0, 0.02, 0.01, 0.076, 0.115, 0.095, 0.18, 0, 0, pal.coatPrimary);
    furB.add(this.prims.taperCyl8, 0, -0.185, -0.039, 0.068, 0.378, 0.076, Math.PI + 0.208, 0, 0, pal.coatPrimary);
    // Iconic angular deer hock joint at (0, -0.37, -0.078)
    furB.add(this.prims.sphere8, 0, -0.37, -0.078, 0.038, 0.044, 0.046, 0, 0, 0, pal.coatDark);
    furB.add(this.prims.taperCyl8, 0, -0.558, -0.046, 0.032, 0.382, 0.034, Math.PI - 0.169, 0, 0, pal.coatDark);
    // Pale cream fetlock tuft
    furB.add(this.prims.sphere8, 0, -0.745, -0.014, 0.032, 0.030, 0.035, 0, 0, 0, pal.ruffCream);
    // Split cloven dark hooves flat at y = -0.82 (world y = 0.0)
    hoofB.add(this.prims.taperCyl8, -0.015, -0.792, 0.002, 0.018, 0.056, 0.029, 0.14, 0, 0, pal.hoofDark);
    hoofB.add(this.prims.taperCyl8, 0.015, -0.792, 0.002, 0.018, 0.056, 0.029, 0.14, 0, 0, pal.hoofDark);

    const furMesh = this.createTrackedMesh(
      furB,
      this.furVertexMat,
      `Reindeer_${name}_HindFur${sideLabel}`,
      true,
      false,
      true,
    );
    const hoofMesh = this.createTrackedMesh(
      hoofB,
      this.smoothVertexMat,
      `Reindeer_${name}_HindHoof${sideLabel}`,
      true,
      false,
      true,
    );
    if (furMesh) leg.add(furMesh);
    if (hoofMesh) leg.add(hoofMesh);

    return leg;
  }

  // -------------------------------------------------------------------------
  // 2. Two Cozy Alpine Winter Robins (European Redbreasts)
  // -------------------------------------------------------------------------

  private buildWinterRobins(): void {
    // Robin 1 ("Pippin"): Perched cleanly on the snow cap of Plaza Signpost_1!
    // Exact verified signpost cap height in both GLB and procedural worlds (zero floating).
    const isGlb = this.world.source.market === 'glb';
    const r1x = isGlb ? -3.60 : -3.40;
    const r1z = isGlb ? 5.20 : 8.80;
    const r1y = isGlb
      ? 2.665 // GLB Signpost_1 root snow cap top max.y = 2.67m
      : this.world.groundSampler(r1x, r1z).height + 2.94;

    this.robins.push(
      this.buildSingleRobin('Pippin', r1x, r1y, r1z, 0.72, 0.6),
    );

    // Robin 2 ("Bramble"): Perched near Stall 3 Toymaker on a handcrafted snow-blanketed
    // alpine cedar perch post grounded directly via world.groundSampler(x, z).height!
    const r2x = 5.45;
    const r2z = -9.85;
    const r2GroundY = this.world.groundSampler(r2x, r2z).height;
    const perchTopY = this.buildRobinPerchPost(r2x, r2GroundY, r2z);

    this.robins.push(
      this.buildSingleRobin('Bramble', r2x, perchTopY, r2z, -0.58, 3.1),
    );
  }

  private buildRobinPerchPost(x: number, groundY: number, z: number): number {
    const postGroup = new THREE.Group();
    postGroup.name = 'Robin_SnowyCedarPerch';
    postGroup.position.set(x, groundY, z);
    this.group.add(postGroup);

    const barkB = new SculptBucket();
    const snowB = new SculptBucket();
    const pineB = new SculptBucket();
    const berryB = new SculptBucket();

    // Weathered carved cedar bollard embedded 8cm into terrain so it never floats on slopes
    barkB.add(this.prims.cyl10, 0, 0.30, 0, 0.115, 0.76, 0.115);
    barkB.add(this.prims.cyl10, 0, 0.68, 0, 0.128, 0.045, 0.128); // carved cap lip
    // Soft snowdrift collar banked around the base + cozy snow pillow on top
    snowB.add(this.prims.sphere12, 0, 0.03, 0, 0.30, 0.14, 0.28);
    snowB.add(this.prims.sphere12, 0.06, 0.02, -0.05, 0.22, 0.11, 0.20);
    snowB.add(this.prims.sphere12, 0, 0.715, 0, 0.132, 0.062, 0.132);
    // Tiny evergreen pine sprig + 3 festive red holly berries tucked on front side
    pineB.add(this.prims.cone8, 0.06, 0.56, 0.11, 0.042, 0.12, 0.028, 0.65, 0.4, -0.45);
    pineB.add(this.prims.cone8, -0.05, 0.55, 0.11, 0.038, 0.11, 0.025, 0.62, -0.45, 0.42);
    berryB.add(this.prims.sphere8, 0.0, 0.59, 0.125, 0.015, 0.015, 0.015);
    berryB.add(this.prims.sphere8, 0.022, 0.578, 0.122, 0.013, 0.013, 0.013);
    berryB.add(this.prims.sphere8, -0.018, 0.576, 0.122, 0.013, 0.013, 0.013);

    const parts: Array<THREE.Mesh | null> = [
      this.createTrackedMesh(barkB, this.shaders.materials.firBark, 'RobinPerch_CedarPost', false, false, true),
      this.createTrackedMesh(snowB, this.shaders.materials.snow, 'RobinPerch_SnowCap', false, false, true),
      this.createTrackedMesh(pineB, this.shaders.materials.firNeedles, 'RobinPerch_PineSprig', false, false, true),
      this.createTrackedMesh(berryB, this.harnessVelvetMat, 'RobinPerch_HollyBerries', false, false, true),
    ];
    for (let i = 0; i < parts.length; i++) {
      const m = parts[i];
      if (m) {
        m.updateMatrix();
        m.matrixAutoUpdate = false;
        postGroup.add(m);
      }
    }
    postGroup.updateMatrix();
    postGroup.matrixAutoUpdate = false;

    this.colliders.push({
      id: 'UCX_RobinPerch_Stall3',
      kind: 'cylinder',
      center: new THREE.Vector3(x, groundY + 0.4, z),
      radius: 0.24,
      halfHeight: 0.45,
    });

    // Top of the cozy snow pillow sits at groundY + 0.772
    return groundY + 0.768;
  }

  private buildSingleRobin(
    name: string,
    x: number,
    y: number,
    z: number,
    baseYaw: number,
    phase: number,
  ): RobinActor {
    const root = new THREE.Group();
    root.name = `WinterRobin_${name}`;
    root.position.set(x, y, z);
    root.rotation.y = baseYaw;
    this.group.add(root);

    const bodyPivot = new THREE.Group();
    bodyPivot.name = `WinterRobin_${name}_BodyPivot`;
    root.add(bodyPivot);

    // Rich festive European Robin plumage colors
    const backBrown = 0x6c5138;
    const backDark = 0x523b27;
    const breastRed = 0xdf461d; // vivid festive robin-red/orange breast!
    const breastGlow = 0xec5b2a;
    const bellyCream = 0xefe8dc;
    const napeGrey = 0x9aa3ab;
    const wingBarBuff = 0xa6835c;
    const beakCharcoal = 0x201a17;

    // 1. Plump fluffed winter body + vibrant robin-red chest + dainty perching legs
    const bodyB = new SculptBucket();
    const legB = new SculptBucket();

    // Round puffed warm olive-brown back & rump
    bodyB.add(this.prims.sphere12, 0, 0.095, -0.008, 0.060, 0.056, 0.072, -0.25, 0, 0, backBrown);
    // Prominent bright festive robin-red breast puff
    bodyB.add(this.prims.sphere12, 0, 0.098, 0.022, 0.054, 0.052, 0.054, 0, 0, 0, breastRed);
    bodyB.add(this.prims.sphere8, 0, 0.088, 0.044, 0.038, 0.036, 0.032, 0, 0, 0, breastGlow);
    // Soft pale grey plumage border along flanks + creamy snowy lower belly
    bodyB.add(this.prims.sphere8, 0, 0.062, -0.005, 0.045, 0.032, 0.056, 0, 0, 0, bellyCream);
    bodyB.add(this.prims.sphere8, 0.044, 0.104, 0.012, 0.018, 0.030, 0.032, 0, 0, 0, napeGrey);
    bodyB.add(this.prims.sphere8, -0.044, 0.104, 0.012, 0.018, 0.030, 0.032, 0, 0, 0, napeGrey);

    // Dainty dark perching legs & 3-toe claws seated cleanly on y = 0.0
    for (const side of [-1, 1]) {
      const lx = side * 0.020;
      legB.add(this.prims.cyl8, lx, 0.028, 0.002, 0.0042, 0.056, 0.0042, 0.12, 0, 0, beakCharcoal);
      // Forward & rear toes gripping the snow perch
      legB.add(this.prims.box, lx, 0.003, 0.016, 0.0045, 0.004, 0.028, 0, side * 0.22, 0, beakCharcoal);
      legB.add(this.prims.box, lx + side * 0.006, 0.003, 0.014, 0.004, 0.004, 0.024, 0, side * 0.55, 0, beakCharcoal);
      legB.add(this.prims.box, lx, 0.003, -0.012, 0.0045, 0.004, 0.018, 0, 0, 0, beakCharcoal);
    }

    const bodyMesh = this.createTrackedMesh(
      bodyB,
      this.furVertexMat,
      `WinterRobin_${name}_Body`,
      true,
      false,
      true,
    );
    const legMesh = this.createTrackedMesh(
      legB,
      this.smoothVertexMat,
      `WinterRobin_${name}_Legs`,
      true,
      false,
      true,
    );
    if (bodyMesh) bodyPivot.add(bodyMesh);
    if (legMesh) bodyPivot.add(legMesh);

    // 2. Perky Upturned Tail Pivot
    const tailPivot = new THREE.Group();
    tailPivot.name = `WinterRobin_${name}_TailPivot`;
    tailPivot.position.set(0, 0.088, -0.068);
    tailPivot.rotation.x = 0.36;
    bodyPivot.add(tailPivot);
    {
      const tailB = new SculptBucket();
      tailB.add(this.prims.box, 0, 0.004, -0.044, 0.032, 0.009, 0.088, 0, 0, 0, backDark);
      tailB.add(this.prims.box, 0.012, 0.003, -0.042, 0.014, 0.008, 0.082, 0, -0.14, 0, backBrown);
      tailB.add(this.prims.box, -0.012, 0.003, -0.042, 0.014, 0.008, 0.082, 0, 0.14, 0, backBrown);
      const tailMesh = this.createTrackedMesh(
        tailB,
        this.furVertexMat,
        `WinterRobin_${name}_Tail`,
        true,
        false,
        true,
      );
      if (tailMesh) tailPivot.add(tailMesh);
    }

    // 3. Articulated Left & Right Wings (for occasional crisp flutter!)
    const wingL = this.buildRobinWing(name, 'L', 1, backDark, wingBarBuff);
    const wingR = this.buildRobinWing(name, 'R', -1, backDark, wingBarBuff);
    bodyPivot.add(wingL);
    bodyPivot.add(wingR);

    // 4. Playful Tilting Head Pivot (crisp glossy eyes, red face bib, tiny pointed beak!)
    const headPivot = new THREE.Group();
    headPivot.name = `WinterRobin_${name}_HeadPivot`;
    headPivot.position.set(0, 0.148, 0.024);
    bodyPivot.add(headPivot);
    {
      const hFurB = new SculptBucket();
      const hBeakB = new SculptBucket();
      const hEyeB = new SculptBucket();

      // Round olive-brown head crown + vivid robin-red forehead & cheek mask
      hFurB.add(this.prims.sphere12, 0, 0.014, -0.004, 0.042, 0.040, 0.044, 0, 0, 0, backBrown);
      hFurB.add(this.prims.sphere8, 0, 0.008, 0.022, 0.033, 0.030, 0.026, 0, 0, 0, breastRed);
      hFurB.add(this.prims.sphere8, 0, 0.016, -0.018, 0.034, 0.028, 0.028, 0, 0, 0, napeGrey);
      // Crisp glossy dark eyes with delicate pale orbital ring
      hFurB.add(this.prims.sphere8, 0.031, 0.018, 0.022, 0.011, 0.011, 0.009, 0, 0, 0, bellyCream);
      hFurB.add(this.prims.sphere8, -0.031, 0.018, 0.022, 0.011, 0.011, 0.009, 0, 0, 0, bellyCream);
      hEyeB.add(this.prims.sphere8, 0.0335, 0.018, 0.024, 0.0088, 0.0088, 0.0082);
      hEyeB.add(this.prims.sphere8, -0.0335, 0.018, 0.024, 0.0088, 0.0088, 0.0082);
      // Tiny sharp dark-charcoal robin beak
      hBeakB.add(this.prims.cone8, 0, 0.010, 0.056, 0.009, 0.032, 0.008, Math.PI * 0.54, 0, 0, beakCharcoal);

      const mHead = this.createTrackedMesh(hFurB, this.furVertexMat, `WinterRobin_${name}_Head`, true, false, true);
      const mBeak = this.createTrackedMesh(hBeakB, this.smoothVertexMat, `WinterRobin_${name}_Beak`, true, false, true);
      const mEyes = this.createTrackedMesh(hEyeB, this.eyeGlossMat, `WinterRobin_${name}_Eyes`, false, false, false);
      if (mHead) headPivot.add(mHead);
      if (mBeak) headPivot.add(mBeak);
      if (mEyes) headPivot.add(mEyes);
    }

    return {
      name,
      root,
      bodyPivot,
      headPivot,
      wingL,
      wingR,
      tailPivot,
      position: new THREE.Vector3(x, y, z),
      baseYaw,
      phase,
      headYaw: 0,
      headPitch: 0,
      headRoll: 0,
      targetHeadYaw: 0.2,
      targetHeadPitch: 0.05,
      targetHeadRoll: 0.14,
      headHoldTimer: 0.9 + this.rng() * 1.4,
      hopTimer: 0,
      hopCooldown: 2.6 + this.rng() * 3.4,
      hopYawOffset: 0,
      currentYawOffset: 0,
      wingTimer: 0,
      wingCooldown: 4.0 + this.rng() * 4.5,
      tailBobAmp: 0,
    };
  }

  private buildRobinWing(
    name: string,
    sideLabel: 'L' | 'R',
    sideSign: 1 | -1,
    wingDark: number,
    wingBar: number,
  ): THREE.Group {
    const wing = new THREE.Group();
    wing.name = `WinterRobin_${name}_Wing${sideLabel}`;
    wing.position.set(sideSign * 0.052, 0.104, 0.002);

    const wB = new SculptBucket();
    // Contoured folded wing teardrop + subtle warm buff wing-bar stripe
    wB.add(this.prims.sphere8, sideSign * 0.006, -0.006, -0.022, 0.015, 0.032, 0.056, -0.22, sideSign * 0.12, 0, wingDark);
    wB.add(this.prims.box, sideSign * 0.012, 0.002, -0.014, 0.006, 0.007, 0.032, -0.20, sideSign * 0.12, 0, wingBar);

    const mesh = this.createTrackedMesh(
      wB,
      this.furVertexMat,
      `WinterRobin_${name}_WingMesh${sideLabel}`,
      true,
      false,
      true,
    );
    if (mesh) wing.add(mesh);
    return wing;
  }

  // -------------------------------------------------------------------------
  // 3. Single-Draw-Call Pooled TSL Particle System (Breath Wisps + Sparkles)
  // -------------------------------------------------------------------------

  private buildParticleSystem(): {
    geo: THREE.PlaneGeometry;
    mat: THREE.MeshBasicNodeMaterial;
    mesh: THREE.InstancedMesh;
  } {
    for (let i = 0; i < PARTICLE_POOL_SIZE; i++) {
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
        endSize: 0.22,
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
    geo.setAttribute('aFaunaPos', this.particlePosAttr);
    geo.setAttribute('aFaunaColA', this.particleColAAttr);
    geo.setAttribute('aFaunaMeta', this.particleMetaAttr);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WinterFaunaBreathAndSparklesTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.NormalBlending;
    mat.fog = true;
    mat.side = THREE.DoubleSide;
    mat.lights = false;

    const aPos = attribute('aFaunaPos', 'vec3');
    const aColA = attribute('aFaunaColA', 'vec4');
    // x = size, y = kind (0 = breath wisp, 0.5 = snow puff, 1.0 = golden sparkle star), z = HDR boost, w = rotation
    const aMeta = attribute('aFaunaMeta', 'vec4');

    // Pure-TSL camera-facing spherical billboard using cameraPosition (no camera argument needed in update!)
    const toCamRaw = cameraPosition.sub(aPos);
    const toCamLen = max(length(toCamRaw), 0.001);
    const toCam = toCamRaw.div(toCamLen);
    const rightRaw = cross(vec3(0.0, 1.0, 0.0001), toCam);
    const rightLen = max(length(rightRaw), 0.001);
    const camRight = rightRaw.div(rightLen);
    const camUp = cross(toCam, camRight);

    const cRot = cos(aMeta.w);
    const sRot = sin(aMeta.w);
    const rx = positionLocal.x.mul(cRot).sub(positionLocal.y.mul(sRot));
    const ry = positionLocal.x.mul(sRot).add(positionLocal.y.mul(cRot));

    mat.positionNode = aPos.add(camRight.mul(rx).add(camUp.mul(ry)).mul(aMeta.x));

    const vColor = varying(aColA.rgb.mul(aMeta.z), 'vFaunaPartCol');
    const vAlpha = varying(aColA.w, 'vFaunaPartAlpha');
    const vKind = varying(aMeta.y, 'vFaunaPartKind');

    // Fast branchless radial puff + 4-point golden holiday star mask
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
    mat.colorNode = vColor.mul(mix(float(1.0), float(1.0).add(core.mul(0.75)), isStar));
    mat.opacityNode = clamp(shapeMask.mul(vAlpha), 0.0, 0.94);

    const mesh = new THREE.InstancedMesh(geo, mat, PARTICLE_POOL_SIZE);
    mesh.name = 'WinterFaunaParticlesMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 5;
    initIdentityMatrices(mesh, PARTICLE_POOL_SIZE);
    mesh.count = 0;

    return { geo, mat, mesh };
  }

  private allocParticle(): FaunaParticle {
    const slot = this.particlePool[this.particleCursor];
    this.particleCursor = (this.particleCursor + 1) % PARTICLE_POOL_SIZE;
    return slot;
  }

  private spawnBreathPuff(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    alpha: number,
  ): void {
    const p = this.allocParticle();
    p.active = true;
    p.kind = 0;
    p.age = 0;
    p.maxAge = 1.35 + this.rng() * 0.55;
    p.x = x;
    p.y = y;
    p.z = z;
    p.vx = vx + (this.rng() - 0.5) * 0.05;
    p.vy = vy + (this.rng() - 0.5) * 0.04;
    p.vz = vz + (this.rng() - 0.5) * 0.05;
    p.startSize = 0.048 + this.rng() * 0.020;
    p.endSize = 0.21 + this.rng() * 0.08;
    p.rotation = this.rng() * Math.PI * 2;
    p.rotSpeed = (this.rng() - 0.5) * 0.45;
    p.r = 0.88;
    p.g = 0.93;
    p.b = 1.0;
    p.baseAlpha = alpha;
    p.boost = 1.0;
    p.gravity = 0.08; // gentle warm-air rise in -4°C frost
    p.drag = 1.55;
  }

  private spawnHoofSnowPuff(x: number, y: number, z: number): void {
    for (let i = 0; i < 4; i++) {
      const p = this.allocParticle();
      const ang = this.rng() * Math.PI * 2;
      const spd = 0.26 + this.rng() * 0.34;
      p.active = true;
      p.kind = 1;
      p.age = 0;
      p.maxAge = 0.65 + this.rng() * 0.35;
      p.x = x + Math.cos(ang) * 0.06;
      p.y = y + 0.05;
      p.z = z + Math.sin(ang) * 0.06;
      p.vx = Math.cos(ang) * spd;
      p.vy = 0.34 + this.rng() * 0.28;
      p.vz = Math.sin(ang) * spd;
      p.startSize = 0.055 + this.rng() * 0.03;
      p.endSize = 0.16 + this.rng() * 0.06;
      p.rotation = this.rng() * Math.PI * 2;
      p.rotSpeed = (this.rng() - 0.5) * 1.4;
      p.r = 0.95;
      p.g = 0.97;
      p.b = 1.0;
      p.baseAlpha = 0.46 + this.rng() * 0.14;
      p.boost = 1.04;
      p.gravity = -0.88;
      p.drag = 1.9;
    }
  }

  private spawnSparkleBurst(
    x: number,
    y: number,
    z: number,
    count: number,
    spread: number,
    upSpeed: number,
  ): void {
    for (let i = 0; i < count; i++) {
      const p = this.allocParticle();
      const ang = this.rng() * Math.PI * 2;
      const radial = 0.38 + this.rng() * 0.95;
      const warmGold = this.rng() > 0.32;
      p.active = true;
      p.kind = 2;
      p.age = 0;
      p.maxAge = 1.15 + this.rng() * 1.05;
      p.x = x + Math.cos(ang) * spread * this.rng();
      p.y = y + (this.rng() - 0.35) * 0.55;
      p.z = z + Math.sin(ang) * spread * this.rng();
      p.vx = Math.cos(ang) * radial;
      p.vy = upSpeed * (0.48 + this.rng() * 0.78);
      p.vz = Math.sin(ang) * radial;
      p.startSize = 0.045 + this.rng() * 0.030;
      p.endSize = 0.075 + this.rng() * 0.050;
      p.rotation = this.rng() * Math.PI * 2;
      p.rotSpeed = (this.rng() - 0.5) * 2.5;
      p.r = 1.0;
      p.g = warmGold ? 0.84 : 0.94;
      p.b = warmGold ? 0.34 : 0.68;
      p.baseAlpha = 0.72;
      p.boost = 1.42; // delicate crisp golden holiday stardust (zero bloom washout)
      p.gravity = -0.34;
      p.drag = 1.25;
    }
  }

  private emitReindeerNostrilBreath(deer: ReindeerActor, alpha: number): void {
    // Update only the 4-node ancestor chain (zero allocations) for exact current nostril world coords
    deer.headPivot.updateWorldMatrix(true, false);

    // Compute world forward direction of snout: local (0, -0.02, 0.36) - local (0, -0.02, 0.26)
    this.tmpVecA.set(0, -0.022, 0.27);
    deer.headPivot.localToWorld(this.tmpVecA);
    this.tmpVecB.set(0, -0.032, 0.39);
    deer.headPivot.localToWorld(this.tmpVecB);
    this.tmpVecC.subVectors(this.tmpVecB, this.tmpVecA).normalize();

    const speed = 0.26;
    for (let sIdx = 0; sIdx < 2; sIdx++) {
      const side = sIdx === 0 ? -1 : 1;
      this.tmpVecA.set(side * 0.028, -0.024, 0.285);
      deer.headPivot.localToWorld(this.tmpVecA);
      this.spawnBreathPuff(
        this.tmpVecA.x,
        this.tmpVecA.y,
        this.tmpVecA.z,
        this.tmpVecC.x * speed + side * 0.035,
        this.tmpVecC.y * speed + 0.09,
        this.tmpVecC.z * speed,
        alpha,
      );
    }
  }

  // -------------------------------------------------------------------------
  // Zero-Alloc Per-Frame Update Loops
  // -------------------------------------------------------------------------

  private updateReindeer(
    dt: number,
    elapsed: number,
    playerPos: THREE.Vector3,
    windStrength: number,
  ): void {
    const px = playerPos.x;
    const py = playerPos.y;
    const pz = playerPos.z;
    const smoothAlpha = 1 - Math.exp(-5.2 * dt);

    let rudolphBoostTarget = 0.0;

    for (let i = 0; i < this.reindeer.length; i++) {
      const r = this.reindeer[i];

      // 1. Calm two-harmonic organic breathing (ribcage swell + subtle chest rise)
      const breath =
        Math.sin(elapsed * 1.45 + r.phase) * 0.72 +
        Math.sin(elapsed * 2.9 + r.phase * 1.6) * 0.28;
      r.torsoMesh.scale.set(1 + breath * 0.018, 1 + breath * 0.014, 1);

      // 2. Joyful 2.8s petting celebration envelope
      let petEnv = 0;
      let petP = 0;
      if (r.petTimer > 0) {
        r.petTimer = Math.max(0, r.petTimer - dt);
        petP = 1 - r.petTimer / PET_DURATION;
        petEnv = Math.sin(petP * Math.PI);
        if (r.isRudolph) {
          rudolphBoostTarget = petEnv;
        }
      }

      // 3. Player proximity head tracking (within 8.5m) vs warm friendly idle glances
      const dx = px - r.position.x;
      const dz = pz - r.position.z;
      const distSq = dx * dx + dz * dz;

      let desiredYaw = r.gazeYaw;
      let desiredPitch = r.gazePitch;

      if (distSq < HEAD_TRACK_RADIUS_SQ) {
        const relYaw = wrapAnglePi(Math.atan2(dx, dz) - r.baseYaw);
        desiredYaw = THREE.MathUtils.clamp(relYaw, -0.92, 0.92);
        const horizDist = Math.max(0.85, Math.sqrt(distSq));
        const eyeDeltaY = py - (r.position.y + 1.52);
        desiredPitch = THREE.MathUtils.clamp(-Math.atan2(eyeDeltaY, horizDist), -0.24, 0.26);
      } else {
        r.gazeHoldTimer -= dt;
        if (r.gazeHoldTimer <= 0) {
          r.gazeHoldTimer = 2.8 + this.rng() * 3.0;
          const pick = this.rng();
          if (pick < 0.55) {
            // Welcoming gentle look toward South Entrance & arriving guests
            r.gazeYaw = r.idleHeadYaw + (this.rng() - 0.5) * 0.18;
            r.gazePitch = 0.02 + (this.rng() - 0.5) * 0.08;
          } else if (pick < 0.82) {
            // Curious look across toward harness partner
            r.gazeYaw = r.isRudolph ? -0.36 : 0.42;
            r.gazePitch = 0.04;
          } else {
            // Gentle upward glance at twinkling market fairy lights
            r.gazeYaw = r.idleHeadYaw * 0.5;
            r.gazePitch = -0.14;
          }
        }
        desiredYaw = r.gazeYaw;
        desiredPitch = r.gazePitch;
      }

      // Split gaze organically across neck (35%) and head (65%)
      const targetNeckYaw = THREE.MathUtils.clamp(desiredYaw * 0.36, -0.34, 0.34);
      const targetHeadYaw = THREE.MathUtils.clamp(desiredYaw * 0.64, -0.62, 0.62);
      const targetNeckPitch = desiredPitch * 0.35;
      const targetHeadPitch = desiredPitch * 0.65;

      r.neckYaw += (targetNeckYaw - r.neckYaw) * smoothAlpha;
      r.neckPitch += (targetNeckPitch - r.neckPitch) * smoothAlpha;
      r.headYaw += (targetHeadYaw - r.headYaw) * smoothAlpha;
      r.headPitch += (targetHeadPitch - r.headPitch) * smoothAlpha;

      // Joyful antler nod & affectionate nuzzle tilt during pet reaction
      const nodWave = petEnv > 0 ? Math.sin(petP * Math.PI * 6.0) * 0.21 * petEnv : 0;
      const nuzzleRoll = petEnv > 0 ? Math.sin(petP * Math.PI * 4.0) * 0.16 * petEnv : 0;
      const nuzzleDip = petEnv * 0.15;

      r.neckPivot.rotation.y = r.neckYaw;
      r.neckPivot.rotation.x = r.neckPitch + breath * 0.018 + nuzzleDip + nodWave * 0.42;
      r.headPivot.rotation.y = r.headYaw + Math.sin(petP * Math.PI * 4.0) * 0.12 * petEnv;
      r.headPivot.rotation.x = r.headPitch + nodWave * 0.72 - breath * 0.012;
      r.headPivot.rotation.z = nuzzleRoll;

      // 4. Natural eye blinking
      r.blinkTimer -= dt;
      if (r.blinkTimer <= 0) {
        r.blinkTimer = 2.6 + this.rng() * 3.4;
      }
      r.eyelidPivot.visible = r.blinkTimer < 0.13;

      // 5. Independent twitching left & right ears
      if (r.earTwitchL > 0) {
        r.earTwitchL = Math.max(0, r.earTwitchL - dt);
      } else {
        r.earCooldownL -= dt;
        if (r.earCooldownL <= 0) {
          r.earTwitchL = 0.28;
          r.earCooldownL = 2.0 + this.rng() * 3.2;
        }
      }
      if (r.earTwitchR > 0) {
        r.earTwitchR = Math.max(0, r.earTwitchR - dt);
      } else {
        r.earCooldownR -= dt;
        if (r.earCooldownR <= 0) {
          r.earTwitchR = 0.28;
          r.earCooldownR = 2.2 + this.rng() * 3.4;
        }
      }
      const flickL = r.earTwitchL > 0 ? Math.sin((r.earTwitchL / 0.28) * Math.PI) : 0;
      const flickR = r.earTwitchR > 0 ? Math.sin((r.earTwitchR / 0.28) * Math.PI) : 0;
      const petEarPerk = petEnv * (0.22 + Math.sin(petP * Math.PI * 10.0) * 0.10);

      r.earL.rotation.z = -0.68 - flickL * 0.34 + petEarPerk;
      r.earL.rotation.x = -0.18 + flickL * 0.22 + petEarPerk * 0.5;
      r.earR.rotation.z = 0.68 + flickR * 0.34 - petEarPerk;
      r.earR.rotation.x = -0.18 + flickR * 0.22 + petEarPerk * 0.5;

      // 6. Wagging white-tipped tail (calm flicks + energetic joyful pet wag)
      if (r.tailFlickTimer > 0) {
        r.tailFlickTimer = Math.max(0, r.tailFlickTimer - dt);
      } else {
        r.tailCooldown -= dt;
        if (r.tailCooldown <= 0) {
          r.tailFlickTimer = 0.72;
          r.tailCooldown = 2.8 + this.rng() * 3.4;
        }
      }
      const idleTailWag =
        r.tailFlickTimer > 0
          ? Math.sin((r.tailFlickTimer / 0.72) * Math.PI * 3.0) * 0.24
          : Math.sin(elapsed * 2.1 + r.phase) * 0.04 * (0.5 + windStrength * 0.5);
      const petTailWag = petEnv > 0 ? Math.sin(petP * Math.PI * 14.0) * 0.48 * petEnv : 0;
      r.tailPivot.rotation.y = idleTailWag + petTailWag;
      r.tailPivot.rotation.x = 0.08 + petEnv * 0.28;

      // 7. Articulated Front-Hoof Snow Pawing & Playful Pet Prance
      let frontLX = 0;
      let shinLX = 0;
      let frontRX = 0;
      let shinRX = 0;
      let bodyBounceY = 0;
      let bodyPitchX = 0;

      if (petEnv > 0) {
        // Cheerful alternating front-hoof prance!
        const pranceWave = Math.sin(petP * Math.PI * 5.0);
        const liftL = Math.max(0, pranceWave) * petEnv;
        const liftR = Math.max(0, -pranceWave) * petEnv;
        frontLX = -0.44 * liftL;
        shinLX = 0.86 * liftL;
        frontRX = -0.44 * liftR;
        shinRX = 0.86 * liftR;
        bodyBounceY = Math.abs(pranceWave) * 0.028 * petEnv;
        bodyPitchX = -0.028 * Math.abs(pranceWave) * petEnv;
      } else {
        // Periodic calm single-hoof snow pawing
        if (r.pawTimer > 0) {
          r.pawTimer = Math.max(0, r.pawTimer - dt);
          const pawP = 1 - r.pawTimer / 1.75;
          const pawEnv = Math.sin(pawP * Math.PI);
          // Two gentle forward-sweep snow scrapes before setting hoof down cleanly
          const scrape = Math.sin(pawP * Math.PI * 3.0);
          const upperAngle = (-0.36 - Math.max(0, scrape) * 0.24) * pawEnv;
          const kneeBend = (0.56 + Math.max(0, -scrape) * 0.34) * pawEnv;

          if (r.pawUseLeft) {
            frontLX = upperAngle;
            shinLX = kneeBend;
          } else {
            frontRX = upperAngle;
            shinRX = kneeBend;
          }
          bodyPitchX = 0.018 * pawEnv;

          // Emit a crisp tiny puff of snow powder as hoof brushes the ground mid-paw!
          if (!r.pawPoofEmitted && pawP > 0.42) {
            r.pawPoofEmitted = true;
            const sideX = r.pawUseLeft ? 0.114 : -0.114;
            const cosY = Math.cos(r.baseYaw);
            const sinY = Math.sin(r.baseYaw);
            const hx = r.position.x + sinY * 0.46 + cosY * sideX;
            const hz = r.position.z + cosY * 0.46 - sinY * sideX;
            this.spawnHoofSnowPuff(hx, r.position.y, hz);
          }
        } else {
          r.pawCooldown -= dt;
          if (r.pawCooldown <= 0) {
            r.pawTimer = 1.75;
            r.pawCooldown = 6.2 + this.rng() * 5.2;
            r.pawPoofEmitted = false;
            r.pawUseLeft = r.pawLeftOnly ? true : this.rng() > 0.45;
          }
        }
      }

      r.frontLegL.rotation.x = frontLX;
      r.frontShinL.rotation.x = shinLX;
      r.frontLegR.rotation.x = frontRX;
      r.frontShinR.rotation.x = shinRX;
      r.hindLegL.rotation.x = -bodyPitchX * 0.35;
      r.hindLegR.rotation.x = -bodyPitchX * 0.35;

      r.bodyPivot.position.y = 0.96 + breath * 0.008 + bodyBounceY;
      r.bodyPivot.rotation.x = bodyPitchX;

      // 8. Rudolph's nose warm rosy PointLight synchronized with TSL pulse
      if (r.rudolphLight) {
        const pulse = 0.86 + 0.14 * Math.sin(elapsed * 2.35);
        r.rudolphLight.intensity = (0.40 + rudolphBoostTarget * 0.28) * pulse;
      }

      // 9. Periodic cold-air nostril breath wisps when player is nearby
      if (distSq < BREATH_VISIBLE_DIST_SQ) {
        r.breathTimer -= dt;
        if (r.breathTimer <= 0) {
          r.breathTimer = 2.5 + this.rng() * 1.6;
          this.emitReindeerNostrilBreath(r, 0.24);
        }
      }
    }

    // Smoothly blend Rudolph TSL emissive boost uniform
    this.uRudolphBoost.value +=
      (rudolphBoostTarget - this.uRudolphBoost.value) * (1 - Math.exp(-8.0 * dt));
  }

  private updateRobins(
    dt: number,
    elapsed: number,
    playerPos: THREE.Vector3,
    windStrength: number,
  ): void {
    const px = playerPos.x;
    const py = playerPos.y;
    const pz = playerPos.z;
    // Snappy, realistic avian head saccade responsiveness
    const headAlpha = 1 - Math.exp(-16.0 * dt);

    for (let i = 0; i < this.robins.length; i++) {
      const b = this.robins[i];

      // 1. Playful avian head-tilts & curious glances toward nearby guests
      const dx = px - b.position.x;
      const dz = pz - b.position.z;
      const distSq = dx * dx + dz * dz;

      b.headHoldTimer -= dt;
      if (b.headHoldTimer <= 0) {
        b.headHoldTimer = 0.75 + this.rng() * 1.45;
        if (distSq < ROBIN_TRACK_RADIUS_SQ && this.rng() < 0.72) {
          const relYaw = wrapAnglePi(
            Math.atan2(dx, dz) - (b.baseYaw + b.currentYawOffset),
          );
          b.targetHeadYaw = THREE.MathUtils.clamp(relYaw, -1.05, 1.05);
          const dy = py - (b.position.y + 0.16);
          b.targetHeadPitch = THREE.MathUtils.clamp(
            -Math.atan2(dy, Math.max(0.8, Math.sqrt(distSq))),
            -0.35,
            0.35,
          );
          // Charming curious robin head-tilt!
          b.targetHeadRoll = (this.rng() > 0.5 ? 1 : -1) * (0.16 + this.rng() * 0.18);
        } else {
          b.targetHeadYaw = (this.rng() - 0.5) * 1.35;
          b.targetHeadPitch = (this.rng() - 0.45) * 0.34;
          b.targetHeadRoll = (this.rng() - 0.5) * 0.42;
        }
      }

      b.headYaw += (b.targetHeadYaw - b.headYaw) * headAlpha;
      b.headPitch += (b.targetHeadPitch - b.headPitch) * headAlpha;
      b.headRoll += (b.targetHeadRoll - b.headRoll) * headAlpha;
      b.headPivot.rotation.set(b.headPitch, b.headYaw, b.headRoll, 'YXZ');

      // 2. Cute tiny hopping bob on perch
      let hopY = 0;
      let hopTilt = 0;
      if (b.hopTimer > 0) {
        b.hopTimer = Math.max(0, b.hopTimer - dt);
        const p = 1 - b.hopTimer / 0.28;
        const arc = Math.sin(p * Math.PI);
        hopY = arc * 0.044;
        hopTilt = Math.sin(p * Math.PI * 2.0) * 0.14;
        b.currentYawOffset +=
          (b.hopYawOffset - b.currentYawOffset) * Math.min(1, dt * 11);
        if (b.hopTimer === 0) {
          b.tailBobAmp = 0.28; // signature robin tail-flick upon landing!
        }
      } else {
        b.hopCooldown -= dt;
        if (b.hopCooldown <= 0) {
          b.hopTimer = 0.28;
          b.hopCooldown = 2.8 + this.rng() * 3.8;
          b.hopYawOffset = (this.rng() - 0.5) * 0.85;
        }
      }

      const breathBob = Math.sin(elapsed * 4.2 + b.phase) * 0.003;
      b.bodyPivot.position.y = hopY + breathBob;
      b.bodyPivot.rotation.x = hopTilt + Math.sin(elapsed * 2.4 + b.phase) * 0.03;
      b.root.rotation.y = b.baseYaw + b.currentYawOffset;

      // 3. Occasional quick playful double wing flutter
      let wingSpread = 0;
      if (b.wingTimer > 0) {
        b.wingTimer = Math.max(0, b.wingTimer - dt);
        const wp = 1 - b.wingTimer / 0.38;
        const env = Math.sin(wp * Math.PI);
        wingSpread = Math.abs(Math.sin(wp * Math.PI * 4.0)) * 0.82 * env;
      } else {
        b.wingCooldown -= dt;
        if (b.wingCooldown <= 0) {
          b.wingTimer = 0.38;
          b.wingCooldown = 4.2 + this.rng() * 5.2;
        }
      }

      const windRuffle = Math.sin(elapsed * 7.0 + b.phase) * 0.025 * windStrength;
      b.wingL.rotation.z = wingSpread + windRuffle;
      b.wingL.rotation.y = -wingSpread * 0.28;
      b.wingR.rotation.z = -wingSpread - windRuffle;
      b.wingR.rotation.y = wingSpread * 0.28;

      // 4. Perky tail-bob settling cleanly after hops & wind gusts
      b.tailBobAmp *= Math.exp(-5.5 * dt);
      const tailOsc =
        Math.sin(elapsed * 14.0 + b.phase) * b.tailBobAmp +
        Math.sin(elapsed * 2.6 + b.phase) * 0.055;
      b.tailPivot.rotation.x = 0.36 + tailOsc;
    }
  }

  private updateParticles(
    dt: number,
    elapsed: number,
    windX: number,
    windZ: number,
  ): void {
    let activeCount = 0;

    for (let i = 0; i < PARTICLE_POOL_SIZE; i++) {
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

      p.vx = p.vx * dragFactor + windX * (p.kind === 2 ? 0.22 : 0.60) * dt;
      p.vz = p.vz * dragFactor + windZ * (p.kind === 2 ? 0.22 : 0.60) * dt;
      p.vy = p.vy * Math.exp(-p.drag * 0.45 * dt) + p.gravity * dt;

      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;
      p.rotation += p.rotSpeed * dt;

      const fadeIn = life < 0.14 ? life / 0.14 : 1.0;
      const fadeOut = oneMinus * oneMinus;
      const twinkle =
        p.kind === 2 ? 0.68 + 0.32 * Math.sin(elapsed * 14.5 + i * 2.3) : 1.0;
      const size =
        p.startSize + (p.endSize - p.startSize) * (1 - oneMinus * oneMinus);
      const alpha = p.baseAlpha * fadeIn * fadeOut * twinkle;

      const pOff = activeCount * 3;
      const cOff = activeCount * 4;
      this.particlePosArray[pOff] = p.x;
      this.particlePosArray[pOff + 1] = p.y;
      this.particlePosArray[pOff + 2] = p.z;

      this.particleColAArray[cOff] = p.r;
      this.particleColAArray[cOff + 1] = p.g;
      this.particleColAArray[cOff + 2] = p.b;
      this.particleColAArray[cOff + 3] = alpha;

      this.particleMetaArray[cOff] = size;
      this.particleMetaArray[cOff + 1] =
        p.kind === 0 ? 0.0 : p.kind === 1 ? 0.5 : 1.0;
      this.particleMetaArray[cOff + 2] = p.boost;
      this.particleMetaArray[cOff + 3] = p.rotation;
      activeCount++;
    }

    this.particleMesh.count = activeCount;
    if (activeCount > 0) {
      this.particlePosAttr.clearUpdateRanges();
      this.particlePosAttr.addUpdateRange(0, activeCount * 3);
      this.particlePosAttr.needsUpdate = true;

      this.particleColAAttr.clearUpdateRanges();
      this.particleColAAttr.addUpdateRange(0, activeCount * 4);
      this.particleColAAttr.needsUpdate = true;

      this.particleMetaAttr.clearUpdateRanges();
      this.particleMetaAttr.addUpdateRange(0, activeCount * 4);
      this.particleMetaAttr.needsUpdate = true;
    }
  }
}
