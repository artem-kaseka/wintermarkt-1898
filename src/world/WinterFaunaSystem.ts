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
  normalMap,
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
const _bColC = new THREE.Color();
const _bColTmp = new THREE.Color();

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Evaluates a C1 monotone cubic Hermite curve (Fritsch-Carlson clamped slopes)
 * through `vals[0..n-1]` at normalized `t in [0, 1]` — smooth with ZERO overshoot/bulging.
 */
function sampleMonotoneCubic(vals: readonly number[], t: number): number {
  const n = vals.length;
  if (n === 0) return 0;
  if (n === 1) return vals[0];
  const clamped = t <= 0 ? 0 : t >= 1 ? 1 : t;
  const scaled = clamped * (n - 1);
  const i = Math.min(n - 2, Math.floor(scaled));
  const f = scaled - i;

  const slopeAt = (idx: number): number => {
    if (idx <= 0) return vals[1] - vals[0];
    if (idx >= n - 1) return vals[n - 1] - vals[n - 2];
    const d0 = vals[idx] - vals[idx - 1];
    const d1 = vals[idx + 1] - vals[idx];
    if (d0 * d1 <= 0) return 0;
    return (2 * d0 * d1) / (d0 + d1);
  };

  const m0 = slopeAt(i);
  const m1 = slopeAt(i + 1);
  const f2 = f * f;
  const f3 = f2 * f;
  return (
    (2 * f3 - 3 * f2 + 1) * vals[i] +
    (f3 - 2 * f2 + f) * m0 +
    (-2 * f3 + 3 * f2) * vals[i + 1] +
    (f3 - f2) * m1
  );
}

interface AnatomicalLoftStation {
  y: number;
  z: number;
  rx: number;
  ryTop: number;
  ryBot: number;
  x?: number;
  colTop: number;
  colSide: number;
  colBot: number;
  crest?: number;
  keel?: number;
  flankFull?: number;
  dapple?: number;
}

/**
 * Builds a seamless continuous organic mesh by smoothly lofting anatomical cross-sections
 * along a YZ-plane centerline curve. Uses monotone cubic Hermite interpolation (ZERO ring seams,
 * ZERO marshmallow bulges), guaranteed outward CCW normals (Right x U = +Tangent), welded wrap
 * seam normals, arc-length fur UVs, and smooth dorsal/flank/ventral vertex color shading.
 */
function buildAnatomicalLoft(
  stations: readonly AnatomicalLoftStation[],
  subdivisions: number,
  radialSegments: number,
  closeStart = true,
  closeEnd = true,
  uvScaleU = 1.0,
  uvScaleV = 1.6,
  dappleSeed = 1.0,
): THREE.BufferGeometry {
  const n = stations.length;
  const xs = new Array<number>(n);
  const ys = new Array<number>(n);
  const zs = new Array<number>(n);
  const rxs = new Array<number>(n);
  const ryTs = new Array<number>(n);
  const ryBs = new Array<number>(n);
  const crests = new Array<number>(n);
  const keels = new Array<number>(n);
  const flanks = new Array<number>(n);
  const dapples = new Array<number>(n);
  const topR = new Array<number>(n);
  const topG = new Array<number>(n);
  const topB = new Array<number>(n);
  const sideR = new Array<number>(n);
  const sideG = new Array<number>(n);
  const sideB = new Array<number>(n);
  const botR = new Array<number>(n);
  const botG = new Array<number>(n);
  const botB = new Array<number>(n);

  for (let i = 0; i < n; i++) {
    const s = stations[i];
    xs[i] = s.x ?? 0;
    ys[i] = s.y;
    zs[i] = s.z;
    rxs[i] = s.rx;
    ryTs[i] = s.ryTop;
    ryBs[i] = s.ryBot;
    crests[i] = s.crest ?? 0;
    keels[i] = s.keel ?? 0;
    flanks[i] = s.flankFull ?? 0;
    dapples[i] = s.dapple ?? 0;

    _bColA.setHex(s.colTop);
    topR[i] = _bColA.r;
    topG[i] = _bColA.g;
    topB[i] = _bColA.b;

    _bColB.setHex(s.colSide);
    sideR[i] = _bColB.r;
    sideG[i] = _bColB.g;
    sideB[i] = _bColB.b;

    _bColC.setHex(s.colBot);
    botR[i] = _bColC.r;
    botG[i] = _bColC.g;
    botB[i] = _bColC.b;
  }

  const ringCount = subdivisions + 1;
  const cxArr = new Float32Array(ringCount);
  const cyArr = new Float32Array(ringCount);
  const czArr = new Float32Array(ringCount);
  const arcV = new Float32Array(ringCount);

  for (let i = 0; i < ringCount; i++) {
    const t = i / subdivisions;
    cxArr[i] = sampleMonotoneCubic(xs, t);
    cyArr[i] = sampleMonotoneCubic(ys, t);
    czArr[i] = sampleMonotoneCubic(zs, t);
    if (i > 0) {
      arcV[i] =
        arcV[i - 1] +
        Math.hypot(
          cxArr[i] - cxArr[i - 1],
          cyArr[i] - cyArr[i - 1],
          czArr[i] - czArr[i - 1],
        );
    }
  }

  const stride = radialSegments + 1;
  const positions: number[] = [];
  const uvs: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i < ringCount; i++) {
    const t = i / subdivisions;
    const iPrev = Math.max(0, i - 1);
    const iNext = Math.min(ringCount - 1, i + 1);
    let ty = cyArr[iNext] - cyArr[iPrev];
    let tz = czArr[iNext] - czArr[iPrev];
    const tLen = Math.hypot(ty, tz);
    if (tLen > 1e-7) {
      ty /= tLen;
      tz /= tLen;
    } else {
      ty = 0;
      tz = 1;
    }
    // Right = (1,0,0), U = (0, tz, -ty) => Right x U = (0, ty, tz) = +Tangent
    const uy = tz;
    const uz = -ty;

    const rx = Math.max(0.002, sampleMonotoneCubic(rxs, t));
    const ryTop = Math.max(0.002, sampleMonotoneCubic(ryTs, t));
    const ryBot = Math.max(0.002, sampleMonotoneCubic(ryBs, t));
    const crest = Math.max(0, sampleMonotoneCubic(crests, t));
    const keel = Math.max(0, sampleMonotoneCubic(keels, t));
    const flankFull = sampleMonotoneCubic(flanks, t);
    const dapple = Math.max(0, sampleMonotoneCubic(dapples, t));

    const tr = THREE.MathUtils.clamp(sampleMonotoneCubic(topR, t), 0, 1);
    const tg = THREE.MathUtils.clamp(sampleMonotoneCubic(topG, t), 0, 1);
    const tb = THREE.MathUtils.clamp(sampleMonotoneCubic(topB, t), 0, 1);
    const sr = THREE.MathUtils.clamp(sampleMonotoneCubic(sideR, t), 0, 1);
    const sg = THREE.MathUtils.clamp(sampleMonotoneCubic(sideG, t), 0, 1);
    const sb = THREE.MathUtils.clamp(sampleMonotoneCubic(sideB, t), 0, 1);
    const br = THREE.MathUtils.clamp(sampleMonotoneCubic(botR, t), 0, 1);
    const bg = THREE.MathUtils.clamp(sampleMonotoneCubic(botG, t), 0, 1);
    const bb = THREE.MathUtils.clamp(sampleMonotoneCubic(botB, t), 0, 1);

    const cx = cxArr[i];
    const cy = cyArr[i];
    const cz = czArr[i];
    const vCoord = arcV[i] * uvScaleV;

    for (let j = 0; j <= radialSegments; j++) {
      const a = (j / radialSegments) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);

      const rxEff = rx * (1 + flankFull * (1 - sa * sa));
      let uOff = (sa >= 0 ? ryTop : ryBot) * sa;
      if (crest > 0 && sa > 0) {
        uOff += crest * ryTop * sa * sa * sa;
      }
      if (keel > 0 && sa < 0) {
        const negSa = -sa;
        uOff -= keel * ryBot * negSa * negSa * Math.sqrt(negSa);
      }

      positions.push(cx + rxEff * ca, cy + uy * uOff, cz + uz * uOff);
      uvs.push((j / radialSegments) * uvScaleU, vCoord);

      let cr: number;
      let cg: number;
      let cb: number;
      if (sa >= 0) {
        const w = smoothstep01(0.05, 0.88, sa);
        cr = sr + (tr - sr) * w;
        cg = sg + (tg - sg) * w;
        cb = sb + (tb - sb) * w;
      } else {
        const w = smoothstep01(0.05, 0.84, -sa);
        cr = sr + (br - sr) * w;
        cg = sg + (bg - sg) * w;
        cb = sb + (bb - sb) * w;
      }

      if (dapple > 0.001) {
        // Subtle organic shoulder/flank dappled caribou coat modulation
        const flankMask = Math.max(0, 1 - sa * sa * 1.45);
        const mott =
          Math.sin(t * 17.0 + ca * 4.2 + dappleSeed) *
            Math.cos(a * 3.0 - t * 9.5 + dappleSeed * 1.7) *
            0.55 +
          Math.sin(t * 29.0 - sa * 6.0 + dappleSeed * 2.3) * 0.45;
        const mul = 1 + mott * dapple * flankMask * 0.11;
        cr = THREE.MathUtils.clamp(cr * mul, 0, 1);
        cg = THREE.MathUtils.clamp(cg * mul, 0, 1);
        cb = THREE.MathUtils.clamp(cb * mul, 0, 1);
      }

      colors.push(cr, cg, cb);
    }
  }

  for (let i = 0; i < subdivisions; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = (i + 1) * stride + j;
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }

  if (closeStart) {
    const startCenterIdx = positions.length / 3;
    const s0 = stations[0];
    positions.push(cxArr[0], cyArr[0], czArr[0]);
    uvs.push(0.5 * uvScaleU, 0);
    _bColTmp.setHex(s0.colSide);
    colors.push(_bColTmp.r, _bColTmp.g, _bColTmp.b);
    for (let j = 0; j < radialSegments; j++) {
      indices.push(startCenterIdx, j + 1, j);
    }
  }

  if (closeEnd) {
    const endCenterIdx = positions.length / 3;
    const lastRingOffset = subdivisions * stride;
    const sEnd = stations[n - 1];
    positions.push(cxArr[subdivisions], cyArr[subdivisions], czArr[subdivisions]);
    uvs.push(0.5 * uvScaleU, arcV[subdivisions] * uvScaleV);
    _bColTmp.setHex(sEnd.colSide);
    colors.push(_bColTmp.r, _bColTmp.g, _bColTmp.b);
    for (let j = 0; j < radialSegments; j++) {
      indices.push(endCenterIdx, lastRingOffset + j, lastRingOffset + j + 1);
    }
  }

  const raw = new THREE.BufferGeometry();
  raw.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  raw.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  raw.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  raw.setIndex(indices);
  raw.computeVertexNormals();

  // Weld wrap-seam vertex normals (j=0 and j=radialSegments) for zero lighting seam
  const normAttr = raw.getAttribute('normal') as THREE.BufferAttribute;
  for (let i = 0; i < ringCount; i++) {
    const idx0 = i * stride;
    const idx1 = idx0 + radialSegments;
    const nx = normAttr.getX(idx0) + normAttr.getX(idx1);
    const ny = normAttr.getY(idx0) + normAttr.getY(idx1);
    const nz = normAttr.getZ(idx0) + normAttr.getZ(idx1);
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-6) {
      const inv = 1 / len;
      normAttr.setXYZ(idx0, nx * inv, ny * inv, nz * inv);
      normAttr.setXYZ(idx1, nx * inv, ny * inv, nz * inv);
    }
  }

  return toNonIndexedClean(raw);
}

/**
 * Builds a smooth `THREE.LatheGeometry` from (radius, y) profile points with optional
 * non-uniform XZ scaling and bottom->mid->top vertex color gradient.
 */
function buildLatheProfileGeometry(
  profileRY: ReadonlyArray<readonly [number, number]>,
  segments: number,
  scaleX = 1.0,
  scaleZ = 1.0,
  hexBot?: number,
  hexTop?: number,
): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [];
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < profileRY.length; i++) {
    const r = Math.max(0.0004, profileRY[i][0]);
    const y = profileRY[i][1];
    pts.push(new THREE.Vector2(r, y));
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  const lathe = new THREE.LatheGeometry(pts, segments);
  const posAttr = lathe.getAttribute('position') as THREE.BufferAttribute;
  if (scaleX !== 1.0 || scaleZ !== 1.0) {
    for (let i = 0; i < posAttr.count; i++) {
      posAttr.setXYZ(
        i,
        posAttr.getX(i) * scaleX,
        posAttr.getY(i),
        posAttr.getZ(i) * scaleZ,
      );
    }
    posAttr.needsUpdate = true;
  }

  lathe.computeVertexNormals();

  if (hexBot !== undefined && hexTop !== undefined) {
    _bColA.setHex(hexBot);
    _bColB.setHex(hexTop);
    const spanY = Math.max(1e-5, maxY - minY);
    const colArr = new Float32Array(posAttr.count * 3);
    for (let i = 0; i < posAttr.count; i++) {
      const t = THREE.MathUtils.clamp((posAttr.getY(i) - minY) / spanY, 0, 1);
      colArr[i * 3] = _bColA.r + (_bColB.r - _bColA.r) * t;
      colArr[i * 3 + 1] = _bColA.g + (_bColB.g - _bColA.g) * t;
      colArr[i * 3 + 2] = _bColA.b + (_bColB.b - _bColA.b) * t;
    }
    lathe.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  }

  return toNonIndexedClean(lathe);
}

/**
 * Builds a watertight curved cupped reindeer ear leaf with true 3D inner-ear concavity,
 * rolled outer helix rim, tapered dark tip, and soft pinkish-cream inner concavity coloring.
 */
function buildCuppedEarGeometry(
  pal: ReindeerCoatPalette,
  innerHex = 0xe4c6b4,
  innerDeepHex = 0xd6ae9c,
): THREE.BufferGeometry {
  const segU = 10;
  const segV = 10;
  const maxWidth = 0.036;
  const height = 0.162;

  const frontPos: number[] = [];
  const backPos: number[] = [];
  const frontUv: number[] = [];
  const backUv: number[] = [];
  const frontCol: number[] = [];
  const backCol: number[] = [];

  _bColA.setHex(pal.coatPrimary);
  _bColB.setHex(pal.coatDark);
  _bColC.setHex(innerHex);
  _bColTmp.setHex(innerDeepHex);

  const cols = segU + 1;
  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV;
    // Broad cupped leaf silhouette tapering smoothly to a delicate point at v = 1
    const widthProfile = Math.pow(Math.sin(Math.pow(v, 0.74) * Math.PI), 0.92);
    const halfW = maxWidth * (0.14 * (1 - v) + 0.86 * widthProfile);
    const y = v * height;
    const tipCurveZ = -0.012 * v * v;

    for (let iu = 0; iu <= segU; iu++) {
      const u = (iu / segU) * 2 - 1; // [-1 .. +1]
      const x = u * halfW;
      const cupFactor = (1 - u * u) * Math.sin(v * Math.PI);
      // True inward spoon concavity facing +Z
      const zFront = tipCurveZ - 0.017 * cupFactor + 0.004 * (u * u) * Math.sin(v * Math.PI);
      const thickness = 0.0045 + 0.0075 * (1 - u * u) * (1 - v * 0.55);
      const zBack = zFront - thickness;

      frontPos.push(x, y, zFront);
      backPos.push(x, y, zBack);
      frontUv.push(iu / segU, v);
      backUv.push(iu / segU, v);

      // Inner ear: warm pinkish-cream concavity transitioning cleanly to outer fur rim & dark tip
      const rimBlend = smoothstep01(0.68, 0.98, Math.abs(u));
      const tipBlend = smoothstep01(0.76, 0.98, v);
      const deepBlend = smoothstep01(0.15, 0.85, cupFactor);
      const inR = _bColC.r + (_bColTmp.r - _bColC.r) * deepBlend;
      const inG = _bColC.g + (_bColTmp.g - _bColC.g) * deepBlend;
      const inB = _bColC.b + (_bColTmp.b - _bColC.b) * deepBlend;
      const edgeMask = Math.max(rimBlend, tipBlend);
      const furR = _bColA.r + (_bColB.r - _bColA.r) * tipBlend;
      const furG = _bColA.g + (_bColB.g - _bColA.g) * tipBlend;
      const furB = _bColA.b + (_bColB.b - _bColA.b) * tipBlend;

      frontCol.push(
        inR + (furR - inR) * edgeMask,
        inG + (furG - inG) * edgeMask,
        inB + (furB - inB) * edgeMask,
      );
      backCol.push(furR, furG, furB);
    }
  }

  const frontVertCount = (segU + 1) * (segV + 1);
  const positions = frontPos.concat(backPos);
  const uvs = frontUv.concat(backUv);
  const colors = frontCol.concat(backCol);
  const indices: number[] = [];

  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * cols + iu;
      const b = a + 1;
      const c = (iv + 1) * cols + iu;
      const d = c + 1;
      // Front concave face (+Z outward): (+X) x (+Y) = +Z
      indices.push(a, b, c, b, d, c);

      // Back outer face (-Z outward): reversed winding
      const ba = frontVertCount + a;
      const bb = frontVertCount + b;
      const bc = frontVertCount + c;
      const bd = frontVertCount + d;
      indices.push(ba, bc, bb, bb, bc, bd);
    }
  }

  // Stitch left/right helix edges and bottom/top rims watertight with outward normals
  for (let iv = 0; iv < segV; iv++) {
    // Left edge (iu = 0, outward -X)
    const f0 = iv * cols;
    const f1 = (iv + 1) * cols;
    const b0 = frontVertCount + f0;
    const b1 = frontVertCount + f1;
    indices.push(f0, f1, b0, f1, b1, b0);

    // Right edge (iu = segU, outward +X)
    const rf0 = iv * cols + segU;
    const rf1 = (iv + 1) * cols + segU;
    const rb0 = frontVertCount + rf0;
    const rb1 = frontVertCount + rf1;
    indices.push(rf0, rb0, rf1, rf1, rb0, rb1);
  }
  for (let iu = 0; iu < segU; iu++) {
    // Bottom edge (iv = 0, outward -Y)
    const f0 = iu;
    const f1 = iu + 1;
    const b0 = frontVertCount + f0;
    const b1 = frontVertCount + f1;
    indices.push(f0, b0, f1, f1, b0, b1);

    // Top tip edge (iv = segV, outward +Y)
    const tf0 = segV * cols + iu;
    const tf1 = tf0 + 1;
    const tb0 = frontVertCount + tf0;
    const tb1 = frontVertCount + tf1;
    indices.push(tf0, tf1, tb0, tf1, tb1, tb0);
  }

  const raw = new THREE.BufferGeometry();
  raw.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  raw.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  raw.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  raw.setIndex(indices);
  raw.computeVertexNormals();
  return toNonIndexedClean(raw);
}

/**
 * Builds a contoured festive holiday saddle blanket draped tightly over the reindeer torso
 * curvature with scalloped lower edges and integrated golden braided trim border.
 */
function buildDrapedSaddleBlanket(
  saddleHex: number,
  trimHex: number,
): THREE.BufferGeometry {
  const segZ = 14;
  const segA = 20;
  const zMin = -0.235;
  const zMax = 0.155;
  const maxAngle = 1.92; // wraps smoothly from spine (0) down both flanks (~110 deg)

  const positions: number[] = [];
  const uvs: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];

  _bColA.setHex(saddleHex);
  _bColB.setHex(trimHex);

  const cols = segA + 1;
  const layerVerts = (segZ + 1) * cols;

  // Build outer draped shell (layer 0) and inner shell (layer 1)
  for (let layer = 0; layer < 2; layer++) {
    const radialPad = layer === 0 ? 0.014 : 0.004;
    for (let iz = 0; iz <= segZ; iz++) {
      const vz = iz / segZ;
      const z = zMin + (zMax - zMin) * vz;
      // Match torso cross-section envelope smoothly along [-0.235 .. +0.155]
      const zNorm = (z + 0.24) / 0.40;
      const rx = 0.160 + Math.sin(zNorm * Math.PI) * 0.017 + zNorm * 0.010;
      const ryTop = 0.174 + zNorm * 0.024;
      const ryBot = 0.165 + zNorm * 0.018;
      const centerY = 0.015 - Math.sin(zNorm * Math.PI) * 0.012;

      // Subtle festive scalloped lower hem wave along Z
      const scallop = Math.abs(Math.sin(vz * Math.PI * 4.0)) * 0.065;

      for (let ia = 0; ia <= segA; ia++) {
        const va = ia / segA;
        // Angle from -maxAngle (right flank) through 0 (spine top) to +maxAngle (left flank)
        const ang = (va * 2 - 1) * (maxAngle + scallop);
        const sa = Math.sin(ang);
        const ca = Math.cos(ang);
        const ry = ca >= 0 ? ryTop : ryBot;

        const px = (rx + radialPad) * sa;
        const py = centerY + (ry + radialPad) * ca;
        positions.push(px, py, z);
        uvs.push(va * 2.0, vz * 2.0);

        // Golden braided border trim along bottom hem, front edge, and rear edge + side diamond accent
        const edgeA = Math.abs(va * 2 - 1);
        const edgeZ = Math.min(vz, 1 - vz);
        const isTrim =
          edgeA > 0.85 ||
          edgeZ < 0.095 ||
          (edgeA > 0.44 &&
            edgeA < 0.68 &&
            Math.abs(vz - 0.5) + Math.abs(edgeA - 0.56) * 0.9 < 0.11);
        const col = isTrim ? _bColB : _bColA;
        colors.push(col.r, col.g, col.b);
      }
    }
  }

  // Outer shell triangles (va increases -X -> +X across top; vz increases -Z -> +Z)
  // At spine top (ang=0): d/dva = (+X), d/dvz = (+Z); (+Z) x (+X) = +Y (outward!)
  for (let iz = 0; iz < segZ; iz++) {
    for (let ia = 0; ia < segA; ia++) {
      const a = iz * cols + ia;
      const b = a + 1;
      const c = (iz + 1) * cols + ia;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);

      // Inner shell (inward normal)
      const ia0 = layerVerts + a;
      const ib0 = layerVerts + b;
      const ic0 = layerVerts + c;
      const id0 = layerVerts + d;
      indices.push(ia0, ib0, ic0, ib0, id0, ic0);
    }
  }

  // Stitch outer perimeter edges so blanket has clean plush thickness
  for (let iz = 0; iz < segZ; iz++) {
    // Right hem (ia = 0)
    const o0 = iz * cols;
    const o1 = (iz + 1) * cols;
    indices.push(o0, layerVerts + o0, o1, o1, layerVerts + o0, layerVerts + o1);
    // Left hem (ia = segA)
    const lo0 = iz * cols + segA;
    const lo1 = (iz + 1) * cols + segA;
    indices.push(lo0, lo1, layerVerts + lo0, lo1, layerVerts + lo1, layerVerts + lo0);
  }
  for (let ia = 0; ia < segA; ia++) {
    // Rear edge (iz = 0, outward -Z)
    const o0 = ia;
    const o1 = ia + 1;
    indices.push(o0, o1, layerVerts + o0, o1, layerVerts + o1, layerVerts + o0);
    // Front edge (iz = segZ, outward +Z)
    const fo0 = segZ * cols + ia;
    const fo1 = fo0 + 1;
    indices.push(fo0, layerVerts + fo0, fo1, fo1, layerVerts + fo0, layerVerts + fo1);
  }

  const raw = new THREE.BufferGeometry();
  raw.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  raw.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  raw.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  raw.setIndex(indices);
  raw.computeVertexNormals();
  return toNonIndexedClean(raw);
}

/**
 * Builds a single sculpted cloven caribou hoof half via smooth LatheGeometry with sloped
 * dorsal wall and crisp flat ground sole at local y = 0.
 */
function buildClovenHoofHalfGeometry(hoofHex: number): THREE.BufferGeometry {
  // Profile from flat sole (y = 0) curving smoothly up to coronet band (y = 0.056)
  const geo = buildLatheProfileGeometry(
    [
      [0.001, 0.0],
      [0.0175, 0.0],
      [0.0195, 0.008],
      [0.0185, 0.022],
      [0.0160, 0.038],
      [0.0142, 0.050],
      [0.0120, 0.056],
      [0.001, 0.056],
    ],
    10,
    0.84,
    1.52,
    hoofHex,
    0x332924,
  );
  // Subtle forward dorsal toe shear so the cloven toe angles forward naturally like real deer hooves
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    const z = pos.getZ(i);
    pos.setZ(i, z + (0.056 - y) * 0.24);
  }
  pos.needsUpdate = true;
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a turned vintage brass sleigh bell via LatheGeometry with spherical bell shell,
 * raised equatorial casting lip, and lower acoustic rim.
 */
function buildBrassSleighBellGeometry(): THREE.BufferGeometry {
  return buildLatheProfileGeometry(
    [
      [0.001, -1.0],
      [0.42, -0.94],
      [0.74, -0.72],
      [0.95, -0.34],
      [1.08, -0.06],
      [1.10, 0.04],
      [0.96, 0.14],
      [0.92, 0.42],
      [0.72, 0.76],
      [0.38, 0.96],
      [0.18, 1.04],
      [0.001, 1.06],
    ],
    12,
    1.0,
    1.0,
  );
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
  boneIndex: number;
  roughness: number;
  metalness: number;
  furWeight: number;
  eyeMask: number;
}

type FaunaPbrPreset = readonly [number, number, number, number];

// [roughness, metalness, furWeight, eyeMask] for unified multi-PBR WinterFauna shader
const PBR_FUR: FaunaPbrPreset = [0.85, 0.0, 1.0, 0.0];
const PBR_VELVET_ANTLER: FaunaPbrPreset = [0.89, 0.0, 0.62, 0.0];
const PBR_VELVET_COLLAR: FaunaPbrPreset = [0.74, 0.0, 0.35, 0.0];
const PBR_LEATHER: FaunaPbrPreset = [0.43, 0.03, 0.0, 0.0];
const PBR_HOOF_HORN: FaunaPbrPreset = [0.36, 0.02, 0.0, 0.0];
const PBR_ANTIQUE_BRASS: FaunaPbrPreset = [0.30, 0.86, 0.0, 0.0];
const PBR_EYE_GLOSS: FaunaPbrPreset = [0.07, 0.0, 0.0, 1.0];
const PBR_WOOD_PINE: FaunaPbrPreset = [0.86, 0.0, 0.22, 0.0];

const _identityMat = new THREE.Matrix4();
const _tintCol = new THREE.Color();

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
      boneIndex: 0,
      roughness: PBR_FUR[0],
      metalness: PBR_FUR[1],
      furWeight: PBR_FUR[2],
      eyeMask: PBR_FUR[3],
    });
    this.totalVerts += pos.count;
  }

  /**
   * Absorbs all parts from a local-space sub-bucket into this merged/skinned bucket,
   * pre-multiplying by `parentMatrix` (e.g. a rest-pose `Bone.matrixWorld`), tagging each
   * vertex with `boneIndex` and per-part PBR surface properties `(roughness, metalness, furWeight, eyeMask)`.
   */
  public absorb(
    src: SculptBucket,
    parentMatrix: THREE.Matrix4,
    boneIndex: number,
    pbr: FaunaPbrPreset,
    overrideHex?: number,
  ): void {
    const useOverride = overrideHex !== undefined;
    if (useOverride) {
      _tintCol.setHex(overrideHex);
    }
    for (let i = 0; i < src.parts.length; i++) {
      const sp = src.parts[i];
      const pos = sp.geo.getAttribute('position');
      if (!pos || pos.count === 0) continue;
      const combined = new THREE.Matrix4().multiplyMatrices(parentMatrix, sp.matrix);
      this.parts.push({
        geo: sp.geo,
        matrix: combined,
        r: useOverride ? _tintCol.r : sp.r,
        g: useOverride ? _tintCol.g : sp.g,
        b: useOverride ? _tintCol.b : sp.b,
        useGeoColors: useOverride ? false : sp.useGeoColors,
        disposeAfterBuild: sp.disposeAfterBuild,
        boneIndex,
        roughness: pbr[0],
        metalness: pbr[1],
        furWeight: pbr[2],
        eyeMask: pbr[3],
      });
      this.totalVerts += pos.count;
    }
    src.parts.length = 0;
    src.totalVerts = 0;
  }

  public build(
    withVertexColors: boolean,
    withPbr = false,
    withSkinning = false,
  ): THREE.BufferGeometry | null {
    if (this.totalVerts === 0) return null;

    const positions = new Float32Array(this.totalVerts * 3);
    const normals = new Float32Array(this.totalVerts * 3);
    const uvs = new Float32Array(this.totalVerts * 2);
    const colors = withVertexColors ? new Float32Array(this.totalVerts * 3) : null;
    const pbrAttr = withPbr ? new Float32Array(this.totalVerts * 4) : null;
    const skinIndices = withSkinning ? new Uint16Array(this.totalVerts * 4) : null;
    const skinWeights = withSkinning ? new Float32Array(this.totalVerts * 4) : null;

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
        const out4 = (cursor + i) * 4;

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

        if (pbrAttr) {
          pbrAttr[out4] = part.roughness;
          pbrAttr[out4 + 1] = part.metalness;
          pbrAttr[out4 + 2] = part.furWeight;
          pbrAttr[out4 + 3] = part.eyeMask;
        }

        if (skinIndices && skinWeights) {
          skinIndices[out4] = part.boneIndex;
          skinWeights[out4] = 1.0;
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
    if (pbrAttr) {
      merged.setAttribute('aFaunaPbr', new THREE.BufferAttribute(pbrAttr, 4));
    }
    if (skinIndices && skinWeights) {
      merged.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
      merged.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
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

function periodicValueNoise(
  u: number,
  v: number,
  periodX: number,
  periodY: number,
  seed: number,
): number {
  const gx = u * periodX;
  const gy = v * periodY;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);
  const x0 = ((ix % periodX) + periodX) % periodX;
  const y0 = ((iy % periodY) + periodY) % periodY;
  const x1 = (x0 + 1) % periodX;
  const y1 = (y0 + 1) % periodY;
  const n00 = hash2D(x0, y0, seed);
  const n10 = hash2D(x1, y0, seed);
  const n01 = hash2D(x0, y1, seed);
  const n11 = hash2D(x1, y1, seed);
  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

function createCoatTextures(): {
  furNormal: THREE.DataTexture;
  furGrain: THREE.DataTexture;
  all: THREE.Texture[];
} {
  const size = 256;
  const heights = new Float32Array(size * size);
  const dappleField = new Float32Array(size * size);
  const sheenField = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const vNorm = y / size;
    const v = vNorm * Math.PI * 2;
    for (let x = 0; x < size; x++) {
      const uNorm = x / size;
      const u = uNorm * Math.PI * 2;

      // Multi-scale directional winter coat bristles flowing smoothly along V (pelt flow)
      const waveWarp =
        Math.sin(v * 4 + u * 2) * 0.85 + Math.cos(v * 7 - u * 3) * 0.42;
      const bristleFine =
        Math.sin(u * 48 + waveWarp * 1.4) * 0.17 +
        Math.cos(u * 76 - v * 4 + waveWarp) * 0.11;
      const bristleGuard =
        Math.sin(u * 23 + Math.sin(v * 6) * 1.15) * 0.19 +
        Math.cos(u * 14 - v * 3 + Math.sin(u * 6) * 0.55) * 0.12;
      // Elongated soft hair clumps along coat lay direction
      const clump =
        (periodicValueNoise(uNorm, vNorm, 32, 10, 409) - 0.5) * 0.24 +
        (periodicValueNoise(uNorm, vNorm, 64, 20, 811) - 0.5) * 0.16;
      const micro = (hash2D(x, y, 1297) - 0.5) * 0.08;

      const h = THREE.MathUtils.clamp(
        0.52 + bristleFine + bristleGuard + clump + micro,
        0,
        1,
      );
      const idx = y * size + x;
      heights[idx] = h;

      // Subtle dappled winter caribou shoulder/flank coat mottling (periodic & seamless)
      const dapple =
        periodicValueNoise(uNorm, vNorm, 5, 5, 2027) * 0.58 +
        periodicValueNoise(uNorm, vNorm, 11, 9, 3191) * 0.42;
      dappleField[idx] = THREE.MathUtils.clamp(dapple, 0, 1);

      // Silky guard-hair tip luster
      sheenField[idx] = THREE.MathUtils.clamp(
        0.35 + Math.max(0, bristleFine + bristleGuard) * 1.35 + clump * 0.5,
        0,
        1,
      );
    }
  }

  const normalData = new Uint8Array(size * size * 4);
  const grainData = new Uint8Array(size * size * 4);
  const mask = size - 1;
  const strength = 2.45;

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

      const idx = y * size + x;
      const off = idx * 4;
      normalData[off] = Math.round((-dx * invLen * 0.5 + 0.5) * 255);
      normalData[off + 1] = Math.round((-dy * invLen * 0.5 + 0.5) * 255);
      normalData[off + 2] = Math.round((dz * invLen * 0.5 + 0.5) * 255);
      normalData[off + 3] = 255;

      // R = directional bristle depth, G = soft dappled pelt shading, B = guard-hair sheen
      grainData[off] = Math.round(heights[idx] * 255);
      grainData[off + 1] = Math.round(dappleField[idx] * 255);
      grainData[off + 2] = Math.round(sheenField[idx] * 255);
      grainData[off + 3] = 255;
    }
  }

  const furNormal = new THREE.DataTexture(normalData, size, size, THREE.RGBAFormat);
  furNormal.colorSpace = THREE.NoColorSpace;
  furNormal.wrapS = THREE.RepeatWrapping;
  furNormal.wrapT = THREE.RepeatWrapping;
  furNormal.repeat.set(3, 3);
  furNormal.magFilter = THREE.LinearFilter;
  furNormal.minFilter = THREE.LinearMipmapLinearFilter;
  furNormal.generateMipmaps = true;
  furNormal.needsUpdate = true;

  const furGrain = new THREE.DataTexture(grainData, size, size, THREE.RGBAFormat);
  furGrain.colorSpace = THREE.NoColorSpace;
  furGrain.wrapS = THREE.RepeatWrapping;
  furGrain.wrapT = THREE.RepeatWrapping;
  furGrain.repeat.set(3, 3);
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
  bodyPivot: THREE.Object3D;
  torsoMesh: THREE.Object3D;
  neckPivot: THREE.Object3D;
  collarPivot: THREE.Object3D;
  headPivot: THREE.Object3D;
  eyelidPivot: THREE.Object3D;
  earL: THREE.Object3D;
  earR: THREE.Object3D;
  tailPivot: THREE.Object3D;
  frontLegL: THREE.Object3D;
  frontShinL: THREE.Object3D;
  frontFetlockL: THREE.Object3D;
  frontLegR: THREE.Object3D;
  frontShinR: THREE.Object3D;
  frontFetlockR: THREE.Object3D;
  hindLegL: THREE.Object3D;
  hindLegR: THREE.Object3D;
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
  pawPoofCount: number;
  headShakeTimer: number;
  headShakeCooldown: number;
  headShakeFleckStage: number;
  collarRoll: number;
  collarRollVel: number;
  breathTimer: number;
  petTimer: number;
  treatIndex: number;
}

interface RobinActor {
  name: string;
  root: THREE.Group;
  bodyPivot: THREE.Object3D;
  headPivot: THREE.Object3D;
  wingL: THREE.Object3D;
  wingR: THREE.Object3D;
  tailPivot: THREE.Object3D;
  position: THREE.Vector3;
  baseYaw: number;
  phase: number;
  perchHopRadius: number;
  perchCurvature: number;
  // Dynamic animation states (mutated in-place, zero allocations)
  headYaw: number;
  headPitch: number;
  headRoll: number;
  targetHeadYaw: number;
  targetHeadPitch: number;
  targetHeadRoll: number;
  headHoldTimer: number;
  doubleTiltStage: number;
  doubleTiltDir: number;
  perchOffsetX: number;
  perchOffsetZ: number;
  hopTimer: number;
  hopDuration: number;
  hopCooldown: number;
  hopStartX: number;
  hopStartZ: number;
  hopTargetX: number;
  hopTargetZ: number;
  hopStartYaw: number;
  hopTargetYaw: number;
  hopArcBow: number;
  hopHeight: number;
  currentYawOffset: number;
  landingSquash: number;
  tailPumpTimer: number;
  wingTimer: number;
  wingDuration: number;
  wingMode: 0 | 1;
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
  private readonly ownedSkeletons: THREE.Skeleton[] = [];

  // Owned TSL NodeMaterials (consolidated to 2 ultra-lean shaders: unified multi-PBR + subtle Rudolph nose!)
  private readonly unifiedFaunaMat: THREE.MeshStandardNodeMaterial;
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

    // 1. Create consolidated photorealistic WebGPU TSL materials (2 materials total instead of 6!)
    this.unifiedFaunaMat = this.createUnifiedFaunaMaterial(coatTex.furNormal, coatTex.furGrain);
    this.rudolphNoseMat = this.createRudolphNoseMaterial();
    this.ownedMaterials.push(this.unifiedFaunaMat, this.rudolphNoseMat);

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
    deer.headShakeTimer = 0; // cancel idle shake cleanly on affectionate pet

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

    for (let i = 0; i < this.ownedSkeletons.length; i++) {
      this.ownedSkeletons[i].dispose();
    }
    this.ownedSkeletons.length = 0;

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

  /**
   * Unified photorealistic multi-PBR WebGPU TSL material shared by all reindeer,
   * robins, leather harness traces, brass bells, antlers, hooves, and cedar perch.
   * Per-vertex `aFaunaPbr = vec4(roughness, metalness, furWeight, eyeMask)` selects
   * coat bristle relief, velvety antler sheen, satin leather, antique brass luster,
   * or wet corneal catchlights in ONE single WGSL pipeline (shadow-pass safe!).
   */
  private createUnifiedFaunaMaterial(
    furNormal: THREE.DataTexture,
    furGrain: THREE.DataTexture,
  ): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaUnifiedTSL';
    mat.roughness = 1.0;
    mat.metalness = 1.0;
    mat.side = THREE.FrontSide;

    const vPbr = varying(attribute('aFaunaPbr', 'vec4'), 'vFaunaPbr');
    const baseRough = vPbr.x;
    const baseMetal = vPbr.y;
    const furWeight = vPbr.z;
    const eyeMask = vPbr.w;

    // Multi-scale Arctic winter coat bristle relief + dappled pelt mottling
    const uvScaled = uv().mul(vec2(3.4, 3.4));
    const furTex = texture(furGrain, uvScaled);
    const dappleTex = texture(furGrain, uv().mul(vec2(1.2, 1.2)));

    // Fur/velvet gets directional bristle micro-variation; leather/brass/eyes stay crisp
    const bristle = furTex.r.mul(0.26).add(0.87);
    const dapple = dappleTex.g.mul(0.18).add(0.91);
    const coatMod = mix(float(1.0), bristle.mul(dapple), furWeight);

    // Per-material normal strength: rich fur bristles, soft velvet antlers, crisp eyes/brass
    const nonMetalNonEye = float(1.0).sub(max(baseMetal, eyeMask));
    const normStrength = furWeight.mul(0.38).add(nonMetalNonEye.mul(0.05));
    mat.normalNode = normalMap(
      texture(furNormal, uvScaled),
      vec2(normStrength, normStrength),
    );

    // Subtle upper-back & antler frost dusting (never on glossy eyes or metallic brass)
    const frostAllow = float(1.0).sub(max(eyeMask, baseMetal.mul(0.75)));
    const snowDust = smoothstep(0.76, 0.98, normalWorld.y)
      .mul(this.shaders.uniforms.snowCoverage)
      .mul(0.15)
      .mul(frostAllow);
    const albedo = vertexColor().rgb.mul(coatMod);
    mat.colorNode = mix(albedo, vec3(0.92, 0.95, 0.99), snowDust);

    // Per-surface roughness modulation (bristle micro-roughness on fur, crisp wet gloss on eyes)
    const furRoughJitter = furTex.r.sub(0.5).mul(0.12).mul(furWeight);
    mat.roughnessNode = clamp(baseRough.add(furRoughJitter), 0.05, 0.96);
    mat.metalnessNode = baseMetal;

    // View-dependent velvet/guard-hair grazing sheen + natural warm lantern corneal catchlight
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const rim2 = oneMinus.mul(oneMinus);
    const rim3 = rim2.mul(oneMinus);

    const guardSheen = furTex.b.mul(rim2).mul(0.075).mul(furWeight);
    const warmCoatScatter = albedo
      .mul(vec3(0.055, 0.036, 0.022))
      .mul(ndotv)
      .mul(furWeight);
    const ambientRim = this.shaders.uniforms.ambientTint.rgb
      .mul(rim3)
      .mul(mix(float(0.045), float(0.085), furWeight))
      .mul(float(1.0).sub(eyeMask));

    // Crisp, tiny realistic corneal lantern glint on eyes (zero anime glare!)
    const glintDir = normalize(viewDir.add(vec3(0.24, 0.42, 0.18)));
    const glint = smoothstep(0.965, 0.996, dot(normalWorld, glintDir)).mul(eyeMask);
    const eyeCatchlight = vec3(0.88, 0.80, 0.68).mul(glint);

    mat.emissiveNode = ambientRim
      .add(albedo.mul(guardSheen))
      .add(warmCoatScatter)
      .add(eyeCatchlight);

    return mat;
  }

  /**
   * Subtle, photorealistic warm lantern-lit rosy sheen for Rudolph's nose
   * (zero neon cartoon blowout — reads like warm inner candlelight in winter frost).
   */
  private createRudolphNoseMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'WinterFaunaRudolphRosyNose';
    mat.color = new THREE.Color(0x8c1b20);
    mat.roughness = 0.22;
    mat.metalness = 0.0;
    mat.side = THREE.FrontSide;

    const slowPulse = sin(this.shaders.uniforms.time.mul(2.1)).mul(0.09).add(0.91);
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);

    // Restrained warm rosy winter lantern sheen (gently brightens when petted)
    const innerRosy = vec3(0.36, 0.065, 0.032).mul(ndotv.mul(0.55).add(0.45));
    const warmRim = vec3(0.14, 0.045, 0.015).mul(oneMinus.mul(oneMinus));
    const glintDir = normalize(viewDir.add(vec3(0.20, 0.46, 0.18)));
    const dampGlint = smoothstep(0.955, 0.994, dot(normalWorld, glintDir)).mul(0.28);
    const petBoost = float(1.0).add(this.uRudolphBoost.mul(0.42));

    mat.emissiveNode = innerRosy
      .add(warmRim)
      .mul(slowPulse)
      .mul(petBoost)
      .add(vec3(1.0, 0.88, 0.76).mul(dampGlint));

    return mat;
  }

  private createTrackedMesh(
    bucket: SculptBucket,
    material: THREE.Material,
    name: string,
    withVertexColors: boolean,
    castShadow: boolean,
    receiveShadow: boolean,
    withPbr = false,
  ): THREE.Mesh | null {
    const geo = bucket.build(withVertexColors, withPbr, false);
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
      coatPrimary: 0x623924, // mottled Arctic chestnut-umber winter coat
      coatDark: 0x412416,
      coatWarm: 0x7e4f34,
      ruffCream: 0xeee6d6,
      muzzlePale: 0xe2d3bc,
      hoofDark: 0x1c1714,
      antlerBase: 0x6f5a46, // warm taupe fuzzy velvet antler base
      antlerTip: 0xdfd1b8, // pale rubbed winter antler tips
      saddleColor: 0x7d1620, // deep Victorian oxblood wool saddle cloth
      saddleTrim: 0xc8a35a, // antique gold bullion trim
    };

    const dasherPalette: ReindeerCoatPalette = {
      coatPrimary: 0x744d33, // weathered alpine fawn-brown winter pelt
      coatDark: 0x4f321e,
      coatWarm: 0x926849,
      ruffCream: 0xf0e9db,
      muzzlePale: 0xe6d9c3,
      hoofDark: 0x1e1814,
      antlerBase: 0x65503e,
      antlerTip: 0xdacbb0,
      saddleColor: 0x1d4330, // deep Bavarian pine green wool saddle cloth
      saddleTrim: 0xc8a35a,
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

    // Merge stitched leather traces + antique brass hitch rings into ONE unified static mesh!
    const traceMergedB = new SculptBucket();
    traceMergedB.absorb(traceLeatherB, _identityMat, 0, PBR_LEATHER, 0x46191e);
    traceMergedB.absorb(traceBrassB, _identityMat, 0, PBR_ANTIQUE_BRASS, 0xc8a35a);

    const traceMesh = this.createTrackedMesh(
      traceMergedB,
      this.unifiedFaunaMat,
      'Reindeer_HarnessTraces',
      true,
      false,
      true,
      true,
    );
    if (traceMesh) {
      traceMesh.updateMatrix();
      traceMesh.matrixAutoUpdate = false;
      this.group.add(traceMesh);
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
    this.group.add(root);

    // Build 18-bone articulation skeleton at origin rest pose (ALL sub-parts merge into 1 SkinnedMesh!)
    const rootBone = new THREE.Bone();
    rootBone.name = `Reindeer_${name}_RootBone`;

    const bodyPivot = new THREE.Bone();
    bodyPivot.name = `Reindeer_${name}_BodyPivot`;
    bodyPivot.position.set(0, 0.96, 0);
    rootBone.add(bodyPivot);

    // Leaf ribcage bone so breathing scale expands barrel without distorting neck/head/tail
    const torsoBone = new THREE.Bone();
    torsoBone.name = `Reindeer_${name}_TorsoBone`;
    bodyPivot.add(torsoBone);

    const tailPivot = new THREE.Bone();
    tailPivot.name = `Reindeer_${name}_TailPivot`;
    tailPivot.position.set(0, 0.10, -0.505);
    bodyPivot.add(tailPivot);

    const neckPivot = new THREE.Bone();
    neckPivot.name = `Reindeer_${name}_NeckPivot`;
    neckPivot.position.set(0, 0.09, 0.31);
    bodyPivot.add(neckPivot);

    const collarPivot = new THREE.Bone();
    collarPivot.name = `Reindeer_${name}_CollarPivot`;
    collarPivot.position.set(0, 0.075, 0.050);
    neckPivot.add(collarPivot);

    const headPivot = new THREE.Bone();
    headPivot.name = `Reindeer_${name}_HeadPivot`;
    headPivot.position.set(0, 0.415, 0.200);
    neckPivot.add(headPivot);

    const eyelidPivot = new THREE.Bone();
    eyelidPivot.name = `Reindeer_${name}_Eyelids`;
    eyelidPivot.position.set(0, 0.046, 0.098);
    headPivot.add(eyelidPivot);

    const earL = new THREE.Bone();
    earL.name = `Reindeer_${name}_EarL`;
    earL.position.set(0.072, 0.094, -0.012);
    headPivot.add(earL);

    const earR = new THREE.Bone();
    earR.name = `Reindeer_${name}_EarR`;
    earR.position.set(-0.072, 0.094, -0.012);
    headPivot.add(earR);

    const frontLegL = new THREE.Bone();
    frontLegL.name = `Reindeer_${name}_FrontLegL`;
    frontLegL.position.set(0.114, 0.82, 0.285);
    rootBone.add(frontLegL);

    const frontShinL = new THREE.Bone();
    frontShinL.name = `Reindeer_${name}_FrontShinL`;
    frontShinL.position.set(0, -0.37, 0.004);
    frontLegL.add(frontShinL);

    const frontFetlockL = new THREE.Bone();
    frontFetlockL.name = `Reindeer_${name}_FrontFetlockL`;
    frontFetlockL.position.set(0, -0.33, 0.002);
    frontShinL.add(frontFetlockL);

    const frontLegR = new THREE.Bone();
    frontLegR.name = `Reindeer_${name}_FrontLegR`;
    frontLegR.position.set(-0.114, 0.82, 0.285);
    rootBone.add(frontLegR);

    const frontShinR = new THREE.Bone();
    frontShinR.name = `Reindeer_${name}_FrontShinR`;
    frontShinR.position.set(0, -0.37, 0.004);
    frontLegR.add(frontShinR);

    const frontFetlockR = new THREE.Bone();
    frontFetlockR.name = `Reindeer_${name}_FrontFetlockR`;
    frontFetlockR.position.set(0, -0.33, 0.002);
    frontShinR.add(frontFetlockR);

    const hindLegL = new THREE.Bone();
    hindLegL.name = `Reindeer_${name}_HindLegL`;
    hindLegL.position.set(0.118, 0.84, -0.315);
    rootBone.add(hindLegL);

    const hindLegR = new THREE.Bone();
    hindLegR.name = `Reindeer_${name}_HindLegR`;
    hindLegR.position.set(-0.118, 0.84, -0.315);
    rootBone.add(hindLegR);

    const bones: THREE.Bone[] = [
      rootBone,      // 0
      bodyPivot,     // 1
      torsoBone,     // 2
      tailPivot,     // 3
      neckPivot,     // 4
      collarPivot,   // 5
      headPivot,     // 6
      eyelidPivot,   // 7
      earL,          // 8
      earR,          // 9
      frontLegL,     // 10
      frontShinL,    // 11
      frontFetlockL, // 12
      frontLegR,     // 13
      frontShinR,    // 14
      frontFetlockR, // 15
      hindLegL,      // 16
      hindLegR,      // 17
    ];

    // Compute exact origin rest-pose matrices for baking all sub-buckets into 1 skinned buffer
    rootBone.updateMatrixWorld(true);
    const skinnedBucket = new SculptBucket();

    // --- 1. Continuous Sculpted Torso (Barrel Chest, Withers, Sloped Haunches, Draped Saddle) ---
    const torsoFurB = new SculptBucket();
    const torsoBrassB = new SculptBucket();
    const torsoLeatherB = new SculptBucket();

    // Seamless 22-station anatomical caribou body loft: sloped rump -> athletic waist -> deep barrel -> withers -> proud chest prow
    const torsoLoft = buildAnatomicalLoft(
      [
        {
          y: 0.022,
          z: -0.535,
          rx: 0.042,
          ryTop: 0.048,
          ryBot: 0.044,
          colTop: pal.ruffCream,
          colSide: pal.ruffCream,
          colBot: pal.ruffCream,
        },
        {
          y: 0.028,
          z: -0.468,
          rx: 0.122,
          ryTop: 0.122,
          ryBot: 0.114,
          colTop: pal.coatPrimary,
          colSide: pal.ruffCream,
          colBot: pal.ruffCream,
        },
        {
          y: 0.036,
          z: -0.345,
          rx: 0.172,
          ryTop: 0.170,
          ryBot: 0.162,
          colTop: pal.coatDark,
          colSide: pal.coatPrimary,
          colBot: pal.ruffCream,
          crest: 0.06,
          flankFull: 0.04,
          dapple: 0.72,
        },
        {
          y: 0.010,
          z: -0.205,
          rx: 0.150,
          ryTop: 0.164,
          ryBot: 0.138,
          colTop: pal.coatDark,
          colSide: pal.coatWarm,
          colBot: pal.ruffCream,
          crest: 0.05,
          dapple: 0.85,
        },
        {
          y: 0.002,
          z: -0.015,
          rx: 0.174,
          ryTop: 0.180,
          ryBot: 0.176,
          colTop: pal.coatDark,
          colSide: pal.coatWarm,
          colBot: pal.ruffCream,
          crest: 0.09,
          flankFull: 0.04,
          dapple: 0.95,
        },
        {
          y: 0.022,
          z: 0.188,
          rx: 0.180,
          ryTop: 0.206,
          ryBot: 0.186,
          colTop: pal.coatDark,
          colSide: pal.coatPrimary,
          colBot: pal.ruffCream,
          crest: 0.18,
          keel: 0.12,
          flankFull: 0.05,
          dapple: 0.88,
        },
        {
          y: -0.008,
          z: 0.348,
          rx: 0.152,
          ryTop: 0.156,
          ryBot: 0.168,
          colTop: pal.coatPrimary,
          colSide: pal.coatWarm,
          colBot: pal.ruffCream,
          keel: 0.20,
          dapple: 0.45,
        },
        {
          y: -0.036,
          z: 0.442,
          rx: 0.072,
          ryTop: 0.066,
          ryBot: 0.078,
          colTop: pal.ruffCream,
          colSide: pal.ruffCream,
          colBot: pal.ruffCream,
          keel: 0.16,
        },
      ],
      22,
      20,
      true,
      true,
      1.6,
      1.9,
      isRudolph ? 1.3 : 4.1,
    );
    torsoFurB.add(torsoLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Fuller layered creamy winter chest mane — sculpted curved feathery cascades (ZERO spheres!)
    const chestManeSpecs: Array<{
      x: number;
      topY: number;
      topZ: number;
      midY: number;
      midZ: number;
      tipY: number;
      tipZ: number;
      w: number;
      d: number;
    }> = [
      { x: 0.0, topY: 0.075, topZ: 0.375, midY: -0.055, midZ: 0.458, tipY: -0.215, tipZ: 0.372, w: 0.094, d: 0.044 },
      { x: 0.064, topY: 0.058, topZ: 0.360, midY: -0.050, midZ: 0.432, tipY: -0.182, tipZ: 0.352, w: 0.066, d: 0.036 },
      { x: -0.064, topY: 0.058, topZ: 0.360, midY: -0.050, midZ: 0.432, tipY: -0.182, tipZ: 0.352, w: 0.066, d: 0.036 },
      { x: 0.112, topY: 0.032, topZ: 0.330, midY: -0.045, midZ: 0.388, tipY: -0.145, tipZ: 0.328, w: 0.048, d: 0.030 },
      { x: -0.112, topY: 0.032, topZ: 0.330, midY: -0.045, midZ: 0.388, tipY: -0.145, tipZ: 0.328, w: 0.048, d: 0.030 },
    ];
    for (let mi = 0; mi < chestManeSpecs.length; mi++) {
      const m = chestManeSpecs[mi];
      const maneGeo = buildAnatomicalLoft(
        [
          {
            x: m.x,
            y: m.topY,
            z: m.topZ,
            rx: m.w * 0.85,
            ryTop: m.d * 0.78,
            ryBot: m.d * 0.65,
            colTop: pal.ruffCream,
            colSide: pal.ruffCream,
            colBot: 0xe6dac4,
          },
          {
            x: m.x * 0.96,
            y: m.midY,
            z: m.midZ,
            rx: m.w,
            ryTop: m.d,
            ryBot: m.d * 0.72,
            colTop: 0xf7f2e8,
            colSide: pal.ruffCream,
            colBot: 0xe5d7bf,
            crest: 0.16,
          },
          {
            x: m.x * 0.85,
            y: (m.midY + m.tipY) * 0.5,
            z: (m.midZ + m.tipZ) * 0.5 + 0.015,
            rx: m.w * 0.64,
            ryTop: m.d * 0.66,
            ryBot: m.d * 0.50,
            colTop: 0xf8f4ec,
            colSide: pal.ruffCream,
            colBot: pal.ruffCream,
          },
          {
            x: m.x * 0.74,
            y: m.tipY,
            z: m.tipZ,
            rx: 0.012,
            ryTop: 0.010,
            ryBot: 0.008,
            colTop: 0xf9f6ef,
            colSide: 0xf6f0e4,
            colBot: pal.ruffCream,
          },
        ],
        7,
        10,
        true,
        true,
        1.0,
        1.6,
        mi * 1.9,
      );
      torsoFurB.add(maneGeo, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
    }

    // Contoured festive embroidered holiday saddle blanket draped tightly over torso curvature
    const saddleGeo = buildDrapedSaddleBlanket(pal.saddleColor, pal.saddleTrim);
    torsoFurB.add(saddleGeo, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Burgundy stitched leather belly girth & breeching harness straps wrapping cleanly around barrel
    torsoLeatherB.add(this.prims.torusThin, 0, 0.004, -0.04, 0.194, 0.206, 0.14, 0, 0, 0);
    torsoLeatherB.add(this.prims.torusThin, 0, 0.025, -0.34, 0.178, 0.192, 0.12, 0.18, 0, 0);
    // Antique brass saddle-pad rosette buckles + subtle harness rivets on both flanks
    torsoBrassB.add(this.prims.torusThick, 0.196, 0.004, -0.04, 0.021, 0.021, 0.012, 0, Math.PI * 0.5, 0);
    torsoBrassB.add(this.prims.torusThick, -0.196, 0.004, -0.04, 0.021, 0.021, 0.012, 0, Math.PI * 0.5, 0);
    for (const side of [-1, 1]) {
      torsoBrassB.add(this.prims.sphere8, side * 0.188, 0.056, -0.04, 0.0065, 0.0065, 0.0065);
      torsoBrassB.add(this.prims.sphere8, side * 0.192, -0.048, -0.04, 0.0065, 0.0065, 0.0065);
      torsoBrassB.add(this.prims.sphere8, side * 0.174, 0.048, -0.34, 0.0065, 0.0065, 0.0065);
    }

    skinnedBucket.absorb(torsoFurB, torsoBone.matrixWorld, 2, PBR_FUR);
    skinnedBucket.absorb(torsoLeatherB, torsoBone.matrixWorld, 2, PBR_LEATHER, 0x46191e);
    skinnedBucket.absorb(torsoBrassB, torsoBone.matrixWorld, 2, PBR_ANTIQUE_BRASS, 0xc8a35a);

    // --- 2. Articulated Sculpted Fluffy White-Tipped Caribou Tail ---
    {
      const tailB = new SculptBucket();
      const tailLoft = buildAnatomicalLoft(
        [
          { y: 0.046, z: -0.172, rx: 0.011, ryTop: 0.010, ryBot: 0.010, colTop: 0xf9f6ef, colSide: 0xf8f4ec, colBot: 0xf8f4ec },
          { y: 0.038, z: -0.115, rx: 0.044, ryTop: 0.036, ryBot: 0.042, colTop: pal.ruffCream, colSide: 0xf7f2e8, colBot: 0xf8f4ec },
          { y: 0.024, z: -0.048, rx: 0.048, ryTop: 0.042, ryBot: 0.046, colTop: pal.coatPrimary, colSide: pal.ruffCream, colBot: 0xf7f2e8 },
          { y: 0.00, z: 0.012, rx: 0.036, ryTop: 0.034, ryBot: 0.032, colTop: pal.coatDark, colSide: pal.coatPrimary, colBot: pal.ruffCream },
        ],
        8,
        10,
        true,
        true,
        1.0,
        1.4,
      );
      tailB.add(tailLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
      skinnedBucket.absorb(tailB, tailPivot.matrixWorld, 3, PBR_FUR);
    }

    // --- 3. Four Anatomical Articulated Legs (3-Joint Front Legs + Contoured Hind Legs) ---
    this.buildFrontLegSkinned(skinnedBucket, frontLegL, 10, frontShinL, 11, frontFetlockL, 12, pal);
    this.buildFrontLegSkinned(skinnedBucket, frontLegR, 13, frontShinR, 14, frontFetlockR, 15, pal);
    this.buildHindLegSkinned(skinnedBucket, hindLegL, 16, pal);
    this.buildHindLegSkinned(skinnedBucket, hindLegR, 17, pal);

    // --- 4. Seamless Gracefully Arched Neck + Articulated Velvet Collar & Turned Brass Bells ---
    {
      const neckFurB = new SculptBucket();
      const collarVelvetB = new SculptBucket();
      const collarBrassB = new SculptBucket();
      const collarLeatherB = new SculptBucket();

      // Single continuous 18-station arched neck loft flowing seamlessly from withers/chest into jaw (ZERO rings!)
      const neckLoft = buildAnatomicalLoft(
        [
          {
            y: -0.135,
            z: -0.095,
            rx: 0.140,
            ryTop: 0.156,
            ryBot: 0.146,
            colTop: pal.coatDark,
            colSide: pal.coatPrimary,
            colBot: pal.ruffCream,
            crest: 0.08,
            dapple: 0.70,
          },
          {
            y: -0.015,
            z: 0.012,
            rx: 0.122,
            ryTop: 0.134,
            ryBot: 0.132,
            colTop: pal.coatDark,
            colSide: pal.coatPrimary,
            colBot: pal.ruffCream,
            crest: 0.12,
            keel: 0.14,
            dapple: 0.65,
          },
          {
            y: 0.120,
            z: 0.088,
            rx: 0.102,
            ryTop: 0.112,
            ryBot: 0.112,
            colTop: pal.coatDark,
            colSide: pal.coatWarm,
            colBot: pal.ruffCream,
            crest: 0.10,
            keel: 0.18,
            dapple: 0.55,
          },
          {
            y: 0.258,
            z: 0.148,
            rx: 0.083,
            ryTop: 0.092,
            ryBot: 0.088,
            colTop: pal.coatPrimary,
            colSide: pal.coatWarm,
            colBot: pal.ruffCream,
            crest: 0.08,
            keel: 0.14,
            dapple: 0.35,
          },
          {
            y: 0.376,
            z: 0.188,
            rx: 0.070,
            ryTop: 0.078,
            ryBot: 0.068,
            colTop: pal.coatPrimary,
            colSide: pal.coatWarm,
            colBot: pal.ruffCream,
          },
          {
            y: 0.442,
            z: 0.205,
            rx: 0.058,
            ryTop: 0.064,
            ryBot: 0.052,
            colTop: pal.coatPrimary,
            colSide: pal.coatWarm,
            colBot: pal.muzzlePale,
          },
        ],
        18,
        18,
        true,
        true,
        1.2,
        1.8,
        isRudolph ? 2.7 : 5.5,
      );
      neckFurB.add(neckLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

      // Continuous flowing feathery winter throat mane along front edge of neck (NO stacked marshmallow spheres!)
      const throatManeMain = buildAnatomicalLoft(
        [
          { y: 0.355, z: 0.228, rx: 0.032, ryTop: 0.022, ryBot: 0.018, colTop: 0xf7f2e8, colSide: pal.ruffCream, colBot: pal.ruffCream },
          { y: 0.240, z: 0.214, rx: 0.060, ryTop: 0.044, ryBot: 0.030, colTop: 0xf8f4ec, colSide: 0xf6efe2, colBot: pal.ruffCream, crest: 0.22 },
          { y: 0.115, z: 0.178, rx: 0.084, ryTop: 0.056, ryBot: 0.038, colTop: 0xf8f4ec, colSide: 0xf6efe2, colBot: pal.ruffCream, crest: 0.24 },
          { y: -0.018, z: 0.128, rx: 0.096, ryTop: 0.052, ryBot: 0.040, colTop: 0xf6efe2, colSide: pal.ruffCream, colBot: pal.ruffCream, crest: 0.20 },
          { y: -0.105, z: 0.092, rx: 0.042, ryTop: 0.022, ryBot: 0.020, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.ruffCream },
        ],
        12,
        12,
        true,
        true,
        1.0,
        1.8,
      );
      neckFurB.add(throatManeMain, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

      // Subtle flanking winter ruff tufts tapering cleanly along lower collar sides
      for (const side of [-1, 1]) {
        const sideRuff = buildAnatomicalLoft(
          [
            { x: side * 0.058, y: 0.235, z: 0.184, rx: 0.024, ryTop: 0.018, ryBot: 0.022, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: 0xf7f2e8 },
            { x: side * 0.078, y: 0.115, z: 0.148, rx: 0.042, ryTop: 0.030, ryBot: 0.036, colTop: pal.ruffCream, colSide: 0xf6efe2, colBot: 0xf8f4ec },
            { x: side * 0.072, y: -0.025, z: 0.108, rx: 0.038, ryTop: 0.026, ryBot: 0.028, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.ruffCream },
            { x: side * 0.048, y: -0.105, z: 0.072, rx: 0.014, ryTop: 0.012, ryBot: 0.012, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.ruffCream },
          ],
          8,
          10,
          true,
          true,
          1.0,
          1.5,
        );
        neckFurB.add(sideRuff, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
      }

      // Festive crimson velvet harness collar encircling lower neck (mounted on collarPivot for ripple animation!)
      const collarTiltX = 0.56;
      collarVelvetB.add(
        this.prims.torusThick,
        0,
        0.010,
        -0.008,
        0.136,
        0.150,
        0.136,
        collarTiltX + Math.PI * 0.5,
        0,
        0,
      );
      // Burgundy leather reinforcement strap on collar crest
      collarLeatherB.add(
        this.prims.torusThin,
        0,
        0.018,
        -0.012,
        0.154,
        0.166,
        0.138,
        collarTiltX + Math.PI * 0.5,
        0,
        0,
      );

      // 5 gleaming turned LatheGeometry brass sleigh bells spaced cleanly around collar front & lower flanks
      const bellGeo = buildBrassSleighBellGeometry();
      const bellAngles = [-1.18, -0.58, 0.0, 0.58, 1.18];
      for (let bi = 0; bi < bellAngles.length; bi++) {
        const ang = bellAngles[bi];
        const bx = Math.sin(ang) * 0.156;
        const fwdCos = Math.cos(ang);
        const by = -0.032 - fwdCos * 0.068;
        const bz = 0.032 + fwdCos * 0.128;
        const bellR = bi === 2 ? 0.030 : 0.0245; // hero center jingle bell
        collarBrassB.add(bellGeo, bx, by, bz, bellR, bellR * 1.04, bellR, 0.12, ang, 0);
        // Tiny mounting loop connecting bell to velvet collar
        collarBrassB.add(
          this.prims.torusThin,
          bx,
          by + bellR * 1.16,
          bz - 0.008,
          0.010,
          0.010,
          0.010,
          0,
          ang,
          0,
        );
      }
      bellGeo.dispose();

      skinnedBucket.absorb(neckFurB, neckPivot.matrixWorld, 4, PBR_FUR);
      skinnedBucket.absorb(collarVelvetB, collarPivot.matrixWorld, 5, PBR_VELVET_COLLAR, 0x8c1420);
      skinnedBucket.absorb(collarLeatherB, collarPivot.matrixWorld, 5, PBR_LEATHER, 0x46191e);
      skinnedBucket.absorb(collarBrassB, collarPivot.matrixWorld, 5, PBR_ANTIQUE_BRASS, 0xc8a35a);
    }

    // --- 5. Refined Sculpted Head (Continuous Loft, Brow Ridges, Nostrils, Concave Ears, Antlers) ---
    const headFurB = new SculptBucket();
    const headAntlerB = new SculptBucket();
    const headSmoothB = new SculptBucket();
    const headEyeB = new SculptBucket();
    const headLeatherB = new SculptBucket();
    const headBrassB = new SculptBucket();

    // Seamless 16-station cranium-to-snout anatomical loft (poll -> broad forehead -> slender nasal bridge -> soft caribou muzzle)
    const headLoft = buildAnatomicalLoft(
      [
        {
          y: 0.048,
          z: -0.064,
          rx: 0.062,
          ryTop: 0.064,
          ryBot: 0.056,
          colTop: pal.coatDark,
          colSide: pal.coatPrimary,
          colBot: pal.coatPrimary,
        },
        {
          y: 0.052,
          z: 0.026,
          rx: 0.092,
          ryTop: 0.088,
          ryBot: 0.080,
          colTop: pal.coatPrimary,
          colSide: pal.coatPrimary,
          colBot: pal.coatWarm,
          flankFull: 0.06,
        },
        {
          y: 0.038,
          z: 0.095,
          rx: 0.082,
          ryTop: 0.068,
          ryBot: 0.070,
          colTop: pal.coatWarm,
          colSide: pal.coatWarm,
          colBot: pal.muzzlePale,
          flankFull: 0.08,
        },
        {
          y: 0.015,
          z: 0.168,
          rx: 0.055,
          ryTop: 0.044,
          ryBot: 0.046,
          colTop: pal.coatWarm,
          colSide: pal.coatWarm,
          colBot: pal.muzzlePale,
        },
        {
          y: -0.004,
          z: 0.236,
          rx: 0.049,
          ryTop: 0.038,
          ryBot: 0.038,
          colTop: pal.muzzlePale,
          colSide: pal.muzzlePale,
          colBot: pal.ruffCream,
        },
        {
          y: -0.011,
          z: 0.282,
          rx: 0.037,
          ryTop: 0.029,
          ryBot: 0.026,
          colTop: pal.muzzlePale,
          colSide: pal.muzzlePale,
          colBot: pal.ruffCream,
        },
      ],
      16,
      18,
      true,
      true,
      1.0,
      1.6,
    );
    headFurB.add(headLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Sculpted soft pale lower jaw & creamy chin tapering seamlessly under muzzle
    const jawLoft = buildAnatomicalLoft(
      [
        { y: -0.026, z: 0.065, rx: 0.052, ryTop: 0.024, ryBot: 0.028, colTop: pal.coatWarm, colSide: pal.muzzlePale, colBot: pal.ruffCream },
        { y: -0.038, z: 0.165, rx: 0.042, ryTop: 0.020, ryBot: 0.024, colTop: pal.muzzlePale, colSide: pal.muzzlePale, colBot: pal.ruffCream },
        { y: -0.036, z: 0.244, rx: 0.030, ryTop: 0.016, ryBot: 0.018, colTop: pal.muzzlePale, colSide: pal.ruffCream, colBot: 0xf7f2e8 },
        { y: -0.032, z: 0.270, rx: 0.014, ryTop: 0.010, ryBot: 0.010, colTop: pal.ruffCream, colSide: 0xf7f2e8, colBot: 0xf7f2e8 },
      ],
      8,
      10,
      true,
      true,
      1.0,
      1.2,
    );
    headFurB.add(jawLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Gentle sculpted orbital brow ridges & pale warm eye-ring contours
    for (const side of [-1, 1]) {
      const browArch = buildTaperedSplineTube(
        [
          new THREE.Vector3(side * 0.044, 0.066, 0.066),
          new THREE.Vector3(side * 0.068, 0.072, 0.095),
          new THREE.Vector3(side * 0.060, 0.056, 0.125),
        ],
        0.0135,
        0.0095,
        7,
        6,
        0.9,
        pal.coatPrimary,
        pal.coatWarm,
      );
      headFurB.add(browArch, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
      // Soft pale cream lower eye-ring highlight framing expressive eyes
      headFurB.add(this.prims.sphere8, side * 0.064, 0.044, 0.094, 0.024, 0.025, 0.021, 0, side * 0.28, 0, pal.muzzlePale);
      // Delicate raised pale nostril wing rim framing recessed dark nostril
      headFurB.add(this.prims.torusThin, side * 0.026, -0.019, 0.266, 0.0115, 0.0085, 0.009, 0.22, side * 0.65, 0, pal.muzzlePale);
    }

    // Expressive large glossy dark deer eyes with warm lantern catchlights
    headEyeB.add(this.prims.sphere12, 0.069, 0.046, 0.098, 0.0205, 0.0215, 0.0185);
    headEyeB.add(this.prims.sphere12, -0.069, 0.046, 0.098, 0.0205, 0.0215, 0.0185);

    // Recessed expressive dark nostrils (exact origin of cold-air breath wisps!) + subtle gentle smile crease
    headSmoothB.add(this.prims.sphere8, 0.025, -0.020, 0.270, 0.0095, 0.0068, 0.0085, 0.2, 0.45, -0.2, pal.hoofDark);
    headSmoothB.add(this.prims.sphere8, -0.025, -0.020, 0.270, 0.0095, 0.0068, 0.0085, 0.2, -0.45, 0.2, pal.hoofDark);
    const smileCurve = buildTaperedSplineTube(
      [
        new THREE.Vector3(-0.028, -0.029, 0.244),
        new THREE.Vector3(0, -0.032, 0.269),
        new THREE.Vector3(0.028, -0.029, 0.244),
      ],
      0.0032,
      0.0032,
      6,
      5,
      1.0,
      0x3a261e,
      0x3a261e,
    );
    headSmoothB.add(smileCurve, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Elegant stitched burgundy leather holiday halter headstall + cheek brass rings & brow studs
    headLeatherB.add(this.prims.torusThin, 0, -0.006, 0.194, 0.056, 0.052, 0.08, 0.18, 0, 0);
    headLeatherB.add(this.prims.torusThin, 0, 0.056, 0.042, 0.095, 0.094, 0.08, 1.15, 0, 0);
    headBrassB.add(this.prims.torusThin, 0.057, -0.005, 0.185, 0.014, 0.014, 0.014, 0, Math.PI * 0.5, 0);
    headBrassB.add(this.prims.torusThin, -0.057, -0.005, 0.185, 0.014, 0.014, 0.014, 0, Math.PI * 0.5, 0);
    headBrassB.add(this.prims.sphere8, 0, 0.036, 0.198, 0.006, 0.006, 0.005);

    // Sculpted Branching Fuzzy Velvet Antlers (main beam + 3 tines per side!)
    this.addBranchingAntlers(headAntlerB, pal, isRudolph ? 1.0 : 0.94);

    // Dasher's velvety dark deer nose (Rudolph gets his warm lantern-lit rosy nose mesh below!)
    if (!isRudolph) {
      headSmoothB.add(this.prims.sphere12, 0, -0.010, 0.285, 0.028, 0.023, 0.023, 0, 0, 0, 0x261a15);
    }

    skinnedBucket.absorb(headFurB, headPivot.matrixWorld, 6, PBR_FUR);
    skinnedBucket.absorb(headAntlerB, headPivot.matrixWorld, 6, PBR_VELVET_ANTLER);
    skinnedBucket.absorb(headSmoothB, headPivot.matrixWorld, 6, PBR_HOOF_HORN);
    skinnedBucket.absorb(headEyeB, headPivot.matrixWorld, 6, PBR_EYE_GLOSS, 0x110c0e);
    skinnedBucket.absorb(headLeatherB, headPivot.matrixWorld, 6, PBR_LEATHER, 0x46191e);
    skinnedBucket.absorb(headBrassB, headPivot.matrixWorld, 6, PBR_ANTIQUE_BRASS, 0xc8a35a);

    // Blinking eyelids baked on eyelidBone (scaled to 0.001 when open, smooth blink curve when blinking!)
    {
      const lidB = new SculptBucket();
      lidB.add(this.prims.sphere8, 0.069, 0, 0, 0.0225, 0.022, 0.0205, 0, 0, 0, pal.coatWarm);
      lidB.add(this.prims.sphere8, -0.069, 0, 0, 0.0225, 0.022, 0.0205, 0, 0, 0, pal.coatWarm);
      skinnedBucket.absorb(lidB, eyelidPivot.matrixWorld, 7, PBR_FUR);
    }

    // Articulated Twitching Left & Right Concave Ears baked onto earL (8) & earR (9)
    this.buildReindeerEarSkinned(skinnedBucket, earL, 8, pal);
    this.buildReindeerEarSkinned(skinnedBucket, earR, 9, pal);

    // Build ONE unified SkinnedMesh for the entire reindeer (1 draw call + 1 shadow caster!)
    const skinnedGeo = skinnedBucket.build(true, true, true)!;
    this.ownedGeometries.push(skinnedGeo);
    const skinnedMesh = new THREE.SkinnedMesh(skinnedGeo, this.unifiedFaunaMat);
    skinnedMesh.name = `Reindeer_${name}_SkinnedMesh`;
    skinnedMesh.castShadow = true; // preserves exact 2 reindeer shadow casters!
    skinnedMesh.receiveShadow = true;
    skinnedMesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.95, 0), 1.9);
    skinnedMesh.frustumCulled = true;

    skinnedMesh.add(rootBone);
    root.add(skinnedMesh);
    root.updateMatrixWorld(true);

    const skeleton = new THREE.Skeleton(bones);
    skinnedMesh.bind(skeleton);
    this.ownedSkeletons.push(skeleton);

    // Apply initial resting poses AFTER skeleton bind
    eyelidPivot.scale.set(0.001, 0.001, 0.001);
    earL.rotation.set(-0.18, 0.25, -0.68);
    earR.rotation.set(-0.18, -0.25, 0.68);

    // Rudolph's subtle warm lantern-lit rosy winter nose + gentle local muzzle warmth (no neon blowout!)
    let rudolphLight: THREE.PointLight | null = null;
    if (isRudolph) {
      const noseB = new SculptBucket();
      noseB.add(this.prims.sphere12, 0, -0.008, 0.289, 0.034, 0.031, 0.032);
      const noseMesh = this.createTrackedMesh(
        noseB,
        this.rudolphNoseMat,
        'Reindeer_Rudolph_RubyNose',
        false,
        false,
        false,
      );
      if (noseMesh) headPivot.add(noseMesh);

      rudolphLight = new THREE.PointLight(0xff5a3a, 0.16, 1.55, 2.2);
      rudolphLight.name = 'Reindeer_Rudolph_NoseLight';
      rudolphLight.position.set(0, -0.006, 0.34);
      rudolphLight.castShadow = false;
      headPivot.add(rudolphLight);
    }

    // Place reindeer into world after origin-space bind
    root.position.set(x, y, z);
    root.rotation.y = baseYaw;

    return {
      id,
      name,
      isRudolph,
      pawLeftOnly,
      root,
      bodyPivot,
      torsoMesh: torsoBone,
      neckPivot,
      collarPivot,
      headPivot,
      eyelidPivot,
      earL,
      earR,
      tailPivot,
      frontLegL,
      frontShinL,
      frontFetlockL,
      frontLegR,
      frontShinR,
      frontFetlockR,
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
      pawPoofCount: 0,
      headShakeTimer: 0,
      headShakeCooldown: isRudolph ? 6.8 + this.rng() * 3.5 : 10.2 + this.rng() * 4.2,
      headShakeFleckStage: 0,
      collarRoll: 0,
      collarRollVel: 0,
      breathTimer: isRudolph ? 1.1 : 2.5,
      petTimer: 0,
      treatIndex: isRudolph ? 0 : 1,
    };
  }

  private buildReindeerEarSkinned(
    skinnedBucket: SculptBucket,
    earBone: THREE.Bone,
    boneIndex: number,
    pal: ReindeerCoatPalette,
  ): void {
    const earB = new SculptBucket();
    // True 3D cupped leaf ear with soft warm pinkish-cream inner-ear concavity & outer chestnut shell
    const earShell = buildCuppedEarGeometry(pal);
    earB.add(earShell, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Delicate pale inner-ear winter fur tuft nestled inside the concave ear base
    const tuftGeo = buildAnatomicalLoft(
      [
        { y: 0.014, z: 0.002, rx: 0.013, ryTop: 0.005, ryBot: 0.004, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.ruffCream },
        { y: 0.048, z: 0.004, rx: 0.010, ryTop: 0.004, ryBot: 0.003, colTop: 0xf6ede2, colSide: pal.ruffCream, colBot: pal.ruffCream },
        { y: 0.078, z: 0.000, rx: 0.003, ryTop: 0.002, ryBot: 0.002, colTop: 0xf7f0e6, colSide: 0xf7f0e6, colBot: 0xf7f0e6 },
      ],
      4,
      6,
      true,
      true,
    );
    earB.add(tuftGeo, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
    skinnedBucket.absorb(earB, earBone.matrixWorld, boneIndex, PBR_FUR);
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

  private buildFrontLegSkinned(
    skinnedBucket: SculptBucket,
    upperBone: THREE.Bone,
    upperIdx: number,
    lowerBone: THREE.Bone,
    lowerIdx: number,
    fetlockBone: THREE.Bone,
    fetlockIdx: number,
    pal: ReindeerCoatPalette,
  ): void {
    // Joint 1: Muscular shoulder + contoured forearm tapering gracefully to carpal knee at y = -0.37
    // (Note: downward loft T=(0,-1,0) => U=(0,0,+1) front of leg, -U=(0,0,-1) rear elbow/tendon)
    const upperB = new SculptBucket();
    const upperLoft = buildAnatomicalLoft(
      [
        { y: 0.088, z: -0.006, rx: 0.052, ryTop: 0.068, ryBot: 0.064, colTop: pal.coatPrimary, colSide: pal.coatPrimary, colBot: pal.coatPrimary },
        { y: 0.015, z: -0.002, rx: 0.066, ryTop: 0.080, ryBot: 0.084, colTop: pal.coatPrimary, colSide: pal.coatPrimary, colBot: pal.coatWarm, dapple: 0.55 },
        { y: -0.095, z: -0.014, rx: 0.052, ryTop: 0.058, ryBot: 0.068, colTop: pal.coatPrimary, colSide: pal.coatPrimary, colBot: pal.coatDark, dapple: 0.40 },
        { y: -0.235, z: 0.000, rx: 0.036, ryTop: 0.040, ryBot: 0.042, colTop: pal.coatPrimary, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.335, z: 0.004, rx: 0.031, ryTop: 0.034, ryBot: 0.035, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.372, z: 0.005, rx: 0.035, ryTop: 0.039, ryBot: 0.037, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.392, z: 0.004, rx: 0.022, ryTop: 0.024, ryBot: 0.024, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
      ],
      12,
      14,
      true,
      true,
      0.9,
      2.0,
    );
    upperB.add(upperLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
    skinnedBucket.absorb(upperB, upperBone.matrixWorld, upperIdx, PBR_FUR);

    // Joint 2: Articulated carpal knee -> slender anatomical cannon bone -> contoured fetlock at y = -0.33
    const lowerFurB = new SculptBucket();
    const lowerLoft = buildAnatomicalLoft(
      [
        { y: 0.024, z: 0.000, rx: 0.026, ryTop: 0.028, ryBot: 0.026, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: 0.000, z: 0.002, rx: 0.035, ryTop: 0.038, ryBot: 0.036, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.055, z: -0.001, rx: 0.026, ryTop: 0.029, ryBot: 0.030, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.175, z: -0.002, rx: 0.023, ryTop: 0.025, ryBot: 0.029, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.285, z: -0.001, rx: 0.024, ryTop: 0.026, ryBot: 0.028, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.ruffCream },
        { y: -0.330, z: 0.002, rx: 0.029, ryTop: 0.031, ryBot: 0.035, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: 0xf6f0e4 },
        { y: -0.346, z: 0.004, rx: 0.021, ryTop: 0.022, ryBot: 0.023, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.ruffCream },
      ],
      10,
      12,
      true,
      true,
      0.8,
      2.2,
    );
    lowerFurB.add(lowerLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Feathery rear fetlock winter fur tuft
    const fetlockTuft = buildAnatomicalLoft(
      [
        { y: -0.295, z: -0.022, rx: 0.017, ryTop: 0.012, ryBot: 0.016, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: 0xf7f2e8 },
        { y: -0.338, z: -0.034, rx: 0.020, ryTop: 0.014, ryBot: 0.016, colTop: 0xf7f2e8, colSide: pal.ruffCream, colBot: pal.ruffCream },
        { y: -0.364, z: -0.038, rx: 0.007, ryTop: 0.006, ryBot: 0.006, colTop: 0xf8f4ec, colSide: 0xf8f4ec, colBot: 0xf8f4ec },
      ],
      5,
      8,
      true,
      true,
    );
    lowerFurB.add(fetlockTuft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);
    skinnedBucket.absorb(lowerFurB, lowerBone.matrixWorld, lowerIdx, PBR_FUR);

    // Joint 3: Articulated Fetlock / Sloped Pastern / Coronet / Split Cloven Hooves (sole flat at y = -0.12 => world y = 0.0)
    const pasternFurB = new SculptBucket();
    const hoofB = new SculptBucket();

    const pasternLoft = buildAnatomicalLoft(
      [
        { y: 0.018, z: 0.000, rx: 0.024, ryTop: 0.026, ryBot: 0.028, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.ruffCream },
        { y: -0.012, z: 0.006, rx: 0.025, ryTop: 0.026, ryBot: 0.028, colTop: pal.ruffCream, colSide: 0xf6efe2, colBot: 0xf6efe2 },
        { y: -0.048, z: 0.016, rx: 0.024, ryTop: 0.025, ryBot: 0.026, colTop: 0xf6efe2, colSide: pal.ruffCream, colBot: pal.ruffCream },
        { y: -0.074, z: 0.022, rx: 0.028, ryTop: 0.029, ryBot: 0.030, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.coatDark },
      ],
      6,
      10,
      true,
      true,
      0.8,
      1.6,
    );
    pasternFurB.add(pasternLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Sculpted split cloven caribou hooves (LatheGeometry halves with crisp central cleft, flat sole at y = -0.120)
    const hoofHalfGeo = buildClovenHoofHalfGeometry(pal.hoofDark);
    hoofB.add(hoofHalfGeo, -0.0155, -0.120, 0.016, 1, 1, 1, 0, -0.08, 0, 0xffffff, false);
    hoofB.add(hoofHalfGeo, 0.0155, -0.120, 0.016, 1, 1, 1, 0, 0.08, 0, 0xffffff, true);
    // Tiny rear caribou dewclaws above pastern heel
    hoofB.add(this.prims.cone8, -0.013, -0.032, -0.024, 0.007, 0.022, 0.008, -2.55, 0, 0, pal.hoofDark);
    hoofB.add(this.prims.cone8, 0.013, -0.032, -0.024, 0.007, 0.022, 0.008, -2.55, 0, 0, pal.hoofDark);

    skinnedBucket.absorb(pasternFurB, fetlockBone.matrixWorld, fetlockIdx, PBR_FUR);
    skinnedBucket.absorb(hoofB, fetlockBone.matrixWorld, fetlockIdx, PBR_HOOF_HORN);
  }

  private buildHindLegSkinned(
    skinnedBucket: SculptBucket,
    legBone: THREE.Bone,
    legIdx: number,
    pal: ReindeerCoatPalette,
  ): void {
    const furB = new SculptBucket();
    const hoofB = new SculptBucket();

    // Continuous 18-station anatomical hind leg: muscular haunch -> stifle -> gaskin -> angular deer hock -> cannon -> fetlock -> sloped pastern
    const hindLoft = buildAnatomicalLoft(
      [
        { y: 0.095, z: 0.010, rx: 0.062, ryTop: 0.088, ryBot: 0.086, colTop: pal.coatPrimary, colSide: pal.coatPrimary, colBot: pal.coatPrimary },
        { y: 0.015, z: 0.018, rx: 0.076, ryTop: 0.106, ryBot: 0.102, colTop: pal.coatPrimary, colSide: pal.coatPrimary, colBot: pal.coatWarm, dapple: 0.65 },
        { y: -0.095, z: 0.028, rx: 0.062, ryTop: 0.078, ryBot: 0.074, colTop: pal.coatPrimary, colSide: pal.coatPrimary, colBot: pal.coatDark, dapple: 0.50 },
        { y: -0.235, z: -0.032, rx: 0.042, ryTop: 0.048, ryBot: 0.056, colTop: pal.coatPrimary, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.372, z: -0.094, rx: 0.031, ryTop: 0.038, ryBot: 0.052, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark, keel: 0.16 },
        { y: -0.455, z: -0.080, rx: 0.025, ryTop: 0.028, ryBot: 0.033, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.585, z: -0.050, rx: 0.023, ryTop: 0.025, ryBot: 0.028, colTop: pal.coatDark, colSide: pal.coatDark, colBot: pal.coatDark },
        { y: -0.715, z: -0.018, rx: 0.029, ryTop: 0.031, ryBot: 0.035, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: 0xf6efe2 },
        { y: -0.768, z: -0.002, rx: 0.025, ryTop: 0.026, ryBot: 0.027, colTop: 0xf6efe2, colSide: pal.ruffCream, colBot: pal.ruffCream },
        { y: -0.794, z: 0.006, rx: 0.028, ryTop: 0.029, ryBot: 0.030, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: pal.coatDark },
      ],
      18,
      14,
      true,
      true,
      0.9,
      2.0,
    );
    furB.add(hindLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Feathery rear hind fetlock winter fur tuft
    const hindFetlockTuft = buildAnatomicalLoft(
      [
        { y: -0.680, z: -0.042, rx: 0.017, ryTop: 0.012, ryBot: 0.016, colTop: pal.ruffCream, colSide: pal.ruffCream, colBot: 0xf7f2e8 },
        { y: -0.722, z: -0.052, rx: 0.020, ryTop: 0.014, ryBot: 0.016, colTop: 0xf7f2e8, colSide: pal.ruffCream, colBot: pal.ruffCream },
        { y: -0.748, z: -0.054, rx: 0.007, ryTop: 0.006, ryBot: 0.006, colTop: 0xf8f4ec, colSide: 0xf8f4ec, colBot: 0xf8f4ec },
      ],
      5,
      8,
      true,
      true,
    );
    furB.add(hindFetlockTuft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Sculpted split cloven dark hooves flat at y = -0.840 (world y = 0.000m) + tiny dewclaws
    const hoofHalfGeo = buildClovenHoofHalfGeometry(pal.hoofDark);
    hoofB.add(hoofHalfGeo, -0.0155, -0.840, 0.002, 1, 1, 1, 0, -0.08, 0, 0xffffff, false);
    hoofB.add(hoofHalfGeo, 0.0155, -0.840, 0.002, 1, 1, 1, 0, 0.08, 0, 0xffffff, true);
    hoofB.add(this.prims.cone8, -0.013, -0.752, -0.040, 0.007, 0.022, 0.008, -2.55, 0, 0, pal.hoofDark);
    hoofB.add(this.prims.cone8, 0.013, -0.752, -0.040, 0.007, 0.022, 0.008, -2.55, 0, 0, pal.hoofDark);

    skinnedBucket.absorb(furB, legBone.matrixWorld, legIdx, PBR_FUR);
    skinnedBucket.absorb(hoofB, legBone.matrixWorld, legIdx, PBR_HOOF_HORN);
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
      this.buildSingleRobin('Pippin', r1x, r1y, r1z, 0.72, 0.6, 0.050, 0.45),
    );

    // Robin 2 ("Bramble"): Perched near Stall 3 Toymaker on a handcrafted snow-blanketed
    // alpine cedar perch post grounded directly via world.groundSampler(x, z).height!
    const r2x = 5.45;
    const r2z = -9.85;
    const r2GroundY = this.world.groundSampler(r2x, r2z).height;
    const perchTopY = this.buildRobinPerchPost(r2x, r2GroundY, r2z);

    this.robins.push(
      this.buildSingleRobin('Bramble', r2x, perchTopY, r2z, -0.58, 3.1, 0.068, 1.85),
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

    // Consolidate cedar bollard + evergreen pine sprig + holly berries into 1 unified mesh + 1 snow cap!
    const perchBaseB = new SculptBucket();
    perchBaseB.absorb(barkB, _identityMat, 0, PBR_WOOD_PINE, 0x4b3424);
    perchBaseB.absorb(pineB, _identityMat, 0, PBR_WOOD_PINE, 0x1e4028);
    perchBaseB.absorb(berryB, _identityMat, 0, PBR_HOOF_HORN, 0x9c1622);

    const parts: Array<THREE.Mesh | null> = [
      this.createTrackedMesh(perchBaseB, this.unifiedFaunaMat, 'RobinPerch_Base', true, false, true, true),
      this.createTrackedMesh(snowB, this.shaders.materials.snow, 'RobinPerch_SnowCap', false, false, true),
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
    perchHopRadius: number,
    perchCurvature: number,
  ): RobinActor {
    const root = new THREE.Group();
    root.name = `WinterRobin_${name}`;
    this.group.add(root);

    // 5-bone avian skeleton so every robin renders in ONE single SkinnedMesh draw call!
    const bodyPivot = new THREE.Bone();
    bodyPivot.name = `WinterRobin_${name}_BodyPivot`;

    const tailPivot = new THREE.Bone();
    tailPivot.name = `WinterRobin_${name}_TailPivot`;
    tailPivot.position.set(0, 0.088, -0.068);
    bodyPivot.add(tailPivot);

    const wingL = new THREE.Bone();
    wingL.name = `WinterRobin_${name}_WingL`;
    wingL.position.set(0.052, 0.104, 0.002);
    bodyPivot.add(wingL);

    const wingR = new THREE.Bone();
    wingR.name = `WinterRobin_${name}_WingR`;
    wingR.position.set(-0.052, 0.104, 0.002);
    bodyPivot.add(wingR);

    const headPivot = new THREE.Bone();
    headPivot.name = `WinterRobin_${name}_HeadPivot`;
    headPivot.position.set(0, 0.146, 0.024);
    bodyPivot.add(headPivot);

    const bones: THREE.Bone[] = [
      bodyPivot, // 0
      tailPivot, // 1
      wingL,     // 2
      wingR,     // 3
      headPivot, // 4
    ];
    bodyPivot.updateMatrixWorld(true);
    const skinnedBucket = new SculptBucket();

    // Rich festive European Robin plumage colors
    const backBrown = 0x6c5138;
    const backDark = 0x523b27;
    const breastRed = 0xdf461d; // vivid festive robin-red/orange breast!
    const breastGlow = 0xec5b2a;
    const bellyCream = 0xefe8dc;
    const napeGrey = 0x9aa3ab;
    const wingBarBuff = 0xa6835c;
    const beakCharcoal = 0x201a17;

    // 1. Plump sculpted teardrop winter robin torso + vibrant robin-red chest + dainty perching legs
    const bodyB = new SculptBucket();
    const legB = new SculptBucket();

    const robinTorsoLoft = buildAnatomicalLoft(
      [
        { y: 0.088, z: -0.072, rx: 0.018, ryTop: 0.016, ryBot: 0.014, colTop: backDark, colSide: backBrown, colBot: bellyCream },
        { y: 0.086, z: -0.044, rx: 0.048, ryTop: 0.042, ryBot: 0.036, colTop: backBrown, colSide: backBrown, colBot: bellyCream },
        { y: 0.094, z: -0.006, rx: 0.060, ryTop: 0.056, ryBot: 0.050, colTop: backBrown, colSide: napeGrey, colBot: bellyCream },
        { y: 0.104, z: 0.032, rx: 0.054, ryTop: 0.050, ryBot: 0.052, colTop: napeGrey, colSide: breastRed, colBot: breastGlow, keel: 0.14 },
        { y: 0.100, z: 0.064, rx: 0.032, ryTop: 0.028, ryBot: 0.030, colTop: breastRed, colSide: breastGlow, colBot: breastGlow },
        { y: 0.094, z: 0.076, rx: 0.012, ryTop: 0.011, ryBot: 0.011, colTop: breastGlow, colSide: breastGlow, colBot: breastGlow },
      ],
      12,
      14,
      true,
      true,
      1.0,
      1.2,
    );
    bodyB.add(robinTorsoLoft, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0xffffff, true);

    // Dainty dark perching legs & 3-toe claws seated cleanly on y = 0.0
    for (const side of [-1, 1]) {
      const lx = side * 0.020;
      legB.add(this.prims.cyl8, lx, 0.028, 0.002, 0.0042, 0.056, 0.0042, 0.12, 0, 0, beakCharcoal);
      // Forward & rear toes gripping the snow perch
      legB.add(this.prims.box, lx, 0.003, 0.016, 0.0045, 0.004, 0.028, 0, side * 0.22, 0, beakCharcoal);
      legB.add(this.prims.box, lx + side * 0.006, 0.003, 0.014, 0.004, 0.004, 0.024, 0, side * 0.55, 0, beakCharcoal);
      legB.add(this.prims.box, lx, 0.003, -0.012, 0.0045, 0.004, 0.018, 0, 0, 0, beakCharcoal);
    }
    skinnedBucket.absorb(bodyB, bodyPivot.matrixWorld, 0, PBR_FUR);
    skinnedBucket.absorb(legB, bodyPivot.matrixWorld, 0, PBR_HOOF_HORN);

    // 2. Perky Upturned Fanned Tail baked onto tailPivot (bone 1)
    {
      const tailB = new SculptBucket();
      tailB.add(this.prims.box, 0, 0.004, -0.046, 0.028, 0.008, 0.092, 0, 0, 0, backDark);
      tailB.add(this.prims.box, 0.013, 0.003, -0.043, 0.014, 0.007, 0.084, 0, -0.16, 0, backBrown);
      tailB.add(this.prims.box, -0.013, 0.003, -0.043, 0.014, 0.007, 0.084, 0, 0.16, 0, backBrown);
      skinnedBucket.absorb(tailB, tailPivot.matrixWorld, 1, PBR_FUR);
    }

    // 3. Articulated Left & Right Wings baked onto wingL (bone 2) & wingR (bone 3)
    this.buildRobinWingSkinned(skinnedBucket, wingL, 2, 1, backDark, wingBarBuff);
    this.buildRobinWingSkinned(skinnedBucket, wingR, 3, -1, backDark, wingBarBuff);

    // 4. Playful Tilting Head Pivot baked onto headPivot (bone 4)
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

      skinnedBucket.absorb(hFurB, headPivot.matrixWorld, 4, PBR_FUR);
      skinnedBucket.absorb(hBeakB, headPivot.matrixWorld, 4, PBR_HOOF_HORN);
      skinnedBucket.absorb(hEyeB, headPivot.matrixWorld, 4, PBR_EYE_GLOSS, 0x110c0e);
    }

    const robinGeo = skinnedBucket.build(true, true, true)!;
    this.ownedGeometries.push(robinGeo);
    const robinMesh = new THREE.SkinnedMesh(robinGeo, this.unifiedFaunaMat);
    robinMesh.name = `WinterRobin_${name}_SkinnedMesh`;
    robinMesh.castShadow = false;
    robinMesh.receiveShadow = true;
    robinMesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.12, 0), 0.42);
    robinMesh.frustumCulled = true;

    robinMesh.add(bodyPivot);
    root.add(robinMesh);
    root.updateMatrixWorld(true);

    const skeleton = new THREE.Skeleton(bones);
    robinMesh.bind(skeleton);
    this.ownedSkeletons.push(skeleton);

    // Apply resting upturned tail angle AFTER bind, then place robin at perch world coordinates
    tailPivot.rotation.x = 0.36;
    root.position.set(x, y, z);
    root.rotation.y = baseYaw;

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
      perchHopRadius,
      perchCurvature,
      headYaw: 0,
      headPitch: 0,
      headRoll: 0,
      targetHeadYaw: 0.2,
      targetHeadPitch: 0.05,
      targetHeadRoll: 0.14,
      headHoldTimer: 0.9 + this.rng() * 1.4,
      doubleTiltStage: 0,
      doubleTiltDir: 1,
      perchOffsetX: 0,
      perchOffsetZ: 0,
      hopTimer: 0,
      hopDuration: 0.30,
      hopCooldown: 2.2 + this.rng() * 2.8,
      hopStartX: 0,
      hopStartZ: 0,
      hopTargetX: 0,
      hopTargetZ: 0,
      hopStartYaw: 0,
      hopTargetYaw: 0,
      hopArcBow: 0,
      hopHeight: 0.056,
      currentYawOffset: 0,
      landingSquash: 0,
      tailPumpTimer: 0,
      wingTimer: 0,
      wingDuration: 0.40,
      wingMode: 0,
      wingCooldown: 3.4 + this.rng() * 4.0,
      tailBobAmp: 0,
    };
  }

  private buildRobinWingSkinned(
    skinnedBucket: SculptBucket,
    wingBone: THREE.Bone,
    boneIndex: number,
    sideSign: 1 | -1,
    wingDark: number,
    wingBar: number,
  ): void {
    const wB = new SculptBucket();
    // Contoured folded wing teardrop + tapered primary flight feather tip + warm buff wing-bar stripe
    wB.add(this.prims.sphere8, sideSign * 0.006, -0.005, -0.020, 0.014, 0.031, 0.054, -0.22, sideSign * 0.12, 0, wingDark);
    wB.add(this.prims.cone8, sideSign * 0.004, -0.018, -0.068, 0.011, 0.044, 0.018, -1.78, sideSign * 0.08, 0, 0x3f2d1e);
    wB.add(this.prims.box, sideSign * 0.012, 0.003, -0.012, 0.0055, 0.0065, 0.032, -0.20, sideSign * 0.12, 0, wingBar);
    skinnedBucket.absorb(wB, wingBone.matrixWorld, boneIndex, PBR_FUR);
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

  private emitAntlerSnowFlecks(deer: ReindeerActor): void {
    // Update ancestor chain with zero allocations and shed delicate snow flecks off shaking antlers
    deer.headPivot.updateWorldMatrix(true, false);
    for (let i = 0; i < 6; i++) {
      const side = i % 2 === 0 ? 1 : -1;
      const crownTier = i < 2 ? 0.28 : i < 4 ? 0.42 : 0.52;
      this.tmpVecA.set(
        side * (0.14 + this.rng() * 0.14),
        crownTier + (this.rng() - 0.5) * 0.08,
        (this.rng() - 0.35) * 0.14,
      );
      deer.headPivot.localToWorld(this.tmpVecA);

      const p = this.allocParticle();
      const ang = this.rng() * Math.PI * 2;
      const radialSpd = 0.32 + this.rng() * 0.48;
      p.active = true;
      p.kind = 1;
      p.age = 0;
      p.maxAge = 0.65 + this.rng() * 0.45;
      p.x = this.tmpVecA.x;
      p.y = this.tmpVecA.y;
      p.z = this.tmpVecA.z;
      p.vx = Math.cos(ang) * radialSpd;
      p.vy = 0.14 + this.rng() * 0.26;
      p.vz = Math.sin(ang) * radialSpd;
      p.startSize = 0.018 + this.rng() * 0.015;
      p.endSize = 0.012 + this.rng() * 0.014;
      p.rotation = this.rng() * Math.PI * 2;
      p.rotSpeed = (this.rng() - 0.5) * 3.2;
      p.r = 0.94;
      p.g = 0.97;
      p.b = 1.0;
      p.baseAlpha = 0.58 + this.rng() * 0.18;
      p.boost = 1.12;
      p.gravity = -1.18;
      p.drag = 1.45;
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

      // 1. Calm two-harmonic organic ribcage breathing (leaf torsoBone swell without distorting neck/head/tail)
      const breath =
        Math.sin(elapsed * 1.45 + r.phase) * 0.72 +
        Math.sin(elapsed * 2.9 + r.phase * 1.6) * 0.28;
      r.torsoMesh.scale.set(
        1 + breath * 0.022,
        1 + breath * 0.016,
        1 + breath * 0.008,
      );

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

      // 3. Periodic Playful Antler Head-Shake & Snow-Fleck Shedding (every ~9-15s)
      let shakeHeadRoll = 0;
      let shakeHeadYaw = 0;
      let shakeNeckRoll = 0;
      let shakeNeckPitch = 0;
      let shakeEarFlop = 0;
      let collarExcite = 0;

      if (petEnv > 0) {
        r.headShakeTimer = 0;
      } else if (r.headShakeTimer > 0) {
        r.headShakeTimer = Math.max(0, r.headShakeTimer - dt);
        const spTotal = 1 - r.headShakeTimer / 0.96;
        if (spTotal < 0.16) {
          // Organic anticipation dip & slight head cock before shaking snow off antlers
          const pre = spTotal / 0.16;
          const preEase = pre * pre * (3 - 2 * pre);
          shakeNeckPitch = 0.10 * preEase;
          shakeHeadRoll = 0.14 * preEase;
        } else {
          const sp = Math.min(1, (spTotal - 0.16) / 0.84);
          const env = Math.sin(sp * Math.PI) * (1 - 0.22 * sp);
          const osc = sp * Math.PI * 7.2;
          shakeHeadRoll = Math.sin(osc) * 0.44 * env;
          shakeHeadYaw = Math.sin(osc - 0.35) * 0.20 * env;
          shakeNeckRoll = Math.sin(osc - 0.65) * 0.16 * env;
          shakeNeckPitch = 0.11 * env;
          // Loose delayed ear-flop during antler head-shake
          shakeEarFlop = Math.sin(osc - 1.15) * 0.56 * env;
          collarExcite = Math.cos(osc - 0.5) * 14.5 * env;

          // Shed 3 staggered bursts of tiny crisp snow flecks from the branching antlers!
          if (r.headShakeFleckStage === 0 && sp > 0.16) {
            r.headShakeFleckStage = 1;
            this.emitAntlerSnowFlecks(r);
          } else if (r.headShakeFleckStage === 1 && sp > 0.44) {
            r.headShakeFleckStage = 2;
            this.emitAntlerSnowFlecks(r);
          } else if (r.headShakeFleckStage === 2 && sp > 0.70) {
            r.headShakeFleckStage = 3;
            this.emitAntlerSnowFlecks(r);
          }
        }
      } else if (r.pawTimer <= 0) {
        r.headShakeCooldown -= dt;
        if (r.headShakeCooldown <= 0) {
          r.headShakeTimer = 0.96;
          r.headShakeCooldown = 9.0 + this.rng() * 6.0;
          r.headShakeFleckStage = 0;
        }
      }

      // 4. Player proximity head tracking (within 8.5m) vs warm friendly idle glances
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

      // 5. Articulated 3-Joint Front-Hoof Snow Pawing & Joyful Petting Prance + Body Weight Shift
      let frontLX = 0;
      let shinLX = 0;
      let fetlockLX = 0;
      let frontRX = 0;
      let shinRX = 0;
      let fetlockRX = 0;
      let hindLX = 0;
      let hindRX = 0;
      let bodyBounceY = 0;
      let bodyShiftX = 0;
      let bodyShiftZ = 0;
      let bodyPitchX = 0;
      let bodyRollZ = 0;
      let pawNeckDip = 0;

      if (petEnv > 0) {
        // Cheerful alternating front-hoof prance with 3-joint fetlock curl & playful weight shift!
        const pranceWave = Math.sin(petP * Math.PI * 5.0);
        const liftL = Math.max(0, pranceWave) * petEnv;
        const liftR = Math.max(0, -pranceWave) * petEnv;
        frontLX = -0.46 * liftL;
        shinLX = 0.88 * liftL;
        fetlockLX = 0.78 * liftL;
        frontRX = -0.46 * liftR;
        shinRX = 0.88 * liftR;
        fetlockRX = 0.78 * liftR;
        bodyBounceY = Math.abs(pranceWave) * 0.026 * petEnv;
        bodyShiftZ = -0.026 * petEnv; // shift weight gently onto hindquarters
        bodyShiftX = -pranceWave * 0.014 * petEnv;
        bodyPitchX = -0.034 * Math.abs(pranceWave) * petEnv;
        bodyRollZ = pranceWave * 0.032 * petEnv;
        hindLX = -0.042 * petEnv;
        hindRX = -0.042 * petEnv;
        collarExcite += pranceWave * 8.5 * petEnv;
      } else {
        // Periodic 3-joint articulated snow pawing with smooth backward/lateral weight transfer
        if (r.pawTimer > 0) {
          r.pawTimer = Math.max(0, r.pawTimer - dt);
          const pawP = 1 - r.pawTimer / 1.90;
          const weightEnv = Math.sin(pawP * Math.PI);
          const pawActive = THREE.MathUtils.clamp((pawP - 0.08) / 0.84, 0, 1);
          const scrapeEnv = Math.sin(pawActive * Math.PI);
          // Two smooth forward-reach & snow-combing cycles
          const reach = Math.sin(pawActive * Math.PI * 4.0);
          const upperAngle = (-0.34 - Math.max(0, reach) * 0.29) * scrapeEnv;
          const kneeBend =
            (0.46 + Math.max(0, -reach) * 0.48 + Math.max(0, reach) * 0.10) *
            scrapeEnv;
          // Fetlock curls hoof backward during lift/drawback and uncurls forward on snow-scrape reach!
          const fetlockCurl =
            (0.30 + Math.max(0, -reach) * 0.62 - Math.max(0, reach) * 0.36) *
            scrapeEnv;

          if (r.pawUseLeft) {
            frontLX = upperAngle;
            shinLX = kneeBend;
            fetlockLX = fetlockCurl;
            frontRX = 0.032 * weightEnv; // supporting front leg braces gently
            bodyShiftX = -0.017 * weightEnv;
            bodyRollZ = 0.036 * weightEnv;
          } else {
            frontRX = upperAngle;
            shinRX = kneeBend;
            fetlockRX = fetlockCurl;
            frontLX = 0.032 * weightEnv;
            bodyShiftX = 0.017 * weightEnv;
            bodyRollZ = -0.036 * weightEnv;
          }

          // Smooth weight shift backward onto hindquarters & supporting legs
          bodyShiftZ = -0.032 * weightEnv;
          bodyBounceY = -0.008 * weightEnv;
          bodyPitchX = -0.022 * weightEnv + Math.max(0, reach) * 0.018 * scrapeEnv;
          hindLX = -0.046 * weightEnv;
          hindRX = -0.046 * weightEnv;
          pawNeckDip = 0.085 * weightEnv;

          // Emit crisp puffs of snow powder on both the 1st and 2nd scrape sweeps!
          if (
            (r.pawPoofCount === 0 && pawP > 0.30) ||
            (r.pawPoofCount === 1 && pawP > 0.70)
          ) {
            r.pawPoofCount++;
            const sideX = r.pawUseLeft ? 0.114 : -0.114;
            const cosY = Math.cos(r.baseYaw);
            const sinY = Math.sin(r.baseYaw);
            const hx = r.position.x + sinY * 0.46 + cosY * sideX;
            const hz = r.position.z + cosY * 0.46 - sinY * sideX;
            this.spawnHoofSnowPuff(hx, r.position.y, hz);
          }
        } else if (r.headShakeTimer <= 0) {
          r.pawCooldown -= dt;
          if (r.pawCooldown <= 0) {
            r.pawTimer = 1.90;
            r.pawCooldown = 6.4 + this.rng() * 5.2;
            r.pawPoofCount = 0;
            r.pawUseLeft = r.pawLeftOnly ? true : this.rng() > 0.45;
          }
        }
      }

      // Joyful antler nod & affectionate nuzzle tilt during pet reaction + head-shake composition
      const nodWave = petEnv > 0 ? Math.sin(petP * Math.PI * 6.0) * 0.21 * petEnv : 0;
      const nuzzleRoll = petEnv > 0 ? Math.sin(petP * Math.PI * 4.0) * 0.16 * petEnv : 0;
      const nuzzleDip = petEnv * 0.15;

      r.neckPivot.rotation.y = r.neckYaw;
      r.neckPivot.rotation.x =
        r.neckPitch + breath * 0.018 + nuzzleDip + nodWave * 0.42 + shakeNeckPitch + pawNeckDip;
      r.neckPivot.rotation.z = shakeNeckRoll - bodyRollZ * 0.45;

      r.headPivot.rotation.y =
        r.headYaw + Math.sin(petP * Math.PI * 4.0) * 0.12 * petEnv + shakeHeadYaw;
      r.headPivot.rotation.x = r.headPitch + nodWave * 0.72 - breath * 0.012;
      r.headPivot.rotation.z = nuzzleRoll + shakeHeadRoll;

      // Secondary damped spring ripple on velvet brass-bell collar (sub-stepped for 100% framerate stability)
      const collarStiff = 240.0; // wn ≈ 15.5 rad/s
      const collarDamp = 8.6; // crisp festive jingle shimmer settling smoothly
      const cSteps = dt > 0.03 ? 2 : 1;
      const cH = dt / cSteps;
      for (let cs = 0; cs < cSteps; cs++) {
        const collarAccel =
          collarExcite - collarStiff * r.collarRoll - collarDamp * r.collarRollVel;
        r.collarRollVel = THREE.MathUtils.clamp(
          r.collarRollVel + collarAccel * cH,
          -6.0,
          6.0,
        );
        r.collarRoll = THREE.MathUtils.clamp(
          r.collarRoll + r.collarRollVel * cH,
          -0.26,
          0.26,
        );
      }
      r.collarPivot.rotation.z = r.collarRoll;
      r.collarPivot.rotation.y = r.collarRoll * 0.42;

      // 6. Smooth bone-driven eye blinking (organic rapid shut & open, zero pop!)
      r.blinkTimer -= dt;
      if (r.blinkTimer <= 0) {
        r.blinkTimer = 2.6 + this.rng() * 3.4;
      }
      if (r.blinkTimer < 0.14) {
        const blinkEnv = Math.sin((r.blinkTimer / 0.14) * Math.PI);
        const lidScaleXZ = 0.94 + 0.08 * blinkEnv;
        const lidScaleY = 0.001 + blinkEnv * 1.03;
        r.eyelidPivot.scale.set(lidScaleXZ, lidScaleY, lidScaleXZ);
      } else {
        r.eyelidPivot.scale.set(0.001, 0.001, 0.001);
      }

      // 7. Independent twitching left & right concave ears + attentive visitor swivel + head-shake ear-flop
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
      const earListenSwivel = distSq < HEAD_TRACK_RADIUS_SQ ? r.headYaw * 0.24 : 0;

      r.earL.rotation.set(
        -0.18 + flickL * 0.22 + petEarPerk * 0.5 + Math.abs(shakeEarFlop) * 0.24,
        0.25 + earListenSwivel + flickL * 0.14,
        -0.68 - flickL * 0.34 + petEarPerk - shakeEarFlop,
      );
      r.earR.rotation.set(
        -0.18 + flickR * 0.22 + petEarPerk * 0.5 + Math.abs(shakeEarFlop) * 0.24,
        -0.25 + earListenSwivel - flickR * 0.14,
        0.68 + flickR * 0.34 - petEarPerk - shakeEarFlop,
      );

      // 8. Wagging white-tipped tail (calm flicks + energetic joyful pet wag)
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

      // Apply 3-joint front leg, hind leg, and torso weight-shift poses
      r.frontLegL.rotation.x = frontLX;
      r.frontShinL.rotation.x = shinLX;
      r.frontFetlockL.rotation.x = fetlockLX;
      r.frontLegR.rotation.x = frontRX;
      r.frontShinR.rotation.x = shinRX;
      r.frontFetlockR.rotation.x = fetlockRX;
      r.hindLegL.rotation.x = hindLX;
      r.hindLegR.rotation.x = hindRX;

      r.bodyPivot.position.set(
        bodyShiftX,
        0.96 + breath * 0.008 + bodyBounceY,
        bodyShiftZ,
      );
      r.bodyPivot.rotation.x = bodyPitchX;
      r.bodyPivot.rotation.z = bodyRollZ;

      // 9. Rudolph's nose subtle warm lantern-lit rosy PointLight synchronized with gentle pulse
      if (r.rudolphLight) {
        const pulse = 0.91 + 0.09 * Math.sin(elapsed * 2.1);
        r.rudolphLight.intensity = (0.16 + rudolphBoostTarget * 0.14) * pulse;
      }

      // 10. Periodic cold-air nostril breath wisps synchronized to ribcage exhale when player is nearby
      if (distSq < BREATH_VISIBLE_DIST_SQ) {
        r.breathTimer -= dt;
        if (r.breathTimer <= 0 && (breath < -0.35 || r.breathTimer < -1.2)) {
          r.breathTimer = 2.4 + this.rng() * 1.5;
          this.emitReindeerNostrilBreath(r, 0.26);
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
    const headAlpha = 1 - Math.exp(-18.0 * dt);

    for (let i = 0; i < this.robins.length; i++) {
      const b = this.robins[i];

      // 1. Curious double head-tilts toward nearby guests & crisp avian glances
      const dx = px - (b.position.x + b.perchOffsetX);
      const dz = pz - (b.position.z + b.perchOffsetZ);
      const distSq = dx * dx + dz * dz;
      const guestNearby = distSq < ROBIN_TRACK_RADIUS_SQ;

      b.headHoldTimer -= dt;
      if (b.headHoldTimer <= 0) {
        if (guestNearby && b.doubleTiltStage === 1) {
          // Second inquisitive counter-tilt toward the visitor!
          b.doubleTiltStage = 2;
          b.headHoldTimer = 0.58 + this.rng() * 0.45;
          const relYaw = wrapAnglePi(
            Math.atan2(dx, dz) - (b.baseYaw + b.currentYawOffset),
          );
          b.targetHeadYaw = THREE.MathUtils.clamp(relYaw, -1.08, 1.08);
          const dy = py - (b.position.y + 0.16);
          b.targetHeadPitch = THREE.MathUtils.clamp(
            -Math.atan2(dy, Math.max(0.8, Math.sqrt(distSq))) + 0.06,
            -0.35,
            0.35,
          );
          b.targetHeadRoll = -b.doubleTiltDir * (0.28 + this.rng() * 0.14);
        } else if (guestNearby && this.rng() < 0.78) {
          // Initiate charming double head-tilt sequence (first sharp curious cock!)
          b.doubleTiltStage = 1;
          b.doubleTiltDir = this.rng() > 0.5 ? 1 : -1;
          b.headHoldTimer = 0.34 + this.rng() * 0.18;
          const relYaw = wrapAnglePi(
            Math.atan2(dx, dz) - (b.baseYaw + b.currentYawOffset),
          );
          b.targetHeadYaw = THREE.MathUtils.clamp(relYaw, -1.08, 1.08);
          const dy = py - (b.position.y + 0.16);
          b.targetHeadPitch = THREE.MathUtils.clamp(
            -Math.atan2(dy, Math.max(0.8, Math.sqrt(distSq))),
            -0.35,
            0.35,
          );
          b.targetHeadRoll = b.doubleTiltDir * (0.26 + this.rng() * 0.14);
        } else {
          b.doubleTiltStage = 0;
          b.headHoldTimer = 0.72 + this.rng() * 1.35;
          b.targetHeadYaw = (this.rng() - 0.5) * 1.38;
          b.targetHeadPitch = (this.rng() - 0.45) * 0.34;
          b.targetHeadRoll = (this.rng() - 0.5) * 0.44;
        }
      }

      b.headYaw += (b.targetHeadYaw - b.headYaw) * headAlpha;
      b.headPitch += (b.targetHeadPitch - b.headPitch) * headAlpha;
      b.headRoll += (b.targetHeadRoll - b.headRoll) * headAlpha;
      b.headPivot.rotation.set(b.headPitch, b.headYaw, b.headRoll, 'YXZ');

      // 2. Curved parabolic little hops across perch with anticipation crouch & landing cushion
      let hopY = 0;
      let hopPitch = 0;
      let hopRoll = 0;
      let hopWingFlare = 0;

      if (b.hopTimer > 0) {
        b.hopTimer = Math.max(0, b.hopTimer - dt);
        const rawP = 1 - b.hopTimer / b.hopDuration;

        if (rawP < 0.16) {
          // Brief springy takeoff crouch anticipation
          const cp = rawP / 0.16;
          const crouch = Math.sin(cp * Math.PI * 0.5);
          hopY = -0.009 * crouch;
          hopPitch = 0.16 * crouch;
        } else {
          // True curved parabolic jump arc across perch top!
          const u = Math.min(1, (rawP - 0.16) / 0.84);
          const uSmooth = u * u * (3 - 2 * u);
          const parabola = 4.0 * u * (1.0 - u);
          hopY = parabola * b.hopHeight;

          // Linear path + subtle curved lateral bow perpendicular to hop vector
          const dHx = b.hopTargetX - b.hopStartX;
          const dHz = b.hopTargetZ - b.hopStartZ;
          const bow = parabola * b.hopArcBow;
          b.perchOffsetX = b.hopStartX + dHx * uSmooth - dHz * bow;
          b.perchOffsetZ = b.hopStartZ + dHz * uSmooth + dHx * bow;

          b.currentYawOffset =
            b.hopStartYaw + (b.hopTargetYaw - b.hopStartYaw) * uSmooth;

          // Pitch upward on takeoff, level at apex, lean forward cleanly into landing
          hopPitch = (0.5 - u) * -0.26;
          hopRoll = b.hopArcBow * parabola * 0.28;
          // Delicate balancing wing-flick mid-hop
          hopWingFlare = parabola * 0.36;
        }

        if (b.hopTimer === 0) {
          b.perchOffsetX = b.hopTargetX;
          b.perchOffsetZ = b.hopTargetZ;
          b.currentYawOffset = b.hopTargetYaw;
          b.landingSquash = 1.0;
          b.tailPumpTimer = 0.58; // brisk signature robin double/triple tail-pump on landing!
          b.tailBobAmp = 0.34;
        }
      } else {
        b.hopCooldown -= dt;
        if (b.hopCooldown <= 0) {
          b.hopDuration = 0.30 + this.rng() * 0.08;
          b.hopTimer = b.hopDuration;
          b.hopCooldown = 2.4 + this.rng() * 3.4;
          b.hopStartX = b.perchOffsetX;
          b.hopStartZ = b.perchOffsetZ;
          b.hopStartYaw = b.currentYawOffset;

          // Pick a fresh nearby perch spot well within safe snow-cap radius
          const spotAngle = this.rng() * Math.PI * 2;
          const spotDist = b.perchHopRadius * (0.35 + this.rng() * 0.65);
          b.hopTargetX = Math.cos(spotAngle) * spotDist;
          b.hopTargetZ = Math.sin(spotAngle) * spotDist;
          b.hopHeight = 0.048 + this.rng() * 0.022;
          b.hopArcBow = (this.rng() > 0.5 ? 1 : -1) * (0.20 + this.rng() * 0.22);

          // Turn slightly toward hop direction or toward nearby visitor!
          if (guestNearby && this.rng() < 0.6) {
            const toGuest = wrapAnglePi(Math.atan2(dx, dz) - b.baseYaw);
            b.hopTargetYaw = THREE.MathUtils.clamp(
              toGuest + (this.rng() - 0.5) * 0.45,
              -1.15,
              1.15,
            );
          } else {
            b.hopTargetYaw = (this.rng() - 0.5) * 1.15;
          }
        }
      }

      // Soft landing cushion squash decay
      b.landingSquash *= Math.exp(-13.0 * dt);
      const squashDip = -b.landingSquash * 0.008;

      // Keep robin feet flush with slightly domed snow cap curvature across hopped spot
      const rSqPerch =
        b.perchOffsetX * b.perchOffsetX + b.perchOffsetZ * b.perchOffsetZ;
      const surfaceDropY = -b.perchCurvature * rSqPerch;

      const breathBob = Math.sin(elapsed * 4.2 + b.phase) * 0.003;
      b.root.position.set(
        b.position.x + b.perchOffsetX,
        b.position.y + surfaceDropY,
        b.position.z + b.perchOffsetZ,
      );
      b.root.rotation.y = b.baseYaw + b.currentYawOffset;
      b.bodyPivot.position.y = hopY + squashDip + breathBob;
      b.bodyPivot.rotation.x =
        hopPitch + b.landingSquash * 0.14 + Math.sin(elapsed * 2.4 + b.phase) * 0.03;
      b.bodyPivot.rotation.z = hopRoll;

      // 3. Smooth wing-tuck & crisp double flutter arcs
      let wingSpread = hopWingFlare;
      let wingSweepY = -hopWingFlare * 0.30;
      let wingPitchX = hopWingFlare * 0.22;

      if (b.wingTimer > 0) {
        b.wingTimer = Math.max(0, b.wingTimer - dt);
        const wp = 1 - b.wingTimer / b.wingDuration;
        if (b.wingMode === 0) {
          // Crisp energetic double flutter arc (lift-sweep-tuck)
          const env = Math.sin(wp * Math.PI);
          const beat = Math.abs(Math.sin(wp * Math.PI * 4.0));
          const spread = beat * 0.86 * env;
          wingSpread = Math.max(wingSpread, spread);
          wingSweepY = -spread * 0.34;
          wingPitchX = Math.sin(wp * Math.PI * 4.0) * 0.26 * env;
        } else {
          // Dainty robin wing-tuck & feather-settle arc (quick lift, crisp snug fold)
          const lift = Math.sin(wp * Math.PI);
          const tuck = Math.pow(lift, 0.75) * 0.38;
          wingSpread = Math.max(wingSpread, tuck);
          wingSweepY = -tuck * 0.42;
          wingPitchX = -lift * 0.22;
        }
      } else {
        b.wingCooldown -= dt;
        if (b.wingCooldown <= 0) {
          b.wingMode = this.rng() < 0.52 ? 1 : 0;
          b.wingDuration = b.wingMode === 0 ? 0.42 : 0.26;
          b.wingTimer = b.wingDuration;
          b.wingCooldown = 3.2 + this.rng() * 4.4;
        }
      }

      const windRuffle = Math.sin(elapsed * 7.0 + b.phase) * 0.025 * windStrength;
      b.wingL.rotation.set(wingPitchX, wingSweepY, wingSpread + windRuffle);
      b.wingR.rotation.set(wingPitchX, -wingSweepY, -wingSpread - windRuffle);

      // 4. Brisk signature European robin tail-pumps on landing + subtle idle tail poise
      let landingTailPump = 0;
      if (b.tailPumpTimer > 0) {
        b.tailPumpTimer = Math.max(0, b.tailPumpTimer - dt);
        const tp = 1 - b.tailPumpTimer / 0.58;
        const pumpEnv = (1 - tp) * (1 - tp * 0.4);
        // Three crisp snappy upward flicks characteristic of a landed robin
        const pumpWave = Math.sin(tp * Math.PI * 5.0);
        landingTailPump = (pumpWave * 0.26 + Math.max(0, pumpWave) * 0.14) * pumpEnv;
      }
      b.tailBobAmp *= Math.exp(-5.2 * dt);
      const tailOsc =
        landingTailPump +
        Math.sin(elapsed * 14.0 + b.phase) * b.tailBobAmp * 0.35 +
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
