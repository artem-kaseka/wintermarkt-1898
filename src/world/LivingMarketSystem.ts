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
  // Sculpted anatomical & tailored 1898 Victorian garment profiles
  headSculpt: THREE.BufferGeometry;
  neckLathe: THREE.BufferGeometry;
  coatTailored: THREE.BufferGeometry;
  dressCloak: THREE.BufferGeometry;
  childCoat: THREE.BufferGeometry;
  santaCoat: THREE.BufferGeometry;
  santaPlacket: THREE.BufferGeometry;
  santaHatTube: THREE.BufferGeometry;
  sleeveUpper: THREE.BufferGeometry;
  sleeveForearm: THREE.BufferGeometry;
  thighGeo: THREE.BufferGeometry;
  shinGeo: THREE.BufferGeometry;
  bootLathe: THREE.BufferGeometry;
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

function makeLathe(pts: Array<[number, number]>, segments = 12): THREE.BufferGeometry {
  // Three.js LatheGeometry produces outward-facing CCW normals when profile y ascends (bottom -> top)
  const ordered = pts.length > 1 && pts[0][1] > pts[pts.length - 1][1] ? [...pts].reverse() : pts;
  const vecs = ordered.map(([r, y]) => new THREE.Vector2(Math.max(0.0005, r), y));
  const raw = new THREE.LatheGeometry(vecs, segments);
  raw.computeVertexNormals();
  return toNonIndexedClean(raw);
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

  // Anatomically tapered human head silhouette (y in [0, 0.235], chin -> jaw -> cheekbones -> cranium)
  const headSculpt = makeLathe(
    [
      [0.004, 0.0],
      [0.044, 0.015],
      [0.068, 0.046],
      [0.080, 0.092],
      [0.085, 0.138],
      [0.083, 0.180],
      [0.066, 0.214],
      [0.036, 0.232],
      [0.004, 0.238],
    ],
    14,
  );

  // Tapered human neck (y in [0, 0.11])
  const neckLathe = makeLathe(
    [
      [0.062, 0.0],
      [0.052, 0.04],
      [0.048, 0.085],
      [0.051, 0.115],
    ],
    10,
  );

  // Tailored 1898 gentleman / artisan Ulster winter greatcoat (y in [0.0, 0.94] relative to hem at y=0.46)
  const coatTailored = makeLathe(
    [
      [0.004, 0.0],
      [0.245, 0.01], // flared greatcoat hem
      [0.222, 0.18],
      [0.194, 0.36],
      [0.168, 0.50], // tailored waist cinch
      [0.198, 0.68], // structured chest
      [0.215, 0.80], // broad shoulder shelf
      [0.165, 0.89], // sloped shoulder slope
      [0.082, 0.94], // collar opening
    ],
    14,
  );

  // Graceful 1898 Victorian lady winter promenade coat-dress (y in [0.0, 1.18] relative to hem at y=0.22)
  const dressCloak = makeLathe(
    [
      [0.004, 0.0],
      [0.325, 0.015], // sweeping bell skirt hem
      [0.295, 0.18],
      [0.245, 0.42],
      [0.185, 0.64],
      [0.132, 0.78], // Victorian corseted waist
      [0.168, 0.94], // fitted bodice bust
      [0.182, 1.05], // gentle sloped shoulders
      [0.138, 1.13],
      [0.072, 1.18],
    ],
    14,
  );

  // Cozy bundled Alpine child winter coat (y in [0.0, 0.90] relative to hem at y=0.44)
  const childCoat = makeLathe(
    [
      [0.004, 0.0],
      [0.255, 0.015],
      [0.235, 0.22],
      [0.205, 0.46],
      [0.195, 0.68],
      [0.175, 0.81],
      [0.085, 0.89],
    ],
    12,
  );

  // Hero Santa Claus plush crimson velvet robe (y in [0.0, 1.14] relative to hem at y=0.28)
  const santaCoat = makeLathe(
    [
      [0.004, 0.0],
      [0.345, 0.015], // lush fur-trimmed bottom hem
      [0.315, 0.20],
      [0.305, 0.40],
      [0.322, 0.56], // jolly round belly contour
      [0.295, 0.72], // waist belt recess line (belt hugs cleanly here!)
      [0.298, 0.88], // warm broad chest
      [0.282, 1.00], // sloped robust shoulders
      [0.195, 1.09],
      [0.105, 1.14],
    ],
    16,
  );

  // Continuous contoured snow-white fur placket running seamlessly from neck collar (y=0.565)
  // down to bottom fur hem (y=-0.470), tucking cleanly behind the leather belt (y=0.17..0.27, z=0.341)
  const placketStations: Array<[number, number, number, number]> = [
    [-0.470, 0.382, 0.335, 0.056],
    [-0.360, 0.362, 0.318, 0.053],
    [-0.220, 0.348, 0.308, 0.051],
    [-0.080, 0.342, 0.304, 0.051],
    [0.065, 0.358, 0.320, 0.052],
    [0.155, 0.335, 0.302, 0.049],
    [0.220, 0.328, 0.296, 0.048],
    [0.285, 0.333, 0.300, 0.049],
    [0.400, 0.336, 0.302, 0.050],
    [0.505, 0.320, 0.286, 0.048],
    [0.565, 0.268, 0.232, 0.044],
  ];
  const placketCols = 6;
  const placketPos: number[] = [];
  const placketUvs: number[] = [];
  const placketIdx: number[] = [];
  for (let i = 0; i < placketStations.length; i++) {
    const [sy, zFront, zBack, halfW] = placketStations[i];
    const vCoord = (i / (placketStations.length - 1)) * 4.0;
    for (let j = 0; j <= placketCols; j++) {
      const uCoord = j / placketCols;
      const ang = (uCoord - 0.5) * Math.PI;
      const px = Math.sin(ang) * halfW;
      const bulge = Math.max(0, Math.cos(ang));
      const pz = zBack + (zFront - zBack) * Math.pow(bulge, 0.72);
      placketPos.push(px, sy, pz);
      placketUvs.push(uCoord, vCoord);
    }
  }
  const placketStride = placketCols + 1;
  for (let i = 0; i < placketStations.length - 1; i++) {
    for (let j = 0; j < placketCols; j++) {
      const a = i * placketStride + j;
      const b = a + 1;
      const c = (i + 1) * placketStride + j;
      const d = c + 1;
      // (+X) x (+Y) = +Z outward front-facing CCW normals
      placketIdx.push(a, b, c, b, d, c);
    }
  }
  const santaPlacketRaw = new THREE.BufferGeometry();
  santaPlacketRaw.setAttribute('position', new THREE.Float32BufferAttribute(placketPos, 3));
  santaPlacketRaw.setAttribute('uv', new THREE.Float32BufferAttribute(placketUvs, 2));
  santaPlacketRaw.setIndex(placketIdx);
  santaPlacketRaw.computeVertexNormals();
  const santaPlacket = toNonIndexedClean(santaPlacketRaw);

  // Smooth organically curving drooping Santa hat crown + draped tail
  const hatCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.0, 0.195, -0.005),
    new THREE.Vector3(0.015, 0.295, -0.025),
    new THREE.Vector3(0.075, 0.365, -0.068),
    new THREE.Vector3(0.155, 0.348, -0.115),
    new THREE.Vector3(0.205, 0.268, -0.145),
    new THREE.Vector3(0.222, 0.195, -0.155),
  ]);
  // Taper tube radius smoothly along the hat curve
  const hatSegs = 14;
  const hatRadSegs = 10;
  const hatFrames = hatCurve.computeFrenetFrames(hatSegs, false);
  const hatPts = hatCurve.getPoints(hatSegs);
  const hatPos: number[] = [];
  const hatUvs: number[] = [];
  const hatIdx: number[] = [];
  for (let i = 0; i <= hatSegs; i++) {
    const t = i / hatSegs;
    const rad = Math.max(0.012, 0.118 * Math.pow(1 - t, 0.88));
    const p = hatPts[i];
    const N = hatFrames.normals[i];
    const B = hatFrames.binormals[i];
    for (let j = 0; j <= hatRadSegs; j++) {
      const a = (j / hatRadSegs) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      hatPos.push(
        p.x + rad * (ca * N.x + sa * B.x),
        p.y + rad * (ca * N.y + sa * B.y),
        p.z + rad * (ca * N.z + sa * B.z),
      );
      hatUvs.push(j / hatRadSegs, t);
    }
  }
  const hatStride = hatRadSegs + 1;
  for (let i = 0; i < hatSegs; i++) {
    for (let j = 0; j < hatRadSegs; j++) {
      const a = i * hatStride + j;
      const b = a + 1;
      const c = (i + 1) * hatStride + j;
      const d = c + 1;
      hatIdx.push(a, b, c, b, d, c);
    }
  }
  const santaHatRaw = new THREE.BufferGeometry();
  santaHatRaw.setAttribute('position', new THREE.Float32BufferAttribute(hatPos, 3));
  santaHatRaw.setAttribute('uv', new THREE.Float32BufferAttribute(hatUvs, 2));
  santaHatRaw.setIndex(hatIdx);
  santaHatRaw.computeVertexNormals();
  const santaHatTube = toNonIndexedClean(santaHatRaw);

  // Tapered upper arm (origin at shoulder pivot y=0, extending down to elbow at y=-0.27)
  const sleeveUpper = makeLathe(
    [
      [0.004, 0.045],
      [0.056, 0.032], // rounded deltoid cap
      [0.068, -0.01],
      [0.064, -0.09],
      [0.056, -0.20],
      [0.050, -0.275], // tapered elbow
      [0.004, -0.285],
    ],
    10,
  );

  // Tapered forearm (origin at elbow pivot y=0, extending down to wrist at y=-0.24)
  const sleeveForearm = makeLathe(
    [
      [0.004, 0.025],
      [0.050, 0.012],
      [0.052, -0.04],
      [0.046, -0.14],
      [0.042, -0.235], // tailored wrist cuff
      [0.004, -0.245],
    ],
    10,
  );

  // Tapered thigh (origin at hip y=0, extending down to knee at y=-0.34)
  const thighGeo = makeLathe(
    [
      [0.004, 0.04],
      [0.072, 0.01],
      [0.074, -0.08],
      [0.064, -0.22],
      [0.054, -0.34],
      [0.004, -0.35],
    ],
    10,
  );

  // Tapered calf / gaiter shin (origin at knee y=0, extending down to ankle at y=-0.30)
  const shinGeo = makeLathe(
    [
      [0.004, 0.03],
      [0.054, 0.005],
      [0.058, -0.09],
      [0.048, -0.22],
      [0.044, -0.30],
      [0.004, -0.31],
    ],
    10,
  );

  // Sculpted Victorian lace-up winter boot shaft (origin at ankle y=0, down to sole y=-0.13)
  const bootLathe = makeLathe(
    [
      [0.004, 0.02],
      [0.054, 0.01], // fur/leather boot cuff
      [0.048, -0.05],
      [0.052, -0.11],
      [0.056, -0.13], // sole edge
      [0.004, -0.132],
    ],
    10,
  );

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
    headSculpt,
    neckLathe,
    coatTailored,
    dressCloak,
    childCoat,
    santaCoat,
    santaPlacket,
    santaHatTube,
    sleeveUpper,
    sleeveForearm,
    thighGeo,
    shinGeo,
    bootLathe,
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
    headSculpt,
    neckLathe,
    coatTailored,
    dressCloak,
    childCoat,
    santaCoat,
    santaPlacket,
    santaHatTube,
    sleeveUpper,
    sleeveForearm,
    thighGeo,
    shinGeo,
    bootLathe,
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

interface CharacterTexturePack {
  woolNormal: THREE.DataTexture;
  woolGrain: THREE.DataTexture;
  furNormal: THREE.DataTexture;
  leatherNormal: THREE.DataTexture;
  all: THREE.Texture[];
}

function makeNormalDataTexFromHeight(
  size: number,
  heightAt: (x: number, y: number) => number,
  strength: number,
  repeatX: number,
  repeatY: number,
): THREE.DataTexture {
  const h = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      h[y * size + x] = heightAt(x, y);
    }
  }

  const data = new Uint8Array(size * size * 4);
  const mask = size - 1;
  for (let y = 0; y < size; y++) {
    const ym = (y - 1) & mask;
    const yp = (y + 1) & mask;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;

      const tl = h[ym * size + xm];
      const t = h[ym * size + x];
      const tr = h[ym * size + xp];
      const l = h[y * size + xm];
      const r = h[y * size + xp];
      const bl = h[yp * size + xm];
      const b = h[yp * size + x];
      const br = h[yp * size + xp];

      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.hypot(dx, dy, dz);

      const off = (y * size + x) * 4;
      data[off] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      data[off + 1] = Math.round(((-dy * invLen) * 0.5 + 0.5) * 255);
      data[off + 2] = Math.round(((dz * invLen) * 0.5 + 0.5) * 255);
      data[off + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

function hash2D(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function createCharacterTextures(): CharacterTexturePack {
  const size = 128;

  // 1. Authentic 1898 Victorian herringbone tweed / brushed melton wool weave
  const woolHeight = (x: number, y: number): number => {
    const col = Math.floor(x / 8) & 1;
    const diag = col === 0 ? (x + y) & 7 : (x - y + 128) & 7;
    const twill = diag < 4 ? 0.65 + (diag / 4) * 0.25 : 0.35 - ((diag - 4) / 4) * 0.15;
    const thread = Math.sin((x / size) * Math.PI * 32) * 0.08 + Math.cos((y / size) * Math.PI * 32) * 0.08;
    const fuzz = (hash2D(x, y, 1898) - 0.5) * 0.18;
    return THREE.MathUtils.clamp(twill + thread + fuzz, 0, 1);
  };
  const woolNormal = makeNormalDataTexFromHeight(size, woolHeight, 2.3, 6, 6);

  // Matching woven melton wool tonal micro-grain (linear [0..1])
  const grainData = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = Math.round(THREE.MathUtils.clamp(woolHeight(x, y), 0, 1) * 255);
      const off = (y * size + x) * 4;
      grainData[off] = v;
      grainData[off + 1] = v;
      grainData[off + 2] = v;
      grainData[off + 3] = 255;
    }
  }
  const woolGrain = new THREE.DataTexture(grainData, size, size, THREE.RGBAFormat);
  woolGrain.colorSpace = THREE.NoColorSpace;
  woolGrain.wrapS = THREE.RepeatWrapping;
  woolGrain.wrapT = THREE.RepeatWrapping;
  woolGrain.repeat.set(6, 6);
  woolGrain.magFilter = THREE.LinearFilter;
  woolGrain.minFilter = THREE.LinearMipmapLinearFilter;
  woolGrain.generateMipmaps = true;
  woolGrain.needsUpdate = true;

  // 2. Plush tufted shearling faux-fur / curly snow-white beard normal map
  const furHeight = (x: number, y: number): number => {
    const u = (x / size) * Math.PI * 2;
    const v = (y / size) * Math.PI * 2;
    const strandA = Math.sin(u * 14 + Math.sin(v * 6) * 1.4) * 0.34;
    const strandB = Math.cos(u * 9 - v * 5 + Math.cos(u * 4)) * 0.22;
    const tuft = (hash2D(x >> 1, y >> 1, 77) - 0.5) * 0.28 + (hash2D(x, y, 91) - 0.5) * 0.16;
    return THREE.MathUtils.clamp(0.5 + strandA + strandB + tuft, 0, 1);
  };
  const furNormal = makeNormalDataTexFromHeight(size, furHeight, 2.8, 4, 4);

  // 3. Fine pebbled Victorian calfskin leather normal map (boots & Santa's belt)
  const leatherHeight = (x: number, y: number): number => {
    const cellX = x >> 2;
    const cellY = y >> 2;
    const fx = (x & 3) / 4 - 0.5;
    const fy = (y & 3) / 4 - 0.5;
    const d2 = fx * fx + fy * fy;
    const pebble = Math.max(0, 1 - d2 * 3.2) * (0.65 + hash2D(cellX, cellY, 31) * 0.35);
    const fine = (hash2D(x, y, 47) - 0.5) * 0.12;
    return THREE.MathUtils.clamp(0.35 + pebble * 0.55 + fine, 0, 1);
  };
  const leatherNormal = makeNormalDataTexFromHeight(size, leatherHeight, 1.8, 3, 3);

  return {
    woolNormal,
    woolGrain,
    furNormal,
    leatherNormal,
    all: [woolNormal, woolGrain, furNormal, leatherNormal],
  };
}

interface VictorianMaterials {
  victorianVertex: THREE.MeshStandardNodeMaterial;
  victorianHead: THREE.MeshStandardNodeMaterial;
  eyeGloss: THREE.MeshStandardNodeMaterial;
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
  textures: THREE.Texture[];
  all: THREE.Material[];
}

function createWinterNodeMaterial(
  name: string,
  hexColor: number,
  roughness: number,
  metalness: number,
  shaders: TSLShaderBundle,
  rimStrength = 0.08,
  opts?: {
    normalMap?: THREE.Texture;
    normalScale?: number;
    woolGrain?: THREE.Texture;
    snowDust?: number;
    warmSkinWrap?: number;
    velvetTint?: [number, number, number];
  },
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = name;
  mat.color = new THREE.Color(hexColor);
  mat.roughness = roughness;
  mat.metalness = metalness;
  mat.side = THREE.FrontSide;

  if (opts?.normalMap) {
    mat.normalMap = opts.normalMap;
    const ns = opts.normalScale ?? 0.3;
    mat.normalScale = new THREE.Vector2(ns, ns);
  }

  const baseColor = new THREE.Color(hexColor);
  if (opts?.woolGrain || (opts?.snowDust && opts.snowDust > 0)) {
    const baseVec = vec3(baseColor.r, baseColor.g, baseColor.b);
    const grained = opts.woolGrain
      ? baseVec.mul(texture(opts.woolGrain, uv().mul(vec2(6.0, 6.0))).r.mul(0.22).add(0.89))
      : baseVec;
    if (opts.snowDust && opts.snowDust > 0) {
      const snowMask = smoothstep(0.68, 0.96, normalWorld.y)
        .mul(shaders.uniforms.snowCoverage)
        .mul(opts.snowDust);
      mat.colorNode = mix(grained, vec3(0.92, 0.95, 1.0), snowMask);
    } else {
      mat.colorNode = grained;
    }
  }

  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const ndotv = max(dot(normalWorld, viewDir), 0.0);
  const oneMinus = float(1.0).sub(ndotv);
  const rim = oneMinus.mul(oneMinus).mul(oneMinus);

  if (opts?.warmSkinWrap && opts.warmSkinWrap > 0) {
    // Soft warm peach-rose lantern wrap glow for natural lifelike winter skin
    const wrap = vec3(0.16, 0.068, 0.045).mul(ndotv.mul(0.45).add(0.25)).mul(opts.warmSkinWrap);
    const ambientRim = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
    mat.emissiveNode = ambientRim.add(wrap);
  } else if (opts?.velvetTint) {
    const [vr, vg, vb] = opts.velvetTint;
    const velvetSheen = vec3(vr, vg, vb).mul(oneMinus.mul(oneMinus)).mul(0.18);
    const ambientRim = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
    mat.emissiveNode = ambientRim.add(velvetSheen);
  } else if (rimStrength > 0) {
    mat.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
  }

  return mat;
}

function createVictorianMaterials(shaders: TSLShaderBundle): VictorianMaterials {
  const texPack = createCharacterTextures();

  // 1. Shared vertex-colored woven winter wool/coat material (herringbone normal + micro-weave + delicate shoulder frost)
  const victorianVertex = new THREE.MeshStandardNodeMaterial();
  victorianVertex.name = 'LivingMarketVictorianFabric';
  victorianVertex.roughness = 0.80;
  victorianVertex.metalness = 0.02;
  victorianVertex.side = THREE.FrontSide;
  victorianVertex.normalMap = texPack.woolNormal;
  victorianVertex.normalScale = new THREE.Vector2(0.30, 0.30);
  {
    const grain = texture(texPack.woolGrain, uv().mul(vec2(6.0, 6.0))).r.mul(0.22).add(0.89);
    const snowDust = smoothstep(0.76, 0.98, normalWorld.y)
      .mul(shaders.uniforms.snowCoverage)
      .mul(0.11);
    victorianVertex.colorNode = mix(vertexColor().rgb.mul(grain), vec3(0.92, 0.95, 1.0), snowDust);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    victorianVertex.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.08);
  }

  // 2. Smooth vertex-colored head/skin/hair/hat material (NO wool bump on faces; warm skin wrap & whisper of hat frost)
  const victorianHead = new THREE.MeshStandardNodeMaterial();
  victorianHead.name = 'LivingMarketVictorianHead';
  victorianHead.roughness = 0.64;
  victorianHead.metalness = 0.01;
  victorianHead.side = THREE.FrontSide;
  {
    const hatSnow = smoothstep(0.88, 0.99, normalWorld.y)
      .mul(shaders.uniforms.snowCoverage)
      .mul(0.06);
    victorianHead.colorNode = mix(vertexColor().rgb, vec3(0.92, 0.95, 1.0), hatSnow);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    // Multiply subtle warm lantern scatter by vertex color so dark hats stay jet-black while skin glows warmly!
    const warmSkinGlow = vertexColor().rgb.mul(vec3(0.095, 0.052, 0.038)).mul(ndotv);
    victorianHead.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.06).add(warmSkinGlow);
  }

  // 3. Glossy dark iris material with view-relative warm lantern eye-catchlight twinkle!
  const eyeGloss = new THREE.MeshStandardNodeMaterial();
  eyeGloss.name = 'LivingMarketEyeGloss';
  eyeGloss.color = new THREE.Color(0x131015);
  eyeGloss.roughness = 0.05;
  eyeGloss.metalness = 0.08;
  eyeGloss.side = THREE.FrontSide;
  {
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const glintDir = normalize(viewDir.add(vec3(0.28, 0.42, 0.14)));
    const glint = smoothstep(0.90, 0.985, dot(normalWorld, glintDir));
    eyeGloss.emissiveNode = vec3(1.28, 1.18, 1.02).mul(glint);
  }

  const skin = createWinterNodeMaterial('Living_WarmSkin', 0xf0bba0, 0.56, 0.0, shaders, 0.045, {
    warmSkinWrap: 0.72,
  });
  const rosyCheek = createWinterNodeMaterial('Living_RosyCheek', 0xe2928a, 0.62, 0.0, shaders, 0.04, {
    warmSkinWrap: 0.65,
  });
  const santaVelvet = createWinterNodeMaterial('Living_SantaVelvet', 0xb41525, 0.76, 0.02, shaders, 0.10, {
    normalMap: texPack.woolNormal,
    normalScale: 0.28,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
    velvetTint: [0.68, 0.14, 0.16],
  });
  const fauxFur = createWinterNodeMaterial('Living_FauxFur', 0xf4f7fc, 0.90, 0.0, shaders, 0.12, {
    normalMap: texPack.furNormal,
    normalScale: 0.42,
  });
  const coatBurgundy = createWinterNodeMaterial('Living_CoatBurgundy', 0x6e1c2b, 0.82, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.30,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatForest = createWinterNodeMaterial('Living_CoatForest', 0x1e4a35, 0.82, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.30,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatNavy = createWinterNodeMaterial('Living_CoatNavy', 0x1c2d4a, 0.80, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.30,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatCamel = createWinterNodeMaterial('Living_CoatCamel', 0xa0703e, 0.84, 0.01, shaders, 0.08, {
    normalMap: texPack.woolNormal,
    normalScale: 0.30,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatCharcoal = createWinterNodeMaterial('Living_CoatCharcoal', 0x2a2d34, 0.82, 0.03, shaders, 0.08, {
    normalMap: texPack.woolNormal,
    normalScale: 0.28,
    woolGrain: texPack.woolGrain,
    snowDust: 0.18,
  });
  const coatPlum = createWinterNodeMaterial('Living_CoatPlum', 0x51244a, 0.82, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.30,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const scarfCrimson = createWinterNodeMaterial('Living_ScarfCrimson', 0xc42536, 0.88, 0.0, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.32,
  });
  const scarfCreamGold = createWinterNodeMaterial('Living_ScarfCreamGold', 0xecd59e, 0.86, 0.0, shaders, 0.08, {
    normalMap: texPack.woolNormal,
    normalScale: 0.32,
  });
  const scarfEmerald = createWinterNodeMaterial('Living_ScarfEmerald', 0x1f6e48, 0.86, 0.0, shaders, 0.08, {
    normalMap: texPack.woolNormal,
    normalScale: 0.32,
  });
  const scarfSapphire = createWinterNodeMaterial('Living_ScarfSapphire', 0x265ca3, 0.86, 0.0, shaders, 0.08, {
    normalMap: texPack.woolNormal,
    normalScale: 0.32,
  });
  const carrotOrange = createWinterNodeMaterial('Living_CarrotOrange', 0xeb6e1a, 0.62, 0.0, shaders, 0.06);
  const hairGolden = createWinterNodeMaterial('Living_HairGolden', 0xd1a45c, 0.68, 0.04, shaders, 0.06);
  const beardWhite = createWinterNodeMaterial('Living_BeardWhite', 0xf1f4fa, 0.86, 0.0, shaders, 0.11, {
    normalMap: texPack.furNormal,
    normalScale: 0.36,
  });
  const parchment = createWinterNodeMaterial('Living_Parchment', 0xf4e8cb, 0.85, 0.0, shaders, 0.05);
  const darkLeather = createWinterNodeMaterial('Living_DarkLeather', 0x1c1919, 0.36, 0.08, shaders, 0.07, {
    normalMap: texPack.leatherNormal,
    normalScale: 0.22,
  });
  const burlap = createWinterNodeMaterial('Living_BurlapSack', 0x9b774c, 0.94, 0.0, shaders, 0.06, {
    normalMap: texPack.woolNormal,
    normalScale: 0.42,
  });
  const pretzelGold = createWinterNodeMaterial('Living_PretzelGold', 0xc97f26, 0.44, 0.02, shaders, 0.05);
  const paddleWhite = createWinterNodeMaterial('Living_PaddleWhite', 0xf3f6fb, 0.72, 0.0, shaders, 0.09);

  const all: THREE.Material[] = [
    victorianVertex,
    victorianHead,
    eyeGloss,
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
    victorianHead,
    eyeGloss,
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
    textures: texPack.all,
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
  pelvisPivot: THREE.Group;
  torsoPivot: THREE.Group;
  headPivot: THREE.Group;
  eyelidPivot: THREE.Group;
  scarfTailPivot: THREE.Group;
  armL: THREE.Group;
  elbowL: THREE.Group;
  armR: THREE.Group;
  elbowR: THREE.Group;
  propPivot: THREE.Group | null;
  legL: THREE.Group | null;
  kneeL: THREE.Group | null;
  ankleL: THREE.Group | null;
  legR: THREE.Group | null;
  kneeR: THREE.Group | null;
  ankleR: THREE.Group | null;
  mouthLocalY: number;
  mouthLocalZ: number;
  scale: number;
  prop: HeldPropKind;
  baseArmLX: number;
  baseArmLZ: number;
  baseElbowLX: number;
  baseArmRX: number;
  baseArmRZ: number;
  baseElbowRX: number;
  // Damped spring-pendulum lantern physics state (zero per-frame heap allocations)
  lanternPitch: number;
  lanternPitchVel: number;
  lanternRoll: number;
  lanternRollVel: number;
  prevDrivePitch: number;
  prevDriveRoll: number;
  prevHandX: number;
  prevHandZ: number;
  lanternInit: boolean;
}

interface SantaActor {
  root: THREE.Group;
  pelvisPivot: THREE.Group;
  torsoPivot: THREE.Group;
  headPivot: THREE.Group;
  eyelidPivot: THREE.Group;
  armL: THREE.Group;
  elbowL: THREE.Group;
  armR: THREE.Group;
  elbowR: THREE.Group;
  bellPivot: THREE.Group;
  position: THREE.Vector3;
  baseYaw: number;
  headYaw: number;
  headPitch: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  laughTimer: number;
  breathTimer: number;
  blinkTimer: number;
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
  headPitch: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  breathTimer: number;
  blinkTimer: number;
  role: 'gluhwein' | 'ornaments' | 'toys' | 'bakery' | 'lanterns' | 'station';
}

interface CarolerActor {
  rig: PersonRig;
  position: THREE.Vector3;
  baseYaw: number;
  phase: number;
  headYaw: number;
  headPitch: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  breathTimer: number;
  blinkTimer: number;
  isLanternHolder: boolean;
}

interface PassengerActor {
  rig: PersonRig;
  position: THREE.Vector3;
  baseYaw: number;
  chatTargetYaw: number;
  phase: number;
  headYaw: number;
  headPitch: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  breathTimer: number;
  blinkTimer: number;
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
  walkBlend: number;
  pauseTimer: number;
  pauseCooldown: number;
  pauseActivity: PauseActivity;
  pauseLookX: number;
  pauseLookZ: number;
  avoidOffset: number;
  currentYaw: number;
  headYaw: number;
  headPitch: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  prevX: number;
  prevZ: number;
  worldX: number;
  worldY: number;
  worldZ: number;
  breathTimer: number;
  blinkTimer: number;
  sipTimer: number;
  sipCooldown: number;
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
  private engineerBlinkTimer = 2.1;
  private engineerHeadYaw = 0.08;
  private engineerHeadPitch = 0;
  private engineerGazeYaw = 0.08;
  private engineerGazePitch = 0;
  private engineerGazeHoldTimer = 2.4;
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
      // Warm jolly Ho-Ho-Ho frosty breath puffs well clear of Santa's face & spectacles
      const lookYaw = this.santa.baseYaw + this.santa.headYaw;
      const fx = Math.sin(lookYaw);
      const fz = Math.cos(lookYaw);
      for (let i = 0; i < 3; i++) {
        this.spawnBreathWisp(
          px + fx * 0.29,
          this.santa.position.y + 1.56,
          pz + fz * 0.29,
          fx * (0.30 + i * 0.07),
          fz * (0.30 + i * 0.07),
          0.21,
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
    this.updateShopkeepers(dt, elapsed, playerPosition, trainEvent, windStrength);
    this.updateCarolers(dt, elapsed, playerPosition, windStrength);
    this.updatePlatformPassengers(dt, elapsed, playerPosition, trainEvent, windStrength);
    this.updateLocomotiveEngineer(dt, elapsed, playerPosition, trainEvent, windStrength);
    this.updateStrollingVisitors(dt, elapsed, playerPosition, trainEvent, windStrength);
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

    for (let i = 0; i < this.mats.textures.length; i++) {
      this.mats.textures[i].dispose();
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

    // Pelvis pivot drives weight-shift & joyful bounce while keeping boots grounded
    const pelvisPivot = new THREE.Group();
    pelvisPivot.name = 'Santa_Pelvis';
    root.add(pelvisPivot);

    // Sturdy sculpted black winter boots with fur cuffs + crimson velvet trousers
    {
      const bootLeatherB = new SculptBucket();
      const bootFurB = new SculptBucket();
      const trouserVelvetB = new SculptBucket();
      for (const side of [-1, 1]) {
        const bx = side * 0.145;
        bootLeatherB.add(this.geos.bootLathe, bx, 0.215, 0.0, 1.52, 1.64, 1.52);
        bootLeatherB.add(this.geos.sphere8, bx, 0.052, 0.088, 0.078, 0.052, 0.118); // contoured toe vamp
        bootLeatherB.add(this.geos.box, bx, 0.024, -0.04, 0.104, 0.048, 0.082); // stacked leather heel
        bootFurB.add(this.geos.torusThick, bx, 0.235, 0.0, 0.094, 0.094, 0.068, Math.PI * 0.5, 0, 0);
        trouserVelvetB.add(this.geos.cyl8, bx, 0.36, 0.0, 0.10, 0.24, 0.10);
      }
      const mBoots = this.createTrackedMesh(bootLeatherB, this.mats.darkLeather, 'Santa_Boots', false, false, true);
      const mBootFur = this.createTrackedMesh(bootFurB, this.mats.fauxFur, 'Santa_BootCuffs', false, false, true);
      const mTrousers = this.createTrackedMesh(trouserVelvetB, this.mats.santaVelvet, 'Santa_Trousers', false, false, true);
      // Boots stay firmly planted on cobblestones while pelvisPivot handles weight-shift & laugh bounce!
      if (mBoots) root.add(mBoots);
      if (mBootFur) root.add(mBootFur);
      if (mTrousers) pelvisPivot.add(mTrousers);
    }

    // Waist-hinged torso pivot at y=0.78m for authentic belly laughs, breathing & bows
    const torsoPivot = new THREE.Group();
    torsoPivot.name = 'Santa_Torso';
    torsoPivot.position.set(0, 0.78, 0);
    pelvisPivot.add(torsoPivot);

    const velvetB = new SculptBucket();
    const furB = new SculptBucket();
    const leatherB = new SculptBucket();
    const brassB = new SculptBucket();

    // Sculpted plush crimson velvet Santa robe (LatheGeometry with jolly belly & tailored waist recess)
    velvetB.add(this.geos.santaCoat, 0, -0.50, 0, 1.04, 1.02, 1.08);
    // Soft tailored winter shoulder yoke + rounded deltoid shoulder pads blending seamlessly into sleeves
    velvetB.add(this.geos.taperCoat, 0, 0.54, 0, 0.285, 0.13, 0.250);
    velvetB.add(this.geos.sphere12, -0.235, 0.545, 0.008, 0.095, 0.085, 0.092);
    velvetB.add(this.geos.sphere12, 0.235, 0.545, 0.008, 0.095, 0.085, 0.092);

    // Plush snowy faux-fur bottom hem, continuous contoured vertical fur placket (tucked cleanly under belt!), & neck collar
    furB.add(this.geos.torusThick, 0, -0.485, 0, 0.352, 0.364, 0.16, Math.PI * 0.5, 0, 0);
    furB.add(this.geos.santaPlacket, 0, 0, 0, 1, 1, 1);
    // Snug plush winter fur collar framing Santa's cascading beard
    furB.add(this.geos.torusThick, 0, 0.615, 0.012, 0.185, 0.178, 0.14, Math.PI * 0.5, 0, 0);

    // Broad pebbled black leather belt cinched into the waist recess + beveled golden brass buckle frame
    leatherB.add(this.geos.cyl12, 0, 0.22, 0.005, 0.326, 0.105, 0.336);
    leatherB.add(this.geos.box, 0.115, 0.22, 0.332, 0.028, 0.118, 0.032, 0, 0.32, 0); // leather belt keeper loop
    // 4-bar beveled brass buckle frame (zero z-fighting against dark belt!)
    brassB.add(this.geos.box, 0, 0.282, 0.348, 0.156, 0.024, 0.026); // top bar
    brassB.add(this.geos.box, 0, 0.158, 0.348, 0.156, 0.024, 0.026); // bottom bar
    brassB.add(this.geos.box, -0.066, 0.22, 0.348, 0.024, 0.146, 0.026); // right bar
    brassB.add(this.geos.box, 0.066, 0.22, 0.348, 0.024, 0.146, 0.026); // left bar
    brassB.add(this.geos.box, 0.018, 0.22, 0.354, 0.056, 0.016, 0.016); // brass prong

    const velvetMesh = this.createTrackedMesh(
      velvetB,
      this.mats.santaVelvet,
      'Santa_CoatBody',
      false,
      true, // Main hero torso casts shadow
      true,
    );
    const furMesh = this.createTrackedMesh(furB, this.mats.fauxFur, 'Santa_FurTrim', false, false, true);
    const leatherMesh = this.createTrackedMesh(leatherB, this.mats.darkLeather, 'Santa_Belt', false, false, true);
    const brassMesh = this.createTrackedMesh(brassB, this.shaders.materials.brushedBrass, 'Santa_Buckle', false, false, true);
    if (velvetMesh) torsoPivot.add(velvetMesh);
    if (furMesh) torsoPivot.add(furMesh);
    if (leatherMesh) torsoPivot.add(leatherMesh);
    if (brassMesh) torsoPivot.add(brassMesh);

    // --- Articulated Sculpted Santa Head (anatomical proportions, twinkling eyes, blinking lids, spectacles, curved velvet cap) ---
    const headPivot = new THREE.Group();
    headPivot.name = 'Santa_Head';
    headPivot.position.set(0, 0.635, 0.015); // tucked warmly onto plush fur collar
    torsoPivot.add(headPivot);

    const hSkinB = new SculptBucket();
    const hCheekB = new SculptBucket();
    const hEyeB = new SculptBucket();
    const hBrassB = new SculptBucket();
    const hBeardB = new SculptBucket();
    const hVelvetB = new SculptBucket();
    const hFurB = new SculptBucket();

    // Sculpted neck, fuller grandfatherly head, ears, & nose bridge
    hSkinB.add(this.geos.neckLathe, 0, -0.025, 0, 1.32, 0.78, 1.28);
    hSkinB.add(this.geos.headSculpt, 0, 0.032, 0.01, 1.32, 1.18, 1.34);
    hSkinB.add(this.geos.capsule8, 0, 0.184, 0.118, 0.016, 0.022, 0.018, -0.22, 0, 0); // nose bridge
    hSkinB.add(this.geos.sphere8, -0.110, 0.174, -0.004, 0.016, 0.028, 0.014); // right ear
    hSkinB.add(this.geos.sphere8, 0.110, 0.174, -0.004, 0.016, 0.028, 0.014); // left ear

    // Soft warm rosy nose tip & gentle winter-wind cheekbones
    hCheekB.add(this.geos.sphere8, 0, 0.166, 0.130, 0.022, 0.019, 0.022);
    hCheekB.add(this.geos.sphere8, -0.066, 0.154, 0.102, 0.033, 0.021, 0.016);
    hCheekB.add(this.geos.sphere8, 0.066, 0.154, 0.102, 0.033, 0.021, 0.016);

    // Glossy twinkling dark irises (view-relative TSL catchlight spark!)
    hEyeB.add(this.geos.sphere8, -0.041, 0.196, 0.108, 0.0145, 0.015, 0.013);
    hEyeB.add(this.geos.sphere8, 0.041, 0.196, 0.108, 0.0145, 0.015, 0.013);

    // Delicate gold-wire half-moon spectacles with nose bridge & side earpieces
    hBrassB.add(this.geos.torusThin, -0.043, 0.190, 0.128, 0.026, 0.023, 0.014);
    hBrassB.add(this.geos.torusThin, 0.043, 0.190, 0.128, 0.026, 0.023, 0.014);
    hBrassB.add(this.geos.box, 0, 0.194, 0.130, 0.036, 0.005, 0.005);
    hBrassB.add(this.geos.box, -0.075, 0.190, 0.068, 0.005, 0.005, 0.12, 0, -0.18, 0);
    hBrassB.add(this.geos.box, 0.075, 0.190, 0.068, 0.005, 0.005, 0.12, 0, 0.18, 0);

    // Rich multi-tuft cascading snow-white beard, sculpted handlebar mustache & bushy arched eyebrows
    hBeardB.add(this.geos.sphere12, 0, 0.048, 0.110, 0.118, 0.124, 0.090); // full upper beard
    hBeardB.add(this.geos.sphere8, -0.082, 0.112, 0.072, 0.066, 0.076, 0.064); // right sideburn/jaw curl
    hBeardB.add(this.geos.sphere8, 0.082, 0.112, 0.072, 0.066, 0.076, 0.064); // left sideburn/jaw curl
    hBeardB.add(this.geos.sphere8, -0.056, -0.006, 0.108, 0.066, 0.078, 0.058); // right mid curl
    hBeardB.add(this.geos.sphere8, 0.056, -0.006, 0.108, 0.066, 0.078, 0.058); // left mid curl
    hBeardB.add(this.geos.sphere8, 0, -0.070, 0.120, 0.080, 0.095, 0.064); // cascading beard tip
    // Lush curved twin mustache
    hBeardB.add(this.geos.capsule8, -0.050, 0.141, 0.130, 0.025, 0.044, 0.024, 0, 0.18, 1.24);
    hBeardB.add(this.geos.capsule8, 0.050, 0.141, 0.130, 0.025, 0.044, 0.024, 0, -0.18, -1.24);
    // Expressive arched snow-white eyebrows + soft silver curls framing temples & nape
    hBeardB.add(this.geos.capsule8, -0.043, 0.222, 0.110, 0.014, 0.036, 0.014, 0, 0.12, 1.44);
    hBeardB.add(this.geos.capsule8, 0.043, 0.222, 0.110, 0.014, 0.036, 0.014, 0, -0.12, -1.44);
    hBeardB.add(this.geos.sphere8, 0, 0.158, -0.092, 0.120, 0.086, 0.074);
    hBeardB.add(this.geos.sphere8, -0.092, 0.154, -0.050, 0.058, 0.064, 0.062);
    hBeardB.add(this.geos.sphere8, 0.092, 0.154, -0.050, 0.058, 0.064, 0.062);

    // Smooth organically drooping crimson velvet Santa cap + thick faux-fur headband + fluffy pom-pom
    hFurB.add(this.geos.torusThick, 0, 0.252, -0.004, 0.122, 0.128, 0.132, Math.PI * 0.5, 0, 0);
    hVelvetB.add(this.geos.santaHatTube, 0, 0.060, 0, 1.04, 1.0, 1.04);
    hFurB.add(this.geos.sphere12, 0.235, 0.252, -0.164, 0.054, 0.054, 0.054); // fluffy pom-pom

    const headParts: Array<THREE.Mesh | null> = [
      this.createTrackedMesh(hSkinB, this.mats.skin, 'Santa_HeadSkin', false, false, true),
      this.createTrackedMesh(hCheekB, this.mats.rosyCheek, 'Santa_Cheeks', false, false, true),
      this.createTrackedMesh(hEyeB, this.mats.eyeGloss, 'Santa_Eyes', false, false, false),
      this.createTrackedMesh(hBrassB, this.shaders.materials.brushedBrass, 'Santa_Spectacles', false, false, false),
      this.createTrackedMesh(hBeardB, this.mats.beardWhite, 'Santa_Beard', false, false, true),
      this.createTrackedMesh(hVelvetB, this.mats.santaVelvet, 'Santa_Hat', false, false, true),
      this.createTrackedMesh(hFurB, this.mats.fauxFur, 'Santa_HatFur', false, false, true),
    ];
    for (const m of headParts) {
      if (m) headPivot.add(m);
    }

    // Animated Santa blinking eyelids (hidden 96% of frames -> zero draw call overhead!)
    const eyelidPivot = new THREE.Group();
    eyelidPivot.name = 'Santa_Eyelids';
    eyelidPivot.position.set(0, 0.197, 0.110);
    eyelidPivot.visible = false;
    headPivot.add(eyelidPivot);
    {
      const lidB = new SculptBucket();
      lidB.add(this.geos.sphere8, -0.041, 0, 0, 0.0165, 0.016, 0.0145);
      lidB.add(this.geos.sphere8, 0.041, 0, 0, 0.0165, 0.016, 0.0145);
      const lidMesh = this.createTrackedMesh(lidB, this.mats.skin, 'Santa_EyelidMesh', false, false, false);
      if (lidMesh) eyelidPivot.add(lidMesh);
    }

    // --- 2-Segment Articulated Left Arm (+X side: shoulder -> elbow -> fur cuff & winter mitten) ---
    const armL = new THREE.Group();
    armL.name = 'Santa_ArmL';
    armL.position.set(0.264, 0.545, 0.01);
    torsoPivot.add(armL);
    {
      const uVelB = new SculptBucket();
      uVelB.add(this.geos.sleeveUpper, 0, 0, 0, 1.28, 1.04, 1.28);
      const mUpper = this.createTrackedMesh(uVelB, this.mats.santaVelvet, 'Santa_ArmL_Upper', false, false, true);
      if (mUpper) armL.add(mUpper);
    }

    const elbowL = new THREE.Group();
    elbowL.name = 'Santa_ElbowL';
    elbowL.position.set(0, -0.275, 0);
    armL.add(elbowL);
    {
      const fVelB = new SculptBucket();
      const fFurB = new SculptBucket();
      const fMitB = new SculptBucket();
      fVelB.add(this.geos.sphere8, 0, 0, 0, 0.064, 0.064, 0.064);
      fVelB.add(this.geos.sleeveForearm, 0, 0, 0, 1.24, 1.04, 1.24);
      fFurB.add(this.geos.torusThick, 0, -0.228, 0, 0.068, 0.068, 0.082, Math.PI * 0.5, 0, 0);
      fMitB.add(this.geos.sphere8, 0, -0.285, 0.01, 0.058, 0.072, 0.048);
      fMitB.add(this.geos.capsule8, -0.042, -0.268, 0.025, 0.022, 0.036, 0.022, 0.25, 0, 0.55); // sculpted thumb
      const m1 = this.createTrackedMesh(fVelB, this.mats.santaVelvet, 'Santa_ArmL_Forearm', false, false, true);
      const m2 = this.createTrackedMesh(fFurB, this.mats.fauxFur, 'Santa_ArmL_Cuff', false, false, true);
      const m3 = this.createTrackedMesh(fMitB, this.mats.darkLeather, 'Santa_ArmL_Mitten', false, false, true);
      if (m1) elbowL.add(m1);
      if (m2) elbowL.add(m2);
      if (m3) elbowL.add(m3);
    }

    // --- 2-Segment Articulated Right Arm (-X side: shoulder -> elbow -> wrist-pivoted brass sleigh handbell!) ---
    const armR = new THREE.Group();
    armR.name = 'Santa_ArmR';
    armR.position.set(-0.264, 0.545, 0.01);
    torsoPivot.add(armR);
    {
      const uVelB = new SculptBucket();
      uVelB.add(this.geos.sleeveUpper, 0, 0, 0, 1.28, 1.04, 1.28);
      const mUpper = this.createTrackedMesh(uVelB, this.mats.santaVelvet, 'Santa_ArmR_Upper', false, false, true);
      if (mUpper) armR.add(mUpper);
    }

    const elbowR = new THREE.Group();
    elbowR.name = 'Santa_ElbowR';
    elbowR.position.set(0, -0.275, 0);
    armR.add(elbowR);
    {
      const fVelB = new SculptBucket();
      const fFurB = new SculptBucket();
      const fMitB = new SculptBucket();
      fVelB.add(this.geos.sphere8, 0, 0, 0, 0.064, 0.064, 0.064);
      fVelB.add(this.geos.sleeveForearm, 0, 0, 0, 1.24, 1.04, 1.24);
      fFurB.add(this.geos.torusThick, 0, -0.228, 0, 0.068, 0.068, 0.082, Math.PI * 0.5, 0, 0);
      fMitB.add(this.geos.sphere8, 0, -0.285, 0.01, 0.058, 0.072, 0.048);
      fMitB.add(this.geos.capsule8, 0.042, -0.268, 0.025, 0.022, 0.036, 0.022, 0.25, 0, -0.55); // sculpted thumb
      const m1 = this.createTrackedMesh(fVelB, this.mats.santaVelvet, 'Santa_ArmR_Forearm', false, false, true);
      const m2 = this.createTrackedMesh(fFurB, this.mats.fauxFur, 'Santa_ArmR_Cuff', false, false, true);
      const m3 = this.createTrackedMesh(fMitB, this.mats.darkLeather, 'Santa_ArmR_Mitten', false, false, true);
      if (m1) elbowR.add(m1);
      if (m2) elbowR.add(m2);
      if (m3) elbowR.add(m3);
    }

    // Articulated wrist pivot gripping the gleaming brass sleigh-bell handbell
    const bellPivot = new THREE.Group();
    bellPivot.name = 'Santa_BellPivot';
    bellPivot.position.set(0, -0.29, 0.025);
    elbowR.add(bellPivot);
    {
      const bellWoodB = new SculptBucket();
      const bellBrassB = new SculptBucket();
      bellWoodB.add(this.geos.cyl8, 0, -0.02, 0.065, 0.017, 0.13, 0.017, Math.PI * 0.45, 0, 0);
      bellBrassB.add(this.geos.taperSkirt, 0, -0.04, 0.185, 0.084, 0.145, 0.084, -Math.PI * 0.55, 0, 0);
      bellBrassB.add(this.geos.torusThin, 0, -0.05, 0.252, 0.080, 0.080, 0.080, -0.05, 0, 0);
      bellBrassB.add(this.geos.sphere8, 0, -0.05, 0.236, 0.022, 0.022, 0.022); // clapper
      const mHandle = this.createTrackedMesh(bellWoodB, this.mats.darkLeather, 'Santa_BellHandle', false, false, true);
      const mBell = this.createTrackedMesh(bellBrassB, this.shaders.materials.brushedBrass, 'Santa_BrassBell', false, false, true);
      if (mHandle) bellPivot.add(mHandle);
      if (mBell) bellPivot.add(mBell);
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
      pelvisPivot,
      torsoPivot,
      headPivot,
      eyelidPivot,
      armL,
      elbowL,
      armR,
      elbowR,
      bellPivot,
      position: new THREE.Vector3(sx, sy, sz),
      baseYaw,
      headYaw: 0,
      headPitch: 0,
      gazeYaw: 0,
      gazePitch: 0,
      gazeHoldTimer: 2.2,
      laughTimer: 0,
      breathTimer: 0.9,
      blinkTimer: 1.7,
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
  // 2. Ornate Vintage Wooden Santa Sleigh at (-7.25, groundY, 9.80), yaw = 1.38
  //    (Positioned cleanly clear of GLB StreetLamp_08, Snowman_3 & Stall 5)
  // -------------------------------------------------------------------------

  private buildSantaSleigh(): void {
    const sx = -7.25;
    const sz = 9.80;
    const sy = this.world.groundSampler(sx, sz).height;
    const yaw = 1.38;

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
  // Articulated 1898 Victorian Character Builder (Anatomical 2-Segment Rig!)
  // -------------------------------------------------------------------------

  private createVictorianPerson(opts: VictorianPersonOptions): PersonRig {
    const scale = opts.scale ?? 1.0;
    const isLady = opts.archetype === 'lady';
    const isChild = opts.archetype === 'child';
    const skinHex = opts.skinColor ?? 0xf0be9f;
    const bootHex = 0x201a18;
    const trouserHex = isLady ? opts.coatColor : 0x262930;
    const furHex = 0xf2f5fb;
    const brassHex = 0xd6ae54;
    const waistcoatHex = 0xd8cab0;

    // Subtle color blends for natural facial flush, lips & coat lapel shading
    const mixHex = (a: number, b: number, t: number): number => {
      const ar = (a >> 16) & 255;
      const ag = (a >> 8) & 255;
      const ab = a & 255;
      const br = (b >> 16) & 255;
      const bg = (b >> 8) & 255;
      const bb = b & 255;
      const r = Math.round(ar + (br - ar) * t);
      const g = Math.round(ag + (bg - ag) * t);
      const bl = Math.round(ab + (bb - ab) * t);
      return (r << 16) | (g << 8) | bl;
    };
    const cheekHex = mixHex(skinHex, 0xd87a74, 0.28);
    const lipHex = mixHex(skinHex, isLady ? 0xbd5d62 : 0xb87066, 0.42);
    const lapelHex = mixHex(opts.coatColor, 0x101216, 0.26);

    const root = new THREE.Group();
    root.name = opts.name;
    root.scale.setScalar(scale);

    // Pelvis pivot drives vertical stride bob & subtle hip weight-shift
    const pelvisPivot = new THREE.Group();
    pelvisPivot.name = `${opts.name}_Pelvis`;
    root.add(pelvisPivot);

    // --- 3-Segment Articulated Legs (Hip -> Knee -> Ankle Boot) for Strolling Visitors ---
    // --- Or Ground-Planted Legs on Root for Standing Characters (boots stay glued during bows!) ---
    let legL: THREE.Group | null = null;
    let kneeL: THREE.Group | null = null;
    let ankleL: THREE.Group | null = null;
    let legR: THREE.Group | null = null;
    let kneeR: THREE.Group | null = null;
    let ankleR: THREE.Group | null = null;

    if (opts.articulateLegs) {
      const buildArticulatedLeg = (
        side: 1 | -1,
      ): { hip: THREE.Group; knee: THREE.Group; ankle: THREE.Group } => {
        const label = side > 0 ? 'L' : 'R';
        const hip = new THREE.Group();
        hip.name = `${opts.name}_Leg${label}`;
        hip.position.set(side * 0.096, 0.77, 0);
        pelvisPivot.add(hip);

        const thighB = new SculptBucket();
        thighB.add(this.geos.thighGeo, 0, 0, 0, 1, 1, 1, 0, 0, 0, trouserHex);
        const thighMesh = this.createTrackedMesh(
          thighB,
          this.mats.victorianVertex,
          `${opts.name}_Thigh${label}`,
          true,
          false,
          true,
        );
        if (thighMesh) hip.add(thighMesh);

        const knee = new THREE.Group();
        knee.name = `${opts.name}_Knee${label}`;
        knee.position.set(0, -0.34, 0); // world y = 0.43
        hip.add(knee);

        const shinB = new SculptBucket();
        shinB.add(this.geos.sphere8, 0, 0, 0.004, 0.052, 0.052, 0.052, 0, 0, 0, trouserHex); // knee cap joint
        shinB.add(this.geos.shinGeo, 0, 0, 0, 1, 1, 1, 0, 0, 0, trouserHex);
        const shinMesh = this.createTrackedMesh(
          shinB,
          this.mats.victorianVertex,
          `${opts.name}_Shin${label}`,
          true,
          false,
          true,
        );
        if (shinMesh) knee.add(shinMesh);

        // Articulated ankle pivot at y = -0.30 (world y = 0.13) for grounded heel-strike & toe push-off!
        const ankle = new THREE.Group();
        ankle.name = `${opts.name}_Ankle${label}`;
        ankle.position.set(0, -0.30, 0);
        knee.add(ankle);

        const bootB = new SculptBucket();
        bootB.add(this.geos.sphere8, 0, 0, 0, 0.045, 0.045, 0.045, 0, 0, 0, bootHex); // seamless ankle joint cap
        // Sculpted Victorian lace-up boot shaft, cuff, contoured vamp & leather heel (sole sits cleanly at y=0.00!)
        bootB.add(this.geos.bootLathe, 0, 0, 0, 1, 1, 1, 0, 0, 0, bootHex);
        bootB.add(
          this.geos.torusThick,
          0,
          0.008,
          0,
          0.052,
          0.052,
          0.044,
          Math.PI * 0.5,
          0,
          0,
          opts.furTrim ? furHex : bootHex,
        );
        bootB.add(this.geos.sphere8, 0, -0.098, 0.052, 0.048, 0.033, 0.078, 0, 0, 0, bootHex);
        bootB.add(this.geos.box, 0, -0.115, -0.024, 0.068, 0.03, 0.052, 0, 0, 0, bootHex);
        const bootMesh = this.createTrackedMesh(
          bootB,
          this.mats.victorianVertex,
          `${opts.name}_Boot${label}`,
          true,
          false,
          true,
        );
        if (bootMesh) ankle.add(bootMesh);

        return { hip, knee, ankle };
      };

      const builtL = buildArticulatedLeg(1);
      const builtR = buildArticulatedLeg(-1);
      legL = builtL.hip;
      kneeL = builtL.knee;
      ankleL = builtL.ankle;
      legR = builtR.hip;
      kneeR = builtR.knee;
      ankleR = builtR.ankle;
    } else {
      const staticLegB = new SculptBucket();
      for (const side of [-1, 1]) {
        const lx = side * 0.098;
        staticLegB.add(this.geos.thighGeo, lx, 0.77, 0, 1, 1, 1, 0, 0, 0, trouserHex);
        staticLegB.add(this.geos.shinGeo, lx, 0.43, 0, 1, 1, 1, 0, 0, 0, trouserHex);
        staticLegB.add(this.geos.bootLathe, lx, 0.13, 0, 1, 1, 1, 0, 0, 0, bootHex);
        staticLegB.add(
          this.geos.torusThick,
          lx,
          0.138,
          0,
          0.052,
          0.052,
          0.044,
          Math.PI * 0.5,
          0,
          0,
          opts.furTrim ? furHex : lapelHex,
        );
        staticLegB.add(this.geos.sphere8, lx, 0.032, 0.052, 0.048, 0.033, 0.078, 0, 0, 0, bootHex);
        staticLegB.add(this.geos.box, lx, 0.015, -0.024, 0.068, 0.03, 0.052, 0, 0, 0, bootHex);
      }
      const staticLegMesh = this.createTrackedMesh(
        staticLegB,
        this.mats.victorianVertex,
        `${opts.name}_LegsMesh`,
        true,
        false,
        true,
      );
      // Planted onto root so pelvic bow counterbalance & weight shifts never slide standing boots!
      if (staticLegMesh) root.add(staticLegMesh);
    }

    // --- Waist-Hinged Torso Pivot at y = 0.74m (enables natural bows, spine twist & breathing!) ---
    const torsoPivot = new THREE.Group();
    torsoPivot.name = `${opts.name}_Torso`;
    torsoPivot.position.set(0, 0.74, 0);
    pelvisPivot.add(torsoPivot);

    const shoulderX = isLady ? 0.168 : isChild ? 0.18 : 0.194;
    const shoulderY = isChild ? 0.505 : 0.565;

    const torsoB = new SculptBucket();

    if (isLady) {
      // Sweeping 1898 Victorian promenade coat-dress with corseted waist & smooth sloped velvet yoke
      torsoB.add(this.geos.dressCloak, 0, -0.52, 0, 1.02, 1.0, 0.96, 0, 0, 0, opts.coatColor);
      torsoB.add(this.geos.taperCoat, 0, 0.515, 0, 0.184, 0.12, 0.172, 0, 0, 0, opts.coatColor);
      // Velvet waist sash + neat rear bow accent
      torsoB.add(this.geos.torusThick, 0, 0.26, 0, 0.142, 0.134, 0.068, Math.PI * 0.5, 0, 0, opts.scarfColor);
      torsoB.add(this.geos.sphere8, 0, 0.255, -0.145, 0.036, 0.030, 0.024, 0, 0, 0, opts.scarfColor);
      // Decorative bodice buttons
      for (const by of [0.35, 0.44, 0.53]) {
        torsoB.add(this.geos.sphere6, 0, by, 0.162, 0.010, 0.010, 0.008, 0, 0, 0, brassHex);
      }
      if (opts.furTrim) {
        torsoB.add(this.geos.torusThick, 0, -0.50, 0, 0.318, 0.298, 0.085, Math.PI * 0.5, 0, 0, furHex);
        torsoB.add(this.geos.torusThick, 0, 0.605, 0.008, 0.118, 0.114, 0.085, Math.PI * 0.5, 0, 0, furHex);
      }
    } else if (isChild) {
      // Cozy bundled A-line Alpine winter coat with wooden duffle toggles
      torsoB.add(this.geos.childCoat, 0, -0.30, 0, 1.0, 1.0, 0.95, 0, 0, 0, opts.coatColor);
      for (const by of [0.16, 0.30, 0.44]) {
        torsoB.add(this.geos.capsule8, 0, by, 0.195, 0.012, 0.044, 0.012, 0, 0, Math.PI * 0.5, 0x5c3c24);
      }
      if (opts.furTrim) {
        torsoB.add(this.geos.torusThick, 0, -0.285, 0, 0.248, 0.236, 0.085, Math.PI * 0.5, 0, 0, furHex);
        torsoB.add(this.geos.torusThick, 0, 0.545, 0.01, 0.128, 0.124, 0.088, Math.PI * 0.5, 0, 0, furHex);
      }
    } else {
      // Gentleman / Artisan / Conductor tailored 1898 Ulster winter greatcoat
      torsoB.add(this.geos.coatTailored, 0, -0.28, 0, 1.02, 1.0, 0.92, 0, 0, 0, opts.coatColor);
      // Soft sloped shoulder yoke (zero boxy corners!)
      torsoB.add(this.geos.taperCoat, 0, 0.525, 0, 0.195, 0.11, 0.175, 0, 0, 0, opts.coatColor);
      // Sleek tapered vertical V-waistcoat & narrow sloped lapels hugging chest contour cleanly
      torsoB.add(this.geos.cone8, 0, 0.485, 0.194, 0.044, 0.115, 0.014, 0.10, 0, Math.PI, waistcoatHex);
      torsoB.add(this.geos.box, 0, 0.562, 0.178, 0.072, 0.075, 0.014, -0.44, 0, 0, waistcoatHex);
      torsoB.add(this.geos.box, -0.036, 0.478, 0.190, 0.026, 0.115, 0.012, 0.08, -0.22, 0.22, lapelHex);
      torsoB.add(this.geos.box, 0.036, 0.478, 0.190, 0.026, 0.115, 0.012, 0.08, 0.22, -0.22, lapelHex);
      torsoB.add(this.geos.box, -0.052, 0.558, 0.172, 0.028, 0.082, 0.012, -0.42, -0.28, 0.20, lapelHex);
      torsoB.add(this.geos.box, 0.052, 0.558, 0.172, 0.028, 0.082, 0.012, -0.42, 0.28, -0.20, lapelHex);
      // Tailored coat hip pocket flaps
      torsoB.add(this.geos.box, -0.165, 0.06, 0.095, 0.032, 0.038, 0.098, 0, 0.35, 0, lapelHex);
      torsoB.add(this.geos.box, 0.165, 0.06, 0.095, 0.032, 0.038, 0.098, 0, -0.35, 0, lapelHex);
      // Double-breasted brass or horn buttons seated flush on coat surface
      const btnHex = opts.archetype === 'conductor' ? brassHex : 0x3b3026;
      const btnRows: Array<[number, number]> = [
        [0.16, 0.164],
        [0.29, 0.168],
        [0.41, 0.184],
      ];
      for (const [by, bz] of btnRows) {
        torsoB.add(this.geos.sphere6, -0.052, by, bz, 0.013, 0.013, 0.011, 0, 0, 0, btnHex);
        torsoB.add(this.geos.sphere6, 0.052, by, bz, 0.013, 0.013, 0.011, 0, 0, 0, btnHex);
      }
      if (opts.furTrim) {
        torsoB.add(this.geos.torusThick, 0, 0.605, 0.01, 0.136, 0.130, 0.095, Math.PI * 0.5, 0, 0, furHex);
      }
    }

    // Smooth rounded coat-colored deltoid shoulder domes blending seamlessly into sleeves
    torsoB.add(this.geos.sphere12, -shoulderX * 0.90, shoulderY, 0, 0.056, 0.052, 0.056, 0, 0, 0, opts.coatColor);
    torsoB.add(this.geos.sphere12, shoulderX * 0.90, shoulderY, 0, 0.056, 0.052, 0.056, 0, 0, 0, opts.coatColor);

    // Merchant artisan apron with crisp bib & waist sash
    if (opts.apronColor !== undefined) {
      torsoB.add(this.geos.box, 0, 0.06, 0.202, 0.31, 0.56, 0.032, 0, 0, 0, opts.apronColor);
      torsoB.add(this.geos.box, 0, 0.42, 0.194, 0.20, 0.21, 0.03, 0, 0, 0, opts.apronColor);
      torsoB.add(this.geos.torusThick, 0, 0.24, 0.0, 0.182, 0.17, 0.048, Math.PI * 0.5, 0, 0, opts.apronColor);
    }

    // Cozy knitted scarf collar tucked warmly around base of neck
    const scarfY = isChild ? 0.57 : 0.625;
    torsoB.add(
      this.geos.torusThick,
      0,
      scarfY,
      0.01,
      isLady ? 0.106 : 0.118,
      isLady ? 0.104 : 0.114,
      0.088,
      Math.PI * 0.5,
      0,
      0,
      opts.scarfColor,
    );

    const torsoMesh = this.createTrackedMesh(
      torsoB,
      this.mats.victorianVertex,
      `${opts.name}_TorsoMesh`,
      true,
      false,
      true,
    );
    if (torsoMesh) torsoPivot.add(torsoMesh);

    // Animated Wind-Fluttering Knitted Scarf Tail draping cleanly outside bodice & lapels!
    const scarfTailPivot = new THREE.Group();
    scarfTailPivot.name = `${opts.name}_ScarfTail`;
    scarfTailPivot.position.set(
      isChild ? 0.072 : isLady ? 0.078 : 0.088,
      scarfY - 0.018,
      isChild ? 0.168 : isLady ? 0.158 : 0.176,
    );
    torsoPivot.add(scarfTailPivot);
    {
      const tailB = new SculptBucket();
      // Folded over-collar bridge connecting scarf collar cleanly into front drape
      tailB.add(this.geos.box, 0.0, -0.015, -0.014, 0.064, 0.048, 0.056, -0.18, 0.16, -0.06, opts.scarfColor);
      // Forward-draping scarf tail (-rx tilts bottom gently into +Z, clear of coat/bodice)
      tailB.add(this.geos.box, 0.005, -0.135, 0.022, 0.068, 0.24, 0.024, -0.08, 0.16, -0.08, opts.scarfColor);
      tailB.add(this.geos.box, 0.014, -0.252, 0.032, 0.070, 0.034, 0.026, -0.08, 0.16, -0.08, furHex); // knit fringe hem
      const tailMesh = this.createTrackedMesh(
        tailB,
        this.mats.victorianVertex,
        `${opts.name}_ScarfTailMesh`,
        true,
        false,
        true,
      );
      if (tailMesh) scarfTailPivot.add(tailMesh);
    }

    // --- Articulated Sculpted Head & Neck (warm natural proportions, nestled cleanly above winter scarf!) ---
    const headPivot = new THREE.Group();
    headPivot.name = `${opts.name}_Head`;
    headPivot.position.set(0, isChild ? 0.585 : 0.648, 0.01); // world y ≈ 1.39m adult, 1.325m child
    if (isChild) {
      headPivot.scale.setScalar(1.12);
    }
    torsoPivot.add(headPivot);

    const headB = new SculptBucket();
    // Natural human neck tucked warmly into scarf collar + fuller contoured face/cranium + ears
    headB.add(this.geos.neckLathe, 0, -0.025, 0, 1.06, 0.68, 1.04, 0, 0, 0, skinHex);
    headB.add(this.geos.headSculpt, 0, 0.026, 0.008, 1.16, 1.00, 1.18, 0, 0, 0, skinHex);
    headB.add(this.geos.sphere8, -0.096, 0.148, -0.004, 0.012, 0.024, 0.011, 0, 0, 0, skinHex);
    headB.add(this.geos.sphere8, 0.096, 0.148, -0.004, 0.012, 0.024, 0.011, 0, 0, 0, skinHex);

    // Sculpted nose bridge & soft tip + subtle blended cheekbone flush + warm gentle smile + eyebrows
    headB.add(this.geos.capsule8, 0, 0.154, 0.104, 0.011, 0.017, 0.013, -0.24, 0, 0, skinHex);
    headB.add(this.geos.sphere8, 0, 0.139, 0.112, 0.014, 0.012, 0.015, 0, 0, 0, cheekHex);
    headB.add(this.geos.sphere8, -0.056, 0.130, 0.086, 0.025, 0.016, 0.012, 0, 0, 0, cheekHex);
    headB.add(this.geos.sphere8, 0.056, 0.130, 0.086, 0.025, 0.016, 0.012, 0, 0, 0, cheekHex);
    headB.add(this.geos.capsule8, 0, 0.102, 0.098, 0.008, 0.022, 0.008, 0, 0, Math.PI * 0.5, lipHex);
    headB.add(this.geos.capsule8, -0.036, 0.184, 0.096, 0.007, 0.028, 0.007, 0, 0.14, 1.48, opts.hairColor);
    headB.add(this.geos.capsule8, 0.036, 0.184, 0.096, 0.007, 0.028, 0.007, 0, -0.14, -1.48, opts.hairColor);

    // Natural styled hair framing temples & nape (+ Victorian chignon bun for ladies)
    headB.add(this.geos.sphere8, 0, 0.165, -0.036, 0.104, 0.094, 0.092, 0, 0, 0, opts.hairColor);
    headB.add(this.geos.sphere8, -0.082, 0.158, -0.010, 0.036, 0.052, 0.058, 0, 0, 0, opts.hairColor);
    headB.add(this.geos.sphere8, 0.082, 0.158, -0.010, 0.036, 0.052, 0.058, 0, 0, 0, opts.hairColor);
    if (isLady) {
      headB.add(this.geos.sphere8, 0, 0.136, -0.118, 0.052, 0.048, 0.046, 0, 0, 0, opts.hairColor); // chignon bun
    }

    // Optional sculpted multi-tuft jawline beard, mustache & spectacles
    if (opts.beardColor !== undefined) {
      headB.add(this.geos.sphere8, 0, 0.068, 0.074, 0.068, 0.064, 0.054, 0, 0, 0, opts.beardColor);
      headB.add(this.geos.sphere8, -0.060, 0.098, 0.052, 0.042, 0.048, 0.044, 0, 0, 0, opts.beardColor);
      headB.add(this.geos.sphere8, 0.060, 0.098, 0.052, 0.042, 0.048, 0.044, 0, 0, 0, opts.beardColor);
      headB.add(this.geos.capsule8, -0.035, 0.118, 0.103, 0.016, 0.030, 0.015, 0, 0.16, 1.28, opts.beardColor);
      headB.add(this.geos.capsule8, 0.035, 0.118, 0.103, 0.016, 0.030, 0.015, 0, -0.16, -1.28, opts.beardColor);
    }
    if (opts.spectacles) {
      headB.add(this.geos.torusThin, -0.036, 0.162, 0.110, 0.022, 0.020, 0.011, 0, 0, 0, brassHex);
      headB.add(this.geos.torusThin, 0.036, 0.162, 0.110, 0.022, 0.020, 0.011, 0, 0, 0, brassHex);
      headB.add(this.geos.box, 0, 0.165, 0.112, 0.024, 0.004, 0.004, 0, 0, 0, brassHex);
      headB.add(this.geos.box, -0.064, 0.162, 0.056, 0.004, 0.004, 0.098, 0, -0.18, 0, brassHex);
      headB.add(this.geos.box, 0.064, 0.162, 0.056, 0.004, 0.004, 0.098, 0, 0.18, 0, brassHex);
    }

    // Bespoke 1898 Victorian Hat proportioned snugly to the fuller natural cranium (crown y ≈ 0.264)
    switch (opts.hatStyle) {
      case 'top-hat':
        headB.add(this.geos.cyl12, 0, 0.226, 0, 0.166, 0.018, 0.174, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.328, -0.004, 0.112, 0.200, 0.116, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.250, -0.002, 0.116, 0.034, 0.120, -0.04, 0, 0, opts.scarfColor);
        break;
      case 'bowler':
        headB.add(this.geos.cyl12, 0, 0.218, 0, 0.156, 0.016, 0.166, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.hemi10, 0, 0.214, 0, 0.116, 0.106, 0.124, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThin, 0, 0.228, 0, 0.115, 0.122, 0.075, Math.PI * 0.5, 0, 0, opts.scarfColor);
        break;
      case 'bonnet':
        headB.add(this.geos.hemi10, 0, 0.194, -0.014, 0.126, 0.112, 0.130, -0.18, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThick, 0, 0.198, 0.022, 0.122, 0.120, 0.090, 0.24, 0, 0, furHex);
        headB.add(this.geos.sphere8, 0.106, 0.214, 0.046, 0.028, 0.028, 0.018, 0, 0, 0, opts.scarfColor);
        break;
      case 'beanie':
        headB.add(this.geos.hemi10, 0, 0.198, -0.004, 0.118, 0.116, 0.122, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThick, 0, 0.206, 0, 0.112, 0.115, 0.098, Math.PI * 0.5, 0, 0, furHex);
        headB.add(this.geos.sphere8, 0, 0.326, -0.012, 0.040, 0.040, 0.040, 0, 0, 0, furHex);
        break;
      case 'tyrolean':
        headB.add(this.geos.cyl12, 0, 0.218, 0, 0.172, 0.018, 0.156, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.taperSkirt, 0, 0.285, 0, 0.116, 0.130, 0.116, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.cone8, 0.106, 0.322, -0.014, 0.016, 0.135, 0.008, -0.1, 0, -0.42, opts.scarfColor);
        break;
      case 'fur-cap':
        // Plush rounded astrakhan winter fur cap (soft dome top, never flat pancake!)
        headB.add(this.geos.cyl12, 0, 0.232, 0, 0.124, 0.095, 0.128, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.hemi10, 0, 0.275, 0, 0.122, 0.055, 0.126, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThick, 0, 0.208, 0, 0.120, 0.124, 0.098, Math.PI * 0.5, 0, 0, furHex);
        break;
      case 'conductor-cap':
        headB.add(this.geos.cyl12, 0, 0.232, 0, 0.116, 0.074, 0.120, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.270, -0.005, 0.132, 0.040, 0.136, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.box, 0, 0.205, 0.120, 0.142, 0.014, 0.092, 0.22, 0, 0, bootHex);
        headB.add(this.geos.sphere8, 0, 0.248, 0.126, 0.022, 0.018, 0.011, 0, 0, 0, brassHex);
        break;
      case 'chef-cap':
        headB.add(this.geos.cyl12, 0, 0.236, 0, 0.114, 0.092, 0.118, 0, 0, 0, furHex);
        headB.add(this.geos.sphere8, 0, 0.308, 0, 0.128, 0.082, 0.128, 0, 0, 0, furHex);
        break;
    }

    const headMesh = this.createTrackedMesh(
      headB,
      this.mats.victorianHead,
      `${opts.name}_HeadMesh`,
      true,
      false,
      true,
    );
    if (headMesh) headPivot.add(headMesh);

    // Glossy twinkling dark irises (view-relative TSL catchlight spark!)
    const eyeB = new SculptBucket();
    eyeB.add(this.geos.sphere8, -0.036, 0.164, 0.094, 0.012, 0.0125, 0.011);
    eyeB.add(this.geos.sphere8, 0.036, 0.164, 0.094, 0.012, 0.0125, 0.011);
    const eyeMesh = this.createTrackedMesh(eyeB, this.mats.eyeGloss, `${opts.name}_Eyes`, false, false, false);
    if (eyeMesh) headPivot.add(eyeMesh);

    // Animated blinking eyelids (hidden 96% of frames -> near-zero GPU overhead!)
    const eyelidPivot = new THREE.Group();
    eyelidPivot.name = `${opts.name}_Eyelids`;
    eyelidPivot.position.set(0, 0.165, 0.096);
    eyelidPivot.visible = false;
    headPivot.add(eyelidPivot);
    {
      const lidB = new SculptBucket();
      lidB.add(this.geos.sphere8, -0.036, 0, 0, 0.014, 0.0135, 0.0125, 0, 0, 0, skinHex);
      lidB.add(this.geos.sphere8, 0.036, 0, 0, 0.014, 0.0135, 0.0125, 0, 0, 0, skinHex);
      const lidMesh = this.createTrackedMesh(lidB, this.mats.victorianHead, `${opts.name}_EyelidMesh`, true, false, false);
      if (lidMesh) eyelidPivot.add(lidMesh);
    }

    // --- 2-Segment Articulated Arms (Shoulder -> Elbow -> Cuff & Glove + Held Props!) ---
    const sleeveW = isLady ? 0.86 : 0.98;
    const mittenHex = opts.scarfColor;

    const armL = new THREE.Group();
    armL.name = `${opts.name}_ArmL`;
    armL.position.set(shoulderX, shoulderY, 0);
    torsoPivot.add(armL);
    {
      const upperLB = new SculptBucket();
      upperLB.add(this.geos.sleeveUpper, 0, 0, 0, sleeveW, 1, sleeveW, 0, 0, 0, opts.coatColor);
      const mUpperL = this.createTrackedMesh(upperLB, this.mats.victorianVertex, `${opts.name}_UpperArmL`, true, false, true);
      if (mUpperL) armL.add(mUpperL);
    }

    const elbowL = new THREE.Group();
    elbowL.name = `${opts.name}_ElbowL`;
    elbowL.position.set(0, -0.265, 0);
    armL.add(elbowL);
    {
      const foreLB = new SculptBucket();
      foreLB.add(this.geos.sphere8, 0, 0, 0, 0.048 * sleeveW, 0.048 * sleeveW, 0.048 * sleeveW, 0, 0, 0, opts.coatColor);
      foreLB.add(this.geos.sleeveForearm, 0, 0, 0, sleeveW, 1, sleeveW, 0, 0, 0, opts.coatColor);
      foreLB.add(
        this.geos.torusThick,
        0,
        -0.22,
        0,
        0.048 * sleeveW,
        0.048 * sleeveW,
        0.052,
        Math.PI * 0.5,
        0,
        0,
        opts.furTrim ? furHex : opts.coatColor,
      );
      foreLB.add(this.geos.sphere8, 0, -0.268, 0.008, 0.042, 0.054, 0.036, 0, 0, 0, mittenHex);
      foreLB.add(this.geos.capsule8, -0.032, -0.255, 0.018, 0.016, 0.026, 0.016, 0.25, 0, 0.55, mittenHex);
      const mForeL = this.createTrackedMesh(foreLB, this.mats.victorianVertex, `${opts.name}_ForearmL`, true, false, true);
      if (mForeL) elbowL.add(mForeL);
    }

    const armR = new THREE.Group();
    armR.name = `${opts.name}_ArmR`;
    armR.position.set(-shoulderX, shoulderY, 0);
    torsoPivot.add(armR);
    {
      const upperRB = new SculptBucket();
      upperRB.add(this.geos.sleeveUpper, 0, 0, 0, sleeveW, 1, sleeveW, 0, 0, 0, opts.coatColor);
      const mUpperR = this.createTrackedMesh(upperRB, this.mats.victorianVertex, `${opts.name}_UpperArmR`, true, false, true);
      if (mUpperR) armR.add(mUpperR);
    }

    const elbowR = new THREE.Group();
    elbowR.name = `${opts.name}_ElbowR`;
    elbowR.position.set(0, -0.265, 0);
    armR.add(elbowR);

    const foreRB = new SculptBucket();
    foreRB.add(this.geos.sphere8, 0, 0, 0, 0.048 * sleeveW, 0.048 * sleeveW, 0.048 * sleeveW, 0, 0, 0, opts.coatColor);
    foreRB.add(this.geos.sleeveForearm, 0, 0, 0, sleeveW, 1, sleeveW, 0, 0, 0, opts.coatColor);
    foreRB.add(
      this.geos.torusThick,
      0,
      -0.22,
      0,
      0.048 * sleeveW,
      0.048 * sleeveW,
      0.052,
      Math.PI * 0.5,
      0,
      0,
      opts.furTrim ? furHex : opts.coatColor,
    );
    foreRB.add(this.geos.sphere8, 0, -0.268, 0.008, 0.042, 0.054, 0.036, 0, 0, 0, mittenHex);
    foreRB.add(this.geos.capsule8, 0.032, -0.255, 0.018, 0.016, 0.026, 0.016, 0.25, 0, -0.55, mittenHex);

    // Natural relaxed bent-elbow defaults (never stiff peg-doll straight arms!)
    let baseArmLX = 0.02;
    let baseArmLZ = 0.07;
    let baseElbowLX = -0.22;
    let baseArmRX = 0.02;
    let baseArmRZ = -0.07;
    let baseElbowRX = -0.22;
    let propPivot: THREE.Group | null = null;

    // Attach held Victorian prop cleanly to bent right forearm (or gravity-stabilized propPivot!)
    if (opts.prop === 'mug') {
      baseArmRX = -0.18;
      baseArmRZ = 0.10;
      baseElbowRX = -1.16;
      // Ceramic Glühwein mug held upright at bent wrist
      const tilt = -(baseArmRX + baseElbowRX);
      foreRB.add(this.geos.cyl8, 0.0, -0.275, 0.052, 0.044, 0.095, 0.044, tilt, 0, 0, 0xb62735);
      foreRB.add(this.geos.cyl8, 0.0, -0.285, 0.095, 0.038, 0.012, 0.038, tilt, 0, 0, 0x5c1018); // mulled wine surface
      foreRB.add(this.geos.torusThin, 0.042, -0.275, 0.052, 0.026, 0.026, 0.026, tilt, 0, 0, 0xe8d5a8);
    } else if (opts.prop === 'songbook') {
      baseArmLX = -0.20;
      baseArmLZ = -0.16;
      baseElbowLX = -1.04;
      baseArmRX = -0.20;
      baseArmRZ = 0.16;
      baseElbowRX = -1.04;
      // Open leather-bound cream parchment carol hymnal cradled neatly in front of chest
      foreRB.add(this.geos.box, 0.08, -0.265, 0.075, 0.155, 0.016, 0.21, 0.92, 0, 0.18, 0x3b2218);
      foreRB.add(this.geos.box, 0.075, -0.255, 0.082, 0.142, 0.014, 0.195, 0.92, 0, 0.18, 0xf3e6c8);
      foreRB.add(this.geos.box, 0.205, -0.265, 0.075, 0.155, 0.016, 0.21, 0.92, 0, -0.18, 0x3b2218);
      foreRB.add(this.geos.box, 0.21, -0.255, 0.082, 0.142, 0.014, 0.195, 0.92, 0, -0.18, 0xf3e6c8);
    } else if (opts.prop === 'ladle') {
      baseArmRX = -0.22;
      baseArmRZ = 0.08;
      baseElbowRX = -0.96;
      foreRB.add(this.geos.cyl8, 0.0, -0.35, 0.06, 0.012, 0.42, 0.012, 0.32, 0, 0, brassHex);
      foreRB.add(this.geos.hemi10, 0.0, -0.54, 0.13, 0.064, 0.052, 0.064, Math.PI + 0.32, 0, 0, brassHex);
    } else if (opts.prop === 'pretzel') {
      baseArmRX = -0.20;
      baseArmRZ = 0.08;
      baseElbowRX = -1.12;
      const tilt = -(baseArmRX + baseElbowRX);
      foreRB.add(this.geos.cyl12, 0.0, -0.275, 0.095, 0.13, 0.018, 0.13, tilt, 0, 0, 0x6b4528);
      foreRB.add(this.geos.torusThick, 0.0, -0.25, 0.115, 0.072, 0.062, 0.042, tilt, 0, 0, 0xc97f26);
    } else if (opts.prop === 'toy') {
      baseArmRX = -0.20;
      baseArmRZ = 0.10;
      baseElbowRX = -1.14;
      const tilt = -(baseArmRX + baseElbowRX);
      // Miniature painted Erzgebirge nutcracker soldier held proudly
      foreRB.add(this.geos.cyl8, 0.0, -0.285, 0.075, 0.038, 0.15, 0.038, tilt, 0, 0, 0xc22232);
      foreRB.add(this.geos.sphere8, 0.0, -0.255, 0.155, 0.038, 0.038, 0.038, 0, 0, 0, skinHex);
      foreRB.add(this.geos.cyl8, 0.0, -0.235, 0.215, 0.035, 0.075, 0.035, tilt, 0, 0, 0x1d1b1b);
    } else if (opts.prop === 'bauble') {
      baseArmRX = -0.22;
      baseArmRZ = 0.10;
      baseElbowRX = -1.16;
      const baubleMesh = new THREE.Mesh(this.geos.sphere8, this.shaders.materials.goldStar);
      baubleMesh.position.set(0.0, -0.285, 0.075);
      baubleMesh.scale.setScalar(0.062);
      baubleMesh.castShadow = false;
      baubleMesh.receiveShadow = false;
      elbowR.add(baubleMesh);
    } else if (opts.prop === 'gift') {
      // 2-handed natural gift cradling: both gloved hands hug the wrapped parcel snugly near chest
      baseArmLX = -0.22;
      baseArmLZ = -0.20;
      baseElbowLX = -1.10;
      baseArmRX = -0.22;
      baseArmRZ = 0.16;
      baseElbowRX = -1.10;
      const tilt = -(baseArmRX + baseElbowRX);
      const gx = isLady ? 0.105 : 0.122;
      const gy = -0.268;
      const gz = 0.045;
      const palette = this.shaders.materials.giftWrapPalette;
      const gMat = palette.length > 0 ? palette[(opts.giftIndex ?? 0) % palette.length] : this.mats.santaVelvet;
      const giftMesh = new THREE.Mesh(this.geos.box, gMat);
      giftMesh.position.set(gx, gy, gz);
      giftMesh.scale.set(0.225, 0.17, 0.17);
      giftMesh.rotation.set(tilt, 0, -baseArmRZ, 'YXZ');
      giftMesh.castShadow = false;
      giftMesh.receiveShadow = true;
      elbowR.add(giftMesh);
      foreRB.add(this.geos.box, gx, gy, gz, 0.235, 0.18, 0.024, tilt, 0, -baseArmRZ, brassHex);
      foreRB.add(this.geos.box, gx, gy, gz, 0.024, 0.18, 0.18, tilt, 0, -baseArmRZ, brassHex);
      foreRB.add(
        this.geos.sphere8,
        gx,
        gy + 0.088 * Math.cos(tilt),
        gz + 0.088 * Math.sin(tilt),
        0.028,
        0.020,
        0.028,
        tilt,
        0,
        -baseArmRZ,
        brassHex,
      );
    } else if (opts.prop === 'lantern' || opts.prop === 'signal-lantern') {
      baseArmRX = -0.24;
      baseArmRZ = -0.06;
      baseElbowRX = -0.82;
      // Gravity-stabilized pendulum pivot keeps brass hurricane lantern hanging plumb!
      const lanternPivot = new THREE.Group();
      lanternPivot.name = `${opts.name}_LanternPivot`;
      lanternPivot.position.set(0.0, -0.275, 0.022);
      lanternPivot.rotation.x = -(baseArmRX + baseElbowRX);
      elbowR.add(lanternPivot);
      propPivot = lanternPivot;

      const frameB = new SculptBucket();
      frameB.add(this.geos.torusThin, 0, -0.02, 0, 0.038, 0.038, 0.038);
      frameB.add(this.geos.cone8, 0, -0.078, 0, 0.076, 0.058, 0.076);
      frameB.add(this.geos.cyl8, 0, -0.225, 0, 0.068, 0.022, 0.068);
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
      glowMesh.position.set(0, -0.152, 0);
      glowMesh.scale.set(0.048, 0.125, 0.048);
      glowMesh.castShadow = false;
      glowMesh.receiveShadow = false;
      lanternPivot.add(glowMesh);
    } else if (opts.prop === 'pole-lantern') {
      // Tall Victorian caroler brass pole lantern stabilized upright in right hand!
      baseArmRX = -0.20;
      baseArmRZ = -0.08;
      baseElbowRX = -0.92;
      const polePivot = new THREE.Group();
      polePivot.name = `${opts.name}_PoleLanternPivot`;
      polePivot.position.set(0.0, -0.27, 0.025);
      polePivot.rotation.x = -(baseArmRX + baseElbowRX);
      elbowR.add(polePivot);
      propPivot = polePivot;

      const poleB = new SculptBucket();
      poleB.add(this.geos.cyl8, 0, 0.36, 0, 0.017, 1.98, 0.017);
      poleB.add(this.geos.cone8, 0, 1.44, 0, 0.106, 0.098, 0.106);
      poleB.add(this.geos.cyl8, 0, 1.24, 0, 0.086, 0.026, 0.086);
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
      glowMesh.position.set(0, 1.33, 0);
      glowMesh.scale.set(0.056, 0.135, 0.056);
      glowMesh.castShadow = false;
      glowMesh.receiveShadow = false;
      polePivot.add(glowMesh);
    }

    const mForeR = this.createTrackedMesh(foreRB, this.mats.victorianVertex, `${opts.name}_ForearmR`, true, false, true);
    if (mForeR) elbowR.add(mForeR);

    armL.rotation.set(baseArmLX, 0, baseArmLZ);
    elbowL.rotation.set(baseElbowLX, 0, 0);
    armR.rotation.set(baseArmRX, 0, baseArmRZ);
    elbowR.rotation.set(baseElbowRX, 0, 0);

    return {
      root,
      pelvisPivot,
      torsoPivot,
      headPivot,
      eyelidPivot,
      scarfTailPivot,
      armL,
      elbowL,
      armR,
      elbowR,
      propPivot,
      legL,
      kneeL,
      ankleL,
      legR,
      kneeR,
      ankleR,
      mouthLocalY: (isChild ? 1.44 : 1.50) * scale,
      mouthLocalZ: 0.13 * scale,
      scale,
      prop: opts.prop,
      baseArmLX,
      baseArmLZ,
      baseElbowLX,
      baseArmRX,
      baseArmRZ,
      baseElbowRX,
      lanternPitch: 0,
      lanternPitchVel: 0,
      lanternRoll: 0,
      lanternRollVel: 0,
      prevDrivePitch: baseArmRX + baseElbowRX,
      prevDriveRoll: baseArmRZ,
      prevHandX: 0,
      prevHandZ: 0,
      lanternInit: false,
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
        headPitch: 0.04,
        gazeYaw: (i % 2 === 0 ? 1 : -1) * 0.14,
        gazePitch: 0.06,
        gazeHoldTimer: 1.5 + i * 0.42,
        breathTimer: 1.5 + i * 0.45,
        blinkTimer: 0.8 + i * 0.73,
        role: sp.role,
      });
    }
  }

  // -------------------------------------------------------------------------
  // 4B. 4 Festive Victorian Carolers at (3.95, groundY, 5.55) — clear of Hero Tree boughs
  // -------------------------------------------------------------------------

  private buildFourCarolers(): void {
    const cx = 3.95;
    const cz = 5.55;
    const cy = this.world.groundSampler(cx, cz).height;
    this.carolerCenter.set(cx, cy, cz);

    const group = new THREE.Group();
    group.name = 'Interact_Carolers';
    this.group.add(group);

    // Semicircle facing South-Southwest toward arriving guests (1.0, 9.4), >= 6.1m clear of Hero Tree
    const centerYaw = Math.atan2(1.0 - cx, 9.4 - cz);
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
        headYaw: 0,
        headPitch: -0.04,
        gazeYaw: 0,
        gazePitch: -0.04,
        gazeHoldTimer: 1.6 + i * 0.58,
        breathTimer: 0.6 + i * 0.65,
        blinkTimer: 1.1 + i * 0.85,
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
        headYaw: 0,
        headPitch: 0,
        gazeYaw: i === 0 ? 0.22 : -0.22,
        gazePitch: 0,
        gazeHoldTimer: 1.8 + i * 0.75,
        breathTimer: 1.2 + i * 0.9,
        blinkTimer: 1.6 + i * 1.1,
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
          [6.1, 5.4],
          [4.3, 7.5],
          [1.6, 6.8],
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
        walkBlend: 1,
        pauseTimer: 0,
        pauseCooldown: 2.5 + (i % 4) * 1.6,
        pauseActivity: 'browse',
        pauseLookX: 0,
        pauseLookZ: 0,
        avoidOffset: 0,
        currentYaw: yaw,
        headYaw: 0,
        headPitch: 0,
        gazeYaw: 0,
        gazePitch: 0,
        gazeHoldTimer: 1.4 + (i % 5) * 0.55,
        prevX: wx,
        prevZ: wz,
        worldX: wx,
        worldY: wy,
        worldZ: wz,
        breathTimer: 1.0 + (i % 5) * 0.65,
        blinkTimer: 0.6 + (i * 0.61) % 3.8,
        sipTimer: 0,
        sipCooldown: 4.0 + (i % 4) * 2.8,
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
  // Per-Actor Animation Helpers & Updates (Zero Allocations)
  // -------------------------------------------------------------------------

  private updateBlink(eyelidPivot: THREE.Group, dt: number, timer: number): number {
    const next = timer - dt;
    if (next > 0) {
      if (eyelidPivot.visible) eyelidPivot.visible = false;
      return next;
    }
    const blinkDur = 0.135;
    if (next > -blinkDur) {
      eyelidPivot.visible = true;
      const p = -next / blinkDur; // 0 -> 1
      const shut = Math.sin(p * Math.PI);
      eyelidPivot.scale.set(1, 0.2 + shut * 0.85, 1);
      return next;
    }
    eyelidPivot.visible = false;
    return 2.4 + this.rng() * 3.4;
  }

  private organicBreath(elapsed: number, phase: number): number {
    return Math.sin(elapsed * 1.65 + phase) * 0.7 + Math.sin(elapsed * 0.71 + phase * 1.9) * 0.3;
  }

  private organicSway(elapsed: number, phase: number): number {
    return Math.sin(elapsed * 0.88 + phase) * 0.65 + Math.sin(elapsed * 0.39 + phase * 2.3) * 0.35;
  }

  private updateScarfFlutter(
    scarfTailPivot: THREE.Group,
    elapsed: number,
    phase: number,
    windStrength: number,
    walkFactor: number,
  ): void {
    const amp = 0.055 + windStrength * 0.18 + walkFactor * 0.08;
    const waveA = Math.sin(elapsed * (3.2 + windStrength * 2.1) + phase) * 0.72 +
      Math.sin(elapsed * (1.45 + windStrength * 0.9) + phase * 1.7) * 0.28;
    const waveB = Math.cos(elapsed * (2.5 + windStrength * 1.7) + phase) * 0.70 +
      Math.cos(elapsed * (1.12 + windStrength * 0.8) + phase * 2.1) * 0.30;
    scarfTailPivot.rotation.z = -0.06 + waveA * amp;
    scarfTailPivot.rotation.x = -0.05 - walkFactor * 0.05 + waveB * amp * 0.25;
  }

  private updateHeldLanternSpring(
    rig: PersonRig,
    dt: number,
    elapsed: number,
    phase: number,
    windStrength: number,
    surgeFwd: number,
    surgeLat: number,
  ): void {
    if (!rig.propPivot) return;

    const handPitch = rig.torsoPivot.rotation.x + rig.armR.rotation.x + rig.elbowR.rotation.x;
    const handRoll = rig.torsoPivot.rotation.z + rig.armR.rotation.z;

    if (!rig.lanternInit || dt <= 1e-5) {
      rig.prevDrivePitch = handPitch;
      rig.prevDriveRoll = handRoll;
      rig.lanternPitch = 0;
      rig.lanternPitchVel = 0;
      rig.lanternRoll = 0;
      rig.lanternRollVel = 0;
      rig.lanternInit = true;
      rig.propPivot.rotation.x = -handPitch;
      rig.propPivot.rotation.z = -handRoll;
      return;
    }

    // Angular rate of hand/arm pivot injects authentic inertial lag into the hanging lantern
    const dHandPitch = THREE.MathUtils.clamp((handPitch - rig.prevDrivePitch) / dt, -8.0, 8.0);
    const dHandRoll = THREE.MathUtils.clamp((handRoll - rig.prevDriveRoll) / dt, -8.0, 8.0);
    rig.prevDrivePitch = handPitch;
    rig.prevDriveRoll = handRoll;

    const isPole = rig.prop === 'pole-lantern';
    const omega = isPole ? 7.6 : 6.2;
    const zeta = isPole ? 0.40 : 0.28;
    const omegaSq = omega * omega;
    const twoZetaOmega = 2.0 * zeta * omega;

    // Gentle multi-harmonic winter breeze torque so stationary lanterns sway softly in alpine air
    const breezeP =
      (Math.sin(elapsed * 2.05 + phase) * 0.68 + Math.sin(elapsed * 0.89 + phase * 1.7) * 0.32) *
      (0.025 + windStrength * 0.075);
    const breezeR =
      (Math.cos(elapsed * 1.72 + phase * 1.3) * 0.68 + Math.cos(elapsed * 0.74 + phase) * 0.32) *
      (0.022 + windStrength * 0.068);

    const driveScale = isPole ? 0.28 : 1.0;
    const extPitch = (-dHandPitch * 1.55 + surgeFwd * 4.2 + breezeP * omegaSq) * driveScale;
    const extRoll = (-dHandRoll * 1.35 + surgeLat * 3.8 + breezeR * omegaSq) * driveScale;

    // Sub-stepped semi-implicit Euler guarantees unconditional stability even on throttled frames
    const steps = dt > 0.032 ? Math.min(4, Math.ceil(dt / 0.025)) : 1;
    const h = dt / steps;
    for (let s = 0; s < steps; s++) {
      const accP = -omegaSq * rig.lanternPitch - twoZetaOmega * rig.lanternPitchVel + extPitch;
      rig.lanternPitchVel += accP * h;
      rig.lanternPitch += rig.lanternPitchVel * h;

      const accR = -omegaSq * rig.lanternRoll - twoZetaOmega * rig.lanternRollVel + extRoll;
      rig.lanternRollVel += accR * h;
      rig.lanternRoll += rig.lanternRollVel * h;
    }

    const maxSwing = isPole ? 0.14 : 0.46;
    rig.lanternPitch = THREE.MathUtils.clamp(rig.lanternPitch, -maxSwing, maxSwing);
    rig.lanternRoll = THREE.MathUtils.clamp(rig.lanternRoll, -maxSwing, maxSwing);

    rig.propPivot.rotation.x = -handPitch + rig.lanternPitch;
    rig.propPivot.rotation.z = -handRoll + rig.lanternRoll;
  }

  private updateSanta(dt: number, elapsed: number, playerPosition: THREE.Vector3): void {
    const s = this.santa;
    if (s.laughTimer > 0) {
      s.laughTimer = Math.max(0, s.laughTimer - dt);
    }

    const dx = playerPosition.x - s.position.x;
    const dz = playerPosition.z - s.position.z;
    const distSq = dx * dx + dz * dz;

    const laughing = s.laughTimer > 0;
    const playerNear = distSq < 36; // 6m cheerful bell wave radius

    // Natural eye blink & multi-harmonic organic breathing/weight shift
    s.blinkTimer = this.updateBlink(s.eyelidPivot, dt, s.blinkTimer);
    const breath = this.organicBreath(elapsed, 0.35);
    const sway = this.organicSway(elapsed, 0.85);

    // Rhythmic 3-beat "Ho! — Ho! — Ho!" belly laugh shaping
    let beat = 0;
    let laughT = 0;
    let laughEnv = 0;
    if (laughing) {
      laughT = 1 - s.laughTimer / 3.2;
      laughEnv = Math.min(1, laughT / 0.08) * Math.min(1, (1 - laughT) / 0.14);
      beat = Math.pow(Math.abs(Math.sin(laughT * Math.PI * 3.0)), 1.6) * laughEnv;
    }

    // Grounded pelvis weight shift & rhythmic belly-laugh knee bounce (boots stay glued on root!)
    s.pelvisPivot.position.x = sway * 0.015 * (1 - laughEnv * 0.5);
    s.pelvisPivot.position.y = -0.024 * beat;
    s.torsoPivot.position.y = 0.78 + breath * 0.008 + 0.030 * beat;
    s.torsoPivot.scale.set(1 + 0.032 * beat, 1 + 0.014 * beat, 1 + 0.042 * beat);
    s.torsoPivot.rotation.z =
      sway * 0.020 * (1 - laughEnv * 0.4) + (laughing ? Math.sin(laughT * Math.PI * 3.0) * 0.048 * laughEnv : 0);
    s.torsoPivot.rotation.x = laughing
      ? -0.095 * beat + breath * 0.010
      : breath * 0.014;
    s.torsoPivot.rotation.y = sway * 0.024;

    // Human Gaze Hold + Crisp Saccade State Machine (zero windshield-wiper head shaking!)
    let targetHeadYaw = s.gazeYaw;
    let targetHeadPitch = s.gazePitch;
    if (distSq < 100 && distSq > 0.01) {
      // Lock warm deliberate eye contact onto the player within 10m
      const worldToPlayer = Math.atan2(dx, dz);
      const relYaw = wrapAnglePi(worldToPlayer - s.baseYaw);
      targetHeadYaw = THREE.MathUtils.clamp(relYaw, -0.68, 0.68);
      const dy = playerPosition.y + 1.55 - (s.position.y + 1.66);
      targetHeadPitch = THREE.MathUtils.clamp(-Math.atan2(dy, Math.sqrt(distSq)), -0.22, 0.22);
    } else {
      s.gazeHoldTimer -= dt;
      if (s.gazeHoldTimer <= 0) {
        s.gazeHoldTimer = 1.8 + this.rng() * 2.4; // 1.8–4.2s steady glance hold
        const pick = this.rng();
        if (pick < 0.24) {
          // Admire the 14m Hero Christmas Tree star
          const relTree = wrapAnglePi(Math.atan2(-s.position.x, -s.position.z) - s.baseYaw);
          s.gazeYaw = THREE.MathUtils.clamp(relTree, -0.66, 0.66);
          s.gazePitch = -0.20;
        } else if (pick < 0.46) {
          // Warm glance toward Victorian Carolers
          const relCar = wrapAnglePi(Math.atan2(2.9 - s.position.x, 4.4 - s.position.z) - s.baseYaw);
          s.gazeYaw = THREE.MathUtils.clamp(relCar, -0.66, 0.66);
          s.gazePitch = -0.02;
        } else if (pick < 0.64) {
          // Fond glance down at his overflowing burlap gift sack
          s.gazeYaw = 0.40;
          s.gazePitch = 0.16;
        } else if (pick < 0.80) {
          // Glance toward arriving guests at South Entrance
          s.gazeYaw = (this.rng() - 0.5) * 0.34;
          s.gazePitch = 0.01;
        } else {
          // Glance warmly toward his ornate gift sleigh
          s.gazeYaw = -0.44;
          s.gazePitch = 0.04;
        }
      }
      targetHeadYaw = s.gazeYaw;
      targetHeadPitch = s.gazePitch;
    }

    const saccadeAlpha = 1 - Math.exp(-8.5 * dt);
    s.headYaw += (targetHeadYaw - s.headYaw) * saccadeAlpha;
    s.headPitch += (targetHeadPitch - s.headPitch) * saccadeAlpha;
    s.headPivot.rotation.y = s.headYaw;
    s.headPivot.rotation.x = s.headPitch - 0.14 * beat + breath * 0.014;

    // 2-segment articulated arms: 3-beat belly pat -> welcome open gesture + shoulder->elbow->wrist bell follow-through!
    const armAlpha = 1 - Math.exp(-9.0 * dt);
    let tArmRX: number;
    let tArmRY: number;
    let tArmRZ: number;
    let tElbowRX: number;
    let tBellX: number;
    let tBellZ: number;
    let tArmLX: number;
    let tArmLY: number;
    let tArmLZ: number;
    let tElbowLX: number;

    if (laughing) {
      // Crisp double-ring accents synced to the 3 "Ho! — Ho! — Ho!" beats with 0.45 rad wrist lag
      const ringPhase = laughT * Math.PI * 18.0;
      const ringAccent = (0.35 + 0.65 * beat) * laughEnv;
      const ringShoulder = Math.sin(ringPhase);
      const ringElbow = Math.sin(ringPhase - 0.25);
      const ringWrist = Math.sin(ringPhase - 0.70); // lags elbow by 0.45 rad!

      tArmRX = -0.82 + ringShoulder * 0.14 * ringAccent;
      tArmRY = 0.12;
      tArmRZ = -0.28 + Math.cos(ringPhase) * 0.10 * ringAccent;
      tElbowRX = -1.12 - ringElbow * 0.24 * ringAccent;
      tBellX = -ringWrist * 0.46 * ringAccent;
      tBellZ = Math.cos(ringPhase - 0.45) * 0.34 * ringAccent;

      // Beats 1–2: left hand happily pats round belly; Beat 3: sweeps outward in warm welcome!
      const welcomeBlend = THREE.MathUtils.smoothstep(laughT, 0.58, 0.78);
      const patArmX = -0.22 - 0.08 * beat;
      const patArmY = -0.50;
      const patArmZ = 0.22 + 0.04 * beat;
      const patElbowX = -1.18 - 0.20 * beat;

      const openArmX = -0.56 - 0.10 * beat;
      const openArmY = 0.40;
      const openArmZ = 0.36 + 0.08 * beat;
      const openElbowX = -0.66 - 0.14 * beat;

      tArmLX = patArmX + (openArmX - patArmX) * welcomeBlend;
      tArmLY = patArmY + (openArmY - patArmY) * welcomeBlend;
      tArmLZ = patArmZ + (openArmZ - patArmZ) * welcomeBlend;
      tElbowLX = patElbowX + (openElbowX - patElbowX) * welcomeBlend;
    } else if (playerNear) {
      // Friendly rhythmic double-chime bell greeting with shoulder -> elbow -> wrist follow-through
      const chimeCycle = (elapsed * 0.55) % 1.0;
      const chimeGate = Math.pow(Math.max(0, Math.sin(chimeCycle * Math.PI)), 1.4);
      const rPhase = elapsed * 9.2;
      const rShoulder = Math.sin(rPhase);
      const rElbow = Math.sin(rPhase - 0.25);
      const rWrist = Math.sin(rPhase - 0.70); // 0.45 rad wrist lag behind elbow!

      tArmRX = -0.62 + rShoulder * 0.09 * chimeGate;
      tArmRY = 0.08;
      tArmRZ = -0.22 + Math.cos(rPhase) * 0.08 * chimeGate;
      tElbowRX = -1.04 - rElbow * 0.16 * chimeGate;
      tBellX = -rWrist * 0.30 * chimeGate;
      tBellZ = Math.cos(rPhase - 0.45) * 0.22 * chimeGate;

      // Left hand rests warmly near belt/belly, subtly opening toward guest
      tArmLX = -0.22 + breath * 0.035;
      tArmLY = -0.18 + sway * 0.08;
      tArmLZ = 0.22 + breath * 0.025;
      tElbowLX = -0.78 + breath * 0.045;
    } else {
      tArmRX = -0.22 + breath * 0.04;
      tArmRY = 0.04;
      tArmRZ = -0.14 + sway * 0.025;
      tElbowRX = -0.78 + breath * 0.05;
      tBellX = this.organicBreath(elapsed - 0.28, 0.35) * 0.08;
      tBellZ = sway * 0.04;

      // Idle: left hand rests naturally tucked near Santa's broad leather belt & belly
      tArmLX = -0.14 + breath * 0.028;
      tArmLY = -0.44;
      tArmLZ = 0.19;
      tElbowLX = -0.94 + breath * 0.035;
    }

    s.armR.rotation.x += (tArmRX - s.armR.rotation.x) * armAlpha;
    s.armR.rotation.y += (tArmRY - s.armR.rotation.y) * armAlpha;
    s.armR.rotation.z += (tArmRZ - s.armR.rotation.z) * armAlpha;
    s.elbowR.rotation.x += (tElbowRX - s.elbowR.rotation.x) * armAlpha;
    s.bellPivot.rotation.x += (tBellX - s.bellPivot.rotation.x) * (1 - Math.exp(-16.0 * dt));
    s.bellPivot.rotation.z += (tBellZ - s.bellPivot.rotation.z) * (1 - Math.exp(-16.0 * dt));

    s.armL.rotation.x += (tArmLX - s.armL.rotation.x) * armAlpha;
    s.armL.rotation.y += (tArmLY - s.armL.rotation.y) * armAlpha;
    s.armL.rotation.z += (tArmLZ - s.armL.rotation.z) * armAlpha;
    s.elbowL.rotation.x += (tElbowLX - s.elbowL.rotation.x) * armAlpha;

    // Clear-face frosty breath wisps spawned further forward & softer so Santa's face & spectacles stay crisp!
    if (distSq < 324) {
      s.breathTimer -= dt;
      if (s.breathTimer <= 0) {
        s.breathTimer = laughing ? 0.72 : 2.7 + this.rng() * 1.4;
        const lookWorldYaw = s.baseYaw + s.headYaw;
        const fx = Math.sin(lookWorldYaw);
        const fz = Math.cos(lookWorldYaw);
        this.spawnBreathWisp(
          s.position.x + fx * 0.29,
          s.position.y + 1.56,
          s.position.z + fz * 0.29,
          fx * 0.30,
          fz * 0.30,
          laughing ? 0.21 : 0.15,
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
    windStrength: number,
  ): void {
    const trainSignaling =
      trainEvent.state === 'decelerating' || trainEvent.state === 'stopped';
    const armAlpha = 1 - Math.exp(-7.5 * dt);
    const saccadeAlpha = 1 - Math.exp(-8.5 * dt);
    const locoX = trainEvent.locoPosition.x;
    const locoZ = trainEvent.locoPosition.z;

    for (let i = 0; i < this.shopkeepers.length; i++) {
      const sk = this.shopkeepers[i];
      const rig = sk.rig;
      const dx = playerPosition.x - sk.position.x;
      const dz = playerPosition.z - sk.position.z;
      const distSq = dx * dx + dz * dz;
      const playerNear = distSq < 42.25; // 6.5m warm customer greeting

      sk.blinkTimer = this.updateBlink(rig.eyelidPivot, dt, sk.blinkTimer);
      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, sk.phase, windStrength, 0);

      const breath = this.organicBreath(elapsed, sk.phase);
      const sway = this.organicSway(elapsed, sk.phase);

      // Gentle multi-harmonic breathing & attentive waist lean behind counter (boots planted on root!)
      rig.pelvisPivot.position.x = sway * 0.011;
      rig.torsoPivot.position.y = 0.74 + breath * 0.007;
      rig.torsoPivot.rotation.z = sway * 0.022;
      const targetTorsoX = playerNear ? 0.05 : breath * 0.014;
      rig.torsoPivot.rotation.x += (targetTorsoX - rig.torsoPivot.rotation.x) * (1 - Math.exp(-5.0 * dt));
      rig.torsoPivot.rotation.y = sway * 0.036;

      // Human Gaze Hold + Crisp Saccade State Machine
      let targetHeadYaw = sk.gazeYaw;
      let targetHeadPitch = sk.gazePitch;
      if (sk.role === 'station' && trainSignaling) {
        const relTrain = wrapAnglePi(Math.atan2(locoX - sk.position.x, locoZ - sk.position.z) - sk.baseYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relTrain, -0.78, 0.78);
        targetHeadPitch = -0.04;
      } else if (playerNear && distSq > 0.01) {
        const rel = wrapAnglePi(Math.atan2(dx, dz) - sk.baseYaw);
        targetHeadYaw = THREE.MathUtils.clamp(rel, -0.75, 0.75);
        const dy = playerPosition.y + 1.55 - (sk.position.y + 1.54);
        targetHeadPitch = THREE.MathUtils.clamp(-Math.atan2(dy, Math.sqrt(distSq)), -0.20, 0.22);
      } else {
        sk.gazeHoldTimer -= dt;
        if (sk.gazeHoldTimer <= 0) {
          sk.gazeHoldTimer = 1.6 + this.rng() * 2.6;
          const pick = this.rng();
          if (pick < 0.36) {
            // Inspecting wares / craft on stall counter
            sk.gazeYaw = (this.rng() - 0.5) * 0.44;
            sk.gazePitch = 0.16 + this.rng() * 0.08;
          } else if (pick < 0.62) {
            // Admiring the glowing Hero Christmas Tree
            const relTree = wrapAnglePi(Math.atan2(-sk.position.x, -sk.position.z) - sk.baseYaw);
            sk.gazeYaw = THREE.MathUtils.clamp(relTree, -0.64, 0.64);
            sk.gazePitch = -0.14;
          } else {
            // Watching strolling market visitors along the promenade
            sk.gazeYaw = (this.rng() - 0.5) * 0.96;
            sk.gazePitch = 0.01;
          }
        }
        targetHeadYaw = sk.gazeYaw;
        targetHeadPitch = sk.gazePitch;
      }

      sk.headYaw += (targetHeadYaw - sk.headYaw) * saccadeAlpha;
      sk.headPitch += (targetHeadPitch - sk.headPitch) * saccadeAlpha;
      rig.headPivot.rotation.y = sk.headYaw;
      rig.headPivot.rotation.x = sk.headPitch + breath * 0.014;

      // Left arm performs warm natural bent-elbow wave with forearm follow-through lag when customer approaches
      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;
      if (playerNear) {
        const wave = Math.sin(elapsed * 6.8 + sk.phase);
        const waveLag = Math.sin(elapsed * 6.8 + sk.phase - 0.52);
        tArmLX = -0.92 + wave * 0.12;
        tArmLZ = 0.44 + Math.cos(elapsed * 6.8 + sk.phase) * 0.15;
        tElbowLX = -1.04 + waveLag * 0.24;
      } else {
        tArmLX = rig.baseArmLX - 0.08 + breath * 0.055;
        tArmLZ = rig.baseArmLZ + sway * 0.035;
        tElbowLX = rig.baseElbowLX - 0.24 + this.organicBreath(elapsed - 0.24, sk.phase) * 0.065;
      }
      rig.armL.rotation.x += (tArmLX - rig.armL.rotation.x) * armAlpha;
      rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * armAlpha;
      rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * armAlpha;

      // Right arm performs authentic bent-elbow artisan craft gesture with natural elbow follow-through!
      let tArmRX = rig.baseArmRX;
      let tArmRZ = rig.baseArmRZ;
      let tElbowRX = rig.baseElbowRX;

      if (sk.role === 'gluhwein') {
        // Circular wooden/brass cauldron stirring with phase-lagged elbow follow-through
        tArmRX = rig.baseArmRX + Math.sin(elapsed * 2.55) * 0.14;
        tArmRZ = rig.baseArmRZ + Math.cos(elapsed * 2.55) * 0.14;
        tElbowRX = rig.baseElbowRX + Math.cos(elapsed * 2.55 - 0.42) * 0.14;
      } else if (sk.role === 'station' && trainSignaling) {
        // Hold railway brass signal lantern high & swing smoothly as Winterbahn enters station!
        const sigWave = Math.sin(elapsed * 4.2);
        tArmRX = -0.78 + sigWave * 0.10;
        tArmRZ = -0.22 + Math.cos(elapsed * 4.2) * 0.14;
        tElbowRX = -0.94 + Math.sin(elapsed * 4.2 - 0.45) * 0.12;
      } else if (sk.role === 'ornaments' || sk.role === 'toys') {
        // Proudly presenting & admiring handcrafted bauble / Erzgebirge nutcracker
        tArmRX = rig.baseArmRX - 0.08 + breath * 0.06;
        tArmRZ = rig.baseArmRZ + sway * 0.05;
        tElbowRX = rig.baseElbowRX - 0.08 + this.organicBreath(elapsed - 0.25, sk.phase) * 0.08;
      } else {
        tArmRX = rig.baseArmRX + breath * 0.06;
        tArmRZ = rig.baseArmRZ + sway * 0.045;
        tElbowRX = rig.baseElbowRX + this.organicBreath(elapsed - 0.25, sk.phase) * 0.065;
      }
      rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * armAlpha;
      rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * armAlpha;
      rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * armAlpha;

      this.updateHeldLanternSpring(rig, dt, elapsed, sk.phase, windStrength, 0, 0);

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

  private updateCarolers(
    dt: number,
    elapsed: number,
    playerPosition: THREE.Vector3,
    windStrength: number,
  ): void {
    if (this.carolerApplauseTimer > 0) {
      this.carolerApplauseTimer = Math.max(0, this.carolerApplauseTimer - dt);
    }

    const applauding = this.carolerApplauseTimer > 0;
    const applauseEnv = applauding
      ? Math.sin((1.0 - this.carolerApplauseTimer / 3.2) * Math.PI)
      : 0;

    // 3/4 waltz musical phrase (~126 beats/min) with multi-harmonic phrase swell
    const waltzSway = Math.sin(elapsed * 2.15) * 0.78 + Math.sin(elapsed * 1.075) * 0.22;
    const waltzLift = Math.abs(Math.sin(elapsed * 2.15)) * 0.013;
    const armAlpha = 1 - Math.exp(-8.5 * dt);
    const saccadeAlpha = 1 - Math.exp(-8.5 * dt);

    const cdx = playerPosition.x - this.carolerCenter.x;
    const cdz = playerPosition.z - this.carolerCenter.z;
    const distCenterSq = cdx * cdx + cdz * cdz;
    const nearCarolers = distCenterSq < 256; // 16m for frosty singing breath wisps
    const playerClose = distCenterSq < 100; // 10m warm audience eye contact

    for (let i = 0; i < this.carolers.length; i++) {
      const c = this.carolers[i];
      const rig = c.rig;

      c.blinkTimer = this.updateBlink(rig.eyelidPivot, dt, c.blinkTimer);
      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, c.phase, windStrength, 0);

      const breath = this.organicBreath(elapsed, c.phase);

      // Center-of-Mass Pelvic Counterbalance on bows (hips pull back -0.055m & dip -0.018m; boots stay planted on root!)
      rig.pelvisPivot.position.z = -0.055 * applauseEnv;
      rig.pelvisPivot.position.y = -0.018 * applauseEnv;
      rig.pelvisPivot.position.x = waltzSway * 0.014 * (1 - applauseEnv);

      // Human Gaze Hold + Crisp Saccade State Machine (songbook -> audience/player -> fellow singer -> Hero Tree)
      let targetHeadYaw = c.gazeYaw;
      let targetHeadPitch = c.gazePitch;
      if (applauding) {
        if (playerClose) {
          const relP = wrapAnglePi(Math.atan2(playerPosition.x - c.position.x, playerPosition.z - c.position.z) - c.baseYaw);
          targetHeadYaw = THREE.MathUtils.clamp(relP, -0.58, 0.58);
        } else {
          targetHeadYaw = 0;
        }
        targetHeadPitch = 0.14 * applauseEnv;
      } else {
        c.gazeHoldTimer -= dt;
        if (c.gazeHoldTimer <= 0) {
          c.gazeHoldTimer = 1.6 + this.rng() * 2.4;
          const pick = this.rng();
          if (!c.isLanternHolder && pick < 0.34) {
            // Glance down at open leather carol hymnal
            c.gazeYaw = (this.rng() - 0.5) * 0.12;
            c.gazePitch = 0.20;
          } else if (pick < 0.66 && playerClose) {
            // Warm singing gaze out toward player
            const relP = wrapAnglePi(Math.atan2(playerPosition.x - c.position.x, playerPosition.z - c.position.z) - c.baseYaw);
            c.gazeYaw = THREE.MathUtils.clamp(relP, -0.62, 0.62);
            c.gazePitch = -0.04;
          } else if (pick < 0.84) {
            // Musical cue glance toward neighboring singer in the semicircle
            const sideDir = i === 0 ? 1 : i === this.carolers.length - 1 ? -1 : this.rng() < 0.5 ? -1 : 1;
            c.gazeYaw = sideDir * 0.42;
            c.gazePitch = -0.02;
          } else {
            // Lift chin slightly toward glowing Hero Christmas Tree star while holding high note
            c.gazeYaw = (this.rng() - 0.5) * 0.26;
            c.gazePitch = -0.18;
          }
        }
        targetHeadYaw = c.gazeYaw;
        targetHeadPitch = c.gazePitch;
      }

      c.headYaw += (targetHeadYaw - c.headYaw) * saccadeAlpha;
      c.headPitch += (targetHeadPitch - c.headPitch) * saccadeAlpha;
      rig.headPivot.rotation.y = c.headYaw;
      rig.headPivot.rotation.x = c.headPitch + breath * 0.016;

      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;
      let tArmRX: number;
      let tArmRZ: number;
      let tElbowRX: number;

      if (applauding) {
        // Warm coordinated waist-hinged Victorian bow & cheerful bent-elbow wave with forearm lag!
        rig.torsoPivot.rotation.x = 0.32 * applauseEnv;
        rig.torsoPivot.rotation.z = waltzSway * 0.032;
        rig.torsoPivot.rotation.y = Math.sin(elapsed * 2.1 + c.phase) * 0.05 * applauseEnv;
        rig.torsoPivot.position.y = 0.74 + 0.008 * applauseEnv;

        const wave = Math.sin(elapsed * 8.2 + c.phase);
        const waveLag = Math.sin(elapsed * 8.2 + c.phase - 0.52);
        tArmLX = -0.92 * applauseEnv + wave * 0.14 * applauseEnv;
        tArmLZ = 0.44 * applauseEnv + Math.cos(elapsed * 8.2 + c.phase) * 0.16 * applauseEnv;
        tElbowLX = rig.baseElbowLX * (1 - applauseEnv) + (-1.04 + waveLag * 0.24) * applauseEnv;
        if (!c.isLanternHolder) {
          tArmRX = rig.baseArmRX * (1 - applauseEnv * 0.4);
          tArmRZ = rig.baseArmRZ;
          tElbowRX = rig.baseElbowRX * (1 - applauseEnv * 0.35);
        } else {
          tArmRX = rig.baseArmRX;
          tArmRZ = rig.baseArmRZ;
          tElbowRX = rig.baseElbowRX;
        }
      } else {
        rig.torsoPivot.rotation.x = breath * 0.024;
        rig.torsoPivot.rotation.z = waltzSway * 0.058;
        rig.torsoPivot.rotation.y = this.organicSway(elapsed, c.phase) * 0.042;
        rig.torsoPivot.position.y = 0.74 + waltzLift + breath * 0.005;

        if (c.isLanternHolder) {
          // Expressive conductor-style 3/4 waltz rhythm with forearm follow-through while holding pole lantern steady
          tArmLX = -0.28 + waltzSway * 0.14;
          tArmLZ = 0.18 + Math.cos(elapsed * 2.15) * 0.10;
          tElbowLX = -0.92 + Math.sin(elapsed * 2.15 - 0.48) * 0.18;
          tArmRX = rig.baseArmRX + waltzSway * 0.045;
          tArmRZ = rig.baseArmRZ;
          tElbowRX = rig.baseElbowRX + Math.sin(elapsed * 2.15 - 0.42) * 0.04;
        } else {
          // Songbooks gently rising and breathing in 3/4 harmony with bent elbows
          const swell = Math.sin(elapsed * 2.15 + c.phase) * 0.7 + breath * 0.3;
          const swellLag = Math.sin(elapsed * 2.15 + c.phase - 0.40) * 0.7 + breath * 0.3;
          tArmLX = rig.baseArmLX + swell * 0.06;
          tArmLZ = rig.baseArmLZ;
          tElbowLX = rig.baseElbowLX + swellLag * 0.08;
          tArmRX = rig.baseArmRX + swell * 0.06;
          tArmRZ = rig.baseArmRZ;
          tElbowRX = rig.baseElbowRX + swellLag * 0.08;
        }
      }

      rig.armL.rotation.x += (tArmLX - rig.armL.rotation.x) * armAlpha;
      rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * armAlpha;
      rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * armAlpha;
      rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * armAlpha;
      rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * armAlpha;
      rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * armAlpha;

      this.updateHeldLanternSpring(rig, dt, elapsed, c.phase, windStrength, 0, waltzSway * 0.08);

      // Rhythmic frosty singing breath wisps floating into the pole lantern light!
      if (nearCarolers) {
        c.breathTimer -= dt;
        if (c.breathTimer <= 0) {
          c.breathTimer = 1.9 + this.rng() * 1.1;
          const lookYaw = c.baseYaw + c.headYaw;
          const fx = Math.sin(lookYaw);
          const fz = Math.cos(lookYaw);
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
    windStrength: number,
  ): void {
    const trainExciting =
      trainEvent.state === 'decelerating' || trainEvent.state === 'stopped';
    const armAlpha = 1 - Math.exp(-8.0 * dt);
    const saccadeAlpha = 1 - Math.exp(-8.5 * dt);
    const locoX = trainEvent.locoPosition.x;
    const locoZ = trainEvent.locoPosition.z;

    for (let i = 0; i < this.passengers.length; i++) {
      const p = this.passengers[i];
      const rig = p.rig;

      p.blinkTimer = this.updateBlink(rig.eyelidPivot, dt, p.blinkTimer);
      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, p.phase, windStrength, 0);

      const breath = this.organicBreath(elapsed, p.phase);
      const sway = this.organicSway(elapsed, p.phase);

      const targetYaw = trainExciting ? p.baseYaw : p.chatTargetYaw;
      rig.root.rotation.y = lerpAngle(rig.root.rotation.y, targetYaw, 1 - Math.exp(-3.5 * dt));

      const dx = playerPosition.x - p.position.x;
      const dz = playerPosition.z - p.position.z;
      const distSq = dx * dx + dz * dz;

      // Human Gaze Hold + Crisp Saccade State Machine
      let targetHeadYaw = p.gazeYaw;
      let targetHeadPitch = p.gazePitch;
      if (trainExciting) {
        // Excitedly track the Winterbahn steam locomotive arriving at Platform 1!
        const relLoco = wrapAnglePi(Math.atan2(locoX - p.position.x, locoZ - p.position.z) - rig.root.rotation.y);
        targetHeadYaw = THREE.MathUtils.clamp(relLoco, -0.78, 0.78);
        targetHeadPitch = -0.05;
      } else if (distSq < 36 && distSq > 0.01) {
        const relPlayer = wrapAnglePi(Math.atan2(dx, dz) - rig.root.rotation.y);
        targetHeadYaw = THREE.MathUtils.clamp(relPlayer, -0.70, 0.70);
        targetHeadPitch = 0;
      } else {
        p.gazeHoldTimer -= dt;
        if (p.gazeHoldTimer <= 0) {
          p.gazeHoldTimer = 1.8 + this.rng() * 2.4;
          const pick = this.rng();
          if (pick < 0.40) {
            // Glance down the tracks watching for the Winterbahn steam locomotive
            p.gazeYaw = i === 0 ? -0.32 : 0.32;
            p.gazePitch = -0.02;
          } else if (pick < 0.74) {
            // Warm conversational glance toward fellow platform passenger
            p.gazeYaw = i === 0 ? 0.36 : -0.36;
            p.gazePitch = 0.02;
          } else {
            // Admire the glowing Hero Christmas Tree & market stalls
            const relTree = wrapAnglePi(Math.atan2(-p.position.x, -p.position.z) - rig.root.rotation.y);
            p.gazeYaw = THREE.MathUtils.clamp(relTree, -0.68, 0.68);
            p.gazePitch = -0.10;
          }
        }
        targetHeadYaw = p.gazeYaw;
        targetHeadPitch = p.gazePitch;
      }

      p.headYaw += (targetHeadYaw - p.headYaw) * saccadeAlpha;
      p.headPitch += (targetHeadPitch - p.headPitch) * saccadeAlpha;
      rig.headPivot.rotation.y = p.headYaw;
      rig.headPivot.rotation.x = p.headPitch + breath * 0.014;

      rig.pelvisPivot.position.x = sway * 0.012;

      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;
      let tArmRX: number;
      let tArmRZ: number;
      let tElbowRX: number;

      if (trainExciting) {
        // Eager joyful bent-elbow waving with forearm follow-through lag as Winterbahn arrives!
        const wave = Math.sin(elapsed * 9.0 + p.phase);
        const waveLag = Math.sin(elapsed * 9.0 + p.phase - 0.52);
        rig.torsoPivot.position.y = 0.74 + Math.abs(Math.sin(elapsed * 4.8 + p.phase)) * 0.018;
        rig.torsoPivot.rotation.z = Math.sin(elapsed * 2.8 + p.phase) * 0.036;
        rig.torsoPivot.rotation.x = 0.03;
        tArmLX = -1.10 + wave * 0.16;
        tArmLZ = 0.52 + Math.cos(elapsed * 9.0 + p.phase) * 0.18;
        tElbowLX = -1.10 + waveLag * 0.24;
        tArmRX = rig.baseArmRX + breath * 0.045;
        tArmRZ = rig.baseArmRZ;
        tElbowRX = rig.baseElbowRX + breath * 0.045;
      } else {
        // Warm cozy waiting & chatting (2-handed gift cradling preserved for gift carrier!)
        rig.torsoPivot.position.y = 0.74 + breath * 0.007;
        rig.torsoPivot.rotation.z = sway * 0.022;
        rig.torsoPivot.rotation.x = breath * 0.012;
        if (rig.prop === 'gift') {
          tArmLX = rig.baseArmLX + breath * 0.03;
          tArmLZ = rig.baseArmLZ;
          tElbowLX = rig.baseElbowLX - breath * 0.03;
          tArmRX = rig.baseArmRX + breath * 0.03;
          tArmRZ = rig.baseArmRZ;
          tElbowRX = rig.baseElbowRX - breath * 0.03;
        } else {
          tArmLX = rig.baseArmLX - 0.18 + breath * 0.06;
          tArmLZ = rig.baseArmLZ + 0.08 + sway * 0.03;
          tElbowLX = -0.68 + this.organicBreath(elapsed - 0.25, p.phase) * 0.09;
          tArmRX = rig.baseArmRX + breath * 0.05;
          tArmRZ = rig.baseArmRZ;
          tElbowRX = rig.baseElbowRX + this.organicBreath(elapsed - 0.25, p.phase) * 0.05;
        }
      }

      rig.armL.rotation.x += (tArmLX - rig.armL.rotation.x) * armAlpha;
      rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * armAlpha;
      rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * armAlpha;
      rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * armAlpha;
      rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * armAlpha;
      rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * armAlpha;

      this.updateHeldLanternSpring(rig, dt, elapsed, p.phase, windStrength, 0, 0);

      // Occasional frosty breath wisps when player is near Winterbahn Station
      if (distSq < 225) {
        p.breathTimer -= dt;
        if (p.breathTimer <= 0) {
          p.breathTimer = 2.6 + this.rng() * 1.6;
          const yaw = rig.root.rotation.y + p.headYaw;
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
    dt: number,
    elapsed: number,
    playerPosition: THREE.Vector3,
    trainEvent: TrainFrameEvent,
    windStrength: number,
  ): void {
    const rig = this.engineerRig;
    const speed = trainEvent.speed;
    const armAlpha = 1 - Math.exp(-8.5 * dt);
    const saccadeAlpha = 1 - Math.exp(-8.5 * dt);

    this.engineerBlinkTimer = this.updateBlink(rig.eyelidPivot, dt, this.engineerBlinkTimer);
    this.updateScarfFlutter(rig.scarfTailPivot, elapsed, 0.7, windStrength + Math.min(1.2, speed * 0.25), 0);

    const breath = this.organicBreath(elapsed, 0.7);
    const sway = this.organicSway(elapsed, 1.1);

    // Subtle mechanical chug bob synced with steam locomotive wheel motion
    const chugBob = Math.sin(trainEvent.wheelPhase * 2.0) * Math.min(0.022, speed * 0.006);
    rig.root.position.y = this.engineerBaseY + chugBob;
    rig.torsoPivot.position.y = 0.74 + breath * 0.005;
    rig.torsoPivot.rotation.z = sway * 0.028;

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

    // Deliberate Gaze Hold + Saccade for Engineer
    let targetYaw = this.engineerGazeYaw;
    let targetPitch = this.engineerGazePitch;
    if (waving) {
      targetYaw = 0.50;
      targetPitch = 0.04;
    } else {
      this.engineerGazeHoldTimer -= dt;
      if (this.engineerGazeHoldTimer <= 0) {
        this.engineerGazeHoldTimer = 1.8 + this.rng() * 2.4;
        const pick = this.rng();
        if (pick < 0.45) {
          this.engineerGazeYaw = 0.05; // eyes ahead down Winterbahn rails
          this.engineerGazePitch = -0.02;
        } else if (pick < 0.75) {
          this.engineerGazeYaw = -0.24; // checking brass boiler pressure gauges
          this.engineerGazePitch = 0.16;
        } else {
          this.engineerGazeYaw = 0.38; // glancing out cab window across plaza
          this.engineerGazePitch = 0.02;
        }
      }
      targetYaw = this.engineerGazeYaw;
      targetPitch = this.engineerGazePitch;
    }
    this.engineerHeadYaw += (targetYaw - this.engineerHeadYaw) * saccadeAlpha;
    this.engineerHeadPitch += (targetPitch - this.engineerHeadPitch) * saccadeAlpha;
    rig.headPivot.rotation.y = this.engineerHeadYaw;
    rig.headPivot.rotation.x = this.engineerHeadPitch + breath * 0.012;

    let tArmLX: number;
    let tArmLZ: number;
    let tElbowLX: number;
    let tArmRX: number;
    let tArmRZ: number;
    let tElbowRX: number;

    if (waving) {
      // Lean cheerily toward open plaza-side cab window (+X) and wave bent left arm with elbow lag!
      const wave = Math.sin(elapsed * 8.4);
      const waveLag = Math.sin(elapsed * 8.4 - 0.52);
      tArmLX = -1.04 + wave * 0.16;
      tArmLZ = 0.60 + Math.cos(elapsed * 8.4) * 0.18;
      tElbowLX = -1.02 + waveLag * 0.24;
      // Right hand rests naturally on brass throttle lever with bent elbow
      tArmRX = -0.35 + breath * 0.04;
      tArmRZ = 0.06;
      tElbowRX = -0.82;
    } else {
      tArmLX = -0.25 + breath * 0.045;
      tArmLZ = 0.14;
      tElbowLX = -0.58 + this.organicBreath(elapsed - 0.24, 0.7) * 0.06;
      tArmRX = -0.38 + Math.sin(trainEvent.wheelPhase) * 0.04;
      tArmRZ = 0.05;
      tElbowRX = -0.85;
    }

    rig.armL.rotation.x += (tArmLX - rig.armL.rotation.x) * armAlpha;
    rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * armAlpha;
    rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * armAlpha;
    rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * armAlpha;
    rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * armAlpha;
    rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * armAlpha;
  }

  private updateStrollingVisitors(
    dt: number,
    elapsed: number,
    playerPosition: THREE.Vector3,
    trainEvent: TrainFrameEvent,
    windStrength: number,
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

      // Measure actual ground displacement (clamped <= 0.35m) so planted boots NEVER ice-skate!
      const moveDx = wx - v.prevX;
      const moveDz = wz - v.prevZ;
      const rawDist = Math.hypot(moveDx, moveDz);
      const dDist = Math.min(0.35, rawDist);
      v.prevX = wx;
      v.prevZ = wz;

      v.worldX = wx;
      v.worldY = wy;
      v.worldZ = wz;

      // Align body yaw smoothly with actual travel vector while strolling, or POI while paused
      let desiredYaw: number;
      if (isPaused) {
        desiredYaw = Math.atan2(v.pauseLookX - wx, v.pauseLookZ - wz);
      } else if (rawDist > 0.0025) {
        const invD = 1 / rawDist;
        const steerX = tx * 0.45 + moveDx * invD * 0.55;
        const steerZ = tz * 0.45 + moveDz * invD * 0.55;
        desiredYaw = Math.atan2(steerX, steerZ);
      } else {
        desiredYaw = Math.atan2(tx, tz);
      }
      v.currentYaw = lerpAngle(v.currentYaw, desiredYaw, 1 - Math.exp(-5.8 * stepDt));

      const rig = v.rig;
      rig.root.position.set(wx, wy, wz);
      rig.root.rotation.y = v.currentYaw;

      // Measure horizontal acceleration in character frame for real lantern pendulum inertia
      let lanternSurgeFwd = 0;
      let lanternSurgeLat = 0;
      if (rig.propPivot && stepDt > 1e-4) {
        const velX = moveDx / stepDt;
        const velZ = moveDz / stepDt;
        if (rig.lanternInit) {
          const accX = THREE.MathUtils.clamp((velX - rig.prevHandX) / stepDt, -6.0, 6.0);
          const accZ = THREE.MathUtils.clamp((velZ - rig.prevHandZ) / stepDt, -6.0, 6.0);
          const fwdX = Math.sin(v.currentYaw);
          const fwdZ = Math.cos(v.currentYaw);
          const rgtX = fwdZ;
          const rgtZ = -fwdX;
          lanternSurgeFwd = -(accX * fwdX + accZ * fwdZ) * 0.22;
          lanternSurgeLat = -(accX * rgtX + accZ * rgtZ) * 0.22;
        }
        rig.prevHandX = velX;
        rig.prevHandZ = velZ;
      }

      // Natural blinking & multi-harmonic breathing
      v.blinkTimer = this.updateBlink(rig.eyelidPivot, stepDt, v.blinkTimer);
      const breath = this.organicBreath(elapsed, v.phase);
      const sway = this.organicSway(elapsed, v.phase);

      // Advance stridePhase strictly proportional to actual ground distance traveled (ZERO foot-slide!)
      const legAmp = v.isChild ? 0.56 : 0.45;
      const kneeSwingAmp = v.isChild ? 1.0 : 0.84;
      const fullStrideDist = 4 * 0.77 * Math.sin(legAmp) * rig.scale;
      if (dDist > 1e-5) {
        v.stridePhase += (dDist / Math.max(0.25, fullStrideDist)) * Math.PI * 2;
        if (v.stridePhase > Math.PI * 200) {
          v.stridePhase -= Math.PI * 200;
        }
      }

      // Smooth continuous walkBlend tied to actual ground motion (eliminates start/stop popping!)
      const actualSpeed = stepDt > 1e-4 ? dDist / stepDt : 0;
      const targetWalk =
        !isPaused && moveFactor > 0.01
          ? THREE.MathUtils.clamp(actualSpeed / Math.max(0.30, v.walkSpeed * 0.52), 0, 1)
          : 0.0;
      v.walkBlend += (targetWalk - v.walkBlend) * (1 - Math.exp(-7.5 * stepDt));
      const wb = v.walkBlend;

      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, v.phase, windStrength, wb);

      // Warm Glühwein mug sipping gesture for mug-carrying visitors!
      let sipWeight = 0;
      if (rig.prop === 'mug') {
        if (v.sipTimer > 0) {
          const prevSip = v.sipTimer;
          v.sipTimer = Math.max(0, v.sipTimer - stepDt);
          const sipP = 1.0 - v.sipTimer / 2.2;
          sipWeight = Math.sin(sipP * Math.PI);
          // Exhale a satisfied warm frosty puff right as the sip finishes!
          if (prevSip > 0.45 && v.sipTimer <= 0.45 && playerDistSq < 196) {
            const lookYaw = v.currentYaw + v.headYaw;
            const fx = Math.sin(lookYaw);
            const fz = Math.cos(lookYaw);
            this.spawnBreathWisp(
              wx + fx * rig.mouthLocalZ,
              wy + rig.mouthLocalY,
              wz + fz * rig.mouthLocalZ,
              fx * 0.24,
              fz * 0.24,
              0.28,
            );
          }
        } else if (v.pauseActivity !== 'warm-hands' || !isPaused) {
          v.sipCooldown -= stepDt;
          if (v.sipCooldown <= 0) {
            v.sipTimer = 2.2;
            v.sipCooldown = 7.5 + this.rng() * 7.5;
          }
        }
      }

      // Human Gaze Hold + Crisp Saccade State Machine (zero windshield-wiper head shaking!)
      const locoDx = locoX - wx;
      const locoDz = locoZ - wz;
      const nearTrain = locoDx * locoDx + locoDz * locoDz < 132.25; // 11.5m
      const nearPlayer = playerDistSq < 20.25; // 4.5m polite friendly glance
      const isInCouple = partner !== null || v.lateralOffset > 0.1;

      let targetHeadYaw = v.gazeYaw;
      let targetHeadPitch = v.gazePitch;

      if (nearTrain) {
        const relTrain = wrapAnglePi(Math.atan2(locoDx, locoDz) - v.currentYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relTrain, -0.82, 0.82);
        targetHeadPitch = -0.08;
      } else if (nearPlayer) {
        const relPlayer = wrapAnglePi(Math.atan2(playerX - wx, playerZ - wz) - v.currentYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relPlayer, -0.72, 0.72);
        targetHeadPitch = v.isChild ? -0.18 : 0.0;
      } else {
        v.gazeHoldTimer -= stepDt;
        if (v.gazeHoldTimer <= 0) {
          v.gazeHoldTimer = 1.6 + this.rng() * 2.6; // steady 1.6–4.2s glance hold
          const pick = this.rng();
          if (isPaused) {
            if (v.pauseActivity === 'admire-tree') {
              if (isInCouple && pick < 0.28) {
                v.gazeYaw = v.lateralOffset > 0 ? -0.48 : 0.48;
                v.gazePitch = -0.04;
              } else {
                v.gazeYaw = (this.rng() - 0.5) * 0.36;
                v.gazePitch = -0.32 - this.rng() * 0.12; // admiring 14m Hero Christmas Tree star!
              }
            } else if (v.pauseActivity === 'warm-hands') {
              if (isInCouple && pick < 0.32) {
                v.gazeYaw = v.lateralOffset > 0 ? -0.48 : 0.48;
                v.gazePitch = 0.02;
              } else if (pick < 0.74) {
                v.gazeYaw = (this.rng() - 0.5) * 0.24;
                v.gazePitch = 0.16 + this.rng() * 0.08; // gazing down at crackling fire basket
              } else {
                const relTree = wrapAnglePi(Math.atan2(-wx, -wz) - v.currentYaw);
                v.gazeYaw = THREE.MathUtils.clamp(relTree, -0.66, 0.66);
                v.gazePitch = -0.14;
              }
            } else {
              // Browsing market stall counter
              if (isInCouple && pick < 0.32) {
                v.gazeYaw = v.lateralOffset > 0 ? -0.50 : 0.50;
                v.gazePitch = 0.02;
              } else {
                v.gazeYaw = (this.rng() - 0.5) * 0.52;
                v.gazePitch = 0.02 + this.rng() * 0.14;
              }
            }
          } else {
            // Strolling along promenade: deliberate glances at path ahead, Hero Tree star, partner, or stalls
            if (pick < 0.38) {
              v.gazeYaw = (this.rng() - 0.5) * 0.14;
              v.gazePitch = v.isChild ? -0.06 : 0.01;
            } else if (pick < 0.62) {
              const relTree = wrapAnglePi(Math.atan2(-wx, -wz) - v.currentYaw);
              v.gazeYaw = THREE.MathUtils.clamp(relTree, -0.66, 0.66);
              v.gazePitch = -0.18 - (v.isChild ? 0.08 : 0);
            } else if (isInCouple && pick < 0.84) {
              v.gazeYaw = v.lateralOffset > 0 ? -0.48 : 0.48;
              v.gazePitch = 0.0;
            } else {
              v.gazeYaw = (this.rng() - 0.5) * 0.92;
              v.gazePitch = v.isChild ? -0.12 : 0.02;
            }
          }
        }
        targetHeadYaw = v.gazeYaw;
        targetHeadPitch = v.gazePitch;
      }

      const saccadeAlpha = 1 - Math.exp(-8.5 * stepDt);
      v.headYaw += (targetHeadYaw - v.headYaw) * saccadeAlpha;
      v.headPitch += (targetHeadPitch - sipWeight * 0.14 - v.headPitch) * saccadeAlpha;
      rig.headPivot.rotation.y = v.headYaw;
      rig.headPivot.rotation.x = v.headPitch + breath * 0.014;

      // Grounded 3-segment biomechanical leg gait (Hip -> Knee -> Ankle Boot)
      const swing = Math.sin(v.stridePhase);
      const cosPhase = Math.cos(v.stridePhase);
      const legLX = -swing * legAmp * wb;
      const legRX = swing * legAmp * wb;
      let kneeLX = 0;
      let kneeRX = 0;

      if (rig.legL) rig.legL.rotation.x = legLX;
      if (rig.legR) rig.legR.rotation.x = legRX;
      if (rig.kneeL) {
        const kSwingL = Math.max(0, Math.cos(v.stridePhase + 0.35));
        const kStanceL = Math.max(0, -Math.cos(v.stridePhase - 0.25)) * 0.14;
        kneeLX = (kSwingL * kneeSwingAmp + kStanceL) * wb;
        rig.kneeL.rotation.x = kneeLX;
      }
      if (rig.kneeR) {
        const kSwingR = Math.max(0, -Math.cos(v.stridePhase + 0.35));
        const kStanceR = Math.max(0, Math.cos(v.stridePhase - 0.25)) * 0.14;
        kneeRX = (kSwingR * kneeSwingAmp + kStanceR) * wb;
        rig.kneeR.rotation.x = kneeRX;
      }
      // Articulated ankle pitch: crisp heel-strike -> flat-foot stance -> toe push-off -> swing clearance!
      if (rig.ankleL) {
        const pL = v.stridePhase;
        const cL = Math.cos(pL);
        const rawBootL = (-0.28 * Math.sin(pL) + 0.12 * (1 + cL)) * (1 - 0.85 * Math.max(0, -cL));
        rig.ankleL.rotation.x = THREE.MathUtils.clamp(rawBootL * wb - (legLX + kneeLX), -0.45 * wb, 0.42 * wb);
      }
      if (rig.ankleR) {
        const pR = v.stridePhase + Math.PI;
        const cR = Math.cos(pR);
        const rawBootR = (-0.28 * Math.sin(pR) + 0.12 * (1 + cR)) * (1 - 0.85 * Math.max(0, -cR));
        rig.ankleR.rotation.x = THREE.MathUtils.clamp(rawBootR * wb - (legRX + kneeRX), -0.45 * wb, 0.42 * wb);
      }

      // Grounded vertical pelvis kinematics: drops at double-support so planted boots remain glued to cobbles!
      const hipDrop = -0.77 * (1 - Math.cos(Math.abs(swing) * legAmp)) * 0.85 * wb;
      const midStanceSpring =
        Math.pow(Math.max(0, Math.cos(v.stridePhase * 2)), 2) * (v.isChild ? 0.014 : 0.009) * wb;
      rig.pelvisPivot.position.y = hipDrop + midStanceSpring;
      // Lateral weight shift directly over stance foot + pelvic hip yaw twist + subtle pelvic obliquity
      rig.pelvisPivot.position.x = -cosPhase * (v.isChild ? 0.020 : 0.015) * wb + sway * 0.008 * (1 - wb);
      rig.pelvisPivot.rotation.y = -swing * (v.isChild ? 0.11 : 0.075) * wb;
      rig.pelvisPivot.rotation.z = -cosPhase * (v.isChild ? 0.030 : 0.022) * wb;

      // Opposing torso counter-rotation twist & organic multi-harmonic breathing
      rig.torsoPivot.position.y = 0.74 + breath * 0.006 * (1 - wb);
      rig.torsoPivot.rotation.y = swing * (v.isChild ? 0.14 : 0.105) * wb + sway * 0.022 * (1 - wb);
      rig.torsoPivot.rotation.z =
        cosPhase * (v.isChild ? 0.040 : 0.028) * wb + sway * 0.016 * (1 - wb);

      // Upper-body posture & 2-segment bent-elbow arm gestures with phase-lagged forearm follow-through!
      const poseAlpha = 1 - Math.exp(-8.5 * stepDt);
      const armLag = Math.sin(v.stridePhase - 0.48);
      const armSwingAmp = v.isChild ? 0.50 : 0.40;
      const elbowLagAmp = v.isChild ? 0.50 : 0.42;

      let tTorsoX = (v.isChild ? 0.055 : 0.028) * wb + breath * 0.010 * (1 - wb);
      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;
      let tArmRX: number;
      let tArmRZ: number;
      let tElbowRX: number;

      if (rig.prop === 'gift') {
        // 2-handed natural gift cradling: both gloved hands stay snugly supporting the wrapped parcel!
        const cradleBob = Math.sin(v.stridePhase * 2) * 0.032 * wb + breath * 0.022 * (1 - wb);
        if (wb <= 0.35 && v.pauseActivity === 'admire-tree') {
          tTorsoX = -0.05;
        } else if (wb <= 0.35 && v.pauseActivity === 'browse') {
          tTorsoX = 0.05;
        } else if (wb <= 0.35 && v.pauseActivity === 'warm-hands') {
          tTorsoX = 0.08;
        }
        tArmLX = rig.baseArmLX + cradleBob;
        tArmLZ = rig.baseArmLZ;
        tElbowLX = rig.baseElbowLX - cradleBob * 0.85;
        tArmRX = rig.baseArmRX + cradleBob;
        tArmRZ = rig.baseArmRZ;
        tElbowRX = rig.baseElbowRX - cradleBob * 0.85;
      } else if (wb > 0.35) {
        // Strolling arms with true double-pendulum forearm follow-through lag (armLag)
        if (v.isChild && nearTrain) {
          const wave = Math.sin(elapsed * 10.6 + v.phase);
          const waveLag = Math.sin(elapsed * 10.6 + v.phase - 0.52);
          tArmLX = -1.16 + wave * 0.18;
          tArmLZ = 0.48 + Math.cos(elapsed * 10.6 + v.phase) * 0.20;
          tElbowLX = -1.04 + waveLag * 0.26;
        } else {
          tArmLX = rig.baseArmLX + swing * armSwingAmp * wb;
          tArmLZ = rig.baseArmLZ - Math.max(0, -swing) * 0.05 * wb;
          tElbowLX = Math.min(
            -0.08,
            rig.baseElbowLX - Math.max(0, -armLag) * elbowLagAmp * wb + Math.max(0, armLag) * 0.14 * wb,
          );
        }

        if (rig.prop === 'none') {
          if (v.isChild && nearTrain) {
            const waveR = Math.sin(elapsed * 10.6 + v.phase + 1.2);
            const waveRLag = Math.sin(elapsed * 10.6 + v.phase + 1.2 - 0.52);
            tArmRX = -1.10 + waveR * 0.16;
            tArmRZ = -0.46 + Math.cos(elapsed * 10.6 + v.phase) * 0.18;
            tElbowRX = -1.00 + waveRLag * 0.24;
          } else {
            tArmRX = rig.baseArmRX - swing * armSwingAmp * wb;
            tArmRZ = rig.baseArmRZ + Math.max(0, swing) * 0.05 * wb;
            tElbowRX = Math.min(
              -0.08,
              rig.baseElbowRX - Math.max(0, armLag) * elbowLagAmp * wb + Math.max(0, -armLag) * 0.14 * wb,
            );
          }
        } else {
          tArmRX = rig.baseArmRX - swing * 0.075 * wb - sipWeight * 0.42;
          tArmRZ = rig.baseArmRZ + sipWeight * 0.16;
          tElbowRX = rig.baseElbowRX - armLag * 0.055 * wb - sipWeight * 0.46;
        }
      } else {
        // Paused expressive vignettes (fire-basket hand warming, admiring 14m Hero Tree, browsing stalls!)
        if (v.pauseActivity === 'warm-hands') {
          const rub = Math.sin(elapsed * 6.4 + v.phase);
          const rubLag = Math.sin(elapsed * 6.4 + v.phase - 0.42);
          tTorsoX = 0.14; // natural waist lean toward crackling wrought-iron fire basket
          tArmLX = -0.56 + rub * 0.08;
          tArmLZ = -0.18 + rub * 0.06;
          tElbowLX = -0.84 - rubLag * 0.12;
          if (rig.prop === 'none' || rig.prop === 'mug') {
            tArmRX = -0.56 - rub * 0.08;
            tArmRZ = 0.18 - rub * 0.06;
            tElbowRX = -0.84 + rubLag * 0.12;
          } else {
            tArmRX = rig.baseArmRX + rub * 0.04;
            tArmRZ = rig.baseArmRZ;
            tElbowRX = rig.baseElbowRX;
          }
        } else if (v.pauseActivity === 'admire-tree') {
          tTorsoX = -0.05;
          tArmLX = -0.16 + breath * 0.045;
          tArmLZ = 0.12;
          tElbowLX = -0.42 + this.organicBreath(elapsed - 0.24, v.phase) * 0.055;
          tArmRX = rig.baseArmRX + breath * 0.035 - sipWeight * 0.42;
          tArmRZ = rig.baseArmRZ + sipWeight * 0.16;
          tElbowRX = rig.baseElbowRX - sipWeight * 0.46;
        } else {
          // Browsing market stall counter with lively appreciative bent-elbow gesture
          tTorsoX = 0.05;
          tArmLX = -0.34 + breath * 0.095;
          tArmLZ = 0.12 + sway * 0.065;
          tElbowLX = -0.78 + this.organicBreath(elapsed - 0.26, v.phase) * 0.13;
          tArmRX = rig.baseArmRX + breath * 0.045 - sipWeight * 0.42;
          tArmRZ = rig.baseArmRZ + sipWeight * 0.16;
          tElbowRX = rig.baseElbowRX - sipWeight * 0.46;
        }
      }

      rig.torsoPivot.rotation.x += (tTorsoX - rig.torsoPivot.rotation.x) * poseAlpha;
      rig.armL.rotation.x += (tArmLX - rig.armL.rotation.x) * poseAlpha;
      rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * poseAlpha;
      rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * poseAlpha;
      rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * poseAlpha;
      rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * poseAlpha;
      rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * poseAlpha;

      // Real damped spring-pendulum physics for held brass hurricane lanterns!
      this.updateHeldLanternSpring(
        rig,
        stepDt,
        elapsed,
        v.phase,
        windStrength,
        lanternSurgeFwd + cosPhase * 0.24 * wb,
        lanternSurgeLat + swing * 0.14 * wb,
      );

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
