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
import {
  CharacterMaterialLibrary,
  cloneSkinnedCharacter,
  type CharacterArchetypeKey,
  type CharacterPack,
  type SkinnedCharacterHandle,
} from './CharacterRigFactory';

// ---------------------------------------------------------------------------
// Public API Types
// ---------------------------------------------------------------------------

export interface LivingMarketConfig {
  world: LoadedWorld;
  shaders: TSLShaderBundle;
  characterPack?: CharacterPack | null;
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
  coatBodice: THREE.BufferGeometry;
  coatSkirtHem: THREE.BufferGeometry;
  dressBodice: THREE.BufferGeometry;
  dressSkirtHem: THREE.BufferGeometry;
  ladyCapelet: THREE.BufferGeometry;
  childBodice: THREE.BufferGeometry;
  childSkirtHem: THREE.BufferGeometry;
  santaCoat: THREE.BufferGeometry;
  santaCapelet: THREE.BufferGeometry;
  santaPlacket: THREE.BufferGeometry;
  santaHatTail: THREE.BufferGeometry;
  santaSackGeo: THREE.BufferGeometry;
  scarfTailGeo: THREE.BufferGeometry;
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

function makePleatedLathe(
  stations: Array<[number, number, number]>,
  segments = 20,
  pleatCount = 7,
  backVentFlare = 0,
): THREE.BufferGeometry {
  const ordered =
    stations.length > 1 && stations[0][1] > stations[stations.length - 1][1]
      ? [...stations].reverse()
      : stations;
  const rows = ordered.length;
  const stride = segments + 1;
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];

  for (let i = 0; i < rows; i++) {
    const [baseR, y, pleatRatio] = ordered[i];
    const vCoord = rows > 1 ? i / (rows - 1) : 0;
    for (let j = 0; j <= segments; j++) {
      const uCoord = j / segments;
      const ang = uCoord * Math.PI * 2;
      const pleatWave = Math.cos(ang * pleatCount) * pleatRatio;
      const backMask = Math.pow(Math.max(0, -Math.cos(ang)), 4);
      const r = Math.max(0.0005, baseR * (1 + pleatWave + backVentFlare * backMask * (1 - vCoord)));
      pos.push(r * Math.sin(ang), y, r * Math.cos(ang));
      uvs.push(uCoord, vCoord);
    }
  }

  for (let i = 0; i < rows - 1; i++) {
    for (let j = 0; j < segments; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = (i + 1) * stride + j;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }

  const raw = new THREE.BufferGeometry();
  raw.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  raw.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  raw.setIndex(idx);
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

  // Anatomically tapered storybook human head silhouette (y in [0, 0.239], chin -> jaw -> cheekbones -> cranium)
  const headSculpt = makeLathe(
    [
      [0.004, 0.0],
      [0.042, 0.014],
      [0.066, 0.044],
      [0.079, 0.088],
      [0.086, 0.136],
      [0.084, 0.178],
      [0.069, 0.212],
      [0.038, 0.232],
      [0.004, 0.239],
    ],
    16,
  );

  // Tapered human neck (y in [0, 0.115])
  const neckLathe = makeLathe(
    [
      [0.062, 0.0],
      [0.052, 0.04],
      [0.048, 0.085],
      [0.051, 0.115],
    ],
    12,
  );

  // Tailored 1898 gentleman / artisan Ulster greatcoat UPPER bodice (smoothly rounded shoulders, placed at torsoPivot y = 0.14)
  const coatBodice = makeLathe(
    [
      [0.004, 0.0],
      [0.180, 0.01], // subtle overlap tucked inside articulated coat skirt
      [0.168, 0.08], // tailored waist cinch (y = 0.22 in torsoPivot)
      [0.194, 0.24], // structured chest
      [0.204, 0.34], // upper chest
      [0.192, 0.41], // smooth rounded shoulder slope (zero blocky square corners!)
      [0.156, 0.465], // anatomical clavicle curve
      [0.114, 0.505],
      [0.084, 0.525], // crisp collar opening
    ],
    18,
  );

  // Articulated flared Ulster greatcoat LOWER skirt with tailored drape & subtle rear vent (pivots at waist y = 0.22)
  const coatSkirtHem = makePleatedLathe(
    [
      [0.004, -0.50, 0.0],
      [0.258, -0.49, 0.034], // crisp flared greatcoat hem
      [0.232, -0.34, 0.026],
      [0.204, -0.18, 0.016],
      [0.176, -0.04, 0.006],
      [0.164, 0.045, 0.0], // tucks cleanly inside tailored waist band
    ],
    20,
    6,
    0.055,
  );

  // Graceful 1898 Victorian lady winter coat-dress UPPER fitted bodice (smooth rounded shoulders, placed at torsoPivot y = 0.20)
  const dressBodice = makeLathe(
    [
      [0.004, 0.0],
      [0.150, 0.01], // tucked inside bell skirt hinge
      [0.132, 0.06], // Victorian corseted waist (y = 0.26 in torsoPivot)
      [0.170, 0.21], // fitted bodice bust
      [0.176, 0.30], // soft rounded shoulder curve (zero blocky corners!)
      [0.154, 0.37],
      [0.118, 0.425],
      [0.074, 0.465], // tailored collar neck
    ],
    18,
  );

  // Articulated sweeping pleated 1898 Victorian bell skirt (pivots at corseted waist y = 0.26, extends down to -0.52)
  const dressSkirtHem = makePleatedLathe(
    [
      [0.004, -0.78, 0.0],
      [0.342, -0.765, 0.044], // sweeping pleated promenade hem
      [0.308, -0.60, 0.036],
      [0.256, -0.38, 0.024],
      [0.194, -0.17, 0.012],
      [0.136, 0.00, 0.004],
      [0.130, 0.045, 0.0], // seats seamlessly beneath waist sash
    ],
    24,
    8,
    0.035,
  );

  // Scalloped 1898 Victorian lady winter shoulder capelet mantle (placed at torsoPivot y = 0.42 -> [0.42, 0.63])
  const ladyCapelet = makePleatedLathe(
    [
      [0.232, 0.0, 0.026],
      [0.220, 0.045, 0.018],
      [0.194, 0.11, 0.010],
      [0.148, 0.17, 0.004],
      [0.086, 0.21, 0.0],
    ],
    20,
    6,
    0.0,
  );

  // Cozy bundled Alpine child winter coat UPPER torso (smooth rounded shoulders, placed at torsoPivot y = 0.10 -> [0.10, 0.59])
  const childBodice = makeLathe(
    [
      [0.004, 0.0],
      [0.210, 0.01],
      [0.206, 0.07], // overlaps seamlessly over tucked lower skirt lip
      [0.196, 0.25],
      [0.180, 0.36],
      [0.152, 0.43], // soft rounded child shoulder slope
      [0.112, 0.475],
      [0.086, 0.495],
    ],
    16,
  );

  // Articulated flared Alpine child coat LOWER hem (pivots at torsoPivot y = 0.16, extends down to -0.30)
  const childSkirtHem = makePleatedLathe(
    [
      [0.004, -0.46, 0.0],
      [0.268, -0.445, 0.030],
      [0.244, -0.26, 0.020],
      [0.214, -0.09, 0.010],
      [0.198, -0.005, 0.003],
      [0.180, 0.055, 0.0], // tapers smoothly inside childBodice + knit waist belt (zero horizontal seam!)
    ],
    18,
    6,
    0.0,
  );

  // Hero Santa Claus plush crimson velvet robe (smooth anatomical shoulder curve, y in [0.0, 1.14] relative to hem at y=0.28)
  const santaCoat = makePleatedLathe(
    [
      [0.004, 0.0, 0.0],
      [0.362, 0.015, 0.026], // lush softly draped velvet hem
      [0.326, 0.20, 0.018],
      [0.310, 0.40, 0.010],
      [0.328, 0.56, 0.004], // jolly round belly contour
      [0.295, 0.72, 0.0], // waist belt recess line (belt hugs cleanly here!)
      [0.300, 0.87, 0.0], // warm broad chest
      [0.278, 0.97, 0.0], // smoothly curved shoulders
      [0.232, 1.045, 0.0],
      [0.172, 1.10, 0.0],
      [0.108, 1.14, 0.0],
    ],
    22,
    8,
    0.02,
  );

  // Santa Father Christmas plush velvet shoulder capelet mantle (y in [0, 0.255])
  const santaCapelet = makePleatedLathe(
    [
      [0.340, 0.0, 0.022],
      [0.326, 0.055, 0.015],
      [0.294, 0.135, 0.008],
      [0.228, 0.205, 0.003],
      [0.125, 0.255, 0.0],
    ],
    20,
    8,
    0.0,
  );

  // Continuous contoured snow-white fur placket cleanly proud of BOTH santaCoat AND santaCapelet,
  // running seamlessly from plush fur collar (y=0.605) down to bottom fur hem (y=-0.475),
  // tucking neatly behind the pebbled black leather belt (y=0.167..0.273, belt front z=0.341)
  const placketStations: Array<[number, number, number, number]> = [
    [-0.475, 0.426, 0.382, 0.058],
    [-0.340, 0.396, 0.352, 0.055],
    [-0.200, 0.378, 0.334, 0.053],
    [-0.080, 0.370, 0.326, 0.052],
    [0.070, 0.384, 0.340, 0.054],
    [0.165, 0.344, 0.312, 0.050],
    [0.220, 0.332, 0.304, 0.049], // tucked smoothly under leather belt
    [0.275, 0.348, 0.312, 0.050],
    [0.360, 0.366, 0.318, 0.052],
    [0.415, 0.376, 0.330, 0.054], // proudly clear of santaCapelet rim (z=0.340) & fur border!
    [0.485, 0.352, 0.306, 0.052],
    [0.555, 0.312, 0.264, 0.049],
    [0.605, 0.264, 0.214, 0.046], // merges cleanly into plush neck fur collar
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

  // Smooth organically curving drooping Santa hat tail pivoted at upper crown dome (0, 0, 0)
  const hatCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.0, 0.0, 0.0),
    new THREE.Vector3(0.025, 0.068, -0.024),
    new THREE.Vector3(0.092, 0.088, -0.064),
    new THREE.Vector3(0.162, 0.044, -0.106),
    new THREE.Vector3(0.202, -0.032, -0.132),
    new THREE.Vector3(0.214, -0.100, -0.142),
  ]);
  // Taper tube radius smoothly along the drooping hat tail
  const hatSegs = 14;
  const hatRadSegs = 10;
  const hatFrames = hatCurve.computeFrenetFrames(hatSegs, false);
  const hatPts = hatCurve.getPoints(hatSegs);
  const hatPos: number[] = [];
  const hatUvs: number[] = [];
  const hatIdx: number[] = [];
  for (let i = 0; i <= hatSegs; i++) {
    const t = i / hatSegs;
    const rad = Math.max(0.013, 0.098 * Math.pow(1 - t, 0.86));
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
  const santaHatTail = toNonIndexedClean(santaHatRaw);

  // Open-mouthed ruffled burlap Santa gift sack (rolled cuff lip descending into recessed dark cavity — ZERO flat top lid!)
  const santaSackGeo = makePleatedLathe(
    [
      [0.004, 0.0, 0.0],
      [0.24, 0.02, 0.015],
      [0.345, 0.16, 0.032],
      [0.365, 0.34, 0.036], // plump overstuffed burlap belly
      [0.322, 0.52, 0.032],
      [0.205, 0.68, 0.028], // cinched neatly by crimson velvet rope
      [0.258, 0.76, 0.048], // flared ruffled burlap cuff
      [0.278, 0.81, 0.056], // rolled upper outer edge
      [0.260, 0.828, 0.046], // smooth rounded rolled rim crest
      [0.235, 0.808, 0.036], // inner lip turning downward
      [0.185, 0.67, 0.016], // recessed dark hollow throat inside sack
      [0.004, 0.645, 0.0], // recessed inner cavity floor safely below nestled gifts
    ],
    20,
    7,
    0.0,
  );

  // Gracefully curved, softly tapered 3D cable-knit scarf tail draping over Victorian coats & capelets!
  const scarfStations: Array<[number, number, number, number]> = [
    // [y, zCenter, halfW, halfThick]
    [0.018, -0.024, 0.031, 0.013], // tucks cleanly into knit scarf collar
    [-0.026, 0.022, 0.034, 0.013], // arches warmly over upper chest/capelet
    [-0.088, 0.056, 0.036, 0.012],
    [-0.158, 0.066, 0.037, 0.011],
    [-0.224, 0.058, 0.035, 0.010],
    [-0.266, 0.052, 0.032, 0.007], // softly tapered hem
    [-0.272, 0.051, 0.003, 0.002], // clean watertight tapered closure
  ];
  const scarfRingSegs = 8;
  const scarfPos: number[] = [];
  const scarfUvs: number[] = [];
  const scarfIdx: number[] = [];
  for (let i = 0; i < scarfStations.length; i++) {
    const [sy, sz, halfW, halfT] = scarfStations[i];
    const vCoord = i / (scarfStations.length - 1);
    for (let j = 0; j <= scarfRingSegs; j++) {
      const uCoord = j / scarfRingSegs;
      const a = uCoord * Math.PI * 2;
      scarfPos.push(Math.cos(a) * halfW, sy, sz + Math.sin(a) * halfT);
      scarfUvs.push(uCoord, vCoord * 1.6);
    }
  }
  const scarfStride = scarfRingSegs + 1;
  for (let i = 0; i < scarfStations.length - 1; i++) {
    for (let j = 0; j < scarfRingSegs; j++) {
      const a = i * scarfStride + j;
      const b = a + 1;
      const c = (i + 1) * scarfStride + j;
      const d = c + 1;
      scarfIdx.push(a, b, c, b, d, c);
    }
  }
  const scarfTailRaw = new THREE.BufferGeometry();
  scarfTailRaw.setAttribute('position', new THREE.Float32BufferAttribute(scarfPos, 3));
  scarfTailRaw.setAttribute('uv', new THREE.Float32BufferAttribute(scarfUvs, 2));
  scarfTailRaw.setIndex(scarfIdx);
  scarfTailRaw.computeVertexNormals();
  const scarfTailGeo = toNonIndexedClean(scarfTailRaw);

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
    coatBodice,
    coatSkirtHem,
    dressBodice,
    dressSkirtHem,
    ladyCapelet,
    childBodice,
    childSkirtHem,
    santaCoat,
    santaCapelet,
    santaPlacket,
    santaHatTail,
    santaSackGeo,
    scarfTailGeo,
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
    coatBodice,
    coatSkirtHem,
    dressBodice,
    dressSkirtHem,
    ladyCapelet,
    childBodice,
    childSkirtHem,
    santaCoat,
    santaCapelet,
    santaPlacket,
    santaHatTail,
    santaSackGeo,
    scarfTailGeo,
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
  velvetNormal: THREE.DataTexture;
  velvetGrain: THREE.DataTexture;
  knitNormal: THREE.DataTexture;
  knitGrain: THREE.DataTexture;
  furNormal: THREE.DataTexture;
  furGrain: THREE.DataTexture;
  leatherNormal: THREE.DataTexture;
  all: THREE.Texture[];
}

function makeNormalAndGrainFromHeight(
  size: number,
  heightAt: (x: number, y: number) => number,
  strength: number,
  repeatX: number,
  repeatY: number,
): { normal: THREE.DataTexture; grain: THREE.DataTexture } {
  const h = new Float32Array(size * size);
  const grainData = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const hv = THREE.MathUtils.clamp(heightAt(x, y), 0, 1);
      const idx = y * size + x;
      h[idx] = hv;
      const gByte = Math.round(hv * 255);
      const off = idx * 4;
      grainData[off] = gByte;
      grainData[off + 1] = gByte;
      grainData[off + 2] = gByte;
      grainData[off + 3] = 255;
    }
  }

  const normalData = new Uint8Array(size * size * 4);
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
      normalData[off] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      normalData[off + 1] = Math.round(((-dy * invLen) * 0.5 + 0.5) * 255);
      normalData[off + 2] = Math.round(((dz * invLen) * 0.5 + 0.5) * 255);
      normalData[off + 3] = 255;
    }
  }

  const normal = new THREE.DataTexture(normalData, size, size, THREE.RGBAFormat);
  normal.colorSpace = THREE.NoColorSpace;
  normal.wrapS = THREE.RepeatWrapping;
  normal.wrapT = THREE.RepeatWrapping;
  normal.repeat.set(repeatX, repeatY);
  normal.magFilter = THREE.LinearFilter;
  normal.minFilter = THREE.LinearMipmapLinearFilter;
  normal.generateMipmaps = true;
  normal.needsUpdate = true;

  const grain = new THREE.DataTexture(grainData, size, size, THREE.RGBAFormat);
  grain.colorSpace = THREE.NoColorSpace;
  grain.wrapS = THREE.RepeatWrapping;
  grain.wrapT = THREE.RepeatWrapping;
  grain.repeat.set(repeatX, repeatY);
  grain.magFilter = THREE.LinearFilter;
  grain.minFilter = THREE.LinearMipmapLinearFilter;
  grain.generateMipmaps = true;
  grain.needsUpdate = true;

  return { normal, grain };
}

function hash2D(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function smoothNoise2DTiled(u: number, v: number, period: number, seed: number): number {
  const fx = u * period;
  const fy = v * period;
  const ix = Math.floor(fx);
  const iy = Math.floor(fy);
  const tx = fx - ix;
  const ty = fy - iy;
  const sx = tx * tx * (3 - 2 * tx);
  const sy = ty * ty * (3 - 2 * ty);
  const x0 = ((ix % period) + period) % period;
  const y0 = ((iy % period) + period) % period;
  const x1 = (x0 + 1) % period;
  const y1 = (y0 + 1) % period;
  const n00 = hash2D(x0, y0, seed);
  const n10 = hash2D(x1, y0, seed);
  const n01 = hash2D(x0, y1, seed);
  const n11 = hash2D(x1, y1, seed);
  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

function createCharacterTextures(): CharacterTexturePack {
  const size = 256;

  // 1. Crisp 1898 Victorian herringbone tweed / brushed melton wool weave
  const woolHeight = (x: number, y: number): number => {
    const col = Math.floor(x / 16) & 1;
    const colEdge = Math.min(x & 15, 15 - (x & 15)) < 1 ? -0.05 : 0;
    const diag = col === 0 ? (x + y) & 7 : (x - y + size) & 7;
    // Crisp 2x2 herringbone twill ridges with clear yarn crossover contrast
    const twill =
      diag < 4
        ? 0.62 + Math.sin((diag / 4) * Math.PI) * 0.24
        : 0.34 - Math.sin(((diag - 4) / 4) * Math.PI) * 0.14;
    const warp = Math.sin((x / size) * Math.PI * 128) * 0.065;
    const weft = Math.cos((y / size) * Math.PI * 128) * 0.065;
    // Subtle tweed yarn slubs & brushed wool fiber micro-fuzz
    const slub = (smoothNoise2DTiled(x / size, y / size, 32, 1898) - 0.5) * 0.16;
    const fuzz = (hash2D(x, y, 1901) - 0.5) * 0.12;
    return THREE.MathUtils.clamp(twill + warp + weft + slub + fuzz + colEdge, 0, 1);
  };
  const woolPack = makeNormalAndGrainFromHeight(size, woolHeight, 2.7, 6, 6);

  // 2. Plush crushed crimson velvet pile for Santa's Father Christmas robe
  const velvetHeight = (x: number, y: number): number => {
    const u = x / size;
    const v = y / size;
    const napWaveA = smoothNoise2DTiled(u, v, 8, 301) * 0.32;
    const napWaveB = smoothNoise2DTiled(u * 2, v * 2, 16, 317) * 0.18;
    const microPile = (hash2D(x, y, 331) - 0.5) * 0.14;
    const fineDirection = Math.sin((u * 28 + napWaveA * 3.0) * Math.PI * 2) * 0.06;
    return THREE.MathUtils.clamp(0.28 + napWaveA + napWaveB + microPile + fineDirection, 0, 1);
  };
  const velvetPack = makeNormalAndGrainFromHeight(size, velvetHeight, 1.55, 5, 5);

  // 3. Authentic braided cable-knit & vertical rib stitch texture for Victorian scarves & beanies
  const knitHeight = (x: number, y: number): number => {
    const u = x / size;
    const v = y / size;
    const cellX = (u * 4) % 1; // 4 knit bands across tile
    const stitchY = (v * 20) * Math.PI * 2;
    const fuzz = (hash2D(x, y, 509) - 0.5) * 0.07;

    if (cellX < 0.48) {
      // Wide central braided cable column: twin interlocking twisted wool cords
      const lx = cellX / 0.48; // [0..1]
      const twist = v * Math.PI * 8; // 4 cable crosses per tile
      const cA = 0.5 + Math.sin(twist) * 0.24;
      const cB = 0.5 - Math.sin(twist) * 0.24;
      const dA = Math.abs(lx - cA) / 0.21;
      const dB = Math.abs(lx - cB) / 0.21;
      const strandA = dA < 1 ? Math.cos(dA * Math.PI * 0.5) * (0.78 + 0.22 * Math.cos(twist)) : 0;
      const strandB = dB < 1 ? Math.cos(dB * Math.PI * 0.5) * (0.78 - 0.22 * Math.cos(twist)) : 0;
      const yarnRib = 0.88 + 0.12 * Math.sin(stitchY + lx * Math.PI * 6);
      const baseCable = Math.max(strandA, strandB) * yarnRib;
      return THREE.MathUtils.clamp(0.22 + baseCable * 0.72 + fuzz, 0, 1);
    }
    // Crisp ribbed V-stitch purl & knit columns flanking the braided cable
    const rx = (cellX - 0.48) / 0.52;
    const ribIndex = (rx * 3) % 1;
    const ribCenter = Math.abs(ribIndex - 0.5) * 2; // 0 at ridge center, 1 at trough
    const ribRidge = Math.cos(ribCenter * Math.PI * 0.5);
    const vStitch = 0.82 + 0.18 * Math.cos(stitchY - ribCenter * 2.8);
    return THREE.MathUtils.clamp(0.24 + ribRidge * vStitch * 0.64 + fuzz, 0, 1);
  };
  const knitPack = makeNormalAndGrainFromHeight(size, knitHeight, 2.85, 4, 5);

  // 4. Soft curly shearling lambskin fur trim & wavy snow-white beard locks
  const furHeight = (x: number, y: number): number => {
    const u = x / size;
    const v = y / size;
    // Domain-warped curly wool locks (tiled seamlessly across [0..1])
    const warpX = (smoothNoise2DTiled(u, v, 8, 701) - 0.5) * 0.14;
    const warpY = (smoothNoise2DTiled(u, v, 8, 719) - 0.5) * 0.14;
    const wu = (u + warpX + 1) % 1;
    const wv = (v + warpY + 1) % 1;

    // Multi-scale curly shearling tuft billows
    const curlsLarge = smoothNoise2DTiled(wu, wv, 10, 733);
    const curlsMed = smoothNoise2DTiled(wu, wv, 20, 751);
    const curlArc =
      Math.sin((wu * 12 + Math.sin(wv * Math.PI * 10) * 0.45) * Math.PI * 2) * 0.18 +
      Math.cos((wv * 10 - Math.cos(wu * Math.PI * 8) * 0.45) * Math.PI * 2) * 0.14;
    // Soft billowy tuft shaping (rounded fluffy peaks, cozy curled crevices)
    const billow = Math.pow(THREE.MathUtils.clamp(curlsLarge * 0.62 + curlsMed * 0.38, 0, 1), 0.72);
    const fleeceMicro = (hash2D(x, y, 769) - 0.5) * 0.11;
    return THREE.MathUtils.clamp(0.18 + billow * 0.64 + curlArc * 0.35 + fleeceMicro, 0, 1);
  };
  const furPack = makeNormalAndGrainFromHeight(size, furHeight, 3.05, 4, 4);

  // 5. Fine pebbled Victorian calfskin leather normal map (boots & Santa's belt)
  const leatherSize = 128;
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
  const leatherPack = makeNormalAndGrainFromHeight(leatherSize, leatherHeight, 1.9, 3, 3);
  leatherPack.grain.dispose();

  return {
    woolNormal: woolPack.normal,
    woolGrain: woolPack.grain,
    velvetNormal: velvetPack.normal,
    velvetGrain: velvetPack.grain,
    knitNormal: knitPack.normal,
    knitGrain: knitPack.grain,
    furNormal: furPack.normal,
    furGrain: furPack.grain,
    leatherNormal: leatherPack.normal,
    all: [
      woolPack.normal,
      woolPack.grain,
      velvetPack.normal,
      velvetPack.grain,
      knitPack.normal,
      knitPack.grain,
      furPack.normal,
      furPack.grain,
      leatherPack.normal,
    ],
  };
}

interface VictorianMaterials {
  victorianVertex: THREE.MeshStandardNodeMaterial;
  victorianKnit: THREE.MeshStandardNodeMaterial;
  victorianFur: THREE.MeshStandardNodeMaterial;
  victorianHead: THREE.MeshStandardNodeMaterial;
  eyeGloss: THREE.MeshStandardNodeMaterial;
  eyeSclera: THREE.MeshStandardNodeMaterial;
  spectacleLens: THREE.MeshStandardNodeMaterial;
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
  texPack: CharacterTexturePack;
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
    grainRepeat?: [number, number];
    grainContrast?: number;
    snowDust?: number;
    warmSkinWrap?: number;
    velvetTint?: [number, number, number];
    fuzzTint?: [number, number, number];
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
    const [gx, gy] = opts.grainRepeat ?? [6.0, 6.0];
    const gc = opts.grainContrast ?? 0.24;
    const grained = opts.woolGrain
      ? baseVec.mul(texture(opts.woolGrain, uv().mul(vec2(gx, gy))).r.mul(gc).add(1.0 - gc * 0.5))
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
  const sheen = oneMinus.mul(oneMinus);

  if (opts?.warmSkinWrap && opts.warmSkinWrap > 0) {
    // Warm subsurface-tinted winter skin: soft rose-peach lantern forward wrap + translucent edge scatter!
    const lanternWrap = max(dot(normalWorld, normalize(vec3(0.18, 0.34, 0.85))), 0.0)
      .mul(0.55)
      .add(0.45);
    const sssScatter = vec3(0.20, 0.078, 0.048)
      .mul(lanternWrap.mul(0.58).add(sheen.mul(0.62)))
      .mul(opts.warmSkinWrap);
    const ambientRim = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
    mat.emissiveNode = ambientRim.add(sssScatter);
  } else if (opts?.velvetTint) {
    const [vr, vg, vb] = opts.velvetTint;
    // Plush velvet pile grazing sheen peaking smoothly along curved sleeve & robe contours
    const velvetSheen = vec3(vr, vg, vb).mul(sheen.mul(0.85).add(rim.mul(0.35))).mul(0.24);
    const ambientRim = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
    mat.emissiveNode = ambientRim.add(velvetSheen);
  } else if (opts?.fuzzTint) {
    const [fr, fg, fb] = opts.fuzzTint;
    const fuzzRim = vec3(fr, fg, fb).mul(sheen).mul(0.14);
    const ambientRim = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
    mat.emissiveNode = ambientRim.add(fuzzRim);
  } else if (rimStrength > 0) {
    mat.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);
  }

  return mat;
}

function createVictorianMaterials(shaders: TSLShaderBundle): VictorianMaterials {
  const texPack = createCharacterTextures();

  // 1. Shared vertex-colored woven Victorian wool/tweed material (crisp herringbone normal + slub grain + wool sheen)
  const victorianVertex = new THREE.MeshStandardNodeMaterial();
  victorianVertex.name = 'LivingMarketVictorianFabric';
  victorianVertex.roughness = 0.82;
  victorianVertex.metalness = 0.02;
  victorianVertex.side = THREE.FrontSide;
  victorianVertex.normalMap = texPack.woolNormal;
  victorianVertex.normalScale = new THREE.Vector2(0.38, 0.38);
  {
    const vc = vertexColor().rgb;
    const grain = texture(texPack.woolGrain, uv().mul(vec2(6.0, 6.0))).r.mul(0.26).add(0.87);
    const snowDust = smoothstep(0.76, 0.98, normalWorld.y)
      .mul(shaders.uniforms.snowCoverage)
      .mul(0.11);
    victorianVertex.colorNode = mix(vc.mul(grain), vec3(0.92, 0.95, 1.0), snowDust);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    // Subtle woven melton microfiber grazing sheen + cool twilight rim
    const woolSheen = vc.mul(sheen).mul(0.10);
    victorianVertex.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.085).add(woolSheen);
  }

  // 2. Shared vertex-colored cable-knit material (scarf collars, fluttering scarf tails, knit mittens & beanies!)
  const victorianKnit = new THREE.MeshStandardNodeMaterial();
  victorianKnit.name = 'LivingMarketVictorianKnit';
  victorianKnit.roughness = 0.88;
  victorianKnit.metalness = 0.0;
  victorianKnit.side = THREE.FrontSide;
  victorianKnit.normalMap = texPack.knitNormal;
  victorianKnit.normalScale = new THREE.Vector2(0.46, 0.46);
  {
    const vc = vertexColor().rgb;
    const knitGrain = texture(texPack.knitGrain, uv().mul(vec2(4.0, 5.0))).r.mul(0.28).add(0.86);
    const snowDust = smoothstep(0.80, 0.98, normalWorld.y)
      .mul(shaders.uniforms.snowCoverage)
      .mul(0.09);
    victorianKnit.colorNode = mix(vc.mul(knitGrain), vec3(0.92, 0.95, 1.0), snowDust);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    const yarnFuzz = vc.mul(sheen).mul(0.13);
    victorianKnit.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.09).add(yarnFuzz);
  }

  // 3. Shared vertex-colored curly shearling fur trim material (fur collars, coat hems, cuffs & astrakhan caps!)
  const victorianFur = new THREE.MeshStandardNodeMaterial();
  victorianFur.name = 'LivingMarketVictorianFur';
  victorianFur.roughness = 0.92;
  victorianFur.metalness = 0.0;
  victorianFur.side = THREE.FrontSide;
  victorianFur.normalMap = texPack.furNormal;
  victorianFur.normalScale = new THREE.Vector2(0.50, 0.50);
  {
    const vc = vertexColor().rgb;
    const furGrain = texture(texPack.furGrain, uv().mul(vec2(4.0, 4.0))).r.mul(0.24).add(0.88);
    victorianFur.colorNode = vc.mul(furGrain);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    const furFluff = vc.mul(sheen).mul(0.16);
    victorianFur.emissiveNode = shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.11).add(furFluff);
  }

  // 4. Smooth vertex-colored head/skin/hair/hat material with warm skin-selective subsurface scattering!
  const victorianHead = new THREE.MeshStandardNodeMaterial();
  victorianHead.name = 'LivingMarketVictorianHead';
  victorianHead.roughness = 0.58;
  victorianHead.metalness = 0.01;
  victorianHead.side = THREE.FrontSide;
  {
    const vc = vertexColor().rgb;
    const hatSnow = smoothstep(0.88, 0.99, normalWorld.y)
      .mul(shaders.uniforms.snowCoverage)
      .mul(0.06);
    victorianHead.colorNode = mix(vc, vec3(0.92, 0.95, 1.0), hatSnow);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    // Isolate warm skin/cheek/ear/lip hues softly so dark hats, dark hair & bright ribbons stay crisp
    const skinMask = smoothstep(0.10, 0.34, vc.r.sub(vc.b))
      .mul(smoothstep(0.36, 0.62, vc.r))
      .mul(smoothstep(0.08, 0.26, vc.g));
    const lanternWrap = max(dot(normalWorld, normalize(vec3(0.18, 0.34, 0.85))), 0.0)
      .mul(0.55)
      .add(0.45);
    const warmSkinSSS = vec3(0.165, 0.064, 0.042)
      .mul(lanternWrap.mul(0.60).add(sheen.mul(0.72)))
      .mul(skinMask);
    const hairHatSheen = vc.mul(vec3(0.05, 0.042, 0.036)).mul(ndotv);
    victorianHead.emissiveNode = shaders.uniforms.ambientTint.rgb
      .mul(rim)
      .mul(0.065)
      .add(warmSkinSSS)
      .add(hairHatSheen);
  }

  // 5. Glossy dark iris material with warm double lantern eye-catchlight twinkle!
  const eyeGloss = new THREE.MeshStandardNodeMaterial();
  eyeGloss.name = 'LivingMarketEyeGloss';
  eyeGloss.color = new THREE.Color(0x161114);
  eyeGloss.roughness = 0.04;
  eyeGloss.metalness = 0.08;
  eyeGloss.side = THREE.FrontSide;
  {
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const glintDirA = normalize(viewDir.add(vec3(0.28, 0.42, 0.14)));
    const glintDirB = normalize(viewDir.add(vec3(-0.34, -0.22, 0.18)));
    const glintA = smoothstep(0.90, 0.985, dot(normalWorld, glintDirA));
    const glintB = smoothstep(0.94, 0.992, dot(normalWorld, glintDirB)).mul(0.45);
    eyeGloss.emissiveNode = vec3(1.32, 1.20, 1.02).mul(glintA.add(glintB));
  }

  // 6. Warm ivory eye sclera giving Pixar storybook life & expressiveness around dark irises
  const eyeSclera = createWinterNodeMaterial('LivingMarketEyeSclera', 0xf3ebe0, 0.22, 0.0, shaders, 0.04, {
    warmSkinWrap: 0.25,
  });

  // 7. Translucent brass-trimmed spectacle glass lenses for Hero Santa
  const spectacleLens = new THREE.MeshStandardNodeMaterial();
  spectacleLens.name = 'LivingMarketSpectacleLens';
  spectacleLens.color = new THREE.Color(0xfff6e6);
  spectacleLens.roughness = 0.06;
  spectacleLens.metalness = 0.12;
  spectacleLens.transparent = true;
  spectacleLens.opacity = 0.24;
  spectacleLens.depthWrite = false;
  spectacleLens.side = THREE.DoubleSide;
  {
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const edgeGlint = oneMinus.mul(oneMinus);
    const sparkDir = normalize(viewDir.add(vec3(0.32, 0.44, 0.16)));
    const spark = smoothstep(0.88, 0.98, dot(normalWorld, sparkDir));
    spectacleLens.emissiveNode = vec3(1.0, 0.90, 0.72).mul(edgeGlint.mul(0.28).add(spark.mul(0.85)));
  }

  const skin = createWinterNodeMaterial('Living_WarmSkin', 0xf2bca1, 0.52, 0.0, shaders, 0.045, {
    warmSkinWrap: 0.85,
  });
  const rosyCheek = createWinterNodeMaterial('Living_RosyCheek', 0xe28c84, 0.56, 0.0, shaders, 0.04, {
    warmSkinWrap: 0.82,
  });
  const santaVelvet = createWinterNodeMaterial('Living_SantaVelvet', 0xa61020, 0.72, 0.02, shaders, 0.10, {
    normalMap: texPack.velvetNormal,
    normalScale: 0.30,
    woolGrain: texPack.velvetGrain,
    grainRepeat: [5.0, 5.0],
    grainContrast: 0.22,
    snowDust: 0.20,
    velvetTint: [0.82, 0.15, 0.18],
  });
  const fauxFur = createWinterNodeMaterial('Living_FauxFur', 0xf4f7fc, 0.92, 0.0, shaders, 0.12, {
    normalMap: texPack.furNormal,
    normalScale: 0.52,
    woolGrain: texPack.furGrain,
    grainRepeat: [4.0, 4.0],
    grainContrast: 0.22,
    fuzzTint: [0.92, 0.95, 1.0],
  });
  const coatBurgundy = createWinterNodeMaterial('Living_CoatBurgundy', 0x6e1c2b, 0.82, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.36,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatForest = createWinterNodeMaterial('Living_CoatForest', 0x1e4a35, 0.82, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.36,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatNavy = createWinterNodeMaterial('Living_CoatNavy', 0x1c2d4a, 0.80, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.36,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatCamel = createWinterNodeMaterial('Living_CoatCamel', 0xa0703e, 0.84, 0.01, shaders, 0.08, {
    normalMap: texPack.woolNormal,
    normalScale: 0.36,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const coatCharcoal = createWinterNodeMaterial('Living_CoatCharcoal', 0x2a2d34, 0.82, 0.03, shaders, 0.08, {
    normalMap: texPack.woolNormal,
    normalScale: 0.34,
    woolGrain: texPack.woolGrain,
    snowDust: 0.18,
  });
  const coatPlum = createWinterNodeMaterial('Living_CoatPlum', 0x51244a, 0.82, 0.02, shaders, 0.09, {
    normalMap: texPack.woolNormal,
    normalScale: 0.36,
    woolGrain: texPack.woolGrain,
    snowDust: 0.22,
  });
  const scarfCrimson = createWinterNodeMaterial('Living_ScarfCrimson', 0xc42536, 0.88, 0.0, shaders, 0.09, {
    normalMap: texPack.knitNormal,
    normalScale: 0.44,
    woolGrain: texPack.knitGrain,
    grainRepeat: [4.0, 5.0],
    grainContrast: 0.26,
    fuzzTint: [0.85, 0.24, 0.28],
  });
  const scarfCreamGold = createWinterNodeMaterial('Living_ScarfCreamGold', 0xecd59e, 0.86, 0.0, shaders, 0.08, {
    normalMap: texPack.knitNormal,
    normalScale: 0.44,
    woolGrain: texPack.knitGrain,
    grainRepeat: [4.0, 5.0],
    grainContrast: 0.24,
    fuzzTint: [0.95, 0.88, 0.68],
  });
  const scarfEmerald = createWinterNodeMaterial('Living_ScarfEmerald', 0x1f6e48, 0.86, 0.0, shaders, 0.08, {
    normalMap: texPack.knitNormal,
    normalScale: 0.44,
    woolGrain: texPack.knitGrain,
    grainRepeat: [4.0, 5.0],
    grainContrast: 0.26,
    fuzzTint: [0.22, 0.65, 0.42],
  });
  const scarfSapphire = createWinterNodeMaterial('Living_ScarfSapphire', 0x265ca3, 0.86, 0.0, shaders, 0.08, {
    normalMap: texPack.knitNormal,
    normalScale: 0.44,
    woolGrain: texPack.knitGrain,
    grainRepeat: [4.0, 5.0],
    grainContrast: 0.26,
    fuzzTint: [0.28, 0.56, 0.88],
  });
  const carrotOrange = createWinterNodeMaterial('Living_CarrotOrange', 0xeb6e1a, 0.62, 0.0, shaders, 0.06);
  const hairGolden = createWinterNodeMaterial('Living_HairGolden', 0xd1a45c, 0.68, 0.04, shaders, 0.06);
  const beardWhite = createWinterNodeMaterial('Living_BeardWhite', 0xf3f5fa, 0.88, 0.0, shaders, 0.12, {
    normalMap: texPack.furNormal,
    normalScale: 0.48,
    woolGrain: texPack.furGrain,
    grainRepeat: [4.0, 4.0],
    grainContrast: 0.20,
    fuzzTint: [0.95, 0.96, 1.0],
  });
  const parchment = createWinterNodeMaterial('Living_Parchment', 0xf4e8cb, 0.85, 0.0, shaders, 0.05);
  const darkLeather = createWinterNodeMaterial('Living_DarkLeather', 0x1c1919, 0.36, 0.08, shaders, 0.07, {
    normalMap: texPack.leatherNormal,
    normalScale: 0.24,
  });
  const burlap = createWinterNodeMaterial('Living_BurlapSack', 0x9b774c, 0.94, 0.0, shaders, 0.06, {
    normalMap: texPack.woolNormal,
    normalScale: 0.44,
  });
  const pretzelGold = createWinterNodeMaterial('Living_PretzelGold', 0xc97f26, 0.44, 0.02, shaders, 0.05);
  const paddleWhite = createWinterNodeMaterial('Living_PaddleWhite', 0xf3f6fb, 0.72, 0.0, shaders, 0.09);

  const all: THREE.Material[] = [
    victorianVertex,
    victorianKnit,
    victorianFur,
    victorianHead,
    eyeGloss,
    eyeSclera,
    spectacleLens,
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
    victorianKnit,
    victorianFur,
    victorianHead,
    eyeGloss,
    eyeSclera,
    spectacleLens,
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
    texPack,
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
  skinned: SkinnedCharacterHandle | null;
  pelvisPivot: THREE.Group;
  torsoPivot: THREE.Group;
  hemPivot: THREE.Group | null;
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
  legLength: number;
  isLady: boolean;
  isChild: boolean;
  prop: HeldPropKind;
  baseArmLX: number;
  baseArmLY: number;
  baseArmLZ: number;
  baseElbowLX: number;
  baseArmRX: number;
  baseArmRY: number;
  baseArmRZ: number;
  baseElbowRX: number;
  // Facial & expressive state (zero per-frame heap allocations)
  blinkShut: number;
  jawOpen: number;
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
  // Secondary spring coat-tail / skirt hem sway physics state (zero heap allocations)
  hemPitch: number;
  hemPitchVel: number;
  hemRoll: number;
  hemRollVel: number;
}

interface SantaActor {
  root: THREE.Group;
  skinned: SkinnedCharacterHandle | null;
  pelvisPivot: THREE.Group;
  torsoPivot: THREE.Group;
  headPivot: THREE.Group;
  hatTailPivot: THREE.Group;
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
  headRoll: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  laughTimer: number;
  breathTimer: number;
  blinkTimer: number;
  blinkShut: number;
  jawOpen: number;
  stanceSide: number;
  stanceShift: number;
  stanceTimer: number;
  giftIndex: number;
  // Secondary spring-damped bell wrist & drooping hat-tail physics (zero heap allocations)
  bellPitch: number;
  bellPitchVel: number;
  bellRoll: number;
  bellRollVel: number;
  prevBellDriveX: number;
  prevBellDriveZ: number;
  hatTipPitch: number;
  hatTipPitchVel: number;
  hatTipRoll: number;
  hatTipRollVel: number;
  prevHeadPitch: number;
  prevHeadYaw: number;
  waveBlend: number;
  springInit: boolean;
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
  headRoll: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  breathTimer: number;
  blinkTimer: number;
  greetTimer: number;
  customerBlend: number;
  role: 'gluhwein' | 'ornaments' | 'toys' | 'bakery' | 'lanterns' | 'station';
}

interface CarolerActor {
  rig: PersonRig;
  position: THREE.Vector3;
  baseYaw: number;
  phase: number;
  voiceIndex: number;
  headYaw: number;
  headPitch: number;
  headRoll: number;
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
  headRoll: number;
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
  coupleMateIndex: number; // symmetric mate index for BOTH leader & follower (-1 if solo)
  isChild: boolean;
  phase: number;
  stridePhase: number;
  walkBlend: number;
  speedScale: number; // smooth anticipation / deceleration multiplier [0..1]
  prevSpeed: number;
  forwardAccel: number;
  pauseTimer: number;
  pauseCooldown: number;
  pauseActivity: PauseActivity;
  pauseLookX: number;
  pauseLookZ: number;
  settleTimer: number; // subtle deceleration settle-bob duration
  avoidOffset: number;
  currentYaw: number;
  prevYaw: number;
  yawVel: number;
  turnBank: number; // smooth lean-into-turns bank angle
  headYaw: number;
  headPitch: number;
  headRoll: number;
  gazeYaw: number;
  gazePitch: number;
  gazeHoldTimer: number;
  // Living couple conversation micro-story state (zero heap allocations)
  chatTimer: number;
  chatCooldown: number;
  chatSpeaking: boolean;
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
  private readonly characterPack: CharacterPack | null;
  private readonly charMatLib: CharacterMaterialLibrary | null;
  private readonly skinnedHandles: SkinnedCharacterHandle[] = [];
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
  private carolerLastPhraseIndex = -1;
  private readonly passengers: PassengerActor[] = [];
  private engineerRig!: PersonRig;
  private engineerBaseY = 1.02;
  private engineerBlinkTimer = 2.1;
  private engineerHeadYaw = 0.08;
  private engineerHeadPitch = 0;
  private engineerHeadRoll = 0;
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
    this.characterPack = config.characterPack ?? null;

    this.geos = createSharedGeometries();
    this.mats = createVictorianMaterials(this.shaders);
    this.charMatLib = this.characterPack
      ? new CharacterMaterialLibrary(this.shaders, this.mats.texPack)
      : null;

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

    for (let i = 0; i < this.skinnedHandles.length; i++) {
      this.skinnedHandles[i].dispose();
    }
    this.skinnedHandles.length = 0;
    this.charMatLib?.dispose();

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

  private buildSantaGiftSackAndRegistration(
    root: THREE.Group,
    sx: number,
    sy: number,
    sz: number,
  ): void {
    // --- Overstuffed Open-Mouthed Burlap Gift Sack right beside Santa's boot ---
    const sackGroup = new THREE.Group();
    sackGroup.name = 'Santa_GiftSack';
    sackGroup.position.set(0.62, 0, 0.22);
    sackGroup.rotation.y = -0.35;
    root.add(sackGroup);

    const sackB = new SculptBucket();
    const sackInnerB = new SculptBucket();
    const sackRopeB = new SculptBucket();
    const sackRibbonB = new SculptBucket();
    sackB.add(this.geos.santaSackGeo, 0, 0, 0, 1.0, 1.0, 0.94);
    sackInnerB.add(this.geos.cyl12, 0, 0.665, 0, 0.175, 0.025, 0.165);
    sackRopeB.add(this.geos.torusThick, 0, 0.685, 0, 0.214, 0.202, 0.132, Math.PI * 0.5, 0, 0);

    const sackMesh = this.createTrackedMesh(sackB, this.mats.burlap, 'Santa_SackBody', false, false, true);
    const sackInnerMesh = this.createTrackedMesh(sackInnerB, this.mats.darkLeather, 'Santa_SackInterior', false, false, true);
    const ropeMesh = this.createTrackedMesh(sackRopeB, this.mats.santaVelvet, 'Santa_SackRope', false, false, true);
    if (sackMesh) sackGroup.add(sackMesh);
    if (sackInnerMesh) sackGroup.add(sackInnerMesh);
    if (ropeMesh) sackGroup.add(ropeMesh);

    const palette = this.shaders.materials.giftWrapPalette;
    const sackGifts: Array<[number, number, number, number, number, number, number, number]> = [
      [-0.075, 0.79, 0.035, 0.185, 0.21, 0.165, 0.16, 0.28],
      [0.095, 0.78, -0.025, 0.175, 0.22, 0.160, -0.18, -0.24],
      [0.008, 0.87, -0.045, 0.155, 0.17, 0.150, 0.10, -0.15],
      [0.44, 0.12, 0.24, 0.25, 0.24, 0.21, 0, 0.42],
      [-0.36, 0.10, 0.34, 0.21, 0.20, 0.19, 0, -0.35],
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

  private buildSantaClaus(): void {
    const sx = -4.2;
    const sz = 7.6;
    const sy = this.world.groundSampler(sx, sz).height;
    const baseYaw = Math.atan2(0 - sx, 11.5 - sz); // facing South-East toward (0, 11.5)

    // Blender-sculpted 28-bone SkinnedMesh Hero Santa when characters.glb is loaded
    if (this.characterPack && this.charMatLib) {
      const skinned = cloneSkinnedCharacter(this.characterPack, this.charMatLib, {
        name: 'Hero_SantaClaus',
        archetype: 'santa',
        coatColor: 0xa61020,
        hatColor: 0xa61020,
        hatBandColor: 0x1b5c26, // festive evergreen holly leaves on cap!
        skinColor: 0xf6cfb9,
        beardColor: 0xf4f6fb,
        mittenColor: 0x1d2d20,
        trouserColor: 0x860e1a,
        scale: 1.0,
        castShadow: true, // Strictly 1 shadow-casting coat SkinnedMesh
      });
      this.skinnedHandles.push(skinned);

      const root = skinned.root;
      root.position.set(sx, sy, sz);
      root.rotation.y = baseYaw;
      this.group.add(root);

      // Mount gleaming brass sleigh handbell directly onto Santa's right mitten socket!
      const bellPivot = new THREE.Group();
      bellPivot.name = 'Santa_BellPivot';
      bellPivot.position.set(0.0, -0.018, 0.0);
      skinned.handMountR.add(bellPivot);
      {
        const bellWoodB = new SculptBucket();
        const bellBrassB = new SculptBucket();
        bellWoodB.add(this.geos.cyl8, 0, -0.005, 0.042, 0.017, 0.135, 0.017, Math.PI * 0.48, 0, 0);
        bellBrassB.add(this.geos.taperSkirt, 0, -0.015, 0.162, 0.082, 0.142, 0.082, -Math.PI * 0.52, 0, 0);
        bellBrassB.add(this.geos.torusThin, 0, -0.020, 0.228, 0.078, 0.078, 0.078, -0.03, 0, 0);
        bellBrassB.add(this.geos.sphere8, 0, -0.020, 0.214, 0.021, 0.021, 0.021);
        const mHandle = this.createTrackedMesh(bellWoodB, this.mats.darkLeather, 'Santa_BellHandle', false, false, true);
        const mBell = this.createTrackedMesh(bellBrassB, this.shaders.materials.brushedBrass, 'Santa_BrassBell', false, false, true);
        if (mHandle) bellPivot.add(mHandle);
        if (mBell) bellPivot.add(mBell);
      }

      this.buildSantaGiftSackAndRegistration(root, sx, sy, sz);

      // Lightweight non-rendered Euler state carriers matching SantaActor interface
      const pelvisPivot = new THREE.Group();
      const torsoPivot = new THREE.Group();
      const headPivot = new THREE.Group();
      const hatTailPivot = new THREE.Group();
      const eyelidPivot = new THREE.Group();
      const armL = new THREE.Group();
      const elbowL = new THREE.Group();
      const armR = new THREE.Group();
      const elbowR = new THREE.Group();
      armL.rotation.set(-0.14, -0.36, 0.14);
      elbowL.rotation.set(-0.88, 0, 0);
      armR.rotation.set(-0.22, 0.04, -0.10);
      elbowR.rotation.set(-0.78, 0, 0);

      this.santa = {
        root,
        skinned,
        pelvisPivot,
        torsoPivot,
        headPivot,
        hatTailPivot,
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
        headRoll: 0,
        gazeYaw: 0,
        gazePitch: 0,
        gazeHoldTimer: 2.2,
        laughTimer: 0,
        breathTimer: 0.9,
        blinkTimer: 1.7,
        blinkShut: 0,
        jawOpen: 0,
        stanceSide: 1,
        stanceShift: 0.35,
        stanceTimer: 5.8,
        giftIndex: 0,
        bellPitch: 0,
        bellPitchVel: 0,
        bellRoll: 0,
        bellRollVel: 0,
        prevBellDriveX: 0,
        prevBellDriveZ: 0,
        hatTipPitch: 0,
        hatTipPitchVel: 0,
        hatTipRoll: 0,
        hatTipRollVel: 0,
        prevHeadPitch: 0,
        prevHeadYaw: 0,
        waveBlend: 0,
        springInit: false,
      };
      return;
    }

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

    // Sculpted plush crimson velvet Santa robe (softly pleated hem, jolly round belly & tailored waist recess)
    velvetB.add(this.geos.santaCoat, 0, -0.50, 0, 1.04, 1.02, 1.08);
    // Father Christmas plush crimson velvet shoulder capelet mantle + seamless rounded deltoid shoulder domes
    velvetB.add(this.geos.santaCapelet, 0, 0.405, 0, 0.94, 0.96, 0.98);
    velvetB.add(this.geos.sphere12, -0.228, 0.542, 0.006, 0.104, 0.094, 0.098);
    velvetB.add(this.geos.sphere12, 0.228, 0.542, 0.006, 0.104, 0.094, 0.098);

    // Plush curly shearling faux-fur bottom hem, shoulder capelet border, continuous vertical placket & collar
    furB.add(this.geos.torusThick, 0, -0.485, 0, 0.368, 0.388, 0.168, Math.PI * 0.5, 0, 0);
    furB.add(this.geos.torusThin, 0, 0.408, 0, 0.328, 0.346, 0.155, Math.PI * 0.5, 0, 0);
    furB.add(this.geos.santaPlacket, 0, 0, 0, 1, 1, 1);
    // Snug plush winter fur collar framing Santa's cascading layered beard
    furB.add(this.geos.torusThick, 0, 0.615, 0.012, 0.188, 0.180, 0.148, Math.PI * 0.5, 0, 0);

    // Broad pebbled black leather belt cinched into the waist recess + beveled golden brass buckle frame
    leatherB.add(this.geos.cyl12, 0, 0.22, 0.005, 0.326, 0.105, 0.336);
    leatherB.add(this.geos.box, 0.115, 0.22, 0.332, 0.028, 0.118, 0.032, 0, 0.32, 0); // leather belt keeper loop
    leatherB.add(this.geos.box, 0.168, 0.22, 0.312, 0.085, 0.082, 0.022, 0, 0.48, 0); // tucked leather belt tongue
    // 4-bar beveled brass buckle frame + corner rivet studs (zero z-fighting against dark belt!)
    brassB.add(this.geos.box, 0, 0.282, 0.348, 0.156, 0.024, 0.026); // top bar
    brassB.add(this.geos.box, 0, 0.158, 0.348, 0.156, 0.024, 0.026); // bottom bar
    brassB.add(this.geos.box, -0.066, 0.22, 0.348, 0.024, 0.146, 0.026); // right bar
    brassB.add(this.geos.box, 0.066, 0.22, 0.348, 0.024, 0.146, 0.026); // left bar
    brassB.add(this.geos.box, 0.018, 0.22, 0.354, 0.056, 0.016, 0.016); // brass prong
    for (const sxB of [-0.066, 0.066]) {
      for (const syB of [0.158, 0.282]) {
        brassB.add(this.geos.sphere6, sxB, syB, 0.360, 0.012, 0.012, 0.008);
      }
    }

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

    // --- Articulated Sculpted Santa Head (expressive face, sclera+twinkling eyes, layered beard, brass spectacles, spring hat tail) ---
    const headPivot = new THREE.Group();
    headPivot.name = 'Santa_Head';
    headPivot.position.set(0, 0.635, 0.015); // tucked warmly onto plush fur collar
    torsoPivot.add(headPivot);

    const hSkinB = new SculptBucket();
    const hCheekB = new SculptBucket();
    const hScleraB = new SculptBucket();
    const hEyeB = new SculptBucket();
    const hBrassB = new SculptBucket();
    const hLensB = new SculptBucket();
    const hBeardB = new SculptBucket();
    const hVelvetB = new SculptBucket();
    const hFurB = new SculptBucket();
    const hHollyB = new SculptBucket();
    const hBerryB = new SculptBucket();

    // Sculpted neck, fuller grandfatherly head, sculpted nose bridge & nostrils, subtle smile-lifted under-eye cheeks
    hSkinB.add(this.geos.neckLathe, 0, -0.025, 0, 1.32, 0.78, 1.28);
    hSkinB.add(this.geos.headSculpt, 0, 0.032, 0.01, 1.32, 1.18, 1.34);
    hSkinB.add(this.geos.capsule8, 0, 0.186, 0.118, 0.015, 0.024, 0.017, -0.24, 0, 0); // nose bridge
    hSkinB.add(this.geos.sphere6, -0.014, 0.163, 0.123, 0.010, 0.0085, 0.010); // right nostril wing
    hSkinB.add(this.geos.sphere6, 0.014, 0.163, 0.123, 0.010, 0.0085, 0.010); // left nostril wing
    hSkinB.add(this.geos.sphere8, -0.044, 0.175, 0.104, 0.024, 0.012, 0.012, 0, 0.18, 0.10); // joyful lower eye crinkle
    hSkinB.add(this.geos.sphere8, 0.044, 0.175, 0.104, 0.024, 0.012, 0.012, 0, -0.18, -0.10);

    // Warm winter-pink ears peeking beneath silver curls, rosy nose tip, joyful cheekbones & warm smiling lower lip
    hCheekB.add(this.geos.sphere8, -0.112, 0.174, -0.004, 0.017, 0.029, 0.015, 0, -0.20, 0.08); // right winter-pink ear
    hCheekB.add(this.geos.sphere8, 0.112, 0.174, -0.004, 0.017, 0.029, 0.015, 0, 0.20, -0.08); // left winter-pink ear
    hCheekB.add(this.geos.sphere8, 0, 0.166, 0.132, 0.021, 0.018, 0.021); // cherry-warm nose tip
    hCheekB.add(this.geos.sphere8, -0.065, 0.156, 0.104, 0.034, 0.022, 0.016, 0, 0.36, 0); // rosy right cheek
    hCheekB.add(this.geos.sphere8, 0.065, 0.156, 0.104, 0.034, 0.022, 0.016, 0, -0.36, 0); // rosy left cheek
    hCheekB.add(this.geos.capsule8, 0, 0.120, 0.114, 0.010, 0.024, 0.010, 0, 0, Math.PI * 0.5); // affectionate smiling lower lip!

    // Warm ivory eye sclera framing glossy twinkling dark irises (double lantern catchlight!)
    hScleraB.add(this.geos.sphere8, -0.041, 0.196, 0.102, 0.018, 0.015, 0.011);
    hScleraB.add(this.geos.sphere8, 0.041, 0.196, 0.102, 0.018, 0.015, 0.011);
    hEyeB.add(this.geos.sphere8, -0.041, 0.196, 0.110, 0.0138, 0.0145, 0.0115);
    hEyeB.add(this.geos.sphere8, 0.041, 0.196, 0.110, 0.0138, 0.0145, 0.0115);

    // Refined brass-trimmed half-moon / round spectacles with curved bridge arch, temple hinges, ear hooks & glass lenses!
    hBrassB.add(this.geos.torusThin, -0.043, 0.190, 0.128, 0.0265, 0.0235, 0.014);
    hBrassB.add(this.geos.torusThin, 0.043, 0.190, 0.128, 0.0265, 0.0235, 0.014);
    hBrassB.add(this.geos.torusThin, 0, 0.193, 0.130, 0.018, 0.012, 0.012, 0, 0, 0); // sculpted curved nose saddle
    hBrassB.add(this.geos.sphere6, -0.071, 0.191, 0.124, 0.005, 0.005, 0.005); // brass temple hinge R
    hBrassB.add(this.geos.sphere6, 0.071, 0.191, 0.124, 0.005, 0.005, 0.005); // brass temple hinge L
    hBrassB.add(this.geos.box, -0.088, 0.191, 0.064, 0.0045, 0.0045, 0.126, 0, -0.26, 0); // earpiece R
    hBrassB.add(this.geos.box, 0.088, 0.191, 0.064, 0.0045, 0.0045, 0.126, 0, 0.26, 0); // earpiece L
    hBrassB.add(this.geos.capsule8, -0.108, 0.180, -0.006, 0.004, 0.020, 0.004, 0.45, 0, 0); // ear hook R
    hBrassB.add(this.geos.capsule8, 0.108, 0.180, -0.006, 0.004, 0.020, 0.004, 0.45, 0, 0); // ear hook L
    hLensB.add(this.geos.cyl12, -0.043, 0.190, 0.128, 0.024, 0.002, 0.021, Math.PI * 0.5, 0, 0);
    hLensB.add(this.geos.cyl12, 0.043, 0.190, 0.128, 0.024, 0.002, 0.021, Math.PI * 0.5, 0, 0);

    // Fuller sculpted multi-layered cascading snow-white curly beard, handlebar mustache & 2-segment arched brows!
    hBeardB.add(this.geos.sphere12, 0, 0.056, 0.112, 0.116, 0.112, 0.088); // lush central upper beard
    hBeardB.add(this.geos.sphere8, -0.084, 0.124, 0.072, 0.062, 0.072, 0.062); // cheek-merging whisker lock R
    hBeardB.add(this.geos.sphere8, 0.084, 0.124, 0.072, 0.062, 0.072, 0.062); // cheek-merging whisker lock L
    hBeardB.add(this.geos.sphere8, -0.076, 0.066, 0.090, 0.064, 0.074, 0.060); // sculpted jaw wave curl R
    hBeardB.add(this.geos.sphere8, 0.076, 0.066, 0.090, 0.064, 0.074, 0.060); // sculpted jaw wave curl L
    hBeardB.add(this.geos.sphere8, -0.058, -0.008, 0.112, 0.064, 0.078, 0.058, 0, 0.15, 0.18); // mid-tier wave curl R
    hBeardB.add(this.geos.sphere8, 0.058, -0.008, 0.112, 0.064, 0.078, 0.058, 0, -0.15, -0.18); // mid-tier wave curl L
    hBeardB.add(this.geos.sphere12, 0, -0.016, 0.126, 0.074, 0.084, 0.062); // fuller central wave
    hBeardB.add(this.geos.sphere8, -0.044, -0.068, 0.118, 0.054, 0.068, 0.052, 0, 0.1, 0.22); // lower layered lock R
    hBeardB.add(this.geos.sphere8, 0.044, -0.068, 0.118, 0.054, 0.068, 0.052, 0, -0.1, -0.22); // lower layered lock L
    hBeardB.add(this.geos.sphere8, 0, -0.094, 0.126, 0.068, 0.082, 0.056); // tapered curling tip
    // Fuller sweeping handlebar mustache with sculpted central dip & playfully upturned curled wingtips!
    hBeardB.add(this.geos.sphere8, 0, 0.147, 0.132, 0.022, 0.016, 0.020);
    hBeardB.add(this.geos.capsule8, -0.045, 0.143, 0.132, 0.024, 0.044, 0.023, 0, 0.20, 1.24);
    hBeardB.add(this.geos.capsule8, 0.045, 0.143, 0.132, 0.024, 0.044, 0.023, 0, -0.20, -1.24);
    hBeardB.add(this.geos.capsule8, -0.084, 0.139, 0.116, 0.017, 0.028, 0.016, 0, 0.44, 2.02); // upturned handlebar tip R
    hBeardB.add(this.geos.capsule8, 0.084, 0.139, 0.116, 0.017, 0.028, 0.016, 0, -0.44, -2.02); // upturned handlebar tip L
    // Expressive 2-segment arched snow-white eyebrows + lush silver curls framing temples & nape
    hBeardB.add(this.geos.capsule8, -0.032, 0.224, 0.113, 0.013, 0.022, 0.013, 0, 0.10, 1.28);
    hBeardB.add(this.geos.capsule8, -0.056, 0.222, 0.104, 0.011, 0.020, 0.011, 0, 0.34, 1.72);
    hBeardB.add(this.geos.capsule8, 0.032, 0.224, 0.113, 0.013, 0.022, 0.013, 0, -0.10, -1.28);
    hBeardB.add(this.geos.capsule8, 0.056, 0.222, 0.104, 0.011, 0.020, 0.011, 0, -0.34, -1.72);
    hBeardB.add(this.geos.sphere8, 0, 0.158, -0.092, 0.122, 0.088, 0.076);
    hBeardB.add(this.geos.sphere8, -0.092, 0.154, -0.050, 0.060, 0.066, 0.064);
    hBeardB.add(this.geos.sphere8, 0.092, 0.154, -0.050, 0.060, 0.066, 0.064);
    hBeardB.add(this.geos.sphere8, -0.058, 0.110, -0.104, 0.054, 0.052, 0.052);
    hBeardB.add(this.geos.sphere8, 0.058, 0.110, -0.104, 0.054, 0.052, 0.052);

    // Plush curly shearling headband + velvet cap dome + festive holly sprig & twin berries
    hFurB.add(this.geos.torusThick, 0, 0.252, -0.004, 0.124, 0.130, 0.134, Math.PI * 0.5, 0, 0);
    hVelvetB.add(this.geos.hemi10, 0, 0.248, -0.004, 0.124, 0.122, 0.128);
    hHollyB.add(this.geos.cone8, -0.108, 0.278, 0.092, 0.022, 0.068, 0.010, 0.35, -0.45, 0.72);
    hHollyB.add(this.geos.cone8, -0.082, 0.292, 0.106, 0.020, 0.062, 0.010, 0.25, -0.20, 0.22);
    hBerryB.add(this.geos.sphere6, -0.098, 0.264, 0.118, 0.012, 0.012, 0.012);
    hBerryB.add(this.geos.sphere6, -0.084, 0.268, 0.124, 0.011, 0.011, 0.011);

    const headParts: Array<THREE.Mesh | null> = [
      this.createTrackedMesh(hSkinB, this.mats.skin, 'Santa_HeadSkin', false, false, true),
      this.createTrackedMesh(hCheekB, this.mats.rosyCheek, 'Santa_Cheeks', false, false, true),
      this.createTrackedMesh(hScleraB, this.mats.eyeSclera, 'Santa_EyeSclera', false, false, false),
      this.createTrackedMesh(hEyeB, this.mats.eyeGloss, 'Santa_Eyes', false, false, false),
      this.createTrackedMesh(hBrassB, this.shaders.materials.brushedBrass, 'Santa_Spectacles', false, false, false),
      this.createTrackedMesh(hLensB, this.mats.spectacleLens, 'Santa_SpectacleLenses', false, false, false),
      this.createTrackedMesh(hBeardB, this.mats.beardWhite, 'Santa_Beard', false, false, true),
      this.createTrackedMesh(hVelvetB, this.mats.santaVelvet, 'Santa_Hat', false, false, true),
      this.createTrackedMesh(hFurB, this.mats.fauxFur, 'Santa_HatFur', false, false, true),
      this.createTrackedMesh(hHollyB, this.shaders.materials.firNeedles, 'Santa_HatHolly', false, false, true),
      this.createTrackedMesh(hBerryB, this.mats.scarfCrimson, 'Santa_HatBerries', false, false, false),
    ];
    for (const m of headParts) {
      if (m) headPivot.add(m);
    }

    // Secondary spring-articulated drooping velvet cap tail & fluffy snow-white pom-pom!
    const hatTailPivot = new THREE.Group();
    hatTailPivot.name = 'Santa_HatTailPivot';
    hatTailPivot.position.set(0.01, 0.335, -0.025);
    headPivot.add(hatTailPivot);
    {
      const tailVelB = new SculptBucket();
      const pomFurB = new SculptBucket();
      tailVelB.add(this.geos.santaHatTail, 0, 0, 0, 1.04, 1.0, 1.04);
      pomFurB.add(this.geos.sphere12, 0.222, -0.104, -0.146, 0.056, 0.056, 0.056);
      const mTail = this.createTrackedMesh(tailVelB, this.mats.santaVelvet, 'Santa_HatTail', false, false, true);
      const mPom = this.createTrackedMesh(pomFurB, this.mats.fauxFur, 'Santa_HatPomPom', false, false, true);
      if (mTail) hatTailPivot.add(mTail);
      if (mPom) hatTailPivot.add(mPom);
    }

    // Animated Santa blinking eyelids (hidden 96% of frames -> zero draw call overhead!)
    const eyelidPivot = new THREE.Group();
    eyelidPivot.name = 'Santa_Eyelids';
    eyelidPivot.position.set(0, 0.197, 0.111);
    eyelidPivot.visible = false;
    headPivot.add(eyelidPivot);
    {
      const lidB = new SculptBucket();
      lidB.add(this.geos.sphere8, -0.041, 0, 0, 0.0195, 0.0165, 0.0145);
      lidB.add(this.geos.sphere8, 0.041, 0, 0, 0.0195, 0.0165, 0.0145);
      const lidMesh = this.createTrackedMesh(lidB, this.mats.skin, 'Santa_EyelidMesh', false, false, false);
      if (lidMesh) eyelidPivot.add(lidMesh);
    }

    // --- 2-Segment Articulated Left Arm (+X side: shoulder -> elbow -> gold piping, curly fur cuff & winter mitten) ---
    const armL = new THREE.Group();
    armL.name = 'Santa_ArmL';
    armL.position.set(0.256, 0.540, 0.008);
    torsoPivot.add(armL);
    {
      const uVelB = new SculptBucket();
      uVelB.add(this.geos.sphere12, 0, 0.006, 0, 0.090, 0.086, 0.090); // seamless rounded deltoid cap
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
      const fBrassB = new SculptBucket();
      const fMitB = new SculptBucket();
      fVelB.add(this.geos.sphere8, 0, 0, 0, 0.064, 0.064, 0.064);
      fVelB.add(this.geos.sleeveForearm, 0, 0, 0, 1.24, 1.04, 1.24);
      fBrassB.add(this.geos.torusThin, 0, -0.194, 0, 0.062, 0.062, 0.045, Math.PI * 0.5, 0, 0);
      fFurB.add(this.geos.torusThick, 0, -0.228, 0, 0.070, 0.070, 0.086, Math.PI * 0.5, 0, 0);
      fMitB.add(this.geos.sphere8, 0, -0.285, 0.01, 0.058, 0.072, 0.048);
      fMitB.add(this.geos.capsule8, -0.042, -0.268, 0.025, 0.022, 0.036, 0.022, 0.25, 0, 0.55); // sculpted thumb
      const m1 = this.createTrackedMesh(fVelB, this.mats.santaVelvet, 'Santa_ArmL_Forearm', false, false, true);
      const m2 = this.createTrackedMesh(fFurB, this.mats.fauxFur, 'Santa_ArmL_Cuff', false, false, true);
      const m3 = this.createTrackedMesh(fMitB, this.mats.darkLeather, 'Santa_ArmL_Mitten', false, false, true);
      const m4 = this.createTrackedMesh(fBrassB, this.shaders.materials.brushedBrass, 'Santa_ArmL_CuffPiping', false, false, true);
      if (m1) elbowL.add(m1);
      if (m2) elbowL.add(m2);
      if (m3) elbowL.add(m3);
      if (m4) elbowL.add(m4);
    }

    // --- 2-Segment Articulated Right Arm (-X side: shoulder -> elbow -> wrist-pivoted brass sleigh handbell!) ---
    const armR = new THREE.Group();
    armR.name = 'Santa_ArmR';
    armR.position.set(-0.256, 0.540, 0.008);
    torsoPivot.add(armR);
    {
      const uVelB = new SculptBucket();
      uVelB.add(this.geos.sphere12, 0, 0.006, 0, 0.090, 0.086, 0.090); // seamless rounded deltoid cap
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
      const fBrassB = new SculptBucket();
      const fMitB = new SculptBucket();
      fVelB.add(this.geos.sphere8, 0, 0, 0, 0.064, 0.064, 0.064);
      fVelB.add(this.geos.sleeveForearm, 0, 0, 0, 1.24, 1.04, 1.24);
      fBrassB.add(this.geos.torusThin, 0, -0.194, 0, 0.062, 0.062, 0.045, Math.PI * 0.5, 0, 0);
      fFurB.add(this.geos.torusThick, 0, -0.228, 0, 0.070, 0.070, 0.086, Math.PI * 0.5, 0, 0);
      fMitB.add(this.geos.sphere8, 0, -0.285, 0.01, 0.058, 0.072, 0.048);
      fMitB.add(this.geos.capsule8, 0.042, -0.268, 0.025, 0.022, 0.036, 0.022, 0.25, 0, -0.55); // sculpted thumb
      const m1 = this.createTrackedMesh(fVelB, this.mats.santaVelvet, 'Santa_ArmR_Forearm', false, false, true);
      const m2 = this.createTrackedMesh(fFurB, this.mats.fauxFur, 'Santa_ArmR_Cuff', false, false, true);
      const m3 = this.createTrackedMesh(fMitB, this.mats.darkLeather, 'Santa_ArmR_Mitten', false, false, true);
      const m4 = this.createTrackedMesh(fBrassB, this.shaders.materials.brushedBrass, 'Santa_ArmR_CuffPiping', false, false, true);
      if (m1) elbowR.add(m1);
      if (m2) elbowR.add(m2);
      if (m3) elbowR.add(m3);
      if (m4) elbowR.add(m4);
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

    this.buildSantaGiftSackAndRegistration(root, sx, sy, sz);

    this.santa = {
      root,
      skinned: null,
      pelvisPivot,
      torsoPivot,
      headPivot,
      hatTailPivot,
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
      headRoll: 0,
      gazeYaw: 0,
      gazePitch: 0,
      gazeHoldTimer: 2.2,
      laughTimer: 0,
      breathTimer: 0.9,
      blinkTimer: 1.7,
      blinkShut: 0,
      jawOpen: 0,
      stanceSide: 1,
      stanceShift: 0.35,
      stanceTimer: 5.8,
      giftIndex: 0,
      bellPitch: 0,
      bellPitchVel: 0,
      bellRoll: 0,
      bellRollVel: 0,
      prevBellDriveX: 0,
      prevBellDriveZ: 0,
      hatTipPitch: 0,
      hatTipPitchVel: 0,
      hatTipRoll: 0,
      hatTipRollVel: 0,
      prevHeadPitch: 0,
      prevHeadYaw: 0,
      waveBlend: 0,
      springInit: false,
    };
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

  private createSkinnedVictorianPerson(opts: VictorianPersonOptions): PersonRig {
    const pack = this.characterPack!;
    const matLib = this.charMatLib!;
    const isLady = opts.archetype === 'lady';
    const isChild = opts.archetype === 'child';

    const glbArchetype: CharacterArchetypeKey = isLady
      ? 'lady'
      : isChild
        ? 'child'
        : 'gentleman';

    // Arch_Child is already sculpted at 1.23m tall in characters.glb (normalize procedural 0.66..0.70 scale!)
    const rigScale = isChild
      ? (opts.scale ?? 0.68) / 0.68
      : (opts.scale ?? 1.0);

    // Subtle deterministic warm winter skin-tone variety across the 26 Victorian townsfolk
    let nameHash = 0;
    for (let i = 0; i < opts.name.length; i++) {
      nameHash = ((nameHash * 31) + opts.name.charCodeAt(i)) >>> 0;
    }
    const SKIN_PALETTE = [0xf4d2c0, 0xeec6b1, 0xf7dacb, 0xe7bda7, 0xf1ccb8];
    const skinHex = opts.skinColor ?? SKIN_PALETTE[nameHash % SKIN_PALETTE.length];

    // Contrasting bespoke Victorian brocade waistcoat for Gentlemen/Artisans/Conductors
    const coatR = (opts.coatColor >> 16) & 255;
    const coatB = opts.coatColor & 255;
    const waistcoatHex =
      opts.archetype === 'conductor'
        ? 0x243658
        : coatR > coatB + 35
          ? 0x27463e
          : (nameHash & 1) === 0
            ? 0x764c26
            : 0x621e2e;

    const hatBandColor =
      opts.hatStyle === 'conductor-cap' || opts.hatStyle === 'tyrolean'
        ? 0xd6ae54
        : opts.scarfColor;

    const skinned = cloneSkinnedCharacter(pack, matLib, {
      name: opts.name,
      archetype: glbArchetype,
      coatColor: opts.coatColor,
      scarfColor: opts.scarfColor,
      hatStyle: opts.hatStyle,
      hatColor: opts.hatColor,
      hatBandColor,
      hairColor: opts.hairColor,
      skinColor: skinHex,
      beardColor: opts.beardColor,
      apronColor: opts.apronColor,
      waistcoatColor: waistcoatHex,
      mittenColor: opts.scarfColor,
      spectacles: opts.spectacles,
      scale: rigScale,
      castShadow: false, // Strict 9 shadow caster budget (Santa + Sleigh + 7 Snowmen)
    });
    this.skinnedHandles.push(skinned);

    // Natural relaxed bent-elbow defaults (post-adduction character space!)
    let baseArmLX = 0.02;
    let baseArmLY = 0;
    let baseArmLZ = isLady ? 0.025 : 0.015;
    let baseElbowLX = -0.20;
    let baseArmRX = 0.02;
    let baseArmRY = 0;
    let baseArmRZ = isLady ? -0.025 : -0.015;
    let baseElbowRX = -0.20;
    let propPivot: THREE.Group | null = null;

    // Configure per-prop arm posture FIRST so we can compute exact millimeter palm alignment!
    if (opts.prop === 'mug') {
      baseArmRX = -0.20;
      baseArmRY = 0.18;
      baseArmRZ = 0.10;
      baseElbowRX = -1.14;
    } else if (opts.prop === 'songbook') {
      // Convergent 2-handed hymnal cradle: both gloved hands meet snugly at x ≈ ±0.095m!
      baseArmLX = -0.22;
      baseArmLY = -0.44;
      baseArmLZ = -0.10;
      baseElbowLX = -1.08;
      baseArmRX = -0.22;
      baseArmRY = 0.44;
      baseArmRZ = 0.10;
      baseElbowRX = -1.08;
    } else if (opts.prop === 'ladle') {
      baseArmRX = -0.22;
      baseArmRZ = 0.08;
      baseElbowRX = -0.96;
    } else if (opts.prop === 'pretzel') {
      baseArmRX = -0.20;
      baseArmRY = 0.16;
      baseArmRZ = 0.08;
      baseElbowRX = -1.12;
    } else if (opts.prop === 'toy') {
      baseArmRX = -0.20;
      baseArmRY = 0.16;
      baseArmRZ = 0.10;
      baseElbowRX = -1.14;
    } else if (opts.prop === 'bauble') {
      baseArmRX = -0.22;
      baseArmRY = 0.16;
      baseArmRZ = 0.10;
      baseElbowRX = -1.16;
    } else if (opts.prop === 'gift') {
      // Convergent 2-handed gift cradle: both gloved hands hug left & right walls of wrapped parcel!
      baseArmLX = -0.22;
      baseArmLY = -0.44;
      baseArmLZ = -0.10;
      baseElbowLX = -1.10;
      baseArmRX = -0.22;
      baseArmRY = 0.44;
      baseArmRZ = 0.10;
      baseElbowRX = -1.10;
    } else if (opts.prop === 'lantern' || opts.prop === 'signal-lantern') {
      baseArmRX = -0.24;
      baseArmRZ = -0.04;
      baseElbowRX = -0.84;
    } else if (opts.prop === 'pole-lantern') {
      baseArmRX = -0.20;
      baseArmRZ = -0.06;
      baseElbowRX = -0.94;
    }

    // Pose skinned arms into exact baseline hold posture & compute upright palm socket frame once!
    skinned.poseBoneCharSpace(skinned.bones.upperArmL, baseArmLX, baseArmLY, baseArmLZ);
    skinned.poseBoneCharSpace(skinned.bones.forearmL, baseElbowLX, 0, 0);
    skinned.poseBoneCharSpace(skinned.bones.upperArmR, baseArmRX, baseArmRY, baseArmRZ);
    skinned.poseBoneCharSpace(skinned.bones.forearmR, baseElbowRX, 0, 0);
    skinned.root.updateMatrixWorld(true);

    const brassHex = 0xd6ae54;
    const handR = skinned.handMountR;

    // Helper: creates a character-space upright child inside handMountR centered at either
    // right palm (for 1-handed props) or exact midpoint between Left & Right mittens (for 2-handed props)!
    const makeUprightPalmHolder = (twoHanded: boolean): THREE.Group => {
      const holder = new THREE.Group();
      holder.name = `${opts.name}_PropAlign`;
      const hmRQuat = new THREE.Quaternion();
      handR.getWorldQuaternion(hmRQuat);
      holder.quaternion.copy(hmRQuat).invert();
      if (twoHanded) {
        const pL = new THREE.Vector3();
        const pR = new THREE.Vector3();
        skinned.handMountL.getWorldPosition(pL);
        handR.getWorldPosition(pR);
        const midWorld = pL.add(pR).multiplyScalar(0.5);
        holder.position.copy(handR.worldToLocal(midWorld));
      }
      handR.add(holder);
      return holder;
    };

    // Mount all 10 Victorian handheld props solidly inside handMountR (zero floating or skewed props!)
    if (opts.prop === 'mug') {
      const holder = makeUprightPalmHolder(false);
      const mugB = new SculptBucket();
      mugB.add(this.geos.cyl8, 0.010, 0.036, 0.026, 0.043, 0.094, 0.043, 0, 0, 0, 0xb62735);
      mugB.add(this.geos.cyl8, 0.010, 0.080, 0.026, 0.037, 0.012, 0.037, 0, 0, 0, 0x5c1018);
      mugB.add(this.geos.torusThin, -0.030, 0.036, 0.026, 0.024, 0.024, 0.024, 0, 0, 0, 0xe8d5a8);
      const mMug = this.createTrackedMesh(mugB, this.mats.victorianVertex, `${opts.name}_Mug`, true, false, true);
      if (mMug) holder.add(mMug);
    } else if (opts.prop === 'songbook') {
      const holder = makeUprightPalmHolder(true);
      const bookB = new SculptBucket();
      // Open leather-bound parchment carol hymnal centered squarely between BOTH gloved hands!
      bookB.add(this.geos.box, -0.068, 0.032, 0.022, 0.142, 0.016, 0.195, -0.46, 0, 0.22, 0x3b2218);
      bookB.add(this.geos.box, -0.066, 0.040, 0.018, 0.132, 0.014, 0.182, -0.46, 0, 0.22, 0xf3e6c8);
      bookB.add(this.geos.box, 0.068, 0.032, 0.022, 0.142, 0.016, 0.195, -0.46, 0, -0.22, 0x3b2218);
      bookB.add(this.geos.box, 0.066, 0.040, 0.018, 0.132, 0.014, 0.182, -0.46, 0, -0.22, 0xf3e6c8);
      const mBook = this.createTrackedMesh(bookB, this.mats.victorianVertex, `${opts.name}_Songbook`, true, false, true);
      if (mBook) holder.add(mBook);
    } else if (opts.prop === 'ladle') {
      const holder = makeUprightPalmHolder(false);
      const ladleB = new SculptBucket();
      ladleB.add(this.geos.cyl8, 0.0, -0.05, 0.095, 0.011, 0.40, 0.011, 0.72, 0, 0, brassHex);
      ladleB.add(this.geos.hemi10, 0.0, -0.19, 0.235, 0.060, 0.048, 0.060, Math.PI, 0, 0, brassHex);
      const mLadle = this.createTrackedMesh(ladleB, this.shaders.materials.brushedBrass, `${opts.name}_Ladle`, false, false, true);
      if (mLadle) holder.add(mLadle);
    } else if (opts.prop === 'pretzel') {
      const holder = makeUprightPalmHolder(false);
      const pretzB = new SculptBucket();
      pretzB.add(this.geos.cyl12, 0.0, 0.032, 0.015, 0.122, 0.018, 0.122, 0, 0, 0, 0x6b4528);
      pretzB.add(this.geos.torusThick, 0.0, 0.052, 0.015, 0.066, 0.056, 0.038, Math.PI * 0.5, 0, 0, 0xc97f26);
      const mPretz = this.createTrackedMesh(pretzB, this.mats.victorianVertex, `${opts.name}_PretzelPlatter`, true, false, true);
      if (mPretz) holder.add(mPretz);
    } else if (opts.prop === 'toy') {
      const holder = makeUprightPalmHolder(false);
      const toyB = new SculptBucket();
      toyB.add(this.geos.cyl8, 0.0, 0.062, 0.012, 0.035, 0.142, 0.035, 0, 0, 0, 0xc22232);
      toyB.add(this.geos.sphere8, 0.0, 0.145, 0.012, 0.035, 0.035, 0.035, 0, 0, 0, skinHex);
      toyB.add(this.geos.cyl8, 0.0, 0.202, 0.012, 0.032, 0.070, 0.032, 0, 0, 0, 0x1d1b1b);
      const mToy = this.createTrackedMesh(toyB, this.mats.victorianVertex, `${opts.name}_NutcrackerToy`, true, false, true);
      if (mToy) holder.add(mToy);
    } else if (opts.prop === 'bauble') {
      const holder = makeUprightPalmHolder(false);
      const baubleMesh = new THREE.Mesh(this.geos.sphere8, this.shaders.materials.goldStar);
      baubleMesh.name = `${opts.name}_GlassBauble`;
      baubleMesh.position.set(0.0, 0.048, 0.012);
      baubleMesh.scale.setScalar(0.058);
      baubleMesh.castShadow = false;
      baubleMesh.receiveShadow = false;
      holder.add(baubleMesh);
    } else if (opts.prop === 'gift') {
      const holder = makeUprightPalmHolder(true);
      const gScale = isChild ? 0.84 : isLady ? 0.90 : 0.96;
      const bw = 0.215 * gScale;
      const bh = 0.165 * gScale;
      const bd = 0.165 * gScale;
      const palette = this.shaders.materials.giftWrapPalette;
      const gMat = palette.length > 0 ? palette[(opts.giftIndex ?? 0) % palette.length] : this.mats.santaVelvet;
      const giftMesh = new THREE.Mesh(this.geos.box, gMat);
      giftMesh.name = `${opts.name}_HeldGift`;
      giftMesh.position.set(0, 0.032 * gScale, 0.016);
      giftMesh.scale.set(bw, bh, bd);
      giftMesh.castShadow = false;
      giftMesh.receiveShadow = true;
      holder.add(giftMesh);

      const ribB = new SculptBucket();
      ribB.add(this.geos.box, 0, 0.032 * gScale, 0.016, bw + 0.010, bh + 0.010, 0.022 * gScale, 0, 0, 0, brassHex);
      ribB.add(this.geos.box, 0, 0.032 * gScale, 0.016, 0.022 * gScale, bh + 0.010, bd + 0.010, 0, 0, 0, brassHex);
      ribB.add(this.geos.sphere8, 0, 0.032 * gScale + bh * 0.52, 0.016, 0.026 * gScale, 0.018 * gScale, 0.026 * gScale, 0, 0, 0, brassHex);
      const mRib = this.createTrackedMesh(ribB, this.shaders.materials.brushedBrass, `${opts.name}_HeldGiftRibbon`, false, false, true);
      if (mRib) holder.add(mRib);
    } else if (opts.prop === 'lantern' || opts.prop === 'signal-lantern') {
      const lanternPivot = new THREE.Group();
      lanternPivot.name = `${opts.name}_LanternPivot`;
      lanternPivot.position.set(0.0, -0.008, 0.012);
      lanternPivot.rotation.x = -(baseArmRX + baseElbowRX);
      handR.add(lanternPivot);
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
      const polePivot = new THREE.Group();
      polePivot.name = `${opts.name}_PoleLanternPivot`;
      polePivot.position.set(0.0, -0.008, 0.016);
      polePivot.rotation.x = -(baseArmRX + baseElbowRX);
      handR.add(polePivot);
      propPivot = polePivot;

      const poleB = new SculptBucket();
      poleB.add(this.geos.cyl8, 0, 0.34, 0, 0.017, 1.98, 0.017);
      poleB.add(this.geos.cone8, 0, 1.42, 0, 0.106, 0.098, 0.106);
      poleB.add(this.geos.cyl8, 0, 1.22, 0, 0.086, 0.026, 0.086);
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
      glowMesh.scale.set(0.056, 0.135, 0.056);
      glowMesh.castShadow = false;
      glowMesh.receiveShadow = false;
      polePivot.add(glowMesh);
    }

    // Lightweight non-rendered Euler state carriers compatible with update loops
    const pelvisPivot = new THREE.Group();
    const torsoPivot = new THREE.Group();
    const hemPivot = new THREE.Group();
    const headPivot = new THREE.Group();
    const eyelidPivot = new THREE.Group();
    const scarfTailPivot = new THREE.Group();
    const armL = new THREE.Group();
    const elbowL = new THREE.Group();
    const armR = new THREE.Group();
    const elbowR = new THREE.Group();
    const legL = opts.articulateLegs ? new THREE.Group() : null;
    const kneeL = opts.articulateLegs ? new THREE.Group() : null;
    const ankleL = opts.articulateLegs ? new THREE.Group() : null;
    const legR = opts.articulateLegs ? new THREE.Group() : null;
    const kneeR = opts.articulateLegs ? new THREE.Group() : null;
    const ankleR = opts.articulateLegs ? new THREE.Group() : null;

    armL.rotation.set(baseArmLX, baseArmLY, baseArmLZ);
    elbowL.rotation.set(baseElbowLX, 0, 0);
    armR.rotation.set(baseArmRX, baseArmRY, baseArmRZ);
    elbowR.rotation.set(baseElbowRX, 0, 0);

    const baseLegLen = isChild ? 0.60 : isLady ? 0.88 : 0.90;

    return {
      root: skinned.root,
      skinned,
      pelvisPivot,
      torsoPivot,
      hemPivot,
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
      mouthLocalY: skinned.mouthLocalY,
      mouthLocalZ: skinned.mouthLocalZ,
      scale: rigScale,
      legLength: baseLegLen * rigScale,
      isLady,
      isChild,
      prop: opts.prop,
      baseArmLX,
      baseArmLY,
      baseArmLZ,
      baseElbowLX,
      baseArmRX,
      baseArmRY,
      baseArmRZ,
      baseElbowRX,
      blinkShut: 0,
      jawOpen: 0,
      lanternPitch: 0,
      lanternPitchVel: 0,
      lanternRoll: 0,
      lanternRollVel: 0,
      prevDrivePitch: baseArmRX + baseElbowRX,
      prevDriveRoll: baseArmRZ,
      prevHandX: 0,
      prevHandZ: 0,
      lanternInit: false,
      hemPitch: 0,
      hemPitchVel: 0,
      hemRoll: 0,
      hemRollVel: 0,
    };
  }

  private createVictorianPerson(opts: VictorianPersonOptions): PersonRig {
    if (this.characterPack && this.charMatLib) {
      return this.createSkinnedVictorianPerson(opts);
    }

    const scale = opts.scale ?? 1.0;
    const isLady = opts.archetype === 'lady';
    const isChild = opts.archetype === 'child';
    const skinHex = opts.skinColor ?? 0xf0be9f;
    const bootHex = 0x201a18;
    const trouserHex = isLady ? opts.coatColor : 0x262930;
    const furHex = 0xf2f5fb;
    const brassHex = 0xd6ae54;
    // Rich bespoke Victorian brocade waistcoat contrasting with coat color (never pale skin-beige!)
    const coatR = (opts.coatColor >> 16) & 255;
    const coatB = opts.coatColor & 255;
    const waistcoatHex = coatR > coatB + 35 ? 0x243f3c : 0x5c1b29;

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
    const earHex = mixHex(skinHex, 0xd6746e, 0.34);
    const earInnerHex = mixHex(earHex, 0x8a4540, 0.24);
    const noseTipHex = mixHex(skinHex, 0xdc7e78, 0.25);
    const lipHex = mixHex(skinHex, isLady ? 0xc25b64 : 0xb86f66, 0.44);
    const upperLipHex = mixHex(lipHex, 0x923d44, 0.20);
    const lapelHex = mixHex(opts.coatColor, 0x101216, 0.28);
    const cuffTrimHex = mixHex(opts.coatColor, 0x0c0e12, 0.18);
    const browHex = mixHex(opts.hairColor, 0x16100c, 0.28);
    const lashHex = mixHex(opts.hairColor, 0x100c0c, 0.56);
    const hairHiHex = mixHex(opts.hairColor, 0xf2d6a6, 0.18);
    const hairLoHex = mixHex(opts.hairColor, 0x0e0907, 0.24);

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

    // Articulated Flared Coat Skirt / Dress Hem Pivot (sways organically with acceleration, stride & wind!)
    const hemWaistY = isLady ? 0.26 : isChild ? 0.16 : 0.22;
    const hemPivot = new THREE.Group();
    hemPivot.name = `${opts.name}_CoatHem`;
    hemPivot.position.set(0, hemWaistY, 0);
    torsoPivot.add(hemPivot);

    const shoulderX = isLady ? 0.160 : isChild ? 0.168 : 0.184;
    const shoulderY = isChild ? 0.495 : 0.552;
    const sleeveW = isLady ? 0.86 : 0.98;

    const torsoB = new SculptBucket();
    const torsoKnitB = new SculptBucket();
    const torsoFurB = new SculptBucket();
    const hemB = new SculptBucket();
    const hemFurB = new SculptBucket();

    if (isLady) {
      // Tailored 1898 Victorian lady winter promenade coat-dress bodice (smooth rounded shoulders!) + shoulder capelet
      torsoB.add(this.geos.dressBodice, 0, 0.20, 0, 1.02, 1.0, 0.96, 0, 0, 0, opts.coatColor);
      torsoB.add(this.geos.ladyCapelet, 0, 0.415, 0, 0.94, 1.0, 0.96, 0, 0, 0, opts.coatColor);
      // Tailored buttoned storm collar lapels hugging upper bodice
      torsoB.add(this.geos.box, -0.040, 0.558, 0.146, 0.030, 0.068, 0.011, -0.34, -0.26, 0.24, lapelHex);
      torsoB.add(this.geos.box, 0.040, 0.558, 0.146, 0.030, 0.068, 0.011, -0.34, 0.26, -0.24, lapelHex);
      // Velvet waist sash + neat sculpted rear bow accent covering waist seam cleanly
      torsoB.add(this.geos.torusThick, 0, 0.26, 0, 0.146, 0.138, 0.078, Math.PI * 0.5, 0, 0, opts.scarfColor);
      torsoB.add(this.geos.sphere8, 0, 0.256, -0.148, 0.036, 0.030, 0.024, 0, 0, 0, opts.scarfColor);
      torsoB.add(this.geos.cone8, -0.042, 0.248, -0.150, 0.026, 0.068, 0.014, 0.12, 0, 1.15, opts.scarfColor);
      torsoB.add(this.geos.cone8, 0.042, 0.248, -0.150, 0.026, 0.068, 0.014, 0.12, 0, -1.15, opts.scarfColor);
      // Decorative gleaming brass bodice buttons
      for (const by of [0.34, 0.43, 0.52]) {
        torsoB.add(this.geos.sphere6, 0, by, 0.165, 0.011, 0.011, 0.009, 0, 0, 0, brassHex);
      }
      // Articulated pleated sweeping bell skirt hem!
      hemB.add(this.geos.dressSkirtHem, 0, 0, 0, 1.02, 1.0, 0.96, 0, 0, 0, opts.coatColor);
      if (opts.furTrim) {
        hemFurB.add(this.geos.torusThick, 0, -0.76, 0, 0.340, 0.320, 0.094, Math.PI * 0.5, 0, 0, furHex);
        torsoFurB.add(this.geos.torusThin, 0, 0.422, 0, 0.216, 0.222, 0.095, Math.PI * 0.5, 0, 0, furHex); // capelet fur border
        torsoFurB.add(this.geos.torusThick, 0, 0.592, 0.008, 0.128, 0.122, 0.090, Math.PI * 0.5, 0, 0, furHex);
      }
    } else if (isChild) {
      // Cozy bundled A-line Alpine winter coat with wooden duffle toggles & snug cable-knit waist sash covering hem hinge!
      torsoB.add(this.geos.childBodice, 0, 0.10, 0, 1.0, 1.0, 0.95, 0, 0, 0, opts.coatColor);
      torsoKnitB.add(this.geos.torusThick, 0, 0.165, 0, 0.208, 0.198, 0.094, Math.PI * 0.5, 0, 0, opts.scarfColor);
      torsoKnitB.add(this.geos.sphere8, 0.186, 0.162, 0.088, 0.032, 0.028, 0.026, 0, 0, 0, opts.scarfColor); // cozy sash knot
      for (const by of [0.24, 0.35, 0.45]) {
        torsoB.add(this.geos.box, 0, by, 0.194, 0.088, 0.008, 0.008, 0, 0, 0, lapelHex); // cord frog strap
        torsoB.add(this.geos.capsule8, 0, by, 0.200, 0.012, 0.044, 0.012, 0, 0, Math.PI * 0.5, 0x5c3c24);
      }
      hemB.add(this.geos.childSkirtHem, 0, 0, 0, 1.0, 1.0, 0.95, 0, 0, 0, opts.coatColor);
      if (opts.furTrim) {
        hemFurB.add(this.geos.torusThick, 0, -0.445, 0, 0.262, 0.250, 0.090, Math.PI * 0.5, 0, 0, furHex);
        torsoFurB.add(this.geos.torusThick, 0, 0.540, 0.01, 0.134, 0.128, 0.088, Math.PI * 0.5, 0, 0, furHex);
      }
    } else {
      // Gentleman / Artisan / Conductor tailored 1898 Ulster winter greatcoat bodice (smooth anatomical shoulder slope!)
      torsoB.add(this.geos.coatBodice, 0, 0.14, 0, 1.02, 1.0, 0.92, 0, 0, 0, opts.coatColor);
      // Recessed flush Victorian brocade V-waistcoat nestled cleanly inside sloped greatcoat lapels!
      torsoB.add(this.geos.cone8, 0, 0.472, 0.186, 0.034, 0.098, 0.008, -0.06, 0, Math.PI, waistcoatHex);
      torsoB.add(this.geos.box, 0, 0.546, 0.168, 0.056, 0.066, 0.008, -0.34, 0, 0, waistcoatHex);
      torsoB.add(this.geos.sphere6, 0, 0.470, 0.190, 0.007, 0.007, 0.006, 0, 0, 0, brassHex);
      torsoB.add(this.geos.sphere6, 0, 0.515, 0.183, 0.007, 0.007, 0.006, 0, 0, 0, brassHex);
      // Pocket watch gold chain arc flush across gentleman/conductor waistcoat
      if (opts.archetype === 'gentleman' || opts.archetype === 'conductor') {
        torsoB.add(this.geos.torusThin, 0, 0.452, 0.187, 0.036, 0.018, 0.009, 0.14, 0, 0, brassHex);
      }
      // Tailored sloped lapels overlapping slightly proud of the recessed waistcoat edges
      torsoB.add(this.geos.box, -0.034, 0.476, 0.188, 0.026, 0.112, 0.011, -0.04, -0.24, 0.22, lapelHex);
      torsoB.add(this.geos.box, 0.034, 0.476, 0.188, 0.026, 0.112, 0.011, -0.04, 0.24, -0.22, lapelHex);
      torsoB.add(this.geos.box, -0.050, 0.548, 0.168, 0.028, 0.082, 0.012, -0.34, -0.28, 0.20, lapelHex);
      torsoB.add(this.geos.box, 0.050, 0.548, 0.168, 0.028, 0.082, 0.012, -0.34, 0.28, -0.20, lapelHex);
      // Rear tailored martingale waist tab & belt covering coat skirt hinge
      torsoB.add(this.geos.torusThin, 0, 0.22, 0, 0.174, 0.158, 0.052, Math.PI * 0.5, 0, 0, lapelHex);
      torsoB.add(this.geos.box, 0, 0.22, -0.160, 0.115, 0.038, 0.018, 0, 0, 0, lapelHex); // rear half-belt
      torsoB.add(this.geos.sphere6, -0.044, 0.22, -0.171, 0.010, 0.010, 0.008, 0, 0, 0, brassHex);
      torsoB.add(this.geos.sphere6, 0.044, 0.22, -0.171, 0.010, 0.010, 0.008, 0, 0, 0, brassHex);
      // Double-breasted brass or horn buttons seated flush on coat surface
      const btnHex = opts.archetype === 'conductor' ? brassHex : 0x3b3026;
      const btnRows: Array<[number, number]> = [
        [0.24, 0.168],
        [0.34, 0.178],
        [0.44, 0.186],
      ];
      for (const [by, bz] of btnRows) {
        torsoB.add(this.geos.sphere6, -0.052, by, bz, 0.013, 0.013, 0.011, 0, 0, 0, btnHex);
        torsoB.add(this.geos.sphere6, 0.052, by, bz, 0.013, 0.013, 0.011, 0, 0, 0, btnHex);
      }
      // Articulated flared Ulster greatcoat lower skirt with subtle pleats, rear vent & tailored hip pocket flaps!
      hemB.add(this.geos.coatSkirtHem, 0, 0, 0, 1.02, 1.0, 0.92, 0, 0, 0, opts.coatColor);
      hemB.add(this.geos.box, -0.172, -0.15, 0.095, 0.032, 0.038, 0.098, 0, 0.35, 0, lapelHex);
      hemB.add(this.geos.box, 0.172, -0.15, 0.095, 0.032, 0.038, 0.098, 0, -0.35, 0, lapelHex);
      hemB.add(this.geos.sphere6, -0.052, -0.09, 0.176, 0.013, 0.013, 0.011, 0, 0, 0, btnHex);
      hemB.add(this.geos.sphere6, 0.052, -0.09, 0.176, 0.013, 0.013, 0.011, 0, 0, 0, btnHex);
      if (opts.furTrim) {
        // Shawl shearling collar resting warmly below knitted scarf (zero floating collar ring gap!)
        torsoFurB.add(this.geos.torusThick, 0, 0.590, 0.008, 0.152, 0.144, 0.088, Math.PI * 0.5, 0, 0, furHex);
      }
    }

    // Generous seamless rounded coat-colored deltoid shoulder domes bridging torso cleanly into sleeves
    torsoB.add(this.geos.sphere12, -shoulderX * 0.84, shoulderY + 0.004, 0, 0.068 * sleeveW, 0.062 * sleeveW, 0.068 * sleeveW, 0, 0, 0, opts.coatColor);
    torsoB.add(this.geos.sphere12, shoulderX * 0.84, shoulderY + 0.004, 0, 0.068 * sleeveW, 0.062 * sleeveW, 0.068 * sleeveW, 0, 0, 0, opts.coatColor);

    // Merchant artisan apron with crisp bib, waist tie & swaying lower apron panel on hemPivot
    if (opts.apronColor !== undefined) {
      torsoB.add(this.geos.box, 0, 0.42, 0.194, 0.20, 0.21, 0.03, 0, 0, 0, opts.apronColor);
      torsoB.add(this.geos.torusThick, 0, 0.24, 0.0, 0.184, 0.172, 0.050, Math.PI * 0.5, 0, 0, opts.apronColor);
      hemB.add(this.geos.box, 0, -0.16, 0.204, 0.31, 0.46, 0.032, 0, 0, 0, opts.apronColor);
    }

    // Cozy braided cable-knit scarf collar + snug inner neck-warmer closing any neck/collar gap completely!
    const scarfY = isChild ? 0.568 : 0.622;
    torsoKnitB.add(
      this.geos.cyl12,
      0,
      scarfY + 0.018,
      0.006,
      isLady ? 0.082 : 0.090,
      0.062,
      isLady ? 0.080 : 0.088,
      0,
      0,
      0,
      opts.scarfColor,
    );
    torsoKnitB.add(
      this.geos.torusThick,
      0,
      scarfY,
      0.01,
      isLady ? 0.112 : 0.122,
      isLady ? 0.108 : 0.118,
      0.106,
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

    const torsoKnitMesh = this.createTrackedMesh(
      torsoKnitB,
      this.mats.victorianKnit,
      `${opts.name}_ScarfCollarMesh`,
      true,
      false,
      true,
    );
    if (torsoKnitMesh) torsoPivot.add(torsoKnitMesh);

    const torsoFurMesh = this.createTrackedMesh(
      torsoFurB,
      this.mats.victorianFur,
      `${opts.name}_TorsoFurTrim`,
      true,
      false,
      true,
    );
    if (torsoFurMesh) torsoPivot.add(torsoFurMesh);

    const hemMesh = this.createTrackedMesh(
      hemB,
      this.mats.victorianVertex,
      `${opts.name}_CoatHemMesh`,
      true,
      false,
      true,
    );
    if (hemMesh) hemPivot.add(hemMesh);

    const hemFurMesh = this.createTrackedMesh(
      hemFurB,
      this.mats.victorianFur,
      `${opts.name}_CoatHemFur`,
      true,
      false,
      true,
    );
    if (hemFurMesh) hemPivot.add(hemFurMesh);

    // Animated Wind-Fluttering Curved Cable-Knit Scarf Tail hugging coats & capelets gracefully!
    const scarfTailPivot = new THREE.Group();
    scarfTailPivot.name = `${opts.name}_ScarfTail`;
    scarfTailPivot.position.set(
      isChild ? 0.064 : isLady ? 0.068 : 0.076,
      scarfY - 0.012,
      isChild ? 0.140 : isLady ? 0.142 : 0.144,
    );
    torsoPivot.add(scarfTailPivot);
    {
      const tailB = new SculptBucket();
      const fringeHex = mixHex(opts.scarfColor, furHex, 0.45);
      // Curved, softly tapered 3D knitted cloth ribbon (zero stiff flat board!)
      tailB.add(this.geos.scarfTailGeo, 0, 0, 0, 1.0, isChild ? 0.88 : 1.0, 1.0, 0, 0.22, -0.05, opts.scarfColor);
      // 4 connected soft tapered yarn fringe tassels seated cleanly into the tapered bottom hem!
      const fScaleY = isChild ? 0.88 : 1.0;
      for (const fx of [-0.022, -0.007, 0.008, 0.023]) {
        tailB.add(
          this.geos.capsule8,
          fx + 0.012,
          -0.275 * fScaleY,
          0.051,
          0.0055,
          0.022,
          0.0055,
          -0.06,
          0.22,
          -0.05,
          fringeHex,
        );
      }
      const tailMesh = this.createTrackedMesh(
        tailB,
        this.mats.victorianKnit,
        `${opts.name}_ScarfTailMesh`,
        true,
        false,
        true,
      );
      if (tailMesh) scarfTailPivot.add(tailMesh);
    }

    // --- Articulated Sculpted Storybook Head & Expressive Face (warm SSS, smiling lips, arched brows, layered hair!) ---
    const headPivot = new THREE.Group();
    headPivot.name = `${opts.name}_Head`;
    headPivot.position.set(0, isChild ? 0.585 : 0.648, 0.01); // world y ≈ 1.39m adult, 1.325m child
    if (isChild) {
      headPivot.scale.setScalar(1.12);
    }
    torsoPivot.add(headPivot);

    const headB = new SculptBucket();
    const headKnitB = new SculptBucket();
    const headFurB = new SculptBucket();

    // Natural human neck + fuller contoured face/cranium + winter-pink sculpted ears peeking beneath hair & hats
    headB.add(this.geos.neckLathe, 0, -0.025, 0, 1.06, 0.68, 1.04, 0, 0, 0, skinHex);
    headB.add(this.geos.headSculpt, 0, 0.026, 0.008, 1.16, 1.00, 1.18, 0, 0, 0, skinHex);
    headB.add(this.geos.sphere8, -0.099, 0.148, -0.002, 0.014, 0.025, 0.013, 0, -0.22, 0.08, earHex);
    headB.add(this.geos.sphere8, 0.099, 0.148, -0.002, 0.014, 0.025, 0.013, 0, 0.22, -0.08, earHex);
    headB.add(this.geos.sphere6, -0.104, 0.148, 0.002, 0.006, 0.014, 0.007, 0, -0.22, 0.08, earInnerHex);
    headB.add(this.geos.sphere6, 0.104, 0.148, 0.002, 0.006, 0.014, 0.007, 0, 0.22, -0.08, earInnerHex);

    // Delicate sculpted nose bridge, soft upturned tip & tiny sculpted nostril wings
    headB.add(this.geos.capsule8, 0, 0.156, 0.104, 0.010, 0.020, 0.012, -0.26, 0, 0, skinHex);
    headB.add(this.geos.sphere8, 0, 0.140, 0.114, 0.013, 0.011, 0.014, 0, 0, 0, noseTipHex);
    headB.add(this.geos.sphere6, -0.0095, 0.137, 0.107, 0.007, 0.006, 0.007, 0, 0, 0, skinHex);
    headB.add(this.geos.sphere6, 0.0095, 0.137, 0.107, 0.007, 0.006, 0.007, 0, 0, 0, skinHex);

    // Softly tinted winter rosy cheeks hugging the zygomatic curve
    headB.add(this.geos.sphere8, -0.055, 0.131, 0.088, 0.025, 0.016, 0.011, 0, 0.42, 0, cheekHex);
    headB.add(this.geos.sphere8, 0.055, 0.131, 0.088, 0.025, 0.016, 0.011, 0, -0.42, 0, cheekHex);

    // Warm gentle smiling sculpted lips (cupid's-bow upper + soft plump lower + subtle upturned smile corners!)
    headB.add(this.geos.sphere8, 0, 0.098, 0.097, 0.019, 0.0065, 0.009, 0, 0, 0, lipHex);
    if (opts.beardColor === undefined) {
      headB.add(this.geos.capsule8, -0.010, 0.104, 0.097, 0.0055, 0.014, 0.0065, 0, 0.26, 1.36, upperLipHex);
      headB.add(this.geos.capsule8, 0.010, 0.104, 0.097, 0.0055, 0.014, 0.0065, 0, -0.26, -1.36, upperLipHex);
      headB.add(this.geos.sphere6, -0.022, 0.106, 0.091, 0.0045, 0.004, 0.005, 0, 0, 0, lipHex);
      headB.add(this.geos.sphere6, 0.022, 0.106, 0.091, 0.0045, 0.004, 0.005, 0, 0, 0, lipHex);
    }

    // Delicate upper lash/eyelid arc & subtle expressive 2-segment arched eyebrows seated cleanly on brow bone!
    headB.add(this.geos.capsule8, -0.036, 0.173, 0.098, 0.0038, isLady ? 0.021 : 0.018, 0.0045, 0, 0.20, 1.48, lashHex);
    headB.add(this.geos.capsule8, 0.036, 0.173, 0.098, 0.0038, isLady ? 0.021 : 0.018, 0.0045, 0, -0.20, -1.48, lashHex);
    headB.add(this.geos.capsule8, -0.027, 0.187, 0.103, 0.0052, 0.015, 0.0055, 0, 0.12, 1.28, browHex);
    headB.add(this.geos.capsule8, -0.046, 0.185, 0.096, 0.0045, 0.014, 0.0050, 0, 0.36, 1.76, browHex);
    headB.add(this.geos.capsule8, 0.027, 0.187, 0.103, 0.0052, 0.015, 0.0055, 0, -0.12, -1.28, browHex);
    headB.add(this.geos.capsule8, 0.046, 0.185, 0.096, 0.0045, 0.014, 0.0050, 0, -0.36, -1.76, browHex);

    // Richer multi-tone sculpted hair locks, buns, ringlets & curls peeking gracefully beneath bonnets & hats!
    headB.add(this.geos.sphere8, 0, 0.166, -0.036, 0.106, 0.096, 0.094, 0, 0, 0, opts.hairColor);
    headB.add(this.geos.sphere8, -0.082, 0.160, -0.010, 0.038, 0.054, 0.060, 0, 0, 0, opts.hairColor);
    headB.add(this.geos.sphere8, 0.082, 0.160, -0.010, 0.038, 0.054, 0.060, 0, 0, 0, opts.hairColor);
    if (isLady) {
      // Soft side-parted framing forehead waves + cascading ear-framing ringlets + braided chignon bun with ribbon accent
      headB.add(this.geos.capsule8, -0.048, 0.194, 0.072, 0.019, 0.040, 0.018, 0.14, 0.38, 0.88, hairHiHex);
      headB.add(this.geos.capsule8, 0.048, 0.194, 0.072, 0.019, 0.040, 0.018, 0.14, -0.38, -0.88, opts.hairColor);
      headB.add(this.geos.sphere8, -0.016, 0.205, 0.082, 0.036, 0.020, 0.022, 0, 0.15, 0.22, hairHiHex);
      headB.add(this.geos.capsule8, -0.086, 0.124, 0.022, 0.018, 0.038, 0.020, 0.16, 0.18, 0.16, opts.hairColor); // ringlet R
      headB.add(this.geos.capsule8, 0.086, 0.124, 0.022, 0.018, 0.038, 0.020, 0.16, -0.18, -0.16, opts.hairColor); // ringlet L
      headB.add(this.geos.sphere8, -0.082, 0.092, 0.010, 0.019, 0.022, 0.019, 0, 0, 0, hairLoHex); // lower curl R
      headB.add(this.geos.sphere8, 0.082, 0.092, 0.010, 0.019, 0.022, 0.019, 0, 0, 0, hairLoHex); // lower curl L
      headB.add(this.geos.sphere8, 0, 0.136, -0.118, 0.054, 0.050, 0.048, 0, 0, 0, opts.hairColor); // chignon bun
      headB.add(this.geos.torusThin, 0, 0.136, -0.106, 0.048, 0.046, 0.026, 0, 0, 0, hairHiHex); // twisted braid wrap
      headB.add(this.geos.sphere6, 0, 0.172, -0.114, 0.016, 0.014, 0.012, 0, 0, 0, opts.scarfColor); // hairpin ribbon jewel
    } else if (isChild) {
      // Playful bouncy forehead curls & tucked side locks peeking out beneath knit beanie
      headB.add(this.geos.sphere8, -0.038, 0.194, 0.082, 0.024, 0.020, 0.020, 0, 0, 0, hairHiHex);
      headB.add(this.geos.sphere8, 0.008, 0.198, 0.088, 0.025, 0.021, 0.020, 0, 0, 0, opts.hairColor);
      headB.add(this.geos.sphere8, 0.046, 0.192, 0.078, 0.022, 0.019, 0.019, 0, 0, 0, hairHiHex);
      headB.add(this.geos.sphere8, -0.084, 0.136, 0.024, 0.022, 0.026, 0.022, 0, 0, 0, opts.hairColor);
      headB.add(this.geos.sphere8, 0.084, 0.136, 0.024, 0.022, 0.026, 0.022, 0, 0, 0, opts.hairColor);
    } else {
      // Gentleman / Artisan / Conductor: continuous snug hairline rim hugging cleanly beneath hat brim + tapered sideburns & nape waves (ZERO floating bangs dots!)
      headB.add(this.geos.torusThick, 0, 0.208, -0.006, 0.094, 0.098, 0.068, Math.PI * 0.5, 0, 0, opts.hairColor);
      headB.add(this.geos.sphere8, -0.082, 0.184, 0.026, 0.024, 0.030, 0.036, 0, 0, 0, hairHiHex);
      headB.add(this.geos.sphere8, 0.082, 0.184, 0.026, 0.024, 0.030, 0.036, 0, 0, 0, opts.hairColor);
      headB.add(this.geos.capsule8, -0.089, 0.146, 0.024, 0.012, 0.028, 0.015, 0.06, 0, 0.08, hairLoHex); // sideburn R
      headB.add(this.geos.capsule8, 0.089, 0.146, 0.024, 0.012, 0.028, 0.015, 0.06, 0, -0.08, hairLoHex); // sideburn L
      headB.add(this.geos.sphere8, -0.056, 0.140, -0.088, 0.034, 0.036, 0.032, 0, 0, 0, hairLoHex);
      headB.add(this.geos.sphere8, 0.056, 0.140, -0.088, 0.034, 0.036, 0.032, 0, 0, 0, hairLoHex);
      headB.add(this.geos.sphere8, 0, 0.134, -0.098, 0.042, 0.034, 0.032, 0, 0, 0, opts.hairColor);
    }

    // Optional sculpted multi-tuft jawline beard, sweeping mustache & brass spectacles
    if (opts.beardColor !== undefined) {
      const beardHi = mixHex(opts.beardColor, 0xf2ece0, 0.14);
      headB.add(this.geos.sphere8, 0, 0.064, 0.078, 0.068, 0.066, 0.056, 0, 0, 0, opts.beardColor);
      headB.add(this.geos.sphere8, -0.060, 0.098, 0.054, 0.042, 0.050, 0.044, 0, 0, 0, opts.beardColor);
      headB.add(this.geos.sphere8, 0.060, 0.098, 0.054, 0.042, 0.050, 0.044, 0, 0, 0, opts.beardColor);
      headB.add(this.geos.sphere8, 0, 0.030, 0.084, 0.048, 0.046, 0.042, 0, 0, 0, beardHi); // layered chin tuft
      headB.add(this.geos.capsule8, -0.035, 0.118, 0.104, 0.016, 0.032, 0.015, 0, 0.18, 1.28, beardHi);
      headB.add(this.geos.capsule8, 0.035, 0.118, 0.104, 0.016, 0.032, 0.015, 0, -0.18, -1.28, beardHi);
    }
    if (opts.spectacles) {
      headB.add(this.geos.torusThin, -0.036, 0.162, 0.111, 0.022, 0.020, 0.011, 0, 0, 0, brassHex);
      headB.add(this.geos.torusThin, 0.036, 0.162, 0.111, 0.022, 0.020, 0.011, 0, 0, 0, brassHex);
      headB.add(this.geos.torusThin, 0, 0.165, 0.112, 0.013, 0.008, 0.008, 0, 0, 0, brassHex);
      headB.add(this.geos.box, -0.066, 0.162, 0.056, 0.004, 0.004, 0.104, 0, -0.22, 0, brassHex);
      headB.add(this.geos.box, 0.066, 0.162, 0.056, 0.004, 0.004, 0.104, 0, 0.22, 0, brassHex);
    }

    // Bespoke 1898 Victorian Hat proportioned snugly to the fuller natural cranium (crown y ≈ 0.264)
    switch (opts.hatStyle) {
      case 'top-hat':
        headB.add(this.geos.cyl12, 0, 0.226, 0, 0.166, 0.018, 0.174, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThin, 0, 0.232, 0, 0.164, 0.172, 0.042, Math.PI * 0.5 - 0.04, 0, 0, opts.hatColor); // rolled silk brim
        headB.add(this.geos.cyl12, 0, 0.328, -0.004, 0.112, 0.200, 0.116, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.250, -0.002, 0.116, 0.034, 0.120, -0.04, 0, 0, opts.scarfColor);
        headB.add(this.geos.box, 0.112, 0.250, 0.034, 0.010, 0.026, 0.022, 0, 0.3, 0, brassHex); // tiny hatband buckle
        break;
      case 'bowler':
        headB.add(this.geos.cyl12, 0, 0.218, 0, 0.156, 0.016, 0.166, -0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThin, 0, 0.224, 0, 0.154, 0.164, 0.045, Math.PI * 0.5 - 0.04, 0, 0, opts.hatColor);
        headB.add(this.geos.hemi10, 0, 0.214, 0, 0.116, 0.106, 0.124, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThin, 0, 0.228, 0, 0.115, 0.122, 0.075, Math.PI * 0.5, 0, 0, opts.scarfColor);
        break;
      case 'bonnet':
        headB.add(this.geos.hemi10, 0, 0.194, -0.014, 0.126, 0.114, 0.132, -0.18, 0, 0, opts.hatColor);
        headFurB.add(this.geos.torusThick, 0, 0.198, 0.022, 0.124, 0.122, 0.094, 0.24, 0, 0, furHex);
        headB.add(this.geos.sphere8, 0.106, 0.214, 0.048, 0.028, 0.028, 0.018, 0, 0, 0, opts.scarfColor);
        headB.add(this.geos.cone8, 0.116, 0.186, 0.056, 0.018, 0.056, 0.010, 0.18, 0, 0.38, opts.scarfColor); // ribbon tail
        headB.add(this.geos.sphere6, 0.106, 0.216, 0.062, 0.010, 0.010, 0.010, 0, 0, 0, brassHex); // bonnet brooch
        break;
      case 'beanie':
        headKnitB.add(this.geos.hemi10, 0, 0.198, -0.004, 0.120, 0.118, 0.124, 0, 0, 0, opts.hatColor);
        headKnitB.add(this.geos.torusThick, 0, 0.206, 0, 0.114, 0.117, 0.102, Math.PI * 0.5, 0, 0, furHex);
        headFurB.add(this.geos.sphere8, 0, 0.326, -0.012, 0.042, 0.042, 0.042, 0, 0, 0, furHex);
        break;
      case 'tyrolean':
        headB.add(this.geos.cyl12, 0, 0.218, 0, 0.172, 0.018, 0.156, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.taperSkirt, 0, 0.285, 0, 0.116, 0.130, 0.116, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThin, 0, 0.232, 0, 0.116, 0.116, 0.065, Math.PI * 0.5 - 0.06, 0, 0, brassHex); // alpine cord
        headB.add(this.geos.cone8, 0.106, 0.322, -0.014, 0.016, 0.135, 0.008, -0.1, 0, -0.42, opts.scarfColor);
        break;
      case 'fur-cap':
        // Plush curly astrakhan winter fur cap (soft dome top, never flat pancake!)
        headFurB.add(this.geos.cyl12, 0, 0.232, 0, 0.124, 0.095, 0.128, 0, 0, 0, opts.hatColor);
        headFurB.add(this.geos.hemi10, 0, 0.275, 0, 0.122, 0.055, 0.126, 0, 0, 0, opts.hatColor);
        headFurB.add(this.geos.torusThick, 0, 0.208, 0, 0.122, 0.126, 0.102, Math.PI * 0.5, 0, 0, furHex);
        break;
      case 'conductor-cap':
        headB.add(this.geos.cyl12, 0, 0.232, 0, 0.116, 0.074, 0.120, 0, 0, 0, opts.hatColor);
        headB.add(this.geos.cyl12, 0, 0.270, -0.005, 0.132, 0.040, 0.136, -0.06, 0, 0, opts.hatColor);
        headB.add(this.geos.torusThin, 0, 0.228, 0, 0.117, 0.121, 0.042, Math.PI * 0.5, 0, 0, brassHex); // railway braid band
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

    const headKnitMesh = this.createTrackedMesh(
      headKnitB,
      this.mats.victorianKnit,
      `${opts.name}_HeadKnit`,
      true,
      false,
      true,
    );
    if (headKnitMesh) headPivot.add(headKnitMesh);

    const headFurMesh = this.createTrackedMesh(
      headFurB,
      this.mats.victorianFur,
      `${opts.name}_HeadFur`,
      true,
      false,
      true,
    );
    if (headFurMesh) headPivot.add(headFurMesh);

    // Warm ivory eye sclera + glossy twinkling dark irises (double lantern catchlight spark!)
    const scleraB = new SculptBucket();
    scleraB.add(this.geos.sphere8, -0.036, 0.164, 0.091, 0.0155, 0.0125, 0.0095);
    scleraB.add(this.geos.sphere8, 0.036, 0.164, 0.091, 0.0155, 0.0125, 0.0095);
    const scleraMesh = this.createTrackedMesh(scleraB, this.mats.eyeSclera, `${opts.name}_EyeSclera`, false, false, false);
    if (scleraMesh) headPivot.add(scleraMesh);

    const eyeB = new SculptBucket();
    eyeB.add(this.geos.sphere8, -0.036, 0.164, 0.097, 0.0112, 0.0118, 0.0095);
    eyeB.add(this.geos.sphere8, 0.036, 0.164, 0.097, 0.0112, 0.0118, 0.0095);
    const eyeMesh = this.createTrackedMesh(eyeB, this.mats.eyeGloss, `${opts.name}_Eyes`, false, false, false);
    if (eyeMesh) headPivot.add(eyeMesh);

    // Animated blinking eyelids (hidden 96% of frames -> near-zero GPU overhead!)
    const eyelidPivot = new THREE.Group();
    eyelidPivot.name = `${opts.name}_Eyelids`;
    eyelidPivot.position.set(0, 0.165, 0.097);
    eyelidPivot.visible = false;
    headPivot.add(eyelidPivot);
    {
      const lidB = new SculptBucket();
      lidB.add(this.geos.sphere8, -0.036, 0, 0, 0.017, 0.0145, 0.0125, 0, 0, 0, skinHex);
      lidB.add(this.geos.sphere8, 0.036, 0, 0, 0.017, 0.0145, 0.0125, 0, 0, 0, skinHex);
      const lidMesh = this.createTrackedMesh(lidB, this.mats.victorianHead, `${opts.name}_EyelidMesh`, true, false, false);
      if (lidMesh) eyelidPivot.add(lidMesh);
    }

    // --- 2-Segment Articulated Arms (Shoulder -> Elbow -> Tailored Cuff / Curly Fur Cuff & Glove + Held Props!) ---
    const mittenHex = opts.scarfColor;

    const armL = new THREE.Group();
    armL.name = `${opts.name}_ArmL`;
    armL.position.set(shoulderX, shoulderY, 0);
    torsoPivot.add(armL);
    {
      const upperLB = new SculptBucket();
      upperLB.add(this.geos.sphere12, 0, 0.006, 0, 0.068 * sleeveW, 0.064 * sleeveW, 0.068 * sleeveW, 0, 0, 0, opts.coatColor);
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
      if (opts.furTrim) {
        // Turned velvet trim + plush curly shearling wrist cuff
        foreLB.add(this.geos.torusThin, 0, -0.194, 0, 0.048 * sleeveW, 0.048 * sleeveW, 0.042, Math.PI * 0.5, 0, 0, cuffTrimHex);
        const cuffFurLB = new SculptBucket();
        cuffFurLB.add(this.geos.torusThick, 0, -0.220, 0, 0.050 * sleeveW, 0.050 * sleeveW, 0.062, Math.PI * 0.5, 0, 0, furHex);
        const mCuffFurL = this.createTrackedMesh(cuffFurLB, this.mats.victorianFur, `${opts.name}_CuffFurL`, true, false, true);
        if (mCuffFurL) elbowL.add(mCuffFurL);
      } else {
        // Crisp turned-back tailored wool cuff with twin brass/horn cuff buttons!
        foreLB.add(this.geos.cyl12, 0, -0.208, 0, 0.047 * sleeveW, 0.052, 0.047 * sleeveW, 0, 0, 0, cuffTrimHex);
        foreLB.add(this.geos.torusThin, 0, -0.184, 0, 0.047 * sleeveW, 0.047 * sleeveW, 0.040, Math.PI * 0.5, 0, 0, lapelHex);
        foreLB.add(this.geos.sphere6, 0.046 * sleeveW, -0.198, -0.012, 0.006, 0.006, 0.006, 0, 0, 0, brassHex);
        foreLB.add(this.geos.sphere6, 0.046 * sleeveW, -0.214, -0.012, 0.006, 0.006, 0.006, 0, 0, 0, brassHex);
      }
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
      upperRB.add(this.geos.sphere12, 0, 0.006, 0, 0.068 * sleeveW, 0.064 * sleeveW, 0.068 * sleeveW, 0, 0, 0, opts.coatColor);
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
    if (opts.furTrim) {
      foreRB.add(this.geos.torusThin, 0, -0.194, 0, 0.048 * sleeveW, 0.048 * sleeveW, 0.042, Math.PI * 0.5, 0, 0, cuffTrimHex);
      const cuffFurRB = new SculptBucket();
      cuffFurRB.add(this.geos.torusThick, 0, -0.220, 0, 0.050 * sleeveW, 0.050 * sleeveW, 0.062, Math.PI * 0.5, 0, 0, furHex);
      const mCuffFurR = this.createTrackedMesh(cuffFurRB, this.mats.victorianFur, `${opts.name}_CuffFurR`, true, false, true);
      if (mCuffFurR) elbowR.add(mCuffFurR);
    } else {
      foreRB.add(this.geos.cyl12, 0, -0.208, 0, 0.047 * sleeveW, 0.052, 0.047 * sleeveW, 0, 0, 0, cuffTrimHex);
      foreRB.add(this.geos.torusThin, 0, -0.184, 0, 0.047 * sleeveW, 0.047 * sleeveW, 0.040, Math.PI * 0.5, 0, 0, lapelHex);
      foreRB.add(this.geos.sphere6, -0.046 * sleeveW, -0.198, -0.012, 0.006, 0.006, 0.006, 0, 0, 0, brassHex);
      foreRB.add(this.geos.sphere6, -0.046 * sleeveW, -0.214, -0.012, 0.006, 0.006, 0.006, 0, 0, 0, brassHex);
    }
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
      skinned: null,
      pelvisPivot,
      torsoPivot,
      hemPivot,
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
      legLength: 0.77 * scale,
      isLady,
      isChild,
      prop: opts.prop,
      baseArmLX,
      baseArmLY: 0,
      baseArmLZ,
      baseElbowLX,
      baseArmRX,
      baseArmRY: 0,
      baseArmRZ,
      baseElbowRX,
      blinkShut: 0,
      jawOpen: 0,
      lanternPitch: 0,
      lanternPitchVel: 0,
      lanternRoll: 0,
      lanternRollVel: 0,
      prevDrivePitch: baseArmRX + baseElbowRX,
      prevDriveRoll: baseArmRZ,
      prevHandX: 0,
      prevHandZ: 0,
      lanternInit: false,
      hemPitch: 0,
      hemPitchVel: 0,
      hemRoll: 0,
      hemRollVel: 0,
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
        headRoll: 0,
        gazeYaw: (i % 2 === 0 ? 1 : -1) * 0.14,
        gazePitch: 0.06,
        gazeHoldTimer: 1.5 + i * 0.42,
        breathTimer: 1.5 + i * 0.45,
        blinkTimer: 0.8 + i * 0.73,
        greetTimer: 0,
        customerBlend: 0,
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
        arcOffset: -1.00,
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
        arcOffset: -0.35,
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
        arcOffset: 0.35,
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
        arcOffset: 1.00,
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

    const arcRadius = 1.06;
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
        voiceIndex: i,
        headYaw: 0,
        headPitch: -0.04,
        headRoll: 0,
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
        headRoll: 0,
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
        coupleMateIndex: sp.partnerIndex,
        isChild: sp.isChild,
        phase: i * 0.93 + 0.25,
        stridePhase: i * 1.4,
        walkBlend: 1,
        speedScale: 1,
        prevSpeed: sp.walkSpeed,
        forwardAccel: 0,
        pauseTimer: 0,
        pauseCooldown: 2.5 + (i % 4) * 1.6,
        pauseActivity: 'browse',
        pauseLookX: 0,
        pauseLookZ: 0,
        settleTimer: 0,
        avoidOffset: 0,
        currentYaw: yaw,
        prevYaw: yaw,
        yawVel: 0,
        turnBank: 0,
        headYaw: 0,
        headPitch: 0,
        headRoll: 0,
        gazeYaw: 0,
        gazePitch: 0,
        gazeHoldTimer: 1.4 + (i % 5) * 0.55,
        chatTimer: 0,
        chatCooldown: 2.2 + (i % 3) * 1.8,
        chatSpeaking: false,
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

    // Wire symmetric coupleMateIndex so BOTH leader & follower know each other for living couple micro-stories!
    for (let i = 0; i < this.visitors.length; i++) {
      const v = this.visitors[i];
      if (v.partnerIndex >= 0 && v.partnerIndex < this.visitors.length) {
        v.coupleMateIndex = v.partnerIndex;
        this.visitors[v.partnerIndex].coupleMateIndex = i;
      }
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

  private updateRigBlink(rig: PersonRig, dt: number, timer: number): number {
    if (!rig.skinned) {
      return this.updateBlink(rig.eyelidPivot, dt, timer);
    }
    const next = timer - dt;
    if (next > 0) {
      rig.blinkShut = 0;
      return next;
    }
    const blinkDur = 0.135;
    if (next > -blinkDur) {
      const p = -next / blinkDur;
      rig.blinkShut = Math.sin(p * Math.PI);
      return next;
    }
    rig.blinkShut = 0;
    return 2.4 + this.rng() * 3.4;
  }

  private applyStandingLegGroundIK(
    skinned: SkinnedCharacterHandle,
    hipDx: number,
    hipDy: number,
    hipDz: number,
    legLen: number,
  ): void {
    const b = skinned.bones;
    const safeLen = Math.max(0.45, legLen);
    const drop = Math.max(0, -hipDy) + Math.abs(hipDz) * 0.24;
    const kneeFlex = Math.min(0.46, Math.sqrt(drop / (safeLen * 0.5)) * 0.70 + 0.045);
    const hipPitch = -kneeFlex * 0.52 - hipDz * 0.62;
    const footPitch = -(hipPitch + kneeFlex);
    const hipRoll = THREE.MathUtils.clamp(-hipDx / safeLen, -0.10, 0.10);
    const footRoll = -hipRoll;

    skinned.poseBoneCharSpace(b.thighL, hipPitch, 0.025, hipRoll);
    skinned.poseBoneCharSpace(b.shinL, kneeFlex, 0, 0);
    skinned.poseBoneCharSpace(b.footL, footPitch, 0, footRoll);
    skinned.poseBoneCharSpace(b.thighR, hipPitch, -0.025, hipRoll);
    skinned.poseBoneCharSpace(b.shinR, kneeFlex, 0, 0);
    skinned.poseBoneCharSpace(b.footR, footPitch, 0, footRoll);
  }

  private applySkinnedPersonPose(
    rig: PersonRig,
    elapsed: number,
    phase: number,
    windStrength: number,
    walkBlend: number,
    strideSwing: number,
    breath: number,
    handLWaveX: number,
    handLWaveZ: number,
    handRWaveX: number,
    handRWaveZ: number,
    isStanding: boolean,
  ): void {
    const sk = rig.skinned;
    if (!sk) return;
    const b = sk.bones;

    // 1. Pelvis / Hips translation & orientation (lateral shift, CoM bounce, bow counterbalance)
    const invScale = rig.scale > 0.1 ? 1 / rig.scale : 1;
    const hipDx = rig.pelvisPivot.position.x;
    const hipDy = rig.pelvisPivot.position.y * (isStanding ? 1 : invScale);
    const hipDz = rig.pelvisPivot.position.z;
    sk.offsetHips(hipDx, hipDy, hipDz);
    sk.poseBoneCharSpace(
      b.hips,
      rig.pelvisPivot.rotation.x,
      rig.pelvisPivot.rotation.y,
      rig.pelvisPivot.rotation.z,
    );

    // 2. 2-Stage Counter-Rotating Spine + Chest + Living Ribcage Breathing
    const tX = rig.torsoPivot.rotation.x;
    const tY = rig.torsoPivot.rotation.y;
    const tZ = rig.torsoPivot.rotation.z;
    sk.poseBoneCharSpace(b.spine, tX * 0.45, tY * 0.45, tZ * 0.45);
    sk.poseBoneCharSpace(b.chest, tX * 0.55 - breath * 0.015, tY * 0.55, tZ * 0.55);
    const breathScale = 1 + breath * 0.008 * (1 - walkBlend * 0.4);
    sk.scaleBelly(1, breathScale, 1 + breath * 0.012 * (1 - walkBlend * 0.4));

    // 3. 2-Stage Stabilized Neck + Head
    const hX = rig.headPivot.rotation.x;
    const hY = rig.headPivot.rotation.y;
    const hZ = rig.headPivot.rotation.z;
    sk.poseBoneCharSpace(b.neck, hX * 0.32, hY * 0.35, hZ * 0.25);
    sk.poseBoneCharSpace(b.head, hX * 0.68, hY * 0.65, hZ * 0.75);

    // 4. Sculpted Eyelid Blinks (+0.76 rad closes relaxed 21° upper lids cleanly down over eyeballs)
    const lidPitch = rig.blinkShut * 0.76;
    sk.poseBoneCharSpace(b.eyelidL, lidPitch, 0, 0);
    sk.poseBoneCharSpace(b.eyelidR, lidPitch, 0, 0);

    // 5. Expressive Jaw (Harmonized Caroler Singing / Couple Chatter / Shopkeeper Greetings)
    sk.poseBoneCharSpace(b.jaw, THREE.MathUtils.clamp(rig.jawOpen, 0, 0.35), 0, 0);

    // 6. Clavicle-Led Arms -> UpperArm -> Forearm -> Wrist-Lagged Hand
    const armLX = rig.armL.rotation.x;
    const armLY = rig.armL.rotation.y;
    const armLZ = rig.armL.rotation.z;
    const elbowLX = rig.elbowL.rotation.x;
    const armRX = rig.armR.rotation.x;
    const armRY = rig.armR.rotation.y;
    const armRZ = rig.armR.rotation.z;
    const elbowRX = rig.elbowR.rotation.x;

    const clavLiftL =
      Math.max(0, -armLX - 0.32) * 0.14 +
      Math.max(0, armLZ - 0.16) * 0.16 +
      breath * 0.012;
    const clavYawL = THREE.MathUtils.clamp(-armLX * 0.09, -0.09, 0.11);
    sk.poseBoneCharSpace(b.shoulderL, 0, clavYawL, clavLiftL);
    sk.poseBoneCharSpace(b.upperArmL, armLX, armLY, armLZ);
    sk.poseBoneCharSpace(b.forearmL, elbowLX, 0, 0);
    sk.poseBoneCharSpace(b.handL, handLWaveX, 0, handLWaveZ);

    // Keep Shoulder_R steady when holding gravity-stabilized hanging lanterns so pendulum stays exact
    const hasPendulumProp = rig.propPivot !== null;
    const clavLiftR = hasPendulumProp
      ? 0
      : Math.max(0, -armRX - 0.32) * 0.14 +
        Math.max(0, -armRZ - 0.16) * 0.16 +
        breath * 0.012;
    const clavYawR = hasPendulumProp
      ? 0
      : THREE.MathUtils.clamp(armRX * 0.09, -0.11, 0.09);
    sk.poseBoneCharSpace(b.shoulderR, 0, clavYawR, -clavLiftR);
    sk.poseBoneCharSpace(b.upperArmR, armRX, armRY, armRZ);
    sk.poseBoneCharSpace(b.forearmR, elbowRX, 0, 0);
    sk.poseBoneCharSpace(b.handR, hasPendulumProp ? 0 : handRWaveX, 0, hasPendulumProp ? 0 : handRWaveZ);

    // 7. 4-Phase Anatomical Walking Legs OR Analytical Boot-Grounded Standing IK
    let legLX = 0;
    let legRX = 0;
    if (!isStanding && rig.legL && rig.legR) {
      legLX = rig.legL.rotation.x;
      legRX = rig.legR.rotation.x;
      const kneeLX = rig.kneeL ? rig.kneeL.rotation.x : 0;
      const kneeRX = rig.kneeR ? rig.kneeR.rotation.x : 0;
      const ankleLX = rig.ankleL ? rig.ankleL.rotation.x : 0;
      const ankleRX = rig.ankleR ? rig.ankleR.rotation.x : 0;

      sk.poseBoneCharSpace(b.thighL, legLX, 0.025, 0);
      sk.poseBoneCharSpace(b.shinL, kneeLX, 0, 0);
      sk.poseBoneCharSpace(b.footL, ankleLX, 0, 0);
      sk.poseBoneCharSpace(b.thighR, legRX, -0.025, 0);
      sk.poseBoneCharSpace(b.shinR, kneeRX, 0, 0);
      sk.poseBoneCharSpace(b.footR, ankleRX, 0, 0);
    } else {
      const baseLegLen = rig.isChild ? 0.60 : rig.isLady ? 0.88 : 0.90;
      this.applyStandingLegGroundIK(sk, hipDx, hipDy, hipDz, baseLegLen);
    }

    // 8. 4-Bone Cloth Draping (CoatFront/Back/L/R) pushed dynamically by thigh swing + spring inertia!
    const skirtGain = rig.isLady ? 0.82 : rig.isChild ? 0.72 : 0.70;
    const frontThighPush = Math.max(0, -legLX, -legRX) * skirtGain;
    const backThighPush = Math.max(0, legLX, legRX) * skirtGain;
    const windHem = Math.sin(elapsed * (2.6 + windStrength * 1.4) + phase) * (0.014 + windStrength * 0.032);
    const windHemB = Math.cos(elapsed * (2.1 + windStrength * 1.2) + phase * 1.3) * (0.012 + windStrength * 0.028);

    const coatFrontX = -frontThighPush - Math.max(0, -rig.hemPitch) * 0.85 - Math.abs(windHem) * 0.7 - Math.max(0, tX) * 0.25;
    const coatBackX = backThighPush + Math.max(0, rig.hemPitch) * 1.05 + walkBlend * 0.07 + Math.abs(windHem) * 0.9;
    const sideFlare = Math.abs(strideSwing) * (rig.isLady ? 0.085 : 0.045) * walkBlend + Math.abs(windHemB) * 0.55;
    const coatLZ = sideFlare + Math.max(0, rig.hemRoll) * 0.95 + Math.max(0, windHemB);
    const coatRZ = -sideFlare - Math.max(0, -rig.hemRoll) * 0.95 + Math.min(0, windHemB);

    sk.poseBoneCharSpace(b.coatFront, THREE.MathUtils.clamp(coatFrontX, -0.58, 0.08), 0, 0);
    sk.poseBoneCharSpace(b.coatBack, THREE.MathUtils.clamp(coatBackX, -0.06, 0.62), 0, 0);
    sk.poseBoneCharSpace(b.coatL, 0, 0, THREE.MathUtils.clamp(coatLZ, -0.06, 0.34));
    sk.poseBoneCharSpace(b.coatR, 0, 0, THREE.MathUtils.clamp(coatRZ, -0.34, 0.06));

    // 9. 2-Bone Flowing Scarf (Scarf_1 -> Scarf_2) hugging coat chest & rippling gracefully sideways in alpine wind!
    const scarfFreq = 3.1 + windStrength * 2.0;
    const scarfAmp = 0.055 + windStrength * 0.14 + walkBlend * 0.075;
    const scWave1 =
      Math.sin(elapsed * scarfFreq + phase) * 0.72 +
      Math.sin(elapsed * (scarfFreq * 0.46) + phase * 1.7) * 0.28;
    const scWave2 =
      Math.sin(elapsed * scarfFreq + phase - 0.88) * 0.72 +
      Math.sin(elapsed * (scarfFreq * 0.46) + phase * 1.7 - 0.75) * 0.28;
    // Gentle forward lift so scarf drapes closely over the coat chest without jutting outward like a plank
    const sc1X = -0.012 - walkBlend * 0.022 - Math.abs(scWave1) * scarfAmp * 0.18;
    const sc2X = -0.018 - walkBlend * 0.032 - Math.abs(scWave2) * scarfAmp * 0.26;
    sk.poseBoneCharSpace(b.scarf1, sc1X, 0, scWave1 * scarfAmp);
    sk.poseBoneCharSpace(b.scarf2, sc2X, 0, scWave2 * scarfAmp * 1.42);
  }

  private organicBreath(elapsed: number, phase: number): number {
    // Natural slightly asymmetric ribcage breathing curve (brisker inhale lift, gentle relaxed exhale)
    const primary = Math.sin(elapsed * 1.62 + phase);
    const asym = Math.sin(elapsed * 3.24 + phase * 2.0 - 0.65) * 0.16;
    const slow = Math.sin(elapsed * 0.71 + phase * 1.9) * 0.24;
    return primary * 0.66 + asym + slow;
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
    const amp = 0.055 + windStrength * 0.18 + walkFactor * 0.085;
    const waveA = Math.sin(elapsed * (3.2 + windStrength * 2.1) + phase) * 0.72 +
      Math.sin(elapsed * (1.45 + windStrength * 0.9) + phase * 1.7) * 0.28;
    const waveB = Math.cos(elapsed * (2.5 + windStrength * 1.7) + phase) * 0.70 +
      Math.cos(elapsed * (1.12 + windStrength * 0.8) + phase * 2.1) * 0.30;
    scarfTailPivot.rotation.z = -0.04 + waveA * amp;
    scarfTailPivot.rotation.x = -0.015 - walkFactor * 0.045 + waveB * amp * 0.22;
  }

  private updateCoatHemSpring(
    rig: PersonRig,
    dt: number,
    elapsed: number,
    phase: number,
    windStrength: number,
    fwdAccel: number,
    turnBank: number,
    strideSwing: number,
    walkBlend: number,
  ): void {
    if (!rig.hemPivot || dt <= 1e-5) return;

    const omega = rig.isLady ? 7.8 : rig.isChild ? 9.4 : 8.8;
    const zeta = rig.isLady ? 0.40 : 0.46;
    const omegaSq = omega * omega;
    const twoZetaOmega = 2.0 * zeta * omega;

    // Cloth breeze flutter + walking acceleration inertial trail + stride hem swish + gravity drape during bows!
    const breezeP =
      (Math.sin(elapsed * 2.35 + phase) * 0.65 + Math.sin(elapsed * 1.05 + phase * 1.8) * 0.35) *
      (0.010 + windStrength * 0.036);
    const breezeR =
      (Math.cos(elapsed * 1.95 + phase * 1.2) * 0.65 + Math.cos(elapsed * 0.88 + phase) * 0.35) *
      (0.010 + windStrength * 0.034);

    const swayGain = rig.isLady ? 1.25 : rig.isChild ? 1.05 : 0.88;
    // +rotation.x swings coat hem BACKWARD (-Z); accelerating forward trails hem back, decelerating sweeps gently forward!
    const targetPitch =
      -rig.torsoPivot.rotation.x * 0.38 +
      walkBlend * (0.028 + Math.abs(strideSwing) * 0.030) * swayGain +
      THREE.MathUtils.clamp(fwdAccel * 0.032 * swayGain, -0.095, 0.095) +
      breezeP * swayGain;
    // -rotation.z swings coat hem toward -X (centrifugally outward during a left turnBank > 0) + skirt walking swish
    const targetRoll =
      -rig.torsoPivot.rotation.z * 0.25 -
      turnBank * 0.55 * swayGain +
      strideSwing * (rig.isLady ? 0.044 : 0.020) * walkBlend +
      breezeR * swayGain;

    const steps = dt > 0.032 ? Math.min(4, Math.ceil(dt / 0.025)) : 1;
    const h = dt / steps;
    for (let s = 0; s < steps; s++) {
      const accP = omegaSq * (targetPitch - rig.hemPitch) - twoZetaOmega * rig.hemPitchVel;
      rig.hemPitchVel += accP * h;
      rig.hemPitch += rig.hemPitchVel * h;

      const accR = omegaSq * (targetRoll - rig.hemRoll) - twoZetaOmega * rig.hemRollVel;
      rig.hemRollVel += accR * h;
      rig.hemRoll += rig.hemRollVel * h;
    }

    rig.hemPitch = THREE.MathUtils.clamp(rig.hemPitch, -0.14, 0.16);
    rig.hemRoll = THREE.MathUtils.clamp(rig.hemRoll, -0.12, 0.12);
    rig.hemPivot.rotation.x = rig.hemPitch;
    rig.hemPivot.rotation.z = rig.hemRoll;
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
    const playerNear = distSq < 42.25; // 6.5m warm beckoning & sleigh-bell greeting radius

    // Also notice nearby strolling visitors passing Santa's corner for living plaza storytelling (zero alloc!)
    let guestNear = playerNear;
    let guestX = playerPosition.x;
    let guestY = playerPosition.y + 1.55;
    let guestZ = playerPosition.z;
    let guestDistSq = distSq;
    if (!playerNear) {
      let bestVisDistSq = 25.0; // 5.0m friendly wave toward strolling guests
      for (let vi = 0; vi < this.visitors.length; vi++) {
        const vis = this.visitors[vi];
        const vdx = vis.worldX - s.position.x;
        const vdz = vis.worldZ - s.position.z;
        const vdSq = vdx * vdx + vdz * vdz;
        if (vdSq < bestVisDistSq) {
          bestVisDistSq = vdSq;
          guestNear = true;
          guestX = vis.worldX;
          guestY = vis.worldY + (vis.isChild ? 1.05 : 1.50);
          guestZ = vis.worldZ;
          guestDistSq = vdSq;
        }
      }
    }

    // Natural eye blink & lively multi-harmonic organic breathing/weight shift
    if (s.skinned) {
      const nextB = s.blinkTimer - dt;
      if (nextB > 0) {
        s.blinkShut = 0;
        s.blinkTimer = nextB;
      } else if (nextB > -0.135) {
        s.blinkShut = Math.sin((-nextB / 0.135) * Math.PI);
        s.blinkTimer = nextB;
      } else {
        s.blinkShut = 0;
        s.blinkTimer = 2.4 + this.rng() * 3.4;
      }
      // Organic non-metronomic alternating stance weight shift every 6-8s!
      s.stanceTimer -= dt;
      if (s.stanceTimer <= 0) {
        s.stanceTimer = 5.8 + this.rng() * 2.6;
        s.stanceSide = -s.stanceSide;
      }
      s.stanceShift += (s.stanceSide - s.stanceShift) * (1 - Math.exp(-1.2 * dt));
    } else {
      s.blinkTimer = this.updateBlink(s.eyelidPivot, dt, s.blinkTimer);
    }
    const breath = this.organicBreath(elapsed, 0.35);
    const sway = s.skinned
      ? s.stanceShift * 0.72 + Math.sin(elapsed * 0.53 + 0.85) * 0.28
      : this.organicSway(elapsed, 0.85);
    s.waveBlend += ((guestNear && !laughing ? 1 : 0) - s.waveBlend) * (1 - Math.exp(-5.5 * dt));

    // Warmer 3-beat "Ho! — Ho! — Ho!" belly laugh with secondary elastic jelly-belly chuckle ripple!
    let beat = 0;
    let jiggle = 0;
    let laughT = 0;
    let laughEnv = 0;
    if (laughing) {
      laughT = 1 - s.laughTimer / 3.2;
      laughEnv = Math.min(1, laughT / 0.08) * Math.min(1, (1 - laughT) / 0.14);
      beat = Math.pow(Math.abs(Math.sin(laughT * Math.PI * 3.0)), 1.45) * laughEnv;
      jiggle = Math.sin(laughT * Math.PI * 12.0) * (0.30 + 0.70 * beat) * laughEnv;
    }

    // Grounded pelvis weight shift & rhythmic belly-laugh knee bounce (boots stay glued on root!)
    s.pelvisPivot.position.x = sway * 0.016 * (1 - laughEnv * 0.45);
    s.pelvisPivot.position.y = -0.028 * beat - 0.005 * Math.abs(jiggle);
    s.pelvisPivot.rotation.z = sway * 0.012 * (1 - laughEnv * 0.5);

    const chestBreathScale = 1 + breath * 0.008 * (1 - laughEnv);
    s.torsoPivot.position.y = 0.78 + breath * 0.010 + 0.036 * beat + 0.006 * jiggle;
    s.torsoPivot.scale.set(
      1 + 0.044 * beat + 0.014 * jiggle,
      chestBreathScale - 0.018 * beat - 0.006 * jiggle,
      chestBreathScale + 0.056 * beat + 0.018 * jiggle,
    );
    s.torsoPivot.rotation.z =
      sway * 0.022 * (1 - laughEnv * 0.4) +
      (laughing ? Math.sin(laughT * Math.PI * 3.0) * 0.062 * laughEnv : Math.sin(elapsed * 2.2) * 0.018 * s.waveBlend);
    const targetTorsoX = laughing
      ? -0.112 * beat + 0.020 * jiggle + breath * 0.010
      : 0.045 * s.waveBlend + breath * 0.016;
    s.torsoPivot.rotation.x += (targetTorsoX - s.torsoPivot.rotation.x) * (1 - Math.exp(-9.0 * dt));
    s.torsoPivot.rotation.y =
      sway * 0.026 + (guestNear ? THREE.MathUtils.clamp(s.headYaw * 0.22, -0.14, 0.14) : 0);

    // Human Gaze Hold + Crisp Saccade State Machine with warm expressive head-tilts!
    let targetHeadYaw = s.gazeYaw;
    let targetHeadPitch = s.gazePitch;
    let targetHeadRoll = sway * 0.035;
    if ((distSq < 100 && distSq > 0.01) || guestNear) {
      const gdx = guestX - s.position.x;
      const gdz = guestZ - s.position.z;
      const worldToGuest = Math.atan2(gdx, gdz);
      const relYaw = wrapAnglePi(worldToGuest - s.baseYaw);
      targetHeadYaw = THREE.MathUtils.clamp(relYaw, -0.68, 0.68);
      const dy = guestY - (s.position.y + 1.66);
      targetHeadPitch = THREE.MathUtils.clamp(-Math.atan2(dy, Math.sqrt(Math.max(0.01, guestDistSq))), -0.22, 0.22);
      targetHeadRoll = laughing
        ? Math.sin(laughT * Math.PI * 3.0) * 0.11 * laughEnv
        : 0.065 * s.waveBlend * Math.sin(elapsed * 1.45 + 0.5) + THREE.MathUtils.clamp(relYaw * 0.10, -0.07, 0.07);
    } else {
      s.gazeHoldTimer -= dt;
      if (s.gazeHoldTimer <= 0) {
        s.gazeHoldTimer = 1.8 + this.rng() * 2.4;
        const pick = this.rng();
        if (pick < 0.24) {
          const relTree = wrapAnglePi(Math.atan2(-s.position.x, -s.position.z) - s.baseYaw);
          s.gazeYaw = THREE.MathUtils.clamp(relTree, -0.66, 0.66);
          s.gazePitch = -0.20;
        } else if (pick < 0.46) {
          const relCar = wrapAnglePi(Math.atan2(3.95 - s.position.x, 5.55 - s.position.z) - s.baseYaw);
          s.gazeYaw = THREE.MathUtils.clamp(relCar, -0.66, 0.66);
          s.gazePitch = -0.02;
        } else if (pick < 0.64) {
          s.gazeYaw = 0.40;
          s.gazePitch = 0.16;
        } else if (pick < 0.80) {
          s.gazeYaw = (this.rng() - 0.5) * 0.34;
          s.gazePitch = 0.01;
        } else {
          s.gazeYaw = -0.44;
          s.gazePitch = 0.04;
        }
      }
      targetHeadYaw = s.gazeYaw;
      targetHeadPitch = s.gazePitch;
      targetHeadRoll = THREE.MathUtils.clamp(s.gazeYaw * 0.08, -0.06, 0.06) + sway * 0.025;
    }

    const saccadeAlpha = 1 - Math.exp(-8.5 * dt);
    s.headYaw += (targetHeadYaw - s.headYaw) * saccadeAlpha;
    s.headPitch += (targetHeadPitch - s.headPitch) * saccadeAlpha;
    s.headRoll += (targetHeadRoll - s.headRoll) * (1 - Math.exp(-6.5 * dt));

    const welcomeNod = s.waveBlend * Math.sin(elapsed * 3.1) * 0.045;
    s.headPivot.rotation.y = s.headYaw;
    s.headPivot.rotation.x = s.headPitch - 0.165 * beat + 0.025 * jiggle + welcomeNod + breath * 0.015;
    s.headPivot.rotation.z = s.headRoll - s.torsoPivot.rotation.z * 0.35;

    // 2-segment articulated arms: Ho-Ho-Ho belly pat -> welcoming open arms, OR inviting beckoning wave + bell chime!
    const armAlpha = 1 - Math.exp(-9.0 * dt);
    let tArmRX: number;
    let tArmRY: number;
    let tArmRZ: number;
    let tElbowRX: number;
    let bellDrivePitch = 0;
    let bellDriveRoll = 0;
    let tArmLX: number;
    let tArmLY: number;
    let tArmLZ: number;
    let tElbowLX: number;

    if (laughing) {
      // Crisp double-ring accents synced to the 3 "Ho! — Ho! — Ho!" beats
      const ringPhase = laughT * Math.PI * 18.0;
      const ringAccent = (0.35 + 0.65 * beat) * laughEnv;
      const ringShoulder = Math.sin(ringPhase);
      const ringElbow = Math.sin(ringPhase - 0.25);

      tArmRX = -0.84 + ringShoulder * 0.15 * ringAccent;
      tArmRY = 0.12;
      tArmRZ = -0.28 + Math.cos(ringPhase) * 0.11 * ringAccent;
      tElbowRX = -1.12 - ringElbow * 0.26 * ringAccent;
      bellDrivePitch = -Math.sin(ringPhase - 0.52) * 0.42 * ringAccent;
      bellDriveRoll = Math.cos(ringPhase - 0.38) * 0.30 * ringAccent;

      // Beats 1–2: left hand happily pats jiggling round belly; Beat 3: sweeps outward in warm generous welcome!
      const welcomeBlend = THREE.MathUtils.smoothstep(laughT, 0.56, 0.76);
      const patArmX = -0.22 - 0.10 * beat - 0.03 * jiggle;
      const patArmY = -0.50;
      const patArmZ = 0.22 + 0.05 * beat;
      const patElbowX = -1.18 - 0.22 * beat;

      const openArmX = -0.60 - 0.10 * beat;
      const openArmY = 0.42;
      const openArmZ = 0.38 + 0.08 * beat;
      const openElbowX = -0.64 - 0.14 * beat;

      tArmLX = patArmX + (openArmX - patArmX) * welcomeBlend;
      tArmLY = patArmY + (openArmY - patArmY) * welcomeBlend;
      tArmLZ = patArmZ + (openArmZ - patArmZ) * welcomeBlend;
      tElbowLX = patElbowX + (openElbowX - patElbowX) * welcomeBlend;
    } else if (guestNear) {
      // Friendly rhythmic double-chime bell greeting with real spring wrist follow-through
      const chimeCycle = (elapsed * 0.52) % 1.0;
      const chimeGate = Math.pow(Math.max(0, Math.sin(chimeCycle * Math.PI)), 1.35);
      const rPhase = elapsed * 8.8;
      const rShoulder = Math.sin(rPhase);
      const rElbow = Math.sin(rPhase - 0.24);

      tArmRX = -0.64 + rShoulder * 0.10 * chimeGate;
      tArmRY = 0.08;
      tArmRZ = -0.22 + Math.cos(rPhase) * 0.08 * chimeGate;
      tElbowRX = -1.04 - rElbow * 0.18 * chimeGate;
      bellDrivePitch = -Math.sin(rPhase - 0.48) * 0.28 * chimeGate;
      bellDriveRoll = Math.cos(rPhase - 0.36) * 0.20 * chimeGate;

      // Inviting beckoning left-hand wave ("Come closer, friend!") with cozy curving sweep & forearm follow-through!
      const beckonCycle = (elapsed * 0.44 + 0.25) % 1.0;
      const beckonGate = Math.pow(Math.max(0, Math.sin(beckonCycle * Math.PI)), 1.2);
      const beckonWave = Math.sin(elapsed * 4.4);
      const beckonLag = Math.sin(elapsed * 4.4 - 0.50);

      tArmLX = -0.72 + beckonWave * 0.15 * beckonGate + breath * 0.03;
      tArmLY = 0.14 + Math.cos(elapsed * 4.4) * 0.20 * beckonGate;
      tArmLZ = 0.34 + Math.sin(elapsed * 2.2) * 0.08 * beckonGate;
      tElbowLX = -0.92 - (0.28 + beckonLag * 0.26) * beckonGate;
    } else {
      tArmRX = -0.22 + breath * 0.04;
      tArmRY = 0.04;
      tArmRZ = -0.14 + sway * 0.025;
      tElbowRX = -0.78 + breath * 0.05;
      bellDrivePitch = this.organicBreath(elapsed - 0.28, 0.35) * 0.07;
      bellDriveRoll = sway * 0.04;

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

    s.armL.rotation.x += (tArmLX - s.armL.rotation.x) * armAlpha;
    s.armL.rotation.y += (tArmLY - s.armL.rotation.y) * armAlpha;
    s.armL.rotation.z += (tArmLZ - s.armL.rotation.z) * armAlpha;
    s.elbowL.rotation.x += (tElbowLX - s.elbowL.rotation.x) * armAlpha;

    // Secondary spring-damped inertial physics for Santa's brass sleigh bell wrist & bouncing velvet hat tail!
    const bellHandX = s.armR.rotation.x + s.elbowR.rotation.x;
    const bellHandZ = s.armR.rotation.z;
    if (!s.springInit || dt <= 1e-5) {
      s.prevBellDriveX = bellHandX;
      s.prevBellDriveZ = bellHandZ;
      s.prevHeadPitch = s.headPivot.rotation.x;
      s.prevHeadYaw = s.headPivot.rotation.y;
      s.bellPitch = 0;
      s.bellPitchVel = 0;
      s.bellRoll = 0;
      s.bellRollVel = 0;
      s.hatTipPitch = 0;
      s.hatTipPitchVel = 0;
      s.hatTipRoll = 0;
      s.hatTipRollVel = 0;
      s.springInit = true;
    } else {
      const dBellX = THREE.MathUtils.clamp((bellHandX - s.prevBellDriveX) / dt, -10.0, 10.0);
      const dBellZ = THREE.MathUtils.clamp((bellHandZ - s.prevBellDriveZ) / dt, -10.0, 10.0);
      s.prevBellDriveX = bellHandX;
      s.prevBellDriveZ = bellHandZ;

      const dHeadP = THREE.MathUtils.clamp((s.headPivot.rotation.x - s.prevHeadPitch) / dt, -8.0, 8.0);
      const dHeadY = THREE.MathUtils.clamp((s.headPivot.rotation.y - s.prevHeadYaw) / dt, -8.0, 8.0);
      s.prevHeadPitch = s.headPivot.rotation.x;
      s.prevHeadYaw = s.headPivot.rotation.y;

      const bOmega = 14.8;
      const bZeta = 0.25;
      const bOmegaSq = bOmega * bOmega;
      const bTwoZO = 2.0 * bZeta * bOmega;

      const hOmega = 8.4;
      const hZeta = 0.27;
      const hOmegaSq = hOmega * hOmega;
      const hTwoZO = 2.0 * hZeta * hOmega;

      const hatBreezeP = Math.sin(elapsed * 2.1 + 0.4) * 0.032;
      const hatBreezeR = Math.cos(elapsed * 1.7 + 0.9) * 0.038;
      const hatLaughImp = (beat * 0.14 + jiggle * 0.08);

      const steps = dt > 0.032 ? Math.min(4, Math.ceil(dt / 0.025)) : 1;
      const h = dt / steps;
      for (let st = 0; st < steps; st++) {
        // Bell wrist damped spring follow-through
        const bAccP = bOmegaSq * (bellDrivePitch - s.bellPitch) - bTwoZO * s.bellPitchVel - dBellX * 3.8;
        s.bellPitchVel += bAccP * h;
        s.bellPitch += s.bellPitchVel * h;

        const bAccR = bOmegaSq * (bellDriveRoll - s.bellRoll) - bTwoZO * s.bellRollVel - dBellZ * 3.2;
        s.bellRollVel += bAccR * h;
        s.bellRoll += s.bellRollVel * h;

        // Velvet cap tail & pom-pom lively bounce spring
        const hAccP = hOmegaSq * (hatBreezeP + hatLaughImp - s.hatTipPitch) - hTwoZO * s.hatTipPitchVel - dHeadP * 1.6;
        s.hatTipPitchVel += hAccP * h;
        s.hatTipPitch += s.hatTipPitchVel * h;

        const hAccR = hOmegaSq * (hatBreezeR - s.hatTipRoll) - hTwoZO * s.hatTipRollVel - dHeadY * 1.3;
        s.hatTipRollVel += hAccR * h;
        s.hatTipRoll += s.hatTipRollVel * h;
      }

      s.bellPitch = THREE.MathUtils.clamp(s.bellPitch, -0.62, 0.62);
      s.bellRoll = THREE.MathUtils.clamp(s.bellRoll, -0.48, 0.48);
      s.hatTipPitch = THREE.MathUtils.clamp(s.hatTipPitch, -0.26, 0.26);
      s.hatTipRoll = THREE.MathUtils.clamp(s.hatTipRoll, -0.24, 0.24);
    }

    s.bellPivot.rotation.x = s.skinned ? s.bellPitch * 0.45 : s.bellPitch;
    s.bellPivot.rotation.z = s.skinned ? s.bellRoll * 0.45 : s.bellRoll;
    s.hatTailPivot.rotation.x = s.hatTipPitch;
    s.hatTailPivot.rotation.z = s.hatTipRoll;

    // Drive full 28-bone Hero Santa skeletal rig (Ho-Ho-Ho Jaw + Beard, Eyelids, 2-bone HatTail, Belly, Arms, Grounded Legs!)
    if (s.skinned) {
      const sk = s.skinned;
      const b = sk.bones;

      // 3-beat "Ho! — Ho! — Ho!" laughing Jaw opening (0 -> +0.34 rad moving lower lip & beard!)
      const talkRipple = Math.max(0, Math.sin(elapsed * 5.8) * Math.sin(elapsed * 2.15 + 0.5));
      const targetJaw = laughing
        ? THREE.MathUtils.clamp(0.055 * laughEnv + 0.275 * beat + Math.max(0, jiggle) * 0.035, 0, 0.345)
        : guestNear
          ? 0.015 + talkRipple * 0.11 * s.waveBlend
          : 0.0;
      s.jawOpen += (targetJaw - s.jawOpen) * (1 - Math.exp(-16.0 * dt));

      // Grounded pelvis weight shift & rhythmic belly-laugh knee dip (analytical leg IK keeps boots glued!)
      const hipDx = s.pelvisPivot.position.x * 1.15;
      const hipDy = s.pelvisPivot.position.y;
      sk.offsetHips(hipDx, hipDy, 0);
      sk.poseBoneCharSpace(b.hips, 0, 0, s.pelvisPivot.rotation.z);
      this.applyStandingLegGroundIK(sk, hipDx, hipDy, 0, 0.87);

      // 2-stage Spine + Chest + elastic belly jiggle (Chest counter-scales so spectacles & head stay crisp!)
      const tX = s.torsoPivot.rotation.x;
      const tY = s.torsoPivot.rotation.y;
      const tZ = s.torsoPivot.rotation.z;
      sk.poseBoneCharSpace(b.spine, tX * 0.45, tY * 0.45, tZ * 0.45);
      sk.poseBoneCharSpace(b.chest, tX * 0.55 - breath * 0.018, tY * 0.55, tZ * 0.55);
      sk.scaleBelly(
        1 + 0.034 * beat + 0.011 * jiggle,
        1 - 0.014 * beat - 0.004 * jiggle + breath * 0.006,
        1 + 0.048 * beat + 0.015 * jiggle + breath * 0.012,
      );

      // 2-stage Neck + Head + twinkling Eyelid_L/R blinks + laughing Jaw!
      const hX = s.headPivot.rotation.x;
      const hY = s.headPivot.rotation.y;
      const hZ = s.headPivot.rotation.z;
      sk.poseBoneCharSpace(b.neck, hX * 0.34, hY * 0.35, hZ * 0.25);
      sk.poseBoneCharSpace(b.head, hX * 0.66, hY * 0.65, hZ * 0.75);
      sk.poseBoneCharSpace(b.eyelidL, s.blinkShut * 0.76, 0, 0);
      sk.poseBoneCharSpace(b.eyelidR, s.blinkShut * 0.76, 0, 0);
      sk.poseBoneCharSpace(b.jaw, s.jawOpen, 0, 0);

      // 2-bone drooping velvet Santa hat tail whip (HatTail_1 -> HatTail_2 with merry pom-pom bounce!)
      const pomWhipP = s.hatTipPitch * 1.48 + jiggle * 0.11;
      const pomWhipR = s.hatTipRoll * 1.42 + Math.cos(elapsed * 2.8 - 0.55) * 0.045;
      sk.poseBoneCharSpace(b.hatTail1, s.hatTipPitch * 0.95, 0, s.hatTipRoll * 0.95);
      sk.poseBoneCharSpace(b.hatTail2, THREE.MathUtils.clamp(pomWhipP, -0.36, 0.36), 0, THREE.MathUtils.clamp(pomWhipR, -0.34, 0.34));

      // Clavicle-led left inviting beckon / belly pat + wrist-lagged right brass handbell chime!
      const clavL =
        Math.max(0, -s.armL.rotation.x - 0.28) * 0.14 +
        Math.max(0, s.armL.rotation.z - 0.14) * 0.16 +
        breath * 0.014;
      const clavR =
        Math.max(0, -s.armR.rotation.x - 0.28) * 0.14 +
        Math.max(0, -s.armR.rotation.z - 0.14) * 0.16 +
        breath * 0.014;
      sk.poseBoneCharSpace(b.shoulderL, 0, -s.armL.rotation.x * 0.08, clavL);
      sk.poseBoneCharSpace(b.upperArmL, s.armL.rotation.x, s.armL.rotation.y, s.armL.rotation.z);
      sk.poseBoneCharSpace(b.forearmL, s.elbowL.rotation.x, 0, 0);
      const waveWristL = guestNear && !laughing ? Math.sin(elapsed * 4.4 - 0.85) * 0.22 * s.waveBlend : 0;
      sk.poseBoneCharSpace(b.handL, waveWristL * 0.75, 0, waveWristL * 0.55);

      sk.poseBoneCharSpace(b.shoulderR, 0, s.armR.rotation.x * 0.08, -clavR);
      sk.poseBoneCharSpace(b.upperArmR, s.armR.rotation.x, s.armR.rotation.y, s.armR.rotation.z);
      sk.poseBoneCharSpace(b.forearmR, s.elbowR.rotation.x, 0, 0);
      sk.poseBoneCharSpace(b.handR, s.bellPitch * 0.55, 0, s.bellRoll * 0.55);

      // 4-bone plush velvet Santa robe flare on laugh bounce + gentle winter breeze
      const robeFlare = 0.055 * beat + 0.020 * Math.abs(jiggle);
      const robeBreeze = Math.sin(elapsed * 2.2 + 0.3) * 0.022;
      sk.poseBoneCharSpace(b.coatFront, -robeFlare - Math.abs(robeBreeze) * 0.6, 0, 0);
      sk.poseBoneCharSpace(b.coatBack, robeFlare + Math.abs(robeBreeze) * 0.8, 0, 0);
      sk.poseBoneCharSpace(b.coatL, 0, 0, robeFlare * 0.85 + Math.max(0, robeBreeze));
      sk.poseBoneCharSpace(b.coatR, 0, 0, -robeFlare * 0.85 + Math.min(0, robeBreeze));
    }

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

      // Also detect strolling visitors pausing / browsing right outside this stall (zero allocations!)
      let hasCustomer = playerNear;
      let custX = playerPosition.x;
      let custY = playerPosition.y + 1.55;
      let custZ = playerPosition.z;
      let custDistSq = distSq;
      let visitorBrowsing = false;
      if (!playerNear) {
        let bestDSq = 30.25; // 5.5m stall counter zone
        for (let vi = 0; vi < this.visitors.length; vi++) {
          const vis = this.visitors[vi];
          const vdx = vis.worldX - sk.position.x;
          const vdz = vis.worldZ - sk.position.z;
          const vdSq = vdx * vdx + vdz * vdz;
          const effectiveDistSq = vis.pauseTimer > 0 && vis.pauseActivity === 'browse' ? vdSq * 0.65 : vdSq;
          if (effectiveDistSq < bestDSq && vdSq < 30.25) {
            bestDSq = effectiveDistSq;
            hasCustomer = true;
            visitorBrowsing = vis.pauseTimer > 0;
            custX = vis.worldX;
            custY = vis.worldY + (vis.isChild ? 1.05 : 1.50);
            custZ = vis.worldZ;
            custDistSq = vdSq;
          }
        }
      }

      // Trigger fresh welcoming wave burst when a customer arrives at the stall counter!
      const prevBlend = sk.customerBlend;
      sk.customerBlend += ((hasCustomer ? 1 : 0) - sk.customerBlend) * (1 - Math.exp(-5.0 * dt));
      if (hasCustomer && prevBlend < 0.25 && sk.greetTimer <= 0) {
        sk.greetTimer = 2.6;
      }
      if (sk.greetTimer > 0) {
        sk.greetTimer = Math.max(0, sk.greetTimer - dt);
      }

      sk.blinkTimer = this.updateRigBlink(rig, dt, sk.blinkTimer);
      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, sk.phase, windStrength, 0);

      const breath = this.organicBreath(elapsed, sk.phase);
      const sway = this.organicSway(elapsed, sk.phase);

      // Lively ribcage breath elevation, counter lean-in & counter-tilted shoulder posture (boots planted!)
      rig.pelvisPivot.position.x = sway * 0.012;
      rig.pelvisPivot.rotation.z = -sway * 0.014;
      rig.torsoPivot.position.y = 0.74 + breath * 0.0085;
      rig.torsoPivot.scale.set(1, 1 + breath * 0.008, 1 + breath * 0.011);
      rig.torsoPivot.rotation.z = sway * 0.026 + (hasCustomer ? Math.sin(elapsed * 2.1 + sk.phase) * 0.018 : 0);
      const targetTorsoX = hasCustomer
        ? 0.095 * sk.customerBlend + breath * 0.012
        : breath * 0.016;
      rig.torsoPivot.rotation.x += (targetTorsoX - rig.torsoPivot.rotation.x) * (1 - Math.exp(-5.5 * dt));

      // Human Gaze Hold + Crisp Saccade State Machine + friendly welcoming head-tilts!
      let targetHeadYaw = sk.gazeYaw;
      let targetHeadPitch = sk.gazePitch;
      let targetHeadRoll = sway * 0.028;
      if (sk.role === 'station' && trainSignaling) {
        const relTrain = wrapAnglePi(Math.atan2(locoX - sk.position.x, locoZ - sk.position.z) - sk.baseYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relTrain, -0.78, 0.78);
        targetHeadPitch = -0.04 + Math.sin(elapsed * 3.4) * 0.03;
        targetHeadRoll = -0.05;
      } else if (hasCustomer && custDistSq > 0.01) {
        const rel = wrapAnglePi(Math.atan2(custX - sk.position.x, custZ - sk.position.z) - sk.baseYaw);
        targetHeadYaw = THREE.MathUtils.clamp(rel, -0.75, 0.75);
        const dy = custY - (sk.position.y + 1.54);
        const friendlyNod = Math.sin(elapsed * 3.8 + sk.phase) * (visitorBrowsing || playerNear ? 0.048 : 0.025);
        targetHeadPitch = THREE.MathUtils.clamp(-Math.atan2(dy, Math.sqrt(custDistSq)), -0.20, 0.22) + friendlyNod;
        // Warm friendly head-tilt inviting guests to browse!
        targetHeadRoll =
          (i % 2 === 0 ? 1 : -1) * 0.085 * sk.customerBlend + Math.sin(elapsed * 1.6 + sk.phase) * 0.035;
      } else {
        sk.gazeHoldTimer -= dt;
        if (sk.gazeHoldTimer <= 0) {
          sk.gazeHoldTimer = 1.6 + this.rng() * 2.6;
          const pick = this.rng();
          if (pick < 0.42) {
            // Inspecting wares / polishing mugs / wrapping parcels on stall counter
            sk.gazeYaw = (this.rng() - 0.5) * 0.44;
            sk.gazePitch = 0.17 + this.rng() * 0.08;
          } else if (pick < 0.66) {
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
        targetHeadRoll = THREE.MathUtils.clamp(sk.gazeYaw * 0.08, -0.06, 0.06) + sway * 0.022;
      }

      sk.headYaw += (targetHeadYaw - sk.headYaw) * saccadeAlpha;
      sk.headPitch += (targetHeadPitch - sk.headPitch) * saccadeAlpha;
      sk.headRoll += (targetHeadRoll - sk.headRoll) * (1 - Math.exp(-6.5 * dt));
      rig.headPivot.rotation.y = sk.headYaw;
      rig.headPivot.rotation.x = sk.headPitch + breath * 0.015;
      rig.headPivot.rotation.z = sk.headRoll - rig.torsoPivot.rotation.z * 0.4;
      rig.torsoPivot.rotation.y = sway * 0.034 + sk.headYaw * 0.18 * sk.customerBlend;

      // Left arm: lively welcoming wave when greeting customer OR rich craft micro-motions (mug-polishing / parcel-wrapping)!
      const wavingCustomer = playerNear || (hasCustomer && sk.greetTimer > 0);
      const craftBeat = elapsed * 4.6 + sk.phase;
      const craftLag = craftBeat - 0.44;
      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;

      if (wavingCustomer) {
        // Alternates lively welcoming wave with warm inviting counter gesture so it never loops robotically
        const waveCycle = (elapsed * 0.45 + sk.phase) % 1.0;
        const doWave = playerNear && (waveCycle < 0.62 || sk.greetTimer > 0.3);
        if (doWave) {
          const wave = Math.sin(elapsed * 7.2 + sk.phase);
          const waveLag = Math.sin(elapsed * 7.2 + sk.phase - 0.50);
          tArmLX = -0.94 + wave * 0.13;
          tArmLZ = 0.46 + Math.cos(elapsed * 7.2 + sk.phase) * 0.16;
          tElbowLX = -1.04 + waveLag * 0.25;
        } else {
          // Warm open-palm welcoming gesture across the market stall wares
          const offer = Math.sin(elapsed * 2.8 + sk.phase);
          tArmLX = -0.46 + offer * 0.10;
          tArmLZ = 0.22 + Math.cos(elapsed * 2.8 + sk.phase) * 0.09;
          tElbowLX = -0.82 + Math.sin(elapsed * 2.8 + sk.phase - 0.42) * 0.14;
        }
      } else if (sk.role === 'gluhwein' || sk.role === 'lanterns') {
        // Rhythmic circular mug-polishing / lantern-glass buffing micro-motion over counter!
        const polishGate = Math.pow(Math.max(0, Math.sin(elapsed * 0.62 + sk.phase)), 1.4);
        tArmLX = -0.34 + Math.sin(craftBeat) * 0.11 * polishGate + breath * 0.04;
        tArmLZ = -0.06 + Math.cos(craftBeat) * 0.12 * polishGate;
        tElbowLX = -0.96 + Math.sin(craftLag) * 0.16 * polishGate;
      } else if (sk.role === 'toys' || sk.role === 'bakery' || sk.role === 'ornaments') {
        // Cozy parcel-wrapping / ribbon-tying / tissue-folding micro-motions over stall counter!
        const wrapGate = Math.pow(Math.max(0, Math.sin(elapsed * 0.55 + sk.phase + 0.8)), 1.3);
        const fold = Math.sin(craftBeat * 0.92);
        const foldLag = Math.sin(craftBeat * 0.92 - 0.46);
        tArmLX = -0.38 + fold * 0.12 * wrapGate + breath * 0.035;
        tArmLZ = -0.10 + Math.cos(craftBeat * 0.92) * 0.14 * wrapGate;
        tElbowLX = -1.02 + foldLag * 0.18 * wrapGate;
      } else {
        // Station ticket master checking pocket watch / stamping tickets
        const stampPulse = Math.pow(Math.max(0, Math.sin(elapsed * 2.1 + sk.phase)), 4);
        tArmLX = -0.26 - stampPulse * 0.12 + breath * 0.04;
        tArmLZ = 0.04 + sway * 0.03;
        tElbowLX = -0.78 - stampPulse * 0.18 + breath * 0.05;
      }
      rig.armL.rotation.x += (tArmLX - rig.armL.rotation.x) * armAlpha;
      rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * armAlpha;
      rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * armAlpha;

      // Right arm performs authentic bent-elbow artisan craft gesture with natural elbow follow-through!
      let tArmRX = rig.baseArmRX;
      let tArmRZ = rig.baseArmRZ;
      let tElbowRX = rig.baseElbowRX;

      if (sk.role === 'gluhwein') {
        // Circular wooden/brass cauldron stirring with periodic tasting/ladle lift
        const stirLift = Math.pow(Math.max(0, Math.sin(elapsed * 0.55)), 6) * 0.18;
        tArmRX = rig.baseArmRX - stirLift + Math.sin(elapsed * 2.55) * 0.15;
        tArmRZ = rig.baseArmRZ + Math.cos(elapsed * 2.55) * 0.15;
        tElbowRX = rig.baseElbowRX - stirLift * 0.5 + Math.cos(elapsed * 2.55 - 0.42) * 0.15;
      } else if (sk.role === 'station' && trainSignaling) {
        // Hold railway brass signal lantern high & swing smoothly as Winterbahn enters station!
        const sigWave = Math.sin(elapsed * 4.2);
        tArmRX = -0.78 + sigWave * 0.10;
        tArmRZ = -0.22 + Math.cos(elapsed * 4.2) * 0.14;
        tElbowRX = -0.94 + Math.sin(elapsed * 4.2 - 0.45) * 0.12;
      } else if (sk.role === 'ornaments' || sk.role === 'toys') {
        // Proudly presenting & admiring handcrafted bauble / Erzgebirge nutcracker (lifts toward guest!)
        const showLift = sk.customerBlend * 0.16;
        tArmRX = rig.baseArmRX - 0.08 - showLift + Math.sin(elapsed * 2.2 + sk.phase) * 0.07;
        tArmRZ = rig.baseArmRZ + sway * 0.06;
        tElbowRX = rig.baseElbowRX - 0.08 - showLift * 0.4 + Math.sin(elapsed * 2.2 + sk.phase - 0.35) * 0.09;
      } else if (sk.role === 'bakery') {
        // Offering warm golden pretzel platter forward with inviting tilt
        const offerLift = sk.customerBlend * 0.14;
        tArmRX = rig.baseArmRX - offerLift + breath * 0.06;
        tArmRZ = rig.baseArmRZ + sway * 0.05;
        tElbowRX = rig.baseElbowRX - offerLift * 0.35 + this.organicBreath(elapsed - 0.25, sk.phase) * 0.07;
      } else {
        // Raising warm hurricane lantern gently to illuminate stall & customer
        const glowLift = sk.customerBlend * 0.18;
        tArmRX = rig.baseArmRX - glowLift + breath * 0.06;
        tArmRZ = rig.baseArmRZ + sway * 0.05;
        tElbowRX = rig.baseElbowRX - glowLift * 0.25 + this.organicBreath(elapsed - 0.25, sk.phase) * 0.065;
      }
      rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * armAlpha;
      rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * armAlpha;
      rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * armAlpha;

      this.updateHeldLanternSpring(rig, dt, elapsed, sk.phase, windStrength, 0, 0);
      this.updateCoatHemSpring(rig, dt, elapsed, sk.phase, windStrength, 0, 0, 0, 0);

      if (rig.skinned) {
        // Warm welcoming conversational Jaw chatter when greeting approaching guests!
        const greetSyllable = Math.max(0, Math.sin(elapsed * 6.4 + sk.phase) * Math.sin(elapsed * 2.35 + sk.phase * 1.4));
        const targetJaw =
          hasCustomer && (sk.greetTimer > 0 || playerNear || visitorBrowsing)
            ? (0.02 + greetSyllable * 0.145) * sk.customerBlend
            : 0;
        rig.jawOpen += (targetJaw - rig.jawOpen) * (1 - Math.exp(-15.0 * dt));
        const waveWristL = wavingCustomer ? Math.sin(elapsed * 7.2 + sk.phase - 0.85) * 0.24 : 0;
        this.applySkinnedPersonPose(
          rig,
          elapsed,
          sk.phase,
          windStrength,
          0,
          0,
          breath,
          waveWristL * 0.65,
          waveWristL * 0.55,
          0,
          0,
          true,
        );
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
    const appT = applauding ? 1.0 - this.carolerApplauseTimer / 3.2 : 0; // 0 -> 1
    // Act 1 (0..0.56): Joyful deep Victorian bow + proud high pole-lantern lift!
    const bowEnv = applauding
      ? Math.sin(THREE.MathUtils.clamp(appT / 0.56, 0, 1) * Math.PI)
      : 0;
    // Act 2 (0.48..1.0): Exuberant rise, clapping / cheerful encore wave & joyful bounce!
    const clapEnv = applauding
      ? Math.sin(THREE.MathUtils.clamp((appT - 0.48) / 0.52, 0, 1) * Math.PI)
      : 0;
    const applauseEnv = applauding ? Math.sin(appT * Math.PI) : 0;

    // Synchronized shared 3/4 Christmas carol musical pulse (~103 BPM -> 0.58s/beat, 1.74s/bar, 6.96s 4-bar phrase!)
    const beatF = elapsed / 0.58;
    const measureF = beatF / 3.0;
    const phraseF = beatF / 12.0;
    const measurePhase = measureF - Math.floor(measureF); // [0..1) across beats 1-2-3
    const phrasePhase = phraseF - Math.floor(phraseF); // [0..1) across 4-bar phrase
    const phraseIndex = Math.floor(phraseF);

    // Classic 3/4 choral waltz sway (left on odd bars, right on even bars) + downbeat pulse + lyrical phrase swell
    const waltzSway = Math.sin(measureF * Math.PI);
    const beatDownPulse = Math.pow(Math.max(0, Math.cos(measurePhase * Math.PI * 2)), 2); // strong beat 1
    const beatLilt = Math.sin(measurePhase * Math.PI * 6) * 0.35 + Math.cos(measurePhase * Math.PI * 2) * 0.65;
    // Collective choir inhale right before the new 4-bar phrase begins!
    const collectiveInhale =
      THREE.MathUtils.smoothstep(phrasePhase, 0.86, 0.96) *
      (1.0 - THREE.MathUtils.smoothstep(phrasePhase, 0.96, 1.0));
    const phraseArc = Math.sin(THREE.MathUtils.clamp(phrasePhase / 0.86, 0, 1) * Math.PI);

    const armAlpha = 1 - Math.exp(-9.0 * dt);
    const saccadeAlpha = 1 - Math.exp(-8.5 * dt);

    const cdx = playerPosition.x - this.carolerCenter.x;
    const cdz = playerPosition.z - this.carolerCenter.z;
    const distCenterSq = cdx * cdx + cdz * cdz;
    const nearCarolers = distCenterSq < 256; // 16m for frosty singing breath wisps
    const playerClose = distCenterSq < 100; // 10m warm audience eye contact

    // Synchronized collective frosty breath release right on the first held note of each musical phrase!
    let emitPhraseBreath = false;
    if (!applauding && nearCarolers && phrasePhase >= 0.04 && phrasePhase < 0.25 && phraseIndex !== this.carolerLastPhraseIndex) {
      this.carolerLastPhraseIndex = phraseIndex;
      emitPhraseBreath = true;
    }

    for (let i = 0; i < this.carolers.length; i++) {
      const c = this.carolers[i];
      const rig = c.rig;

      c.blinkTimer = this.updateRigBlink(rig, dt, c.blinkTimer);
      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, c.phase, windStrength, 0);

      // Shared musical pulse with delicate vocal-harmony offset so all 4 feel unified yet organically human
      const voiceLag = c.voiceIndex * 0.055;
      const harmonicSway = Math.sin((measureF - voiceLag * 0.2) * Math.PI);
      const harmonicBob = Math.sin((measurePhase * 2.0 - voiceLag) * Math.PI) * 0.55 + beatDownPulse * 0.45;
      const breath = this.organicBreath(elapsed, c.phase);

      // Center-of-Mass Pelvic Counterbalance on bows (boots stay planted on root!) + graceful waltz weight shift
      rig.pelvisPivot.position.z = -0.062 * bowEnv;
      rig.pelvisPivot.position.y = -0.020 * bowEnv + Math.abs(Math.sin(elapsed * 9.5 + c.phase)) * 0.012 * clapEnv;
      rig.pelvisPivot.position.x = harmonicSway * 0.018 * (1 - applauseEnv);
      rig.pelvisPivot.rotation.z = -harmonicSway * 0.020 * (1 - applauseEnv);

      // Human Gaze Hold + Musical Harmony Cue Glances + Expressive Head-Bob & Tilt!
      let targetHeadYaw = c.gazeYaw;
      let targetHeadPitch = c.gazePitch;
      let targetHeadRoll = harmonicSway * 0.075 * (0.55 + 0.45 * phraseArc);

      if (applauding) {
        if (playerClose) {
          const relP = wrapAnglePi(Math.atan2(playerPosition.x - c.position.x, playerPosition.z - c.position.z) - c.baseYaw);
          targetHeadYaw = THREE.MathUtils.clamp(relP, -0.58, 0.58);
        } else {
          targetHeadYaw = 0;
        }
        targetHeadPitch = 0.16 * bowEnv - 0.08 * clapEnv + Math.sin(elapsed * 9.0 + c.phase) * 0.06 * clapEnv;
        targetHeadRoll = Math.sin(elapsed * 4.5 + c.phase) * 0.08 * applauseEnv;
      } else if (collectiveInhale > 0.35) {
        // Brief collective choir cue glance toward center of semicircle right before phrase downbeat!
        const inwardDir = i < 2 ? 1 : -1;
        targetHeadYaw = inwardDir * 0.24 * collectiveInhale;
        targetHeadPitch = -0.07 * collectiveInhale;
        targetHeadRoll = inwardDir * 0.04 * collectiveInhale;
      } else {
        c.gazeHoldTimer -= dt;
        if (c.gazeHoldTimer <= 0) {
          c.gazeHoldTimer = 1.6 + this.rng() * 2.4;
          const pick = this.rng();
          if (!c.isLanternHolder && pick < 0.34) {
            c.gazeYaw = (this.rng() - 0.5) * 0.12;
            c.gazePitch = 0.18;
          } else if (pick < 0.66 && playerClose) {
            const relP = wrapAnglePi(Math.atan2(playerPosition.x - c.position.x, playerPosition.z - c.position.z) - c.baseYaw);
            c.gazeYaw = THREE.MathUtils.clamp(relP, -0.62, 0.62);
            c.gazePitch = -0.04;
          } else if (pick < 0.84) {
            const sideDir = i === 0 ? 1 : i === this.carolers.length - 1 ? -1 : this.rng() < 0.5 ? -1 : 1;
            c.gazeYaw = sideDir * 0.40;
            c.gazePitch = -0.02;
          } else {
            c.gazeYaw = (this.rng() - 0.5) * 0.26;
            c.gazePitch = -0.17;
          }
        }
        targetHeadYaw = c.gazeYaw;
        targetHeadPitch = c.gazePitch;
      }

      c.headYaw += (targetHeadYaw - c.headYaw) * saccadeAlpha;
      c.headPitch += (targetHeadPitch - c.headPitch) * saccadeAlpha;
      c.headRoll += (targetHeadRoll - c.headRoll) * (1 - Math.exp(-7.0 * dt));

      const musicalHeadBob = applauding ? 0 : harmonicBob * 0.048 - phraseArc * 0.055;
      rig.headPivot.rotation.y = c.headYaw;
      rig.headPivot.rotation.x = c.headPitch + musicalHeadBob + breath * 0.010;
      rig.headPivot.rotation.z = c.headRoll - rig.torsoPivot.rotation.z * 0.30;

      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;
      let tArmRX: number;
      let tArmRZ: number;
      let tElbowRX: number;

      if (applauding) {
        // Exuberant coordinated Victorian bow -> joyful rise with claps / cheering wave & proud pole-lantern lift!
        const joyBounce = Math.abs(Math.sin(elapsed * 9.5 + c.phase)) * 0.014 * clapEnv;
        rig.torsoPivot.rotation.x = 0.36 * bowEnv - 0.05 * clapEnv;
        rig.torsoPivot.rotation.z = waltzSway * 0.028 + Math.sin(elapsed * 4.8 + c.phase) * 0.045 * clapEnv;
        rig.torsoPivot.rotation.y = Math.sin(elapsed * 3.0 + c.phase) * 0.065 * applauseEnv;
        rig.torsoPivot.position.y = 0.74 + 0.010 * bowEnv + joyBounce;
        rig.torsoPivot.scale.set(1, 1 + 0.014 * clapEnv, 1 + 0.016 * clapEnv);

        if (c.isLanternHolder) {
          // Proudly lift the tall brass pole lantern high on the bow & keep it raised in celebration!
          const liftEnv = Math.max(bowEnv, clapEnv * 0.72);
          tArmRX = rig.baseArmRX - 0.62 * liftEnv;
          tArmRZ = rig.baseArmRZ - 0.14 * liftEnv;
          tElbowRX = rig.baseElbowRX + 0.16 * liftEnv;
          // Free left hand sweeps courteously during bow, then waves exuberantly on the rise!
          const wave = Math.sin(elapsed * 9.2 + c.phase);
          const waveLag = Math.sin(elapsed * 9.2 + c.phase - 0.48);
          tArmLX = -0.35 * bowEnv + (-1.08 + wave * 0.18) * clapEnv;
          tArmLZ = 0.38 * bowEnv + (0.52 + Math.cos(elapsed * 9.2 + c.phase) * 0.20) * clapEnv;
          tElbowLX = -0.58 * bowEnv + (-1.02 + waveLag * 0.26) * clapEnv;
        } else {
          // Songbook singers: gracious bow holding hymnal -> joyful rhythmic celebratory applause clap + cheerful wave!
          const clapPulse = Math.pow(Math.abs(Math.sin(elapsed * 10.5 + c.voiceIndex * 0.35)), 1.6);
          const wave = Math.sin(elapsed * 8.6 + c.phase);
          const waveLag = Math.sin(elapsed * 8.6 + c.phase - 0.48);
          if (i === 1) {
            // Soprano raises left hand in joyous festive wave while cradling hymnal!
            tArmLX = rig.baseArmLX * (1 - applauseEnv) + (-0.28 * bowEnv + (-1.02 + wave * 0.16) * clapEnv);
            tArmLZ = rig.baseArmLZ * (1 - applauseEnv) + (0.28 * bowEnv + (0.48 + Math.cos(elapsed * 8.6 + c.phase) * 0.18) * clapEnv);
            tElbowLX = rig.baseElbowLX * (1 - applauseEnv) + (-0.75 * bowEnv + (-1.04 + waveLag * 0.24) * clapEnv);
            tArmRX = rig.baseArmRX + 0.12 * bowEnv - 0.14 * clapEnv;
            tArmRZ = rig.baseArmRZ;
            tElbowRX = rig.baseElbowRX + 0.12 * bowEnv - 0.12 * clapEnv;
          } else {
            // Tenor & Alto perform joyous rhythmic double-clap pulses on the rise!
            tArmLX = rig.baseArmLX + 0.10 * bowEnv - 0.24 * clapEnv;
            tArmLZ = rig.baseArmLZ - (0.14 - clapPulse * 0.24) * clapEnv;
            tElbowLX = rig.baseElbowLX + 0.10 * bowEnv - (0.18 + clapPulse * 0.16) * clapEnv;
            tArmRX = rig.baseArmRX + 0.10 * bowEnv - 0.24 * clapEnv;
            tArmRZ = rig.baseArmRZ + (0.14 - clapPulse * 0.24) * clapEnv;
            tElbowRX = rig.baseElbowRX + 0.10 * bowEnv - (0.18 + clapPulse * 0.16) * clapEnv;
          }
        }
      } else {
        // Collective breath-in elevation + lyrical 3/4 musical ribcage sway & shoulder counter-tilt!
        const inhaleLift = collectiveInhale * 0.015;
        const waltzLift = beatDownPulse * 0.011 + phraseArc * 0.006;
        rig.torsoPivot.position.y = 0.74 + waltzLift + inhaleLift + breath * 0.004;
        rig.torsoPivot.scale.set(
          1,
          1 + collectiveInhale * 0.016 + phraseArc * 0.009,
          1 + collectiveInhale * 0.022 + phraseArc * 0.012,
        );
        rig.torsoPivot.rotation.x = -phraseArc * 0.036 - collectiveInhale * 0.028 + beatLilt * 0.018;
        rig.torsoPivot.rotation.z = harmonicSway * 0.068;
        rig.torsoPivot.rotation.y = harmonicSway * 0.055 + this.organicSway(elapsed, c.phase) * 0.024;

        if (c.isLanternHolder) {
          // True 3/4 musical triangle conducting pattern on left arm (Beat 1 down, Beat 2 out, Beat 3 up-rebound!)
          const beatAng = measurePhase * Math.PI * 2;
          const condDown = Math.cos(beatAng); // peaks down on beat 1
          const condOut = Math.sin(beatAng - 0.65); // sweeps outward on beat 2
          const condRebound = Math.sin(beatAng - 1.15); // graceful forearm follow-through!
          tArmLX = -0.44 + condDown * 0.18 - collectiveInhale * 0.16 - phraseArc * 0.08;
          tArmLZ = 0.26 + condOut * 0.18;
          tElbowLX = -0.94 + condRebound * 0.24 - collectiveInhale * 0.10;

          // Tall brass pole lantern sways softly in 3/4 harmony
          tArmRX = rig.baseArmRX - phraseArc * 0.06 + harmonicSway * 0.04;
          tArmRZ = rig.baseArmRZ;
          tElbowRX = rig.baseElbowRX + Math.sin(beatAng - 0.45) * 0.045;
        } else {
          // Songbooks poise on pre-phrase inhale & rise expressively on musical phrasing crescendos!
          const phrasingLift = phraseArc * 0.13 + collectiveInhale * 0.07;
          const pulseLag = Math.sin((measurePhase * 2.0 - 0.25 - voiceLag) * Math.PI) * 0.045;
          tArmLX = rig.baseArmLX - phrasingLift + beatDownPulse * 0.035;
          tArmLZ = rig.baseArmLZ + harmonicSway * 0.025;
          tElbowLX = rig.baseElbowLX - phrasingLift * 0.65 + pulseLag;
          tArmRX = rig.baseArmRX - phrasingLift + beatDownPulse * 0.035;
          tArmRZ = rig.baseArmRZ + harmonicSway * 0.025;
          tElbowRX = rig.baseElbowRX - phrasingLift * 0.65 + pulseLag;
        }
      }

      rig.armL.rotation.x += (tArmLX - rig.armL.rotation.x) * armAlpha;
      rig.armL.rotation.y += ((applauding && i === 1 ? 0 : rig.baseArmLY) - rig.armL.rotation.y) * armAlpha;
      rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * armAlpha;
      rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * armAlpha;
      rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * armAlpha;
      rig.armR.rotation.y += (rig.baseArmRY - rig.armR.rotation.y) * armAlpha;
      rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * armAlpha;
      rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * armAlpha;

      this.updateHeldLanternSpring(rig, dt, elapsed, c.phase, windStrength, 0, harmonicSway * 0.09);
      this.updateCoatHemSpring(rig, dt, elapsed, c.phase, windStrength, 0, harmonicSway * 0.03, 0, 0);

      if (rig.skinned) {
        // Visible 4-part harmonized singing Jaw across Tenor (0), Soprano (1), Alto (2), Baritone (3)!
        // Closes cleanly on collective pre-phrase inhale breath, opens expressively on held lyrical vowels!
        const voiceRate = c.voiceIndex === 0 ? 3.5 : c.voiceIndex === 1 ? 4.3 : c.voiceIndex === 2 ? 3.8 : 2.9;
        const syllable = 0.52 + 0.48 * Math.sin(elapsed * voiceRate + c.phase * 2.1);
        const vibrato = 0.018 * Math.sin(elapsed * 13.5 + c.phase);
        const breathMask = 1.0 - collectiveInhale * 0.92;
        const singOpen = (0.075 + (0.145 * phraseArc + 0.045 * beatDownPulse) * syllable + vibrato) * breathMask;
        const cheerOpen = 0.16 * clapEnv * (0.55 + 0.45 * Math.sin(elapsed * 9.5 + c.phase));
        const targetJaw = applauding ? cheerOpen : Math.max(0.01, singOpen);
        rig.jawOpen += (targetJaw - rig.jawOpen) * (1 - Math.exp(-15.0 * dt));

        // Expressive left wrist flourish for Caroler 4 conducting 3/4 time & cheer waves!
        let wristLX = 0;
        let wristLZ = 0;
        if (applauding && (c.isLanternHolder || i === 1)) {
          const w = Math.sin(elapsed * 9.0 + c.phase - 0.85) * 0.24 * clapEnv;
          wristLX = w * 0.7;
          wristLZ = w * 0.55;
        } else if (!applauding && c.isLanternHolder) {
          const beatAng = measurePhase * Math.PI * 2;
          wristLX = Math.sin(beatAng - 1.55) * 0.22;
          wristLZ = Math.cos(beatAng - 1.2) * 0.16;
        }
        this.applySkinnedPersonPose(
          rig,
          elapsed,
          c.phase,
          windStrength,
          0,
          0,
          breath + collectiveInhale * 0.45,
          wristLX,
          wristLZ,
          0,
          0,
          true,
        );
      }

      // Collective synchronized breath wisps on phrase downbeats + gentle mid-phrase wisps!
      if (nearCarolers) {
        c.breathTimer -= dt;
        if (emitPhraseBreath || c.breathTimer <= 0) {
          c.breathTimer = 2.4 + this.rng() * 1.2;
          const lookYaw = c.baseYaw + c.headYaw;
          const fx = Math.sin(lookYaw);
          const fz = Math.cos(lookYaw);
          this.spawnBreathWisp(
            c.position.x + fx * rig.mouthLocalZ,
            c.position.y + rig.mouthLocalY,
            c.position.z + fz * rig.mouthLocalZ,
            fx * 0.25,
            fz * 0.25,
            emitPhraseBreath ? 0.28 : 0.22,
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

      p.blinkTimer = this.updateRigBlink(rig, dt, p.blinkTimer);
      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, p.phase, windStrength, 0);

      const breath = this.organicBreath(elapsed, p.phase);
      const sway = this.organicSway(elapsed, p.phase);

      const targetYaw = trainExciting ? p.baseYaw : p.chatTargetYaw;
      rig.root.rotation.y = lerpAngle(rig.root.rotation.y, targetYaw, 1 - Math.exp(-3.5 * dt));

      const dx = playerPosition.x - p.position.x;
      const dz = playerPosition.z - p.position.z;
      const distSq = dx * dx + dz * dz;

      // Human Gaze Hold + Crisp Saccade State Machine + warm conversational head-tilts!
      let targetHeadYaw = p.gazeYaw;
      let targetHeadPitch = p.gazePitch;
      let targetHeadRoll = sway * 0.032;
      if (trainExciting) {
        const relLoco = wrapAnglePi(Math.atan2(locoX - p.position.x, locoZ - p.position.z) - rig.root.rotation.y);
        targetHeadYaw = THREE.MathUtils.clamp(relLoco, -0.78, 0.78);
        targetHeadPitch = -0.05;
        targetHeadRoll = Math.sin(elapsed * 3.2 + p.phase) * 0.06;
      } else if (distSq < 36 && distSq > 0.01) {
        const relPlayer = wrapAnglePi(Math.atan2(dx, dz) - rig.root.rotation.y);
        targetHeadYaw = THREE.MathUtils.clamp(relPlayer, -0.70, 0.70);
        targetHeadPitch = 0;
        targetHeadRoll = (i === 0 ? 0.055 : -0.055);
      } else {
        p.gazeHoldTimer -= dt;
        if (p.gazeHoldTimer <= 0) {
          p.gazeHoldTimer = 1.8 + this.rng() * 2.4;
          const pick = this.rng();
          if (pick < 0.40) {
            p.gazeYaw = i === 0 ? -0.32 : 0.32;
            p.gazePitch = -0.02;
          } else if (pick < 0.74) {
            p.gazeYaw = i === 0 ? 0.36 : -0.36;
            p.gazePitch = 0.02;
          } else {
            const relTree = wrapAnglePi(Math.atan2(-p.position.x, -p.position.z) - rig.root.rotation.y);
            p.gazeYaw = THREE.MathUtils.clamp(relTree, -0.68, 0.68);
            p.gazePitch = -0.10;
          }
        }
        targetHeadYaw = p.gazeYaw;
        targetHeadPitch = p.gazePitch + Math.sin(elapsed * 2.4 + p.phase) * 0.028;
        targetHeadRoll = THREE.MathUtils.clamp(p.gazeYaw * 0.12, -0.07, 0.07);
      }

      p.headYaw += (targetHeadYaw - p.headYaw) * saccadeAlpha;
      p.headPitch += (targetHeadPitch - p.headPitch) * saccadeAlpha;
      p.headRoll += (targetHeadRoll - p.headRoll) * (1 - Math.exp(-6.5 * dt));
      rig.headPivot.rotation.y = p.headYaw;
      rig.headPivot.rotation.x = p.headPitch + breath * 0.014;
      rig.headPivot.rotation.z = p.headRoll - rig.torsoPivot.rotation.z * 0.35;

      rig.pelvisPivot.position.x = sway * 0.012;
      rig.pelvisPivot.rotation.z = -sway * 0.014;

      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;
      let tArmRX: number;
      let tArmRZ: number;
      let tElbowRX: number;

      if (trainExciting) {
        const wave = Math.sin(elapsed * 9.0 + p.phase);
        const waveLag = Math.sin(elapsed * 9.0 + p.phase - 0.52);
        rig.torsoPivot.position.y = 0.74 + Math.abs(Math.sin(elapsed * 4.8 + p.phase)) * 0.018;
        rig.torsoPivot.scale.set(1, 1 + 0.010, 1 + 0.012);
        rig.torsoPivot.rotation.z = Math.sin(elapsed * 2.8 + p.phase) * 0.038;
        rig.torsoPivot.rotation.y = Math.sin(elapsed * 2.8 + p.phase) * 0.045;
        rig.torsoPivot.rotation.x = 0.03;
        tArmLX = -1.10 + wave * 0.16;
        tArmLZ = 0.52 + Math.cos(elapsed * 9.0 + p.phase) * 0.18;
        tElbowLX = -1.10 + waveLag * 0.24;
        tArmRX = rig.baseArmRX + breath * 0.045;
        tArmRZ = rig.baseArmRZ;
        tElbowRX = rig.baseElbowRX + breath * 0.045;
      } else {
        rig.torsoPivot.position.y = 0.74 + breath * 0.008;
        rig.torsoPivot.scale.set(1, 1 + breath * 0.008, 1 + breath * 0.010);
        rig.torsoPivot.rotation.z = sway * 0.024;
        rig.torsoPivot.rotation.y = sway * 0.032;
        rig.torsoPivot.rotation.x = breath * 0.014;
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
      rig.armL.rotation.y += ((trainExciting ? 0 : rig.baseArmLY) - rig.armL.rotation.y) * armAlpha;
      rig.armL.rotation.z += (tArmLZ - rig.armL.rotation.z) * armAlpha;
      rig.elbowL.rotation.x += (tElbowLX - rig.elbowL.rotation.x) * armAlpha;
      rig.armR.rotation.x += (tArmRX - rig.armR.rotation.x) * armAlpha;
      rig.armR.rotation.y += (rig.baseArmRY - rig.armR.rotation.y) * armAlpha;
      rig.armR.rotation.z += (tArmRZ - rig.armR.rotation.z) * armAlpha;
      rig.elbowR.rotation.x += (tElbowRX - rig.elbowR.rotation.x) * armAlpha;

      this.updateHeldLanternSpring(rig, dt, elapsed, p.phase, windStrength, 0, 0);
      this.updateCoatHemSpring(rig, dt, elapsed, p.phase, windStrength, 0, 0, 0, 0);

      if (rig.skinned) {
        // Cozy alternating platform conversation chatter & excited train-arrival cheers!
        const chatTurn = Math.sin(elapsed * 0.48 + i * Math.PI) > 0.15;
        const talkWave = Math.max(0, Math.sin(elapsed * 6.0 + p.phase) * Math.sin(elapsed * 2.2 + p.phase));
        const targetJaw = trainExciting
          ? 0.04 + talkWave * 0.15
          : chatTurn
            ? talkWave * 0.13
            : 0;
        rig.jawOpen += (targetJaw - rig.jawOpen) * (1 - Math.exp(-14.0 * dt));
        const waveW = trainExciting ? Math.sin(elapsed * 9.0 + p.phase - 0.85) * 0.24 : 0;
        this.applySkinnedPersonPose(
          rig,
          elapsed,
          p.phase,
          windStrength,
          0,
          0,
          breath,
          waveW * 0.7,
          waveW * 0.55,
          0,
          0,
          true,
        );
      }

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

    this.engineerBlinkTimer = this.updateRigBlink(rig, dt, this.engineerBlinkTimer);
    this.updateScarfFlutter(rig.scarfTailPivot, elapsed, 0.7, windStrength + Math.min(1.2, speed * 0.25), 0);

    const breath = this.organicBreath(elapsed, 0.7);
    const sway = this.organicSway(elapsed, 1.1);

    // Subtle mechanical chug bob synced with steam locomotive wheel motion + organic ribcage lift
    const chugBob = Math.sin(trainEvent.wheelPhase * 2.0) * Math.min(0.022, speed * 0.006);
    rig.root.position.y = this.engineerBaseY + chugBob;
    rig.torsoPivot.position.y = 0.74 + breath * 0.006;
    rig.torsoPivot.rotation.z = sway * 0.030;
    rig.torsoPivot.rotation.y = sway * 0.028;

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
    let targetRoll = sway * 0.025;
    if (waving) {
      targetYaw = 0.50;
      targetPitch = 0.04;
      targetRoll = -0.07;
    } else {
      this.engineerGazeHoldTimer -= dt;
      if (this.engineerGazeHoldTimer <= 0) {
        this.engineerGazeHoldTimer = 1.8 + this.rng() * 2.4;
        const pick = this.rng();
        if (pick < 0.45) {
          this.engineerGazeYaw = 0.05;
          this.engineerGazePitch = -0.02;
        } else if (pick < 0.75) {
          this.engineerGazeYaw = -0.24;
          this.engineerGazePitch = 0.16;
        } else {
          this.engineerGazeYaw = 0.38;
          this.engineerGazePitch = 0.02;
        }
      }
      targetYaw = this.engineerGazeYaw;
      targetPitch = this.engineerGazePitch;
    }
    this.engineerHeadYaw += (targetYaw - this.engineerHeadYaw) * saccadeAlpha;
    this.engineerHeadPitch += (targetPitch - this.engineerHeadPitch) * saccadeAlpha;
    this.engineerHeadRoll += (targetRoll - this.engineerHeadRoll) * (1 - Math.exp(-6.5 * dt));
    rig.headPivot.rotation.y = this.engineerHeadYaw;
    rig.headPivot.rotation.x = this.engineerHeadPitch + breath * 0.012;
    rig.headPivot.rotation.z = this.engineerHeadRoll;

    let tArmLX: number;
    let tArmLZ: number;
    let tElbowLX: number;
    let tArmRX: number;
    let tArmRZ: number;
    let tElbowRX: number;

    if (waving) {
      const wave = Math.sin(elapsed * 8.4);
      const waveLag = Math.sin(elapsed * 8.4 - 0.52);
      tArmLX = -1.04 + wave * 0.16;
      tArmLZ = 0.60 + Math.cos(elapsed * 8.4) * 0.18;
      tElbowLX = -1.02 + waveLag * 0.24;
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

    this.updateCoatHemSpring(rig, dt, elapsed, 0.7, windStrength + Math.min(0.8, speed * 0.18), 0, 0, 0, 0);

    if (rig.skinned) {
      const targetJaw = waving
        ? 0.03 + Math.max(0, Math.sin(elapsed * 6.8) * Math.sin(elapsed * 2.4)) * 0.13
        : 0;
      rig.jawOpen += (targetJaw - rig.jawOpen) * (1 - Math.exp(-14.0 * dt));
      const waveW = waving ? Math.sin(elapsed * 8.4 - 0.85) * 0.26 : 0;
      this.applySkinnedPersonPose(
        rig,
        elapsed,
        0.7,
        windStrength + Math.min(1.2, speed * 0.25),
        0,
        0,
        breath,
        waveW * 0.65,
        waveW * 0.55,
        0,
        0,
        true,
      );
    }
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

      // Distance-throttle far visitors (> 26m from camera update every 2nd frame; couples stay synced!)
      const camDx = v.worldX - camX;
      const camDz = v.worldZ - camZ;
      const isFar = camDx * camDx + camDz * camDz > FAR_THROTTLE_DIST_SQ;
      if (isFar && ((this.frameIndex + v.index) & 1) === 1 && v.coupleMateIndex < 0) {
        continue;
      }

      const stepDt = Math.min(v.accumDt, MAX_DT * 2);
      v.accumDt = 0;

      const loop = this.loops[v.loopIndex];
      const partner = v.partnerIndex >= 0 ? this.visitors[v.partnerIndex] : null;
      const mate = v.coupleMateIndex >= 0 ? this.visitors[v.coupleMateIndex] : null;

      let isPaused = false;
      let moveFactor = 1.0;

      if (partner) {
        // Couple follower glides seamlessly in lockstep deceleration & acceleration beside leader!
        v.s = partner.s;
        v.speedScale = partner.speedScale;
        isPaused = partner.pauseTimer > 0;
        v.pauseActivity = partner.pauseActivity;
        v.pauseLookX = partner.pauseLookX;
        v.pauseLookZ = partner.pauseLookZ;
        v.settleTimer = partner.settleTimer;
        moveFactor = v.speedScale;
      } else {
        if (v.pauseTimer > 0) {
          const prevPause = v.pauseTimer;
          v.pauseTimer = Math.max(0, v.pauseTimer - stepDt);
          isPaused = v.pauseTimer > 0;
          // Smooth natural stride deceleration coast into stall / tree viewpoint (never snaps!)
          const prevScale = v.speedScale;
          v.speedScale += (0 - v.speedScale) * (1 - Math.exp(-4.8 * stepDt));
          if (v.speedScale < 0.015) v.speedScale = 0;
          if (prevScale >= 0.22 && v.speedScale < 0.22) {
            v.settleTimer = 0.55; // subtle momentum settle-bob as boots come to rest
          }
          if (prevPause > 0 && v.pauseTimer <= 0) {
            v.settleTimer = 0;
          }
          moveFactor = v.speedScale;
        } else {
          if (v.pauseCooldown > 0) {
            v.pauseCooldown -= stepDt;
          }
          // Smooth anticipation & acceleration ramp when resuming walk
          v.speedScale += (1 - v.speedScale) * (1 - Math.exp(-3.6 * stepDt));
          moveFactor = v.speedScale;
        }

        if (v.settleTimer > 0) {
          v.settleTimer = Math.max(0, v.settleTimer - stepDt);
        }

        if (v.speedScale > 0.001) {
          const ds = (v.walkSpeed * v.speedScale * stepDt) / loop.length;
          let nextS = v.s + ds * v.direction;
          if (nextS >= 1) nextS -= 1;
          else if (nextS < 0) nextS += 1;
          v.s = nextS;

          // Organic POI pause check (stalls, fire baskets, Hero Tree)
          if (!isPaused && v.pauseCooldown <= 0 && loop.pois.length > 0) {
            for (let pi = 0; pi < loop.pois.length; pi++) {
              const poi = loop.pois[pi];
              let delta = Math.abs(nextS - poi.s);
              if (delta > 0.5) delta = 1 - delta;
              if (delta < Math.max(ds * 1.55, 0.004)) {
                if (this.rng() < 0.62) {
                  v.pauseTimer = 3.2 + this.rng() * 3.6; // 3.2–6.8s organic pause
                  v.pauseCooldown = 8.5 + this.rng() * 6.0;
                  v.pauseActivity = poi.activity;
                  v.pauseLookX = poi.lookX;
                  v.pauseLookZ = poi.lookZ;
                  isPaused = true;
                } else {
                  v.pauseCooldown = 2.6;
                }
                break;
              }
            }
          }
        }
      }

      // Synchronized living couple conversation micro-story scheduler (leader drives both!)
      if (mate && !partner) {
        if (v.chatTimer > 0) {
          v.chatTimer = Math.max(0, v.chatTimer - stepDt);
          // Swap speaker & listener cleanly mid-conversation for natural back-and-forth banter!
          const swapPhase = v.chatTimer < 1.85;
          v.chatSpeaking = !swapPhase;
          mate.chatTimer = v.chatTimer;
          mate.chatSpeaking = swapPhase;
        } else {
          mate.chatTimer = 0;
          mate.chatSpeaking = false;
          v.chatCooldown -= stepDt;
          if (v.chatCooldown <= 0) {
            const dur = 3.2 + this.rng() * 1.5;
            v.chatTimer = dur;
            v.chatCooldown = 5.2 + this.rng() * 4.5;
            const leaderFirst = this.rng() < 0.5;
            v.chatSpeaking = leaderFirst;
            mate.chatTimer = dur;
            mate.chatSpeaking = !leaderFirst;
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

      // Align body yaw smoothly with actual travel vector while strolling, or POI as speed coasts down
      let desiredYaw: number;
      if (isPaused && v.speedScale < 0.45) {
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

      // Measure angular yaw velocity & smooth lean-into-turns banking!
      if (stepDt > 1e-4) {
        const rawYawVel = THREE.MathUtils.clamp(wrapAnglePi(v.currentYaw - v.prevYaw) / stepDt, -3.0, 3.0);
        v.yawVel += (rawYawVel - v.yawVel) * (1 - Math.exp(-7.0 * stepDt));
      }
      v.prevYaw = v.currentYaw;

      const rig = v.rig;
      rig.root.position.set(wx, wy, wz);
      rig.root.rotation.y = v.currentYaw;

      // Measure horizontal velocity & acceleration for lantern pendulum AND coat-tail hem sway!
      const actualSpeed = stepDt > 1e-4 ? dDist / stepDt : 0;
      if (stepDt > 1e-4) {
        const rawFwdAccel = THREE.MathUtils.clamp((actualSpeed - v.prevSpeed) / stepDt, -4.5, 4.5);
        v.forwardAccel += (rawFwdAccel - v.forwardAccel) * (1 - Math.exp(-8.5 * stepDt));
      }
      v.prevSpeed = actualSpeed;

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

      // Natural blinking & multi-harmonic ribcage breathing
      v.blinkTimer = this.updateRigBlink(rig, stepDt, v.blinkTimer);
      const breath = this.organicBreath(elapsed, v.phase);
      const sway = this.organicSway(elapsed, v.phase);

      // Advance stridePhase strictly proportional to actual ground distance traveled (ZERO foot-slide!)
      const legAmp = v.isChild ? 0.56 : 0.45;
      const kneeSwingAmp = v.isChild ? 1.0 : 0.88;
      const fullStrideDist = 4 * rig.legLength * Math.sin(legAmp);
      if (dDist > 1e-5) {
        v.stridePhase += (dDist / Math.max(0.25, fullStrideDist)) * Math.PI * 2;
        if (v.stridePhase > Math.PI * 200) {
          v.stridePhase -= Math.PI * 200;
        }
      } else if (isPaused && v.speedScale < 0.08) {
        // Gently bring swinging leg cleanly back to neutral stance when settled at a stall!
        const nearestNeutral = Math.round(v.stridePhase / Math.PI) * Math.PI;
        v.stridePhase += (nearestNeutral - v.stridePhase) * (1 - Math.exp(-5.0 * stepDt));
      }

      // Smooth continuous walkBlend tied to actual ground motion & anticipation deceleration
      const targetWalk =
        moveFactor > 0.02
          ? THREE.MathUtils.clamp(actualSpeed / Math.max(0.30, v.walkSpeed * 0.58), 0, 1)
          : 0.0;
      v.walkBlend += (targetWalk - v.walkBlend) * (1 - Math.exp(-7.2 * stepDt));
      const wb = v.walkBlend;

      // Smooth lean-into-turns bank angle proportional to angular yaw velocity
      const targetBank = THREE.MathUtils.clamp(v.yawVel * (v.isChild ? 0.085 : 0.068) * wb, -0.13, 0.13);
      v.turnBank += (targetBank - v.turnBank) * (1 - Math.exp(-6.5 * stepDt));

      this.updateScarfFlutter(rig.scarfTailPivot, elapsed, v.phase, windStrength, wb);

      // Warm Glühwein mug sipping gesture for mug-carrying visitors!
      let sipWeight = 0;
      if (rig.prop === 'mug') {
        if (v.sipTimer > 0) {
          const prevSip = v.sipTimer;
          v.sipTimer = Math.max(0, v.sipTimer - stepDt);
          const sipP = 1.0 - v.sipTimer / 2.2;
          sipWeight = Math.sin(sipP * Math.PI);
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

      // Human Gaze Hold + Crisp Saccade State Machine + Cozy Couple Conversational Head-Turns & Nods!
      const locoDx = locoX - wx;
      const locoDz = locoZ - wz;
      const nearTrain = locoDx * locoDx + locoDz * locoDz < 132.25; // 11.5m
      const nearPlayer = playerDistSq < 20.25; // 4.5m polite friendly glance
      const isInCouple = mate !== null;
      const coupleChatting = isInCouple && v.chatTimer > 0 && !nearTrain && !nearPlayer;

      let targetHeadYaw = v.gazeYaw;
      let targetHeadPitch = v.gazePitch;
      let targetHeadRoll = -v.turnBank * 0.35; // gently look & tilt into promenade turns!

      if (nearTrain) {
        const relTrain = wrapAnglePi(Math.atan2(locoDx, locoDz) - v.currentYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relTrain, -0.82, 0.82);
        targetHeadPitch = -0.08;
        targetHeadRoll = THREE.MathUtils.clamp(relTrain * 0.10, -0.07, 0.07);
      } else if (nearPlayer) {
        const relPlayer = wrapAnglePi(Math.atan2(playerX - wx, playerZ - wz) - v.currentYaw);
        targetHeadYaw = THREE.MathUtils.clamp(relPlayer, -0.72, 0.72);
        targetHeadPitch = v.isChild ? -0.18 : 0.0;
        targetHeadRoll = THREE.MathUtils.clamp(relPlayer * 0.09, -0.06, 0.06);
      } else if (coupleChatting && mate) {
        // Strolling couple turns warmly toward each other with fond head-tilts & conversational nods!
        const relMate = wrapAnglePi(Math.atan2(mate.worldX - wx, mate.worldZ - wz) - v.currentYaw);
        const chatEnv = Math.min(1, v.chatTimer / 0.45);
        targetHeadYaw = THREE.MathUtils.clamp(relMate, -0.68, 0.68) * chatEnv;
        const nodFreq = v.chatSpeaking ? 5.2 : 3.6;
        const nodAmp = v.chatSpeaking ? 0.068 : 0.052;
        const nodPhase = v.chatSpeaking ? v.phase : v.phase + 1.1;
        targetHeadPitch = (rig.isLady ? -0.04 : 0.03) + Math.sin(elapsed * nodFreq + nodPhase) * nodAmp * chatEnv;
        targetHeadRoll = (relMate >= 0 ? -0.085 : 0.085) * chatEnv;
      } else {
        v.gazeHoldTimer -= stepDt;
        if (v.gazeHoldTimer <= 0) {
          v.gazeHoldTimer = 1.6 + this.rng() * 2.6;
          const pick = this.rng();
          if (isPaused) {
            if (v.pauseActivity === 'admire-tree') {
              if (isInCouple && pick < 0.28) {
                v.gazeYaw = v.lateralOffset > 0 ? -0.48 : 0.48;
                v.gazePitch = -0.04;
              } else {
                v.gazeYaw = (this.rng() - 0.5) * 0.36;
                v.gazePitch = -0.32 - this.rng() * 0.12;
              }
            } else if (v.pauseActivity === 'warm-hands') {
              if (isInCouple && pick < 0.32) {
                v.gazeYaw = v.lateralOffset > 0 ? -0.48 : 0.48;
                v.gazePitch = 0.02;
              } else if (pick < 0.74) {
                v.gazeYaw = (this.rng() - 0.5) * 0.24;
                v.gazePitch = 0.16 + this.rng() * 0.08;
              } else {
                const relTree = wrapAnglePi(Math.atan2(-wx, -wz) - v.currentYaw);
                v.gazeYaw = THREE.MathUtils.clamp(relTree, -0.66, 0.66);
                v.gazePitch = -0.14;
              }
            } else {
              if (isInCouple && pick < 0.32) {
                v.gazeYaw = v.lateralOffset > 0 ? -0.50 : 0.50;
                v.gazePitch = 0.02;
              } else {
                v.gazeYaw = (this.rng() - 0.5) * 0.52;
                v.gazePitch = 0.02 + this.rng() * 0.14;
              }
            }
          } else {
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
        targetHeadPitch = v.gazePitch + (isPaused && v.pauseActivity === 'browse' ? Math.sin(elapsed * 2.8 + v.phase) * 0.036 : 0);
        targetHeadRoll =
          -v.turnBank * 0.35 +
          (isPaused ? THREE.MathUtils.clamp(v.gazeYaw * 0.12, -0.08, 0.08) + sway * 0.03 : sway * 0.015);
      }

      const saccadeAlpha = 1 - Math.exp(-8.5 * stepDt);
      v.headYaw += (targetHeadYaw - v.headYaw) * saccadeAlpha;
      v.headPitch += (targetHeadPitch - sipWeight * 0.14 - v.headPitch) * saccadeAlpha;
      v.headRoll += (targetHeadRoll - v.headRoll) * (1 - Math.exp(-6.8 * stepDt));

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

      // Grounded vertical pelvis kinematics + subtle deceleration settle-bob + turn banking lean!
      const hipDrop = -rig.legLength * (1 - Math.cos(Math.abs(swing) * legAmp)) * 0.85 * wb;
      const midStanceSpring =
        Math.pow(Math.max(0, Math.cos(v.stridePhase * 2)), 2) * (v.isChild ? 0.015 : 0.010) * wb;
      const settleDip = v.settleTimer > 0 ? -Math.sin((v.settleTimer / 0.55) * Math.PI) * 0.014 : 0;
      const childTreeHop =
        v.isChild && wb < 0.25 && v.pauseActivity === 'admire-tree'
          ? Math.pow(Math.max(0, Math.sin(elapsed * 4.4 + v.phase)), 4) * 0.032
          : 0;
      rig.pelvisPivot.position.y = hipDrop + midStanceSpring + settleDip + childTreeHop;
      rig.pelvisPivot.position.x =
        -cosPhase * (v.isChild ? 0.024 : 0.022) * wb + sway * 0.012 * (1 - wb);
      rig.pelvisPivot.rotation.y = -swing * (v.isChild ? 0.115 : 0.082) * wb;
      // Pelvic hip-drop obliquity + smooth lean-into-turns bank (-turnBank leans top toward +X on left turn!)
      rig.pelvisPivot.rotation.z =
        -cosPhase * (v.isChild ? 0.034 : 0.026) * wb - v.turnBank * 0.65 - sway * 0.012 * (1 - wb);

      // Full-body organic spine counter-twist + synchronized opposite shoulder-line counter-tilt + lively ribcage breath!
      const spineTwistPhase = Math.sin(v.stridePhase - 0.14);
      const shoulderTiltPhase = Math.cos(v.stridePhase - 0.18);
      const ribBreathLift = breath * (0.0085 - 0.0035 * wb);
      rig.torsoPivot.position.y = 0.74 + ribBreathLift + midStanceSpring * 0.35;
      rig.torsoPivot.scale.set(1, 1 + breath * 0.0075 * (1 - wb * 0.45), 1 + breath * 0.010 * (1 - wb * 0.45));
      const chatSpineYaw = coupleChatting ? THREE.MathUtils.clamp(v.headYaw * 0.16, -0.10, 0.10) : 0;
      rig.torsoPivot.rotation.y =
        spineTwistPhase * (v.isChild ? 0.16 : 0.122) * wb + sway * 0.026 * (1 - wb) + chatSpineYaw;
      rig.torsoPivot.rotation.z =
        shoulderTiltPhase * (v.isChild ? 0.048 : 0.036) * wb -
        v.turnBank * 0.45 +
        sway * 0.020 * (1 - wb);

      // Apply head orientation with gentle stabilization counter-roll against torso tilt!
      rig.headPivot.rotation.y = v.headYaw - rig.torsoPivot.rotation.y * 0.18 * wb;
      rig.headPivot.rotation.x = v.headPitch + breath * 0.015;
      rig.headPivot.rotation.z = v.headRoll - rig.torsoPivot.rotation.z * 0.32;

      // Upper-body posture & 2-segment bent-elbow arm gestures with phase-lagged forearm follow-through!
      const poseAlpha = 1 - Math.exp(-8.5 * stepDt);
      const armLag = Math.sin(v.stridePhase - 0.48);
      const armSwingAmp = v.isChild ? 0.50 : 0.40;
      const elbowLagAmp = v.isChild ? 0.50 : 0.42;

      // Subtle forward anticipation lean when accelerating into a walk + gentle momentum settle pitch
      const startAnticipation = !isPaused && v.speedScale < 0.75 ? (1 - v.speedScale) * 0.055 : 0;
      const accelLean = THREE.MathUtils.clamp(v.forwardAccel * 0.016, -0.045, 0.055);
      let tTorsoX =
        (v.isChild ? 0.058 : 0.032) * wb +
        startAnticipation +
        accelLean +
        breath * 0.012 * (1 - wb);
      let tArmLX: number;
      let tArmLZ: number;
      let tElbowLX: number;
      let tArmRX: number;
      let tArmRZ: number;
      let tElbowRX: number;

      if (rig.prop === 'gift') {
        const cradleBob = Math.sin(v.stridePhase * 2) * 0.032 * wb + breath * 0.022 * (1 - wb);
        if (wb <= 0.35 && v.pauseActivity === 'admire-tree') {
          tTorsoX = -0.055;
        } else if (wb <= 0.35 && v.pauseActivity === 'browse') {
          tTorsoX = 0.065;
        } else if (wb <= 0.35 && v.pauseActivity === 'warm-hands') {
          tTorsoX = 0.09;
        }
        tArmLX = rig.baseArmLX + cradleBob;
        tArmLZ = rig.baseArmLZ;
        tElbowLX = rig.baseElbowLX - cradleBob * 0.85;
        tArmRX = rig.baseArmRX + cradleBob;
        tArmRZ = rig.baseArmRZ;
        tElbowRX = rig.baseElbowRX - cradleBob * 0.85;
      } else if (wb > 0.35) {
        // Strolling arms with true double-pendulum forearm follow-through + subtle couple conversational gesturing!
        if (v.isChild && nearTrain) {
          const wave = Math.sin(elapsed * 10.6 + v.phase);
          const waveLag = Math.sin(elapsed * 10.6 + v.phase - 0.52);
          tArmLX = -1.16 + wave * 0.18;
          tArmLZ = 0.48 + Math.cos(elapsed * 10.6 + v.phase) * 0.20;
          tElbowLX = -1.04 + waveLag * 0.26;
        } else if (coupleChatting && v.chatSpeaking) {
          // Warm conversational left-hand gesture while strolling side-by-side!
          const gWave = Math.sin(elapsed * 4.2 + v.phase);
          const gLag = Math.sin(elapsed * 4.2 + v.phase - 0.42);
          tArmLX = -0.34 + gWave * 0.12 + swing * 0.14 * wb;
          tArmLZ = 0.05 + Math.cos(elapsed * 4.2 + v.phase) * 0.06;
          tElbowLX = -0.84 + gLag * 0.18;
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
        // Paused expressive vignettes (fire-basket hand warming, admiring 14m Hero Tree, browsing stalls & couple banter!)
        if (v.pauseActivity === 'warm-hands') {
          const rub = Math.sin(elapsed * 6.4 + v.phase);
          const rubLag = Math.sin(elapsed * 6.4 + v.phase - 0.42);
          tTorsoX = 0.15;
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
          tTorsoX = -0.06;
          // Excited children & conversational partners point gently upward toward the glowing star!
          const pointUp = v.isChild || (coupleChatting && v.chatSpeaking) ? 1.0 : 0.0;
          tArmLX = -0.18 - pointUp * 0.56 + breath * 0.05;
          tArmLZ = 0.12 + pointUp * 0.10;
          tElbowLX = -0.44 - pointUp * 0.24 + this.organicBreath(elapsed - 0.24, v.phase) * 0.06;
          tArmRX = rig.baseArmRX + breath * 0.035 - sipWeight * 0.42;
          tArmRZ = rig.baseArmRZ + sipWeight * 0.16;
          tElbowRX = rig.baseElbowRX - sipWeight * 0.46;
        } else {
          // Browsing market stall counter with curious lean & lively conversational/appreciative gesture
          const gesture = Math.sin(elapsed * 3.1 + v.phase);
          const gestureLag = Math.sin(elapsed * 3.1 + v.phase - 0.44);
          tTorsoX = 0.075 + breath * 0.012;
          tArmLX = -0.40 + gesture * 0.11;
          tArmLZ = 0.12 + Math.cos(elapsed * 3.1 + v.phase) * 0.09;
          tElbowLX = -0.84 + gestureLag * 0.16;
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

      // Secondary spring physics: held brass hurricane lanterns AND flared coat-tail / skirt hems!
      this.updateHeldLanternSpring(
        rig,
        stepDt,
        elapsed,
        v.phase,
        windStrength,
        lanternSurgeFwd + cosPhase * 0.24 * wb,
        lanternSurgeLat + swing * 0.14 * wb,
      );
      this.updateCoatHemSpring(
        rig,
        stepDt,
        elapsed,
        v.phase,
        windStrength,
        v.forwardAccel,
        v.turnBank,
        swing,
        wb,
      );

      // Apply full 28-bone biomechanical skeletal pose (gait, cloth drape, 2-bone scarf, blinks & chatter Jaw!)
      if (rig.skinned) {
        const chattingNow =
          (coupleChatting && v.chatSpeaking) ||
          (isPaused && v.pauseActivity === 'browse' && Math.sin(elapsed * 0.72 + v.phase) > 0.25);
        const talkSyllable = Math.max(0, Math.sin(elapsed * 6.5 + v.phase) * Math.sin(elapsed * 2.5 + v.phase * 1.3));
        const targetJaw = chattingNow
          ? 0.02 + talkSyllable * 0.145
          : v.isChild && nearTrain
            ? 0.06 + talkSyllable * 0.16
            : 0;
        rig.jawOpen += (targetJaw - rig.jawOpen) * (1 - Math.exp(-15.0 * stepDt));

        // Relaxed stride wrist trail or excited train wave wrist flick!
        let handLX = 0;
        let handLZ = 0;
        let handRX = 0;
        let handRZ = 0;
        if (wb > 0.35 && v.isChild && nearTrain) {
          const wL = Math.sin(elapsed * 10.6 + v.phase - 0.85) * 0.24;
          handLX = wL * 0.65;
          handLZ = wL * 0.55;
          if (rig.prop === 'none') {
            const wR = Math.sin(elapsed * 10.6 + v.phase + 0.35) * 0.22;
            handRX = wR * 0.65;
            handRZ = -wR * 0.55;
          }
        } else if (rig.prop !== 'gift') {
          const wristTrail = Math.sin(v.stridePhase - 0.92);
          handLX = wristTrail * 0.14 * wb;
          if (rig.prop === 'none') {
            handRX = -wristTrail * 0.14 * wb;
          }
        }

        this.applySkinnedPersonPose(
          rig,
          elapsed,
          v.phase,
          windStrength,
          wb,
          swing,
          breath,
          handLX,
          handLZ,
          handRX,
          handRZ,
          false,
        );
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
