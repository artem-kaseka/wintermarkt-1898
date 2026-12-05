import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  clamp,
  color,
  cos,
  dot,
  float,
  max,
  mix,
  normalViewGeometry,
  normalize,
  positionLocal,
  positionView,
  pow,
  sin,
  smoothstep,
  step,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import type {
  LoadedWorld,
  SurfaceType,
  TimeMood,
  TSLShaderUniforms,
  WeatherIntensity,
} from '../types/MarketTypes';

// ---------------------------------------------------------------------------
// Configuration & Tuning Constants
// ---------------------------------------------------------------------------

const MAX_DT = 0.08;

// 1) Fire-basket flames
const FIRE_STOKE_DURATION = 4.5; // seconds
const FIRE_STOKE_HEIGHT_BOOST = 0.45; // +45% flame height when stoked

// 2) Persistent snow boot footprints
const FOOTPRINT_COUNT = 120;
const FOOTPRINT_LIFETIME_NORMAL = 22.0; // seconds (calm / snowfall)
const FOOTPRINT_BLIZZARD_RATE = 2.0; // 22s / 2 = 11s in blizzard
const FOOTPRINT_LATERAL_OFFSET = 0.14; // ±0.14m perpendicular to yaw
const FOOTPRINT_GROUND_LIFT = 0.018; // m above sampled snow height
const FOOTPRINT_WIDTH = 0.24; // m
const FOOTPRINT_LENGTH = 0.42; // m

// 3) Aurora Borealis (subtle, high-altitude silky northern Alpine curtains)
const AURORA_STRENGTH_DEEP_NIGHT = 0.56;
const AURORA_STRENGTH_BLUE_HOUR = 0.16;
const AURORA_STRENGTH_BLIZZARD = 0.025;

// 4) Interactive Christmas Eve aerial fireworks (gravity-trailed embers + gunpowder smoke wisps)
const FIREWORK_PARTICLE_COUNT = 520;
const FIREWORK_SMOKE_COUNT = 28;
const MAX_CONCURRENT_SHELLS = 8;
const MAX_QUEUED_LAUNCHES = 16;
const STARS_PER_BURST = 42;
const SHELL_LAUNCH_Y = 8.0;
const SHELL_GRAVITY = 6.2; // m/s^2 during rocket climb
const STAR_GRAVITY = 4.15; // m/s^2 during weeping starburst droop
const STAR_DRAG = 1.38; // exponential aerodynamic drag
const TRACER_GRAVITY = 2.6;
const TRACER_DRAG = 2.85;
const EMBER_TRAIL_GRAVITY = 3.2;
const EMBER_TRAIL_DRAG = 2.4;

const UP_AXIS = new THREE.Vector3(0, 1, 0);
const FLIP_X_QUAT = new THREE.Quaternion().setFromAxisAngle(
  new THREE.Vector3(1, 0, 0),
  Math.PI,
);
const ZERO_MATRIX = new THREE.Matrix4().makeScale(0, 0, 0);

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

export interface FireworkBurstEvent {
  position: THREE.Vector3;
  intensity: number;
}

// ---------------------------------------------------------------------------
// Internal Pooled Record Types
// ---------------------------------------------------------------------------

interface FirePitState {
  x: number;
  y: number;
  z: number;
  phase: number;
  scale: number;
  stokeRemaining: number;
  stokeLevel: number;
}

interface FootprintSlot {
  active: boolean;
  age: number;
  baseOpacity: number;
}

interface FireworkPalette {
  readonly primaryR: number;
  readonly primaryG: number;
  readonly primaryB: number;
  readonly secondaryR: number;
  readonly secondaryG: number;
  readonly secondaryB: number;
  readonly flashR: number;
  readonly flashG: number;
  readonly flashB: number;
  readonly twinkleR: number;
  readonly twinkleG: number;
  readonly twinkleB: number;
}

interface FireworkShell {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  flightTime: number;
  tracerAccum: number;
  paletteIndex: number;
  intensity: number;
  isFinale: boolean;
}

interface QueuedFireworkLaunch {
  active: boolean;
  delay: number;
  originX: number;
  originZ: number;
  paletteIndex: number;
  isFinale: boolean;
}

const enum FireworkParticleKind {
  Tracer = 0,
  Star = 1,
  Flash = 2,
  EmberTrail = 3,
}

interface FireworkParticle {
  active: boolean;
  kind: FireworkParticleKind;
  age: number;
  maxAge: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  r: number;
  g: number;
  b: number;
  twinkleR: number;
  twinkleG: number;
  twinkleB: number;
  baseSize: number;
  brightness: number;
  twinkleFreq: number;
  twinklePhase: number;
  hasTwinkle: boolean;
  trailAccum: number;
}

interface FireworkSmokePuff {
  active: boolean;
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
  flashR: number;
  flashG: number;
  flashB: number;
  baseAlpha: number;
  rotY: number;
  rotSpeed: number;
}

// Pre-converted linear-RGB festive palettes (zero allocations at burst time)
function makePalette(
  primaryHex: string,
  secondaryHex: string,
  flashHex: string,
  twinkleHex: string,
): FireworkPalette {
  const p = new THREE.Color(primaryHex);
  const s = new THREE.Color(secondaryHex);
  const f = new THREE.Color(flashHex);
  const t = new THREE.Color(twinkleHex);
  return {
    primaryR: p.r,
    primaryG: p.g,
    primaryB: p.b,
    secondaryR: s.r,
    secondaryG: s.g,
    secondaryB: s.b,
    flashR: f.r,
    flashG: f.g,
    flashB: f.b,
    twinkleR: t.r,
    twinkleG: t.g,
    twinkleB: t.b,
  };
}

const FIREWORK_PALETTES: readonly FireworkPalette[] = [
  // 0: Warm Gold Chrysanthemum
  makePalette('#ffd56b', '#ff9b30', '#fff7df', '#ffeba6'),
  // 1: Crimson & Gold Star
  makePalette('#ff3352', '#ffd154', '#fff0d6', '#ff8294'),
  // 2: Frost Sapphire & Silver
  makePalette('#4bb6ff', '#e4f2ff', '#ffffff', '#9ee2ff'),
  // 3: Emerald & Champagne
  makePalette('#2ee68a', '#ffe6ae', '#f5fff8', '#a0ffd0'),
];

// Choreographed 5-beat Christmas Eve salvo (0.0s, 0.55s, 1.15s, 1.85s, 2.55s grand double-finale)
const SALVO_CUES: readonly {
  readonly delay: number;
  readonly x: number;
  readonly z: number;
  readonly paletteIndex: number;
  readonly isFinale: boolean;
}[] = [
  { delay: 0.0, x: -7.6, z: -14.5, paletteIndex: 0, isFinale: false },
  { delay: 0.55, x: 7.4, z: -13.6, paletteIndex: 1, isFinale: false },
  { delay: 1.15, x: -3.2, z: -16.2, paletteIndex: 2, isFinale: false },
  { delay: 1.85, x: 3.8, z: -15.4, paletteIndex: 3, isFinale: false },
  // Grand double-finale flanking the northern alpine sky within the 2.8s window
  { delay: 2.55, x: -5.6, z: -14.8, paletteIndex: 0, isFinale: true },
  { delay: 2.75, x: 5.6, z: -14.2, paletteIndex: 1, isFinale: true },
];

// Precomputed Fibonacci sphere unit directions for balanced 44-star spherical blossoms
const FIBONACCI_DIRS = new Float32Array(STARS_PER_BURST * 3);
{
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < STARS_PER_BURST; i++) {
    const y = 1 - ((i + 0.5) / STARS_PER_BURST) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    FIBONACCI_DIRS[i * 3] = Math.cos(theta) * r;
    FIBONACCI_DIRS[i * 3 + 1] = y;
    FIBONACCI_DIRS[i * 3 + 2] = Math.sin(theta) * r;
  }
}

// ---------------------------------------------------------------------------
// Procedural Geometry & Texture Builders (run once at construction)
// ---------------------------------------------------------------------------

/**
 * Builds one compound fire-pit flame assembly geometry:
 * 3 intersecting tapered curved flame sheets (0°, 60°, 120°) + 1 twisted inner bright core tongue.
 * Stores per-vertex `aSheetInfo` = vec3(isCore, sheetPhase, heightFactor).
 */
function createFireFlameGeometry(): THREE.BufferGeometry {
  interface SheetSpec {
    yaw: number;
    width: number;
    height: number;
    segsX: number;
    segsY: number;
    radialOffset: number;
    cupDepth: number;
    twist: number;
    isCore: number;
    phase: number;
  }

  const sheets: readonly SheetSpec[] = [
    {
      yaw: 0.0,
      width: 0.58,
      height: 0.88,
      segsX: 6,
      segsY: 12,
      radialOffset: 0.025,
      cupDepth: 0.06,
      twist: 0.16,
      isCore: 0.0,
      phase: 0.0,
    },
    {
      yaw: Math.PI / 3,
      width: 0.55,
      height: 0.84,
      segsX: 6,
      segsY: 12,
      radialOffset: -0.02,
      cupDepth: 0.055,
      twist: -0.18,
      isCore: 0.0,
      phase: 2.094,
    },
    {
      yaw: (2 * Math.PI) / 3,
      width: 0.56,
      height: 0.92,
      segsX: 6,
      segsY: 12,
      radialOffset: 0.022,
      cupDepth: 0.058,
      twist: 0.14,
      isCore: 0.0,
      phase: 4.189,
    },
    // Inner incandescent core tongue centered inside the crossed outer tongues
    {
      yaw: Math.PI / 6,
      width: 0.34,
      height: 0.56,
      segsX: 6,
      segsY: 10,
      radialOffset: 0.0,
      cupDepth: 0.045,
      twist: 0.85,
      isCore: 1.0,
      phase: 5.236,
    },
  ];

  const positions: number[] = [];
  const uvs: number[] = [];
  const sheetInfos: number[] = [];
  const indices: number[] = [];
  let vertexBase = 0;

  for (let s = 0; s < sheets.length; s++) {
    const spec = sheets[s];
    const cosY = Math.cos(spec.yaw);
    const sinY = Math.sin(spec.yaw);

    for (let iy = 0; iy <= spec.segsY; iy++) {
      const v = iy / spec.segsY;
      // Plump rounded flame belly near v ≈ 0.25 tapering gracefully toward tip v = 1
      const baseRound = Math.min(1, v / 0.22);
      const widthTaper =
        (0.72 + 0.28 * Math.sin(baseRound * Math.PI * 0.5)) *
        (1.0 - Math.pow(v, 1.25) * 0.62);
      const localTwist = (v - 0.25) * spec.twist;
      const cosT = Math.cos(localTwist);
      const sinT = Math.sin(localTwist);

      for (let ix = 0; ix <= spec.segsX; ix++) {
        const u = ix / spec.segsX;
        const xNorm = (u - 0.5) * 2.0; // [-1, 1]

        // Sculptural curved bow along Z so flame sheets never read as rigid flat X-planes
        const lxRaw = xNorm * (spec.width * 0.5) * widthTaper;
        const cup =
          Math.sin(u * Math.PI) * spec.cupDepth * (1.0 - v * 0.45) +
          Math.sin(v * Math.PI) * 0.025;
        const lzRaw = cup + spec.radialOffset;

        // Apply subtle helical twist along flame height
        const lxTwisted = lxRaw * cosT - lzRaw * sinT;
        const lzTwisted = lxRaw * sinT + lzRaw * cosT;

        // Rotate sheet around vertical axis
        const px = lxTwisted * cosY + lzTwisted * sinY;
        const py = v * spec.height;
        const pz = -lxTwisted * sinY + lzTwisted * cosY;

        positions.push(px, py, pz);
        uvs.push(u, v);
        sheetInfos.push(spec.isCore, spec.phase, spec.height);
      }
    }

    const rowStride = spec.segsX + 1;
    for (let iy = 0; iy < spec.segsY; iy++) {
      for (let ix = 0; ix < spec.segsX; ix++) {
        const a = vertexBase + iy * rowStride + ix;
        const b = a + 1;
        const c = a + rowStride;
        const d = c + 1;
        indices.push(a, b, c, b, d, c);
      }
    }

    vertexBase += (spec.segsX + 1) * (spec.segsY + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute(
    'aSheetInfo',
    new THREE.Float32BufferAttribute(sheetInfos, 3),
  );
  geo.setIndex(indices);
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Generates a soft-edged procedural winter boot-sole indentation decal texture
 * (right boot orientation: toe toward top / -Z, heel toward bottom / +Z)
 * with realistic sole curve, arch waist, heel well, lug treads, and feathered snow shadow.
 */
function createBootFootprintTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    ctx.clearRect(0, 0, size, size);

    // Subtle soft pushed-up outer compression halo around boot perimeter
    const traceSolePath = (pad: number): void => {
      // Forefoot sole (anatomical right boot: slightly fuller outer right edge, tucked inner left arch)
      ctx.beginPath();
      ctx.moveTo(size * 0.52, size * (0.12 - pad));
      ctx.bezierCurveTo(
        size * (0.72 + pad),
        size * (0.12 - pad * 0.5),
        size * (0.78 + pad),
        size * 0.28,
        size * (0.74 + pad),
        size * 0.45,
      );
      ctx.bezierCurveTo(
        size * (0.71 + pad * 0.7),
        size * 0.54,
        size * (0.64 + pad * 0.4),
        size * 0.59,
        size * 0.52,
        size * (0.6 + pad * 0.35),
      );
      ctx.bezierCurveTo(
        size * (0.39 - pad * 0.4),
        size * 0.59,
        size * (0.31 - pad * 0.7),
        size * 0.52,
        size * (0.28 - pad),
        size * 0.41,
      );
      ctx.bezierCurveTo(
        size * (0.25 - pad),
        size * 0.25,
        size * (0.33 - pad),
        size * (0.12 - pad * 0.5),
        size * 0.52,
        size * (0.12 - pad),
      );
      ctx.closePath();
    };

    const traceHeelPath = (pad: number): void => {
      // Distinct sturdy winter boot heel block below arch gap
      ctx.beginPath();
      ctx.moveTo(size * (0.34 - pad * 0.6), size * (0.655 - pad * 0.35));
      ctx.quadraticCurveTo(
        size * 0.51,
        size * (0.635 - pad * 0.35),
        size * (0.68 + pad * 0.6),
        size * (0.655 - pad * 0.35),
      );
      ctx.bezierCurveTo(
        size * (0.72 + pad * 0.8),
        size * 0.76,
        size * (0.67 + pad * 0.7),
        size * (0.875 + pad),
        size * 0.51,
        size * (0.885 + pad),
      );
      ctx.bezierCurveTo(
        size * (0.35 - pad * 0.7),
        size * (0.875 + pad),
        size * (0.3 - pad * 0.8),
        size * 0.76,
        size * (0.34 - pad * 0.6),
        size * (0.655 - pad * 0.35),
      );
      ctx.closePath();
    };

    // Layer 1: Soft outer snow-compression rim halo (neutral bright so TSL #8da8cf tint stays true)
    ctx.save();
    ctx.filter = 'blur(9px)';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.24)';
    traceSolePath(0.036);
    ctx.fill();
    traceHeelPath(0.032);
    ctx.fill();
    ctx.restore();

    // Layer 2: Soft ambient occlusion depression shadow around perimeter
    ctx.save();
    ctx.filter = 'blur(6px)';
    ctx.fillStyle = 'rgba(232, 238, 248, 0.58)';
    traceSolePath(0.012);
    ctx.fill();
    traceHeelPath(0.01);
    ctx.fill();
    ctx.restore();

    // Layer 3: Crisp recessed forefoot sole & heel wells (tinted to exact #8da8cf in TSL)
    ctx.save();
    ctx.filter = 'blur(2.4px)';
    const soleGrad = ctx.createRadialGradient(
      size * 0.51,
      size * 0.34,
      size * 0.04,
      size * 0.51,
      size * 0.36,
      size * 0.26,
    );
    soleGrad.addColorStop(0, 'rgba(222, 230, 242, 0.92)');
    soleGrad.addColorStop(0.68, 'rgba(238, 244, 252, 0.84)');
    soleGrad.addColorStop(1, 'rgba(252, 254, 255, 0.42)');
    ctx.fillStyle = soleGrad;
    traceSolePath(-0.006);
    ctx.fill();

    const heelGrad = ctx.createRadialGradient(
      size * 0.51,
      size * 0.76,
      size * 0.03,
      size * 0.51,
      size * 0.76,
      size * 0.17,
    );
    heelGrad.addColorStop(0, 'rgba(216, 224, 238, 0.94)');
    heelGrad.addColorStop(0.7, 'rgba(236, 242, 252, 0.85)');
    heelGrad.addColorStop(1, 'rgba(250, 253, 255, 0.44)');
    ctx.fillStyle = heelGrad;
    traceHeelPath(-0.005);
    ctx.fill();

    // Subtle shallow snow bridge under the boot arch waist
    ctx.fillStyle = 'rgba(236, 242, 250, 0.26)';
    ctx.fillRect(size * 0.41, size * 0.57, size * 0.21, size * 0.09);
    ctx.restore();

    // Layer 4: Winter-boot horizontal grip tread lugs clipped inside sole & heel
    ctx.save();
    traceSolePath(-0.022);
    ctx.clip();
    ctx.filter = 'blur(1.4px)';
    ctx.fillStyle = 'rgba(156, 172, 198, 0.54)';
    const soleBars = [0.21, 0.29, 0.37, 0.45, 0.525];
    for (let i = 0; i < soleBars.length; i++) {
      const y = size * soleBars[i];
      ctx.fillRect(size * 0.26, y, size * 0.52, size * 0.028);
    }
    ctx.restore();

    ctx.save();
    traceHeelPath(-0.02);
    ctx.clip();
    ctx.filter = 'blur(1.4px)';
    ctx.fillStyle = 'rgba(150, 166, 194, 0.58)';
    const heelBars = [0.7, 0.77, 0.835];
    for (let i = 0; i < heelBars.length; i++) {
      const y = size * heelBars[i];
      ctx.fillRect(size * 0.3, y, size * 0.44, size * 0.026);
    }
    ctx.restore();

    // Layer 5: Elliptical feathered outer safety mask ensuring zero rectangular border artifacts
    ctx.globalCompositeOperation = 'destination-in';
    const vignette = ctx.createRadialGradient(
      size * 0.5,
      size * 0.5,
      size * 0.24,
      size * 0.5,
      size * 0.5,
      size * 0.485,
    );
    vignette.addColorStop(0, 'rgba(255, 255, 255, 1)');
    vignette.addColorStop(0.75, 'rgba(255, 255, 255, 0.92)');
    vignette.addColorStop(0.92, 'rgba(255, 255, 255, 0.35)');
    vignette.addColorStop(1, 'rgba(255, 255, 255, 0)');
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, size, size);
    ctx.globalCompositeOperation = 'source-over';
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Creates a sinuous curved vertical Aurora Borealis ribbon geometry spanning
 * x in [-spanHalfX, +spanHalfX], z near zCenter ± wave, arching high across y ≈ 24..46.
 */
function createAuroraRibbonGeometry(
  ribbonId: number,
  segsX: number,
  segsY: number,
  xMin: number,
  xMax: number,
  zCenter: number,
  zWaveAmpA: number,
  zWaveAmpB: number,
  zPhase: number,
  baseYMin: number,
  archLift: number,
  curtainHeight: number,
): THREE.BufferGeometry {
  const vertCount = (segsX + 1) * (segsY + 1);
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const ribbonIds = new Float32Array(vertCount);
  const indices: number[] = [];

  let ptr = 0;
  for (let iy = 0; iy <= segsY; iy++) {
    const v = iy / segsY;
    for (let ix = 0; ix <= segsX; ix++) {
      const u = ix / segsX;
      const s = u * 2.0 - 1.0; // [-1, 1]
      const x = THREE.MathUtils.lerp(xMin, xMax, u);

      // Graceful sinuous S-curve across northern sky (z ≈ -42..-34)
      const zCurve =
        zCenter +
        Math.sin(s * Math.PI * 1.15 + zPhase) * zWaveAmpA +
        Math.cos(s * Math.PI * 2.15 - zPhase * 0.7) * zWaveAmpB;

      // Slight magnetic field-line lean backward toward top of curtain
      const z = zCurve - v * 2.1;

      // Arching elevation profile rising higher toward center-north
      const arch = Math.max(0, 1.0 - s * s);
      const undulateY = Math.sin(s * Math.PI * 1.4 + zPhase) * 1.35;
      const lowerY = baseYMin + arch * archLift + undulateY;
      const localH = curtainHeight * (0.86 + arch * 0.24);
      const y = lowerY + v * localH;

      positions[ptr * 3] = x;
      positions[ptr * 3 + 1] = y;
      positions[ptr * 3 + 2] = z;
      uvs[ptr * 2] = u;
      uvs[ptr * 2 + 1] = v;
      ribbonIds[ptr] = ribbonId;
      ptr++;
    }
  }

  const stride = segsX + 1;
  for (let iy = 0; iy < segsY; iy++) {
    for (let ix = 0; ix < segsX; ix++) {
      const a = iy * stride + ix;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('aRibbonId', new THREE.BufferAttribute(ribbonIds, 1));
  geo.setIndex(indices);
  geo.computeBoundingSphere();
  return geo;
}

function initIdentityMatrices(mesh: THREE.InstancedMesh, count: number): void {
  const identity = new THREE.Matrix4();
  for (let i = 0; i < count; i++) {
    mesh.setMatrixAt(i, identity);
  }
  mesh.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// WinterWonderEffects Main System
// ---------------------------------------------------------------------------

export class WinterWonderEffects {
  public readonly group = new THREE.Group();

  private readonly world: LoadedWorld;
  private readonly uniforms: TSLShaderUniforms;
  private readonly onFireworkBurst?: (ev: FireworkBurstEvent) => void;

  // 1) Animated TSL Procedural Fire-Basket & Brazier Flames
  private readonly firePits: FirePitState[] = [];
  private readonly fireGeo: THREE.BufferGeometry | null;
  private readonly fireMat: THREE.MeshBasicNodeMaterial | null;
  private readonly fireMesh: THREE.InstancedMesh | null;
  private readonly fireStokeArray: Float32Array | null;
  private readonly fireStokeAttr: THREE.InstancedBufferAttribute | null;
  private readonly uStokeBoost = uniform(FIRE_STOKE_HEIGHT_BOOST);
  private fireStokeDirty = false;

  // 2) Persistent Fading Snow Boot Footprints
  private readonly footprintTexture: THREE.CanvasTexture;
  private readonly footprintGeo: THREE.PlaneGeometry;
  private readonly footprintMat: THREE.MeshBasicNodeMaterial;
  private readonly footprintMesh: THREE.InstancedMesh;
  private readonly footprints: FootprintSlot[] = [];
  private readonly footprintAlphaArray: Float32Array;
  private readonly footprintMirrorArray: Float32Array;
  private readonly footprintAlphaAttr: THREE.InstancedBufferAttribute;
  private readonly footprintMirrorAttr: THREE.InstancedBufferAttribute;
  private footprintCursor = 0;
  private footprintHighWater = 0;
  private activeFootprintCount = 0;

  // 3) Shimmering Alpine Aurora Borealis Ribbons
  private readonly uAuroraStrength = uniform(AURORA_STRENGTH_BLUE_HOUR);
  private auroraStrengthValue = AURORA_STRENGTH_BLUE_HOUR;
  private readonly auroraGeos: THREE.BufferGeometry[] = [];
  private readonly auroraMat: THREE.MeshBasicNodeMaterial;
  private readonly auroraMeshes: THREE.Mesh[] = [];

  // 4) Interactive Christmas Eve Aerial Fireworks Show (+ gunpowder smoke wisps)
  private readonly fireworkGeo: THREE.SphereGeometry;
  private readonly fireworkMat: THREE.MeshBasicNodeMaterial;
  private readonly fireworkMesh: THREE.InstancedMesh;
  private readonly fireworkSmokeGeo: THREE.IcosahedronGeometry;
  private readonly fireworkSmokeMat: THREE.MeshBasicNodeMaterial;
  private readonly fireworkSmokeMesh: THREE.InstancedMesh;
  private readonly fireworkSmokeColorAlphaArray = new Float32Array(
    FIREWORK_SMOKE_COUNT * 4,
  );
  private readonly fireworkSmokeColorAlphaAttr: THREE.InstancedBufferAttribute;
  private readonly fireworkSmokes: FireworkSmokePuff[] = [];
  private fireworkSmokeCursor = 0;
  private readonly shells: FireworkShell[] = [];
  private readonly salvoQueue: QueuedFireworkLaunch[] = [];
  private readonly fireworkParticles: FireworkParticle[] = [];
  private fireworkParticleCursor = 0;
  private nextPaletteIndex = 0;
  private activeShellCount = 0;
  private activeQueueCount = 0;

  // Reusable scratch objects (ZERO per-frame / per-event heap allocations)
  private readonly burstEvent: FireworkBurstEvent = {
    position: new THREE.Vector3(),
    intensity: 1,
  };
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpMatrix = new THREE.Matrix4();
  private readonly tmpColor = new THREE.Color();

  private disposed = false;

  constructor(
    world: LoadedWorld,
    uniforms: TSLShaderUniforms,
    onFireworkBurst?: (ev: FireworkBurstEvent) => void,
  ) {
    this.group.name = 'WinterWonderEffectsRoot';
    this.world = world;
    this.uniforms = uniforms;
    this.onFireworkBurst = onFireworkBurst;

    // 1. Build animated TSL fire-basket & brazier flames
    const fireBuilt = this.buildFireFlames();
    this.fireGeo = fireBuilt.geo;
    this.fireMat = fireBuilt.mat;
    this.fireMesh = fireBuilt.mesh;
    this.fireStokeArray = fireBuilt.stokeArray;
    this.fireStokeAttr = fireBuilt.stokeAttr;
    if (this.fireMesh) {
      this.group.add(this.fireMesh);
    }

    // 2. Build persistent fading snow boot footprints
    this.footprintTexture = createBootFootprintTexture();
    this.footprintAlphaArray = new Float32Array(FOOTPRINT_COUNT);
    this.footprintMirrorArray = new Float32Array(FOOTPRINT_COUNT);
    this.footprintAlphaAttr = new THREE.InstancedBufferAttribute(
      this.footprintAlphaArray,
      1,
    );
    this.footprintMirrorAttr = new THREE.InstancedBufferAttribute(
      this.footprintMirrorArray,
      1,
    );
    this.footprintAlphaAttr.setUsage(THREE.DynamicDrawUsage);
    this.footprintMirrorAttr.setUsage(THREE.DynamicDrawUsage);

    const footBuilt = this.buildFootprintSystem();
    this.footprintGeo = footBuilt.geo;
    this.footprintMat = footBuilt.mat;
    this.footprintMesh = footBuilt.mesh;
    this.group.add(this.footprintMesh);

    // 3. Build shimmering Alpine Aurora Borealis ribbons
    const auroraBuilt = this.buildAuroraSystem();
    this.auroraMat = auroraBuilt.mat;
    for (let i = 0; i < auroraBuilt.geos.length; i++) {
      this.auroraGeos.push(auroraBuilt.geos[i]);
      this.auroraMeshes.push(auroraBuilt.meshes[i]);
      this.group.add(auroraBuilt.meshes[i]);
    }

    // 4. Build pooled interactive Christmas Eve aerial fireworks show + gunpowder smoke wisps
    this.fireworkSmokeColorAlphaAttr = new THREE.InstancedBufferAttribute(
      this.fireworkSmokeColorAlphaArray,
      4,
    );
    this.fireworkSmokeColorAlphaAttr.setUsage(THREE.DynamicDrawUsage);
    const fwBuilt = this.buildFireworkSystem();
    this.fireworkGeo = fwBuilt.geo;
    this.fireworkMat = fwBuilt.mat;
    this.fireworkMesh = fwBuilt.mesh;
    this.fireworkSmokeGeo = fwBuilt.smokeGeo;
    this.fireworkSmokeMat = fwBuilt.smokeMat;
    this.fireworkSmokeMesh = fwBuilt.smokeMesh;
    this.group.add(this.fireworkMesh);
    this.group.add(this.fireworkSmokeMesh);
  }

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  public stampFootprint(
    position: THREE.Vector3,
    yawRad: number,
    isRightFoot: boolean,
    surface: SurfaceType,
  ): void {
    if (this.disposed) return;
    if (surface !== 'snow' && surface !== 'slush') return;

    const side = isRightFoot ? 1 : -1;
    // Right unit vector for YXZ yawRad (matching FirstPersonController): (cos(yaw), 0, -sin(yaw))
    const fx = position.x + Math.cos(yawRad) * (side * FOOTPRINT_LATERAL_OFFSET);
    const fz = position.z - Math.sin(yawRad) * (side * FOOTPRINT_LATERAL_OFFSET);
    const fy = this.world.groundSampler(fx, fz).height + FOOTPRINT_GROUND_LIFT;

    const idx = this.footprintCursor;
    this.footprintCursor = (this.footprintCursor + 1) % FOOTPRINT_COUNT;

    const slot = this.footprints[idx];
    if (!slot.active) {
      slot.active = true;
      this.activeFootprintCount++;
    }
    slot.age = 0;
    slot.baseOpacity = surface === 'slush' ? 0.66 : 0.78;

    // Orient boot toe forward along yawRad with subtle ~3° natural outward toe splay
    this.tmpPos.set(fx, fy, fz);
    this.tmpEuler.set(0, yawRad - side * 0.055, 0, 'YXZ');
    this.tmpQuat.setFromEuler(this.tmpEuler);
    this.tmpScale.set(1, 1, 1);
    this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
    this.footprintMesh.setMatrixAt(idx, this.tmpMatrix);

    this.footprintAlphaArray[idx] = slot.baseOpacity;
    this.footprintMirrorArray[idx] = side;

    if (idx + 1 > this.footprintHighWater) {
      this.footprintHighWater = idx + 1;
    }
    this.footprintMesh.count = this.footprintHighWater;
    this.footprintMesh.visible = true;

    this.footprintMesh.instanceMatrix.clearUpdateRanges();
    this.footprintMesh.instanceMatrix.addUpdateRange(
      0,
      this.footprintHighWater * 16,
    );
    this.footprintMesh.instanceMatrix.needsUpdate = true;

    this.footprintMirrorAttr.clearUpdateRanges();
    this.footprintMirrorAttr.addUpdateRange(0, this.footprintHighWater);
    this.footprintMirrorAttr.needsUpdate = true;

    this.footprintAlphaAttr.clearUpdateRanges();
    this.footprintAlphaAttr.addUpdateRange(0, this.footprintHighWater);
    this.footprintAlphaAttr.needsUpdate = true;
  }

  public launchFireworkSalvo(): void {
    if (this.disposed) return;

    for (let c = 0; c < SALVO_CUES.length; c++) {
      const cue = SALVO_CUES[c];
      if (cue.delay <= 0) {
        this.spawnRocketShell(
          cue.x + (Math.random() - 0.5) * 1.4,
          cue.z + (Math.random() - 0.5) * 1.2,
          cue.paletteIndex,
          cue.isFinale,
        );
        continue;
      }

      // Queue into pre-allocated salvo launch slots (zero heap allocations)
      for (let q = 0; q < MAX_QUEUED_LAUNCHES; q++) {
        const entry = this.salvoQueue[q];
        if (!entry.active) {
          entry.active = true;
          entry.delay = cue.delay;
          entry.originX = cue.x + (Math.random() - 0.5) * 1.4;
          entry.originZ = cue.z + (Math.random() - 0.5) * 1.2;
          entry.paletteIndex = cue.paletteIndex;
          entry.isFinale = cue.isFinale;
          this.activeQueueCount++;
          break;
        }
      }
    }
  }

  public launchSingleFirework(originX?: number, originZ?: number): void {
    if (this.disposed) return;

    const x = originX !== undefined ? originX : -14 + Math.random() * 28;
    const z = originZ !== undefined ? originZ : -18 + Math.random() * 8;
    const paletteIndex = this.nextPaletteIndex;
    this.nextPaletteIndex =
      (this.nextPaletteIndex + 1) % FIREWORK_PALETTES.length;

    this.spawnRocketShell(x, z, paletteIndex, false);
  }

  public stokeFireAt(position: THREE.Vector3): void {
    if (this.disposed || this.firePits.length === 0) return;

    let nearestIdx = 0;
    let bestDistSq = Number.POSITIVE_INFINITY;
    const px = position.x;
    const py = position.y;
    const pz = position.z;

    for (let i = 0; i < this.firePits.length; i++) {
      const pit = this.firePits[i];
      const dx = pit.x - px;
      const dy = pit.y - py;
      const dz = pit.z - pz;
      const distSq = dx * dx + dy * dy + dz * dz;
      if (distSq < bestDistSq) {
        bestDistSq = distSq;
        nearestIdx = i;
      }
    }

    const nearest = this.firePits[nearestIdx];
    nearest.stokeRemaining = FIRE_STOKE_DURATION;
    nearest.stokeLevel = 1.0;

    if (this.fireStokeArray && this.fireStokeAttr) {
      this.fireStokeArray[nearestIdx] = 1.0;
      this.fireStokeAttr.needsUpdate = true;
      this.fireStokeDirty = true;
    }
  }

  public update(
    dt: number,
    elapsed: number,
    mood: TimeMood,
    weather: WeatherIntensity,
  ): void {
    if (this.disposed) return;

    const clampedDt = dt > MAX_DT ? MAX_DT : dt < 0 ? 0 : dt;

    // 1. Update localized fire-pit stoke decay
    this.updateFireStoke(clampedDt);

    // 2. Fade persistent snow boot footprints (22s normal, 11s blizzard)
    this.updateFootprints(clampedDt, weather);

    // 3. Smoothly modulate Aurora Borealis visibility by mood
    this.updateAuroraMood(clampedDt, mood);

    // 4. Advance queued fireworks salvos, ascending rocket shells, and radial starburst particles
    this.updateFireworks(clampedDt, elapsed);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (this.fireGeo) this.fireGeo.dispose();
    if (this.fireMat) this.fireMat.dispose();

    this.footprintGeo.dispose();
    this.footprintMat.dispose();
    this.footprintTexture.dispose();

    for (let i = 0; i < this.auroraGeos.length; i++) {
      this.auroraGeos[i].dispose();
    }
    this.auroraMat.dispose();

    this.fireworkGeo.dispose();
    this.fireworkMat.dispose();
    this.fireworkSmokeGeo.dispose();
    this.fireworkSmokeMat.dispose();

    this.group.clear();
  }

  // ---------------------------------------------------------------------------
  // 1. Animated TSL Procedural Fire-Basket & Brazier Flames
  // ---------------------------------------------------------------------------

  private buildFireFlames(): {
    geo: THREE.BufferGeometry | null;
    mat: THREE.MeshBasicNodeMaterial | null;
    mesh: THREE.InstancedMesh | null;
    stokeArray: Float32Array | null;
    stokeAttr: THREE.InstancedBufferAttribute | null;
  } {
    const pitPositions = this.world.firePitPositions;
    const pitCount = pitPositions.length;
    if (pitCount === 0) {
      return {
        geo: null,
        mat: null,
        mesh: null,
        stokeArray: null,
        stokeAttr: null,
      };
    }

    const geo = createFireFlameGeometry();

    const pitPosArr = new Float32Array(pitCount * 3);
    const pitSeedArr = new Float32Array(pitCount * 2); // x = phase, y = scale
    const stokeArr = new Float32Array(pitCount);

    for (let i = 0; i < pitCount; i++) {
      const p = pitPositions[i];
      const groundH = this.world.groundSampler(p.x, p.z).height;
      // Slightly compact flames on elevated chestnut braziers vs full open plaza fire baskets
      const elevationAboveGround = p.y - groundH;
      const scale = elevationAboveGround > 0.92 ? 0.84 : 1.0 + (i % 2) * 0.05;
      const phase = i * 1.937 + 0.42;

      this.firePits.push({
        x: p.x,
        y: p.y,
        z: p.z,
        phase,
        scale,
        stokeRemaining: 0,
        stokeLevel: 0,
      });

      // Sink flame base 0.14m into the glowing logs/ember bed so tongues lick out organically
      pitPosArr[i * 3] = p.x;
      pitPosArr[i * 3 + 1] = p.y - 0.14;
      pitPosArr[i * 3 + 2] = p.z;

      pitSeedArr[i * 2] = phase;
      pitSeedArr[i * 2 + 1] = scale;
      stokeArr[i] = 0;
    }

    const pitPosAttr = new THREE.InstancedBufferAttribute(pitPosArr, 3);
    const pitSeedAttr = new THREE.InstancedBufferAttribute(pitSeedArr, 2);
    const stokeAttr = new THREE.InstancedBufferAttribute(stokeArr, 1);
    stokeAttr.setUsage(THREE.DynamicDrawUsage);

    geo.setAttribute('aPitPos', pitPosAttr);
    geo.setAttribute('aPitSeed', pitSeedAttr);
    geo.setAttribute('aPitStoke', stokeAttr);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WinterWonderFireFlamesTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.AdditiveBlending;
    mat.side = THREE.DoubleSide;
    mat.fog = false;
    mat.lights = false;

    const aSheetInfo = attribute('aSheetInfo', 'vec3'); // x = isCore, y = sheetPhase, z = sheetH
    const aPitPos = attribute('aPitPos', 'vec3');
    const aPitSeed = attribute('aPitSeed', 'vec2'); // x = pitPhase, y = pitScale
    const aPitStoke = attribute('aPitStoke', 'float');

    const t = this.uniforms.time;
    const vertV = uv().y;

    // Vertex-stage organic wind whip, rising turbulence sway & +45% stoke height expansion
    const flex = vertV.mul(vertV);
    const phase = aPitSeed.x.add(aSheetInfo.y);
    const stokeHeightAdd = aPitStoke.mul(this.uStokeBoost);
    const vertFlicker = sin(t.mul(7.6).add(phase))
      .mul(0.075)
      .add(cos(t.mul(13.4).add(phase.mul(1.7))).mul(0.04));

    const heightScale = float(1.0)
      .add(stokeHeightAdd)
      .add(vertFlicker.mul(vertV));
    const bellyExpand = float(1.0).add(
      sin(vertV.mul(3.14159)).mul(
        aPitStoke.mul(0.14).add(sin(t.mul(9.2).add(phase)).mul(0.04)),
      ),
    );

    const swayWaveX = sin(t.mul(8.8).sub(vertV.mul(6.4)).add(phase))
      .mul(0.058)
      .add(
        cos(t.mul(14.6).sub(vertV.mul(9.8)).add(phase.mul(1.3))).mul(0.028),
      );
    const swayWaveZ = cos(t.mul(8.1).sub(vertV.mul(5.9)).add(phase.mul(1.15)))
      .mul(0.058)
      .add(sin(t.mul(13.9).sub(vertV.mul(9.1)).sub(phase)).mul(0.028));

    const windBias = this.uniforms.windStrength.mul(0.13);
    const swayX = swayWaveX
      .add(this.uniforms.windDirection.x.mul(windBias))
      .mul(flex);
    const swayZ = swayWaveZ
      .add(this.uniforms.windDirection.y.mul(windBias))
      .mul(flex);

    const scaledX = positionLocal.x.mul(aPitSeed.y).mul(bellyExpand).add(swayX);
    const scaledY = positionLocal.y.mul(aPitSeed.y).mul(heightScale);
    const scaledZ = positionLocal.z.mul(aPitSeed.y).mul(bellyExpand).add(swayZ);

    mat.positionNode = aPitPos.add(vec3(scaledX, scaledY, scaledZ));

    // Pass per-instance & per-sheet data cleanly to fragment stage
    const vIsCore = varying(aSheetInfo.x, 'vFlameIsCore');
    const vSheetPhase = varying(aSheetInfo.y, 'vFlameSheetPhase');
    const vPitPhase = varying(aPitSeed.x, 'vFlamePitPhase');
    const vPitStoke = varying(aPitStoke, 'vFlamePitStoke');

    // Fragment-stage procedural teardrop mask + rising multi-frequency sin/cos flame turbulence
    const fragUV = uv();
    const u = fragUV.x;
    const v = fragUV.y;
    const xc = u.sub(0.5).mul(2.0);
    const fragPhase = vPitPhase.add(vSheetPhase);

    const rise1 = v.mul(5.6).sub(t.mul(6.9)).add(fragPhase);
    const rise2 = v
      .mul(11.2)
      .sub(t.mul(11.8))
      .add(vPitPhase.mul(1.73))
      .sub(vSheetPhase.mul(1.27));
    const rise3 = v
      .mul(18.4)
      .sub(t.mul(16.5))
      .add(xc.mul(3.1))
      .add(vPitPhase.mul(2.4));

    const turbReach = smoothstep(0.05, 0.76, v);
    const turbX = sin(rise1)
      .mul(0.24)
      .add(cos(rise2.add(xc.mul(2.5))).mul(0.14))
      .add(sin(rise3).mul(0.06))
      .mul(turbReach);
    const turbLick = sin(rise1.mul(1.18).add(xc.mul(2.3)))
      .mul(0.17)
      .add(cos(rise2.mul(0.92).sub(xc.mul(3.4))).mul(0.11))
      .add(sin(rise3.mul(0.85)).mul(0.06));

    // Teardrop UV envelope: rounded base tapering into lively flickering flame tips
    const baseRound = smoothstep(0.0, 0.22, v);
    const taper = pow(clamp(float(1.0).sub(v), 0.0001, 1.0), 0.72);
    const teardropHalfW = max(
      float(0.065),
      mix(float(0.68), float(0.96), baseRound)
        .mul(taper)
        .mul(float(1.0).add(vPitStoke.mul(0.12))),
    );

    const distX = abs(xc.add(turbX)).div(teardropHalfW);
    const radialFill = max(float(0.0), float(1.0).sub(distX.mul(distX)));
    const tipErode = float(1.0).sub(
      smoothstep(0.54, 0.98, v.sub(turbLick.mul(0.35))),
    );
    const baseMask = smoothstep(0.0, 0.15, v);

    // Quad-edge feathering guarantees zero rectangular polygon seams under any turbulence
    const edgeSafe = smoothstep(0.0, 0.14, u)
      .mul(float(1.0).sub(smoothstep(0.86, 1.0, u)))
      .mul(smoothstep(0.0, 0.07, v))
      .mul(float(1.0).sub(smoothstep(0.92, 1.0, v)));

    const flameField = clamp(
      radialFill.mul(baseMask).mul(tipErode).mul(1.48),
      0.0,
      1.0,
    ).mul(edgeSafe);

    const softFlame = smoothstep(0.04, 0.62, flameField);
    const coreHeat = smoothstep(0.32, 0.9, flameField).mul(
      float(1.0).sub(smoothstep(0.16, 0.76, v)),
    );

    // Rich blackbody temperature ramp calibrated for 4 additive sheets under AgX + Kawase bloom:
    // deep crimson-vermilion #c92a06 -> glowing tangerine #f57618 -> luminous warm gold #ffe088
    const deepOrange = color('#c92a06').rgb;
    const goldenAmber = color('#f57618').rgb;
    const creamCore = color('#ffe088').rgb;

    const amberMix = smoothstep(0.18, 0.68, flameField.add(vIsCore.mul(0.24)));
    const coreMix = clamp(
      coreHeat.mul(0.76).add(vIsCore.mul(softFlame).mul(0.52)),
      0.0,
      1.0,
    );
    const flameCol = mix(mix(deepOrange, goldenAmber, amberMix), creamCore, coreMix);

    // Per-pit flicker + stoke radiance calibrated so stacked additive tongues keep rich orange-gold color
    const pitFlicker = float(0.88)
      .add(sin(t.mul(9.8).add(vPitPhase)).mul(0.09))
      .add(cos(t.mul(17.4).add(vPitPhase.mul(2.1))).mul(0.05));
    const stokeGlow = float(1.0).add(vPitStoke.mul(0.36));
    const emberMod = clamp(this.uniforms.emberGlow, 0.65, 2.0)
      .mul(0.35)
      .add(0.65);
    const sheetRadiance = mix(float(0.38), float(0.68), vIsCore);

    mat.colorNode = flameCol
      .mul(softFlame)
      .mul(pitFlicker)
      .mul(stokeGlow)
      .mul(emberMod)
      .mul(sheetRadiance);
    mat.opacityNode = clamp(
      softFlame.mul(float(0.68).add(vPitStoke.mul(0.12))),
      0.0,
      1.0,
    );

    const mesh = new THREE.InstancedMesh(geo, mat, pitCount);
    mesh.name = 'FireBasketFlamesInstancedMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 3;
    initIdentityMatrices(mesh, pitCount);

    return { geo, mat, mesh, stokeArray: stokeArr, stokeAttr };
  }

  private updateFireStoke(dt: number): void {
    if (!this.fireStokeArray || !this.fireStokeAttr) return;

    let anyChanged = this.fireStokeDirty;
    this.fireStokeDirty = false;

    for (let i = 0; i < this.firePits.length; i++) {
      const pit = this.firePits[i];
      if (pit.stokeRemaining > 0) {
        pit.stokeRemaining -= dt;
        if (pit.stokeRemaining <= 0) {
          pit.stokeRemaining = 0;
          pit.stokeLevel = 0;
        } else {
          // Smooth S-curve decay over 4.5s so stoked flames stay lively then settle gracefully
          const norm = pit.stokeRemaining / FIRE_STOKE_DURATION;
          pit.stokeLevel = norm * norm * (3 - 2 * norm);
        }
        this.fireStokeArray[i] = pit.stokeLevel;
        anyChanged = true;
      }
    }

    if (anyChanged) {
      this.fireStokeAttr.needsUpdate = true;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Persistent Fading Snow Boot Footprints
  // ---------------------------------------------------------------------------

  private buildFootprintSystem(): {
    geo: THREE.PlaneGeometry;
    mat: THREE.MeshBasicNodeMaterial;
    mesh: THREE.InstancedMesh;
  } {
    for (let i = 0; i < FOOTPRINT_COUNT; i++) {
      this.footprints.push({
        active: false,
        age: 0,
        baseOpacity: 0,
      });
      this.footprintAlphaArray[i] = 0;
      this.footprintMirrorArray[i] = 1;
    }

    const geo = new THREE.PlaneGeometry(FOOTPRINT_WIDTH, FOOTPRINT_LENGTH);
    // Rotate flat onto XZ plane: top of canvas (+Y before rot) aligns to -Z (forward at yaw = 0)
    geo.rotateX(-Math.PI * 0.5);
    geo.setAttribute('aAlpha', this.footprintAlphaAttr);
    geo.setAttribute('aMirror', this.footprintMirrorAttr);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'SnowBootFootprintsTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.polygonOffset = true;
    mat.polygonOffsetFactor = -2;
    mat.polygonOffsetUnits = -2;
    mat.blending = THREE.NormalBlending;
    mat.side = THREE.FrontSide;
    mat.fog = true;
    mat.lights = false;

    const aAlpha = attribute('aAlpha', 'float');
    const aMirror = attribute('aMirror', 'float');
    const vFootAlpha = varying(aAlpha, 'vFootAlpha');
    const vFootMirror = varying(aMirror, 'vFootMirror');

    const uvCoord = uv();
    // Mirror U horizontally for left boot while preserving FrontSide triangle winding
    const mirroredU = mix(
      float(1.0).sub(uvCoord.x),
      uvCoord.x,
      step(0.0, vFootMirror),
    );
    const bootSample = texture(
      this.footprintTexture,
      vec2(mirroredU, uvCoord.y),
    );

    // Cool shadowed snow-blue indentation (#8da8cf) subtly harmonized with ambient twilight tint
    const snowShadowBlue = mix(
      color('#8da8cf').rgb,
      this.uniforms.ambientTint.rgb,
      0.18,
    );
    mat.colorNode = bootSample.rgb.mul(snowShadowBlue);
    mat.opacityNode = clamp(bootSample.a.mul(vFootAlpha), 0.0, 0.92);

    const mesh = new THREE.InstancedMesh(geo, mat, FOOTPRINT_COUNT);
    mesh.name = 'SnowBootFootprintsInstancedMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 1;

    for (let i = 0; i < FOOTPRINT_COUNT; i++) {
      mesh.setMatrixAt(i, ZERO_MATRIX);
    }
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.instanceMatrix.needsUpdate = true;
    mesh.count = 0;
    mesh.visible = false;

    return { geo, mat, mesh };
  }

  private updateFootprints(dt: number, weather: WeatherIntensity): void {
    if (this.activeFootprintCount === 0) return;

    const ageRate = weather === 'blizzard' ? FOOTPRINT_BLIZZARD_RATE : 1.0;
    const deltaAge = dt * ageRate;
    const limit = this.footprintHighWater;

    for (let i = 0; i < limit; i++) {
      const slot = this.footprints[i];
      if (!slot.active) continue;

      slot.age += deltaAge;
      if (slot.age >= FOOTPRINT_LIFETIME_NORMAL) {
        slot.active = false;
        this.footprintAlphaArray[i] = 0;
        this.activeFootprintCount--;
      } else {
        const rem = 1.0 - slot.age / FOOTPRINT_LIFETIME_NORMAL;
        // Hold crisp track briefly, then softly snow-fill away smoothly
        const smoothRem = rem * rem * (3.0 - 2.0 * rem);
        this.footprintAlphaArray[i] = slot.baseOpacity * smoothRem;
      }
    }

    if (this.activeFootprintCount <= 0) {
      this.activeFootprintCount = 0;
      this.footprintHighWater = 0;
      this.footprintCursor = 0;
      this.footprintMesh.count = 0;
      this.footprintMesh.visible = false;
      return;
    }

    this.footprintAlphaAttr.clearUpdateRanges();
    this.footprintAlphaAttr.addUpdateRange(0, limit);
    this.footprintAlphaAttr.needsUpdate = true;
  }

  // ---------------------------------------------------------------------------
  // 3. Shimmering Alpine Aurora Borealis Ribbons
  // ---------------------------------------------------------------------------

  private buildAuroraSystem(): {
    geos: THREE.BufferGeometry[];
    mat: THREE.MeshBasicNodeMaterial;
    meshes: THREE.Mesh[];
  } {
    // 2 graceful high-altitude sinuous Alpine Aurora Borealis silk curtains
    // arching ethereally above the distant craggy summits (z ≈ -54..-44, y ≈ 27..52)
    const primaryGeo = createAuroraRibbonGeometry(
      0.0,
      96,
      20,
      -58,
      58,
      -46.5,
      4.4,
      1.6,
      0.35,
      27.2,
      4.6,
      19.5,
    );
    const secondaryGeo = createAuroraRibbonGeometry(
      1.0,
      84,
      18,
      -54,
      54,
      -51.0,
      3.8,
      1.4,
      2.55,
      29.6,
      4.0,
      18.2,
    );

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'AlpineAuroraBorealisTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.AdditiveBlending;
    mat.side = THREE.DoubleSide;
    mat.fog = false;
    mat.lights = false;

    const t = this.uniforms.time;
    const vertUV = uv();
    const vertU = vertUV.x;
    const vertV = vertUV.y;
    const aRibbonId = attribute('aRibbonId', 'float');

    // Slow hypnotic geomagnetic curtain undulation in vertex stage
    const endAnchor = sin(vertU.mul(3.14159));
    const waveZ = sin(vertU.mul(7.8).sub(t.mul(0.18)).add(aRibbonId.mul(2.8)))
      .mul(2.4)
      .add(
        cos(vertU.mul(14.6).add(t.mul(0.27)).add(aRibbonId.mul(4.1))).mul(1.15),
      );
    const waveY = sin(
      vertU.mul(5.8).add(t.mul(0.15)).add(aRibbonId.mul(1.7)),
    ).mul(1.35);
    const verticalDrift = float(0.58).add(vertV.mul(0.56));

    mat.positionNode = positionLocal.add(
      vec3(
        float(0.0),
        waveY.mul(endAnchor),
        waveZ.mul(endAnchor).mul(verticalDrift),
      ),
    );

    const vRid = varying(aRibbonId, 'vAuroraRibbonId');

    // Fragment-stage silky draped geomagnetic curtain rays with organic varying ray reach
    const fragUV = uv();
    const u = fragUV.x;
    const v = fragUV.y;
    const fold = sin(u.mul(6.8).sub(t.mul(0.16)).add(vRid.mul(2.4)))
      .mul(0.082)
      .add(cos(u.mul(12.8).add(t.mul(0.13)).sub(vRid.mul(1.8))).mul(0.045));
    const su = u.add(fold.mul(float(0.32).add(v.mul(0.86))));

    const ray1 = sin(su.mul(36.0).sub(t.mul(0.46)).add(vRid.mul(3.1)))
      .mul(0.5)
      .add(0.5);
    const ray2 = sin(
      su.mul(76.0).add(t.mul(0.68)).sub(v.mul(1.2)).add(vRid.mul(5.4)),
    )
      .mul(0.5)
      .add(0.5);
    const ray3 = cos(
      su.mul(126.0).sub(t.mul(0.92)).add(v.mul(1.8)).add(vRid.mul(1.3)),
    )
      .mul(0.5)
      .add(0.5);
    const breathWave = sin(
      su.mul(14.0).add(t.mul(0.24)).sub(v.mul(1.9)).add(vRid.mul(3.9)),
    )
      .mul(0.5)
      .add(0.5);

    const raySum = clamp(
      ray1.mul(0.46).add(ray2.mul(0.36)).add(ray3.mul(0.18)),
      0.0001,
      1.0,
    );
    const curtainRays = pow(raySum, 1.85).mul(float(0.44).add(breathWave.mul(0.72)));

    // Luminous thin lower oxygen-emission skirt dissolving upward into gossamer shafts of varying height
    const skirtRipple = sin(su.mul(19.0).sub(t.mul(0.32)).add(vRid.mul(2.1)))
      .mul(0.058)
      .add(cos(su.mul(34.0).add(t.mul(0.44))).mul(0.032));
    const rayHeightMod = float(0.68).add(ray1.mul(0.24)).add(breathWave.mul(0.18));
    const vWarp = clamp(v.add(skirtRipple).div(rayHeightMod), 0.0, 1.0);

    const lowerSkirt = smoothstep(0.0, 0.16, vWarp).mul(
      float(1.0).sub(smoothstep(0.19, 0.68, vWarp)),
    );
    const upperRays = smoothstep(0.06, 0.24, vWarp)
      .mul(float(1.0).sub(smoothstep(0.42, 0.94, vWarp)))
      .mul(curtainRays);

    // Wide silky feathering on all four edges (ZERO geometric ribbon seams)
    const horizFade = smoothstep(0.0, 0.26, u).mul(
      float(1.0).sub(smoothstep(0.74, 1.0, u)),
    );
    const vertFade = smoothstep(0.0, 0.15, v).mul(
      float(1.0).sub(smoothstep(0.72, 1.0, v)),
    );
    const layerWeight = mix(float(1.0), float(0.62), vRid);

    const curtainMask = clamp(
      lowerSkirt
        .mul(float(0.44).add(curtainRays.mul(0.82)))
        .add(upperRays.mul(0.86))
        .mul(horizFade)
        .mul(vertFade)
        .mul(layerWeight),
      0.0,
      1.15,
    );

    // Physically grounded atmospheric aurora palette (soft celadon-emerald -> misty glacial teal -> faint plum-violet)
    const colEmerald = color('#3ec994').rgb;
    const colAqua = color('#48a6cc').rgb;
    const colViolet = color('#7e4ea8').rgb;

    const aquaBlend = smoothstep(0.18, 0.58, vWarp.add(ray2.sub(0.5).mul(0.1)));
    const violetBlend = smoothstep(
      0.52,
      0.88,
      vWarp.add(ray1.sub(0.5).mul(0.09)),
    );
    const auroraColor = mix(
      mix(colEmerald, colAqua, aquaBlend),
      colViolet,
      violetBlend.mul(0.68),
    );

    const strength = this.uAuroraStrength;
    mat.colorNode = auroraColor.mul(curtainMask).mul(strength).mul(0.95);
    mat.opacityNode = clamp(curtainMask.mul(strength).mul(0.85), 0.0, 0.72);

    const primaryMesh = new THREE.Mesh(primaryGeo, mat);
    primaryMesh.name = 'AuroraCurtainPrimary';
    primaryMesh.frustumCulled = false;
    primaryMesh.renderOrder = -8;

    const secondaryMesh = new THREE.Mesh(secondaryGeo, mat);
    secondaryMesh.name = 'AuroraCurtainSecondary';
    secondaryMesh.frustumCulled = false;
    secondaryMesh.renderOrder = -8;

    return {
      geos: [primaryGeo, secondaryGeo],
      mat,
      meshes: [primaryMesh, secondaryMesh],
    };
  }

  private updateAuroraMood(dt: number, mood: TimeMood): void {
    let target = AURORA_STRENGTH_BLUE_HOUR;
    if (mood === 'deep-night') {
      target = AURORA_STRENGTH_DEEP_NIGHT;
    } else if (mood === 'blizzard') {
      target = AURORA_STRENGTH_BLIZZARD;
    }

    const alpha = 1.0 - Math.exp(-1.8 * dt);
    this.auroraStrengthValue += (target - this.auroraStrengthValue) * alpha;
    this.uAuroraStrength.value = this.auroraStrengthValue;

    // Skip draw calls completely only if practically invisible (still stays visible at 0.04 in blizzard)
    const visible = this.auroraStrengthValue > 0.002;
    for (let i = 0; i < this.auroraMeshes.length; i++) {
      this.auroraMeshes[i].visible = visible;
    }
  }

  // ---------------------------------------------------------------------------
  // 4. Interactive Christmas Eve Aerial Fireworks Show
  // ---------------------------------------------------------------------------

  private buildFireworkSystem(): {
    geo: THREE.SphereGeometry;
    mat: THREE.MeshBasicNodeMaterial;
    mesh: THREE.InstancedMesh;
    smokeGeo: THREE.IcosahedronGeometry;
    smokeMat: THREE.MeshBasicNodeMaterial;
    smokeMesh: THREE.InstancedMesh;
  } {
    // Pre-allocate concurrent rocket shells (max 8)
    for (let i = 0; i < MAX_CONCURRENT_SHELLS; i++) {
      this.shells.push({
        active: false,
        x: 0,
        y: 0,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        age: 0,
        flightTime: 1,
        tracerAccum: 0,
        paletteIndex: 0,
        intensity: 1,
        isFinale: false,
      });
    }

    // Pre-allocate choreographed salvo launch queue (zero alloc on launchFireworkSalvo)
    for (let i = 0; i < MAX_QUEUED_LAUNCHES; i++) {
      this.salvoQueue.push({
        active: false,
        delay: 0,
        originX: 0,
        originZ: -14,
        paletteIndex: 0,
        isFinale: false,
      });
    }

    // Pre-allocate 520 star / tracer / weeping ember-trail particles
    for (let i = 0; i < FIREWORK_PARTICLE_COUNT; i++) {
      this.fireworkParticles.push({
        active: false,
        kind: FireworkParticleKind.Star,
        age: 0,
        maxAge: 1,
        x: 0,
        y: -50,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        r: 1,
        g: 1,
        b: 1,
        twinkleR: 1,
        twinkleG: 1,
        twinkleB: 1,
        baseSize: 0.12,
        brightness: 1,
        twinkleFreq: 18,
        twinklePhase: 0,
        hasTwinkle: false,
        trailAccum: 0,
      });
    }

    // Pre-allocate 28 illuminated gunpowder smoke wisps lingering after aerial bursts
    for (let i = 0; i < FIREWORK_SMOKE_COUNT; i++) {
      this.fireworkSmokes.push({
        active: false,
        age: 0,
        maxAge: 3.5,
        x: 0,
        y: -50,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        startSize: 0.9,
        endSize: 4.5,
        flashR: 1,
        flashG: 0.85,
        flashB: 0.65,
        baseAlpha: 0.24,
        rotY: 0,
        rotSpeed: 0.2,
      });
    }

    // Smooth radial glowing sphere (velocity-aligned comet streaks + soft incandescent orbs from every angle)
    const geo = new THREE.SphereGeometry(1, 10, 8);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'ChristmasEveFireworksTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.AdditiveBlending;
    mat.fog = false;
    mat.lights = false;
    mat.side = THREE.FrontSide;

    // View-space radial falloff: incandescent pinhole core -> soft feathered additive glow -> 0 at silhouette.
    // Note: NodeMaterial automatically multiplies colorNode by instanceColor (set via mesh.setColorAt).
    const viewDir = normalize(positionView.negate());
    const ndotv = max(dot(normalize(normalViewGeometry), viewDir), 0.0);
    const aura = ndotv.mul(ndotv);
    const core = aura.mul(aura).mul(aura);
    const glowProfile = aura.mul(0.68).add(core.mul(1.75));

    mat.colorNode = vec3(glowProfile);
    mat.opacityNode = clamp(aura.mul(1.12), 0.0, 1.0);

    const mesh = new THREE.InstancedMesh(geo, mat, FIREWORK_PARTICLE_COUNT);
    mesh.name = 'FireworksInstancedMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 5;
    mesh.visible = false;

    this.tmpColor.setRGB(0, 0, 0);
    for (let i = 0; i < FIREWORK_PARTICLE_COUNT; i++) {
      mesh.setMatrixAt(i, ZERO_MATRIX);
      mesh.setColorAt(i, this.tmpColor);
    }
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) {
      mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
      mesh.instanceColor.needsUpdate = true;
    }
    mesh.count = 0;

    // Soft billowing gunpowder smoke clouds illuminated by burst flash, cooling into night haze
    const smokeGeo = new THREE.IcosahedronGeometry(1, 1);
    smokeGeo.setAttribute('aSmokeColorAlpha', this.fireworkSmokeColorAlphaAttr);

    const smokeMat = new THREE.MeshBasicNodeMaterial();
    smokeMat.name = 'FireworkSmokeWispsTSL';
    smokeMat.transparent = true;
    smokeMat.depthWrite = false;
    smokeMat.blending = THREE.NormalBlending;
    smokeMat.fog = false;
    smokeMat.lights = false;
    smokeMat.side = THREE.FrontSide;

    const aSmokeCA = attribute('aSmokeColorAlpha', 'vec4');
    const vSmokeCol = varying(aSmokeCA.rgb, 'vFwSmokeCol');
    const vSmokeAlpha = varying(aSmokeCA.w, 'vFwSmokeAlpha');
    const smokeView = normalize(positionView.negate());
    const smokeNdotV = max(dot(normalize(normalViewGeometry), smokeView), 0.0);
    const smokeBillow = smokeNdotV.mul(smokeNdotV).mul(smokeNdotV);
    const smokeRipple = sin(
      positionLocal.x.mul(3.8).add(positionLocal.y.mul(3.2)).add(this.uniforms.time.mul(0.8)),
    )
      .mul(0.14)
      .add(0.92);

    smokeMat.colorNode = vSmokeCol.mul(smokeRipple);
    smokeMat.opacityNode = clamp(smokeBillow.mul(vSmokeAlpha), 0.0, 0.34);

    const smokeMesh = new THREE.InstancedMesh(
      smokeGeo,
      smokeMat,
      FIREWORK_SMOKE_COUNT,
    );
    smokeMesh.name = 'FireworkSmokeInstancedMesh';
    smokeMesh.frustumCulled = false;
    smokeMesh.renderOrder = 4;
    smokeMesh.visible = false;
    for (let i = 0; i < FIREWORK_SMOKE_COUNT; i++) {
      smokeMesh.setMatrixAt(i, ZERO_MATRIX);
    }
    smokeMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    smokeMesh.instanceMatrix.needsUpdate = true;
    smokeMesh.count = 0;

    return { geo, mat, mesh, smokeGeo, smokeMat, smokeMesh };
  }

  private spawnRocketShell(
    originX: number,
    originZ: number,
    paletteIndex: number,
    isFinale: boolean,
  ): void {
    let slot: FireworkShell | null = null;
    for (let i = 0; i < MAX_CONCURRENT_SHELLS; i++) {
      if (!this.shells[i].active) {
        slot = this.shells[i];
        break;
      }
    }
    if (!slot) return;

    const apexY = isFinale
      ? 23.2 + Math.random() * 2.8 // 23.2..26.0m grand finale apex
      : 19.0 + Math.random() * 6.2; // 19.0..25.2m regular apex
    const flightTime = 0.96 + Math.random() * 0.28;
    // Exact ballistic launch velocity peaking right at apexY after flightTime
    const vy0 =
      (apexY - SHELL_LAUNCH_Y) / flightTime + 0.5 * SHELL_GRAVITY * flightTime;

    slot.active = true;
    slot.x = originX;
    slot.y = SHELL_LAUNCH_Y;
    slot.z = originZ;
    slot.vx = (Math.random() - 0.5) * 2.2;
    slot.vy = vy0;
    slot.vz = (Math.random() - 0.5) * 1.4;
    slot.age = 0;
    slot.flightTime = flightTime;
    slot.tracerAccum = 0.025; // emit first golden ignition spark immediately
    slot.paletteIndex = paletteIndex % FIREWORK_PALETTES.length;
    slot.intensity = isFinale ? 1.25 : 0.88 + Math.random() * 0.24;
    slot.isFinale = isFinale;
    this.activeShellCount++;
  }

  private allocFireworkParticle(): FireworkParticle {
    // Prefer an inactive particle slot first so active starbursts stay lush
    for (let stepIdx = 0; stepIdx < FIREWORK_PARTICLE_COUNT; stepIdx++) {
      const idx =
        (this.fireworkParticleCursor + stepIdx) % FIREWORK_PARTICLE_COUNT;
      const p = this.fireworkParticles[idx];
      if (!p.active) {
        this.fireworkParticleCursor = (idx + 1) % FIREWORK_PARTICLE_COUNT;
        return p;
      }
    }

    // Pool saturated: overwrite next ring-buffer slot cleanly without allocating
    const idx = this.fireworkParticleCursor;
    this.fireworkParticleCursor = (idx + 1) % FIREWORK_PARTICLE_COUNT;
    return this.fireworkParticles[idx];
  }

  private spawnAscentTracer(
    x: number,
    y: number,
    z: number,
    shellVx: number,
    shellVy: number,
    shellVz: number,
    isHead: boolean,
  ): void {
    const p = this.allocFireworkParticle();
    p.active = true;
    p.kind = FireworkParticleKind.Tracer;
    p.age = 0;
    p.maxAge = isHead ? 0.14 : 0.34 + Math.random() * 0.22;
    p.x = x + (Math.random() - 0.5) * 0.08;
    p.y = y + (Math.random() - 0.5) * 0.08;
    p.z = z + (Math.random() - 0.5) * 0.08;

    if (isHead) {
      p.vx = shellVx * 0.35;
      p.vy = shellVy * 0.35;
      p.vz = shellVz * 0.35;
      // Bright warm incandescent gold comet head
      p.r = 1.0;
      p.g = 0.86;
      p.b = 0.48;
      p.baseSize = 0.14;
      p.brightness = 2.6;
    } else {
      p.vx = shellVx * 0.14 + (Math.random() - 0.5) * 1.15;
      p.vy = -1.4 - Math.random() * 1.6;
      p.vz = shellVz * 0.14 + (Math.random() - 0.5) * 1.15;
      // Glowing golden ascent tracer spark
      p.r = 1.0;
      p.g = 0.68 + Math.random() * 0.2;
      p.b = 0.22 + Math.random() * 0.14;
      p.baseSize = 0.075 + Math.random() * 0.04;
      p.brightness = 1.85;
    }

    p.twinkleR = 1.0;
    p.twinkleG = 0.92;
    p.twinkleB = 0.65;
    p.twinkleFreq = 22.0;
    p.twinklePhase = Math.random() * Math.PI * 2;
    p.hasTwinkle = !isHead;
    p.trailAccum = 0;
  }

  private spawnFireworkSmoke(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    startSize: number,
    endSize: number,
    flashR: number,
    flashG: number,
    flashB: number,
    baseAlpha: number,
  ): void {
    const idx = this.fireworkSmokeCursor;
    this.fireworkSmokeCursor = (idx + 1) % FIREWORK_SMOKE_COUNT;
    const s = this.fireworkSmokes[idx];
    s.active = true;
    s.age = 0;
    s.maxAge = 3.2 + Math.random() * 1.6;
    s.x = x;
    s.y = y;
    s.z = z;
    s.vx = vx;
    s.vy = vy;
    s.vz = vz;
    s.startSize = startSize;
    s.endSize = endSize;
    s.flashR = flashR;
    s.flashG = flashG;
    s.flashB = flashB;
    s.baseAlpha = baseAlpha;
    s.rotY = Math.random() * Math.PI * 2;
    s.rotSpeed = (Math.random() - 0.5) * 0.45;
  }

  private spawnEmberTrailSpark(parent: FireworkParticle): void {
    const p = this.allocFireworkParticle();
    p.active = true;
    p.kind = FireworkParticleKind.EmberTrail;
    p.age = 0;
    p.maxAge = 0.32 + Math.random() * 0.28;
    p.x = parent.x + (Math.random() - 0.5) * 0.08;
    p.y = parent.y + (Math.random() - 0.5) * 0.08;
    p.z = parent.z + (Math.random() - 0.5) * 0.08;
    p.vx = parent.vx * 0.24 + (Math.random() - 0.5) * 0.65;
    p.vy = parent.vy * 0.24 - 0.35 - Math.random() * 0.45;
    p.vz = parent.vz * 0.24 + (Math.random() - 0.5) * 0.65;
    // Warm incandescent charcoal-gold spark cooling naturally into ember amber
    p.r = parent.r * 0.5 + 0.5;
    p.g = parent.g * 0.45 + 0.34;
    p.b = parent.b * 0.35 + 0.12;
    p.twinkleR = 1.0;
    p.twinkleG = 0.72;
    p.twinkleB = 0.32;
    p.baseSize = 0.048 + Math.random() * 0.028;
    p.brightness = 1.15;
    p.twinkleFreq = 26.0;
    p.twinklePhase = Math.random() * Math.PI * 2;
    p.hasTwinkle = true;
    p.trailAccum = 0;
  }

  private detonateShell(shell: FireworkShell): void {
    // Notify Web Audio system with zero-allocation reusable burst event
    if (this.onFireworkBurst) {
      this.burstEvent.position.set(shell.x, shell.y, shell.z);
      this.burstEvent.intensity = shell.intensity;
      this.onFireworkBurst(this.burstEvent);
    }

    const pal = FIREWORK_PALETTES[shell.paletteIndex];

    // Spawn 4 soft illuminated gunpowder smoke billows at burst core
    for (let k = 0; k < 4; k++) {
      const ang = (k / 4) * Math.PI * 2 + Math.random() * 0.8;
      const spread = 0.55 + Math.random() * 0.75;
      this.spawnFireworkSmoke(
        shell.x + Math.cos(ang) * 0.45,
        shell.y + (Math.random() - 0.5) * 0.45,
        shell.z + Math.sin(ang) * 0.45,
        Math.cos(ang) * spread + shell.vx * 0.12,
        0.35 + Math.random() * 0.5,
        Math.sin(ang) * spread + shell.vz * 0.12,
        shell.isFinale ? 1.15 : 0.88,
        shell.isFinale ? 5.2 : 4.1,
        pal.primaryR * 0.6 + 0.4,
        pal.primaryG * 0.6 + 0.36,
        pal.primaryB * 0.6 + 0.28,
        shell.isFinale ? 0.26 : 0.2,
      );
    }

    // Random 3D orientation of the Fibonacci burst sphere (using 2 simple angles, zero allocations)
    const rotY = Math.random() * Math.PI * 2;
    const rotX = (Math.random() - 0.5) * Math.PI;
    const cosY = Math.cos(rotY);
    const sinY = Math.sin(rotY);
    const cosX = Math.cos(rotX);
    const sinX = Math.sin(rotX);

    const finaleBoost = shell.isFinale ? 1.14 : 1.0;

    // Brief radiant core flash orb at burst epicenter
    const flash = this.allocFireworkParticle();
    flash.active = true;
    flash.kind = FireworkParticleKind.Flash;
    flash.age = 0;
    flash.maxAge = 0.24;
    flash.x = shell.x;
    flash.y = shell.y;
    flash.z = shell.z;
    flash.vx = 0;
    flash.vy = 0;
    flash.vz = 0;
    flash.r = pal.flashR;
    flash.g = pal.flashG;
    flash.b = pal.flashB;
    flash.twinkleR = pal.flashR;
    flash.twinkleG = pal.flashG;
    flash.twinkleB = pal.flashB;
    flash.baseSize = shell.isFinale ? 0.98 : 0.78;
    flash.brightness = shell.isFinale ? 2.5 : 2.1;
    flash.twinkleFreq = 0;
    flash.twinklePhase = 0;
    flash.hasTwinkle = false;
    flash.trailAccum = 0;

    // Explode into 42 radial starburst trails (dual-layer chrysanthemum + weeping ember tails)
    for (let i = 0; i < STARS_PER_BURST; i++) {
      const p = this.allocFireworkParticle();

      const fx = FIBONACCI_DIRS[i * 3];
      const fy = FIBONACCI_DIRS[i * 3 + 1];
      const fz = FIBONACCI_DIRS[i * 3 + 2];

      // Apply random burst tilt (Rx then Ry) + organic angular jitter
      const y1 = fy * cosX - fz * sinX;
      const z1 = fy * sinX + fz * cosX;
      const dx = fx * cosY + z1 * sinY + (Math.random() - 0.5) * 0.14;
      const dy = y1 + (Math.random() - 0.5) * 0.14;
      const dz = -fx * sinY + z1 * cosY + (Math.random() - 0.5) * 0.14;
      const invLen = 1 / Math.max(0.001, Math.hypot(dx, dy, dz));

      // Every 4th star forms a slightly tighter inner contrasting ring for rich holiday blossom depth
      const isInnerRing = (i & 3) === 0;
      const speed =
        (isInnerRing
          ? 5.2 + Math.random() * 1.4
          : 8.0 + Math.random() * 2.6) * finaleBoost;

      p.active = true;
      p.kind = FireworkParticleKind.Star;
      p.age = 0;
      p.maxAge = isInnerRing
        ? 1.55 + Math.random() * 0.45
        : 1.85 + Math.random() * 0.65;
      p.x = shell.x;
      p.y = shell.y;
      p.z = shell.z;
      p.vx = dx * invLen * speed + shell.vx * 0.25;
      p.vy = dy * invLen * speed + 0.75;
      p.vz = dz * invLen * speed + shell.vz * 0.25;

      const useSecondary = isInnerRing || i % 3 === 1;
      if (useSecondary) {
        p.r = pal.secondaryR;
        p.g = pal.secondaryG;
        p.b = pal.secondaryB;
      } else {
        p.r = pal.primaryR;
        p.g = pal.primaryG;
        p.b = pal.primaryB;
      }
      p.twinkleR = pal.twinkleR;
      p.twinkleG = pal.twinkleG;
      p.twinkleB = pal.twinkleB;

      p.baseSize =
        (isInnerRing
          ? 0.115 + Math.random() * 0.035
          : 0.135 + Math.random() * 0.05) * finaleBoost;
      p.brightness = isInnerRing ? 2.05 : 2.25;
      p.twinkleFreq = 16.0 + Math.random() * 18.0;
      p.twinklePhase = Math.random() * Math.PI * 2;
      p.hasTwinkle = true;
      p.trailAccum = Math.random() * 0.18;
    }
  }

  private updateFireworks(dt: number, elapsed: number): void {
    // 1) Process queued choreographed salvo timers
    if (this.activeQueueCount > 0) {
      for (let q = 0; q < MAX_QUEUED_LAUNCHES; q++) {
        const entry = this.salvoQueue[q];
        if (!entry.active) continue;

        entry.delay -= dt;
        if (entry.delay <= 0) {
          entry.active = false;
          this.activeQueueCount--;
          this.spawnRocketShell(
            entry.originX,
            entry.originZ,
            entry.paletteIndex,
            entry.isFinale,
          );
        }
      }
    }

    // 2) Advance ascending rocket shells & emit golden ascent tracer sparks
    if (this.activeShellCount > 0) {
      for (let s = 0; s < MAX_CONCURRENT_SHELLS; s++) {
        const shell = this.shells[s];
        if (!shell.active) continue;

        shell.age += dt;
        shell.vy -= SHELL_GRAVITY * dt;
        shell.x += shell.vx * dt;
        shell.y += shell.vy * dt;
        shell.z += shell.vz * dt;

        if (shell.age >= shell.flightTime) {
          shell.active = false;
          this.activeShellCount--;
          this.detonateShell(shell);
          continue;
        }

        // Glowing golden comet head + trailing ascent sparks
        shell.tracerAccum += dt;
        if (shell.tracerAccum >= 0.026) {
          shell.tracerAccum -= 0.026;
          this.spawnAscentTracer(
            shell.x,
            shell.y,
            shell.z,
            shell.vx,
            shell.vy,
            shell.vz,
            true,
          );
          this.spawnAscentTracer(
            shell.x,
            shell.y,
            shell.z,
            shell.vx,
            shell.vy,
            shell.vz,
            false,
          );
        }
      }
    }

    // 3) Integrate active stars/tracers/ember-trails and compact contiguous active instances
    const starDragFactor = Math.exp(-STAR_DRAG * dt);
    const tracerDragFactor = Math.exp(-TRACER_DRAG * dt);
    const emberDragFactor = Math.exp(-EMBER_TRAIL_DRAG * dt);
    const windX =
      this.uniforms.windDirection.value.x *
      this.uniforms.windStrength.value *
      0.75;
    const windZ =
      this.uniforms.windDirection.value.y *
      this.uniforms.windStrength.value *
      0.75;

    let activeCount = 0;

    for (let i = 0; i < FIREWORK_PARTICLE_COUNT; i++) {
      const p = this.fireworkParticles[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.maxAge) {
        p.active = false;
        continue;
      }

      const life = p.age / p.maxAge;
      const oneMinusLife = 1.0 - life;

      if (p.kind === FireworkParticleKind.Star) {
        p.vx = p.vx * starDragFactor + windX * dt;
        p.vz = p.vz * starDragFactor + windZ * dt;
        p.vy = p.vy * starDragFactor - STAR_GRAVITY * dt;
        // Shed delicate weeping gravity-trailed ember sparks during main starburst arc
        if (life > 0.08 && life < 0.72) {
          p.trailAccum += dt;
          if (p.trailAccum >= 0.24) {
            p.trailAccum -= 0.24;
            this.spawnEmberTrailSpark(p);
          }
        }
      } else if (p.kind === FireworkParticleKind.Tracer) {
        p.vx *= tracerDragFactor;
        p.vz *= tracerDragFactor;
        p.vy = p.vy * tracerDragFactor - TRACER_GRAVITY * dt;
      } else if (p.kind === FireworkParticleKind.EmberTrail) {
        p.vx = p.vx * emberDragFactor + windX * 0.8 * dt;
        p.vz = p.vz * emberDragFactor + windZ * 0.8 * dt;
        p.vy = p.vy * emberDragFactor - EMBER_TRAIL_GRAVITY * dt;
      }

      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;

      let radius = p.baseSize;
      let stretch = 1.0;
      let lum = p.brightness;
      let colR = p.r;
      let colG = p.g;
      let colB = p.b;

      if (p.kind === FireworkParticleKind.Flash) {
        // Rapid expanding bloom flash right at detonation
        radius = p.baseSize * (0.45 + life * 1.45);
        lum = p.brightness * oneMinusLife * oneMinusLife;
      } else if (p.kind === FireworkParticleKind.Tracer) {
        radius = p.baseSize * (0.4 + 0.6 * oneMinusLife);
        lum = p.brightness * oneMinusLife * oneMinusLife;
      } else if (p.kind === FireworkParticleKind.EmberTrail) {
        radius = p.baseSize * (0.35 + 0.65 * oneMinusLife);
        const emberFlicker =
          0.75 + 0.25 * Math.sin(elapsed * p.twinkleFreq + p.twinklePhase);
        // Cool gradually from golden spark to deep orange-red ember ash
        colR = p.r;
        colG = p.g * (0.4 + 0.6 * oneMinusLife);
        colB = p.b * (0.2 + 0.8 * oneMinusLife * oneMinusLife);
        lum = p.brightness * oneMinusLife * oneMinusLife * emberFlicker;
      } else {
        // Starburst trail: crisp bright launch -> weeping arcing glow -> glittering secondary twinkle
        const fadeOut = Math.pow(oneMinusLife, 1.38);
        const corePop = life < 0.08 ? 0.65 + (life / 0.08) * 0.55 : 1.0;
        radius = p.baseSize * (0.45 + 0.68 * oneMinusLife);

        let twinkleMult = 1.0;
        let twinkleMix = 0.0;
        if (p.hasTwinkle && life > 0.36) {
          const twinkleWindow = Math.min(1.0, (life - 0.36) / 0.24);
          const wave = Math.sin(elapsed * p.twinkleFreq + p.twinklePhase);
          // Crisp sparkling glitter pulses in the second half of descent
          const spark = wave > 0.35 ? (wave - 0.35) / 0.65 : 0.0;
          const glint = spark * spark;
          twinkleMult = 1.0 - twinkleWindow * 0.38 + glint * twinkleWindow * 1.35;
          twinkleMix = glint * twinkleWindow * 0.82;
        }

        colR = p.r + (p.twinkleR - p.r) * twinkleMix;
        colG = p.g + (p.twinkleG - p.g) * twinkleMix;
        colB = p.b + (p.twinkleB - p.b) * twinkleMix;
        lum = p.brightness * corePop * fadeOut * twinkleMult;
      }

      // Align glowing orb along velocity vector to render crisp 3D starburst comet trails
      const spdSq = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
      if (p.kind !== FireworkParticleKind.Flash && spdSq > 0.16) {
        const spd = Math.sqrt(spdSq);
        const invSpd = 1.0 / spd;
        const dirY = p.vy * invSpd;
        this.tmpDir.set(p.vx * invSpd, dirY, p.vz * invSpd);
        if (dirY < -0.999) {
          this.tmpQuat.copy(FLIP_X_QUAT);
        } else {
          this.tmpQuat.setFromUnitVectors(UP_AXIS, this.tmpDir);
        }
        const maxStretch =
          p.kind === FireworkParticleKind.Tracer
            ? 3.8
            : p.kind === FireworkParticleKind.EmberTrail
              ? 2.2
              : 3.2;
        stretch = 1.0 + Math.min(maxStretch, spd * 0.32);
      } else {
        this.tmpQuat.identity();
      }

      this.tmpPos.set(p.x, p.y, p.z);
      this.tmpScale.set(radius, radius * stretch, radius);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.fireworkMesh.setMatrixAt(activeCount, this.tmpMatrix);

      this.tmpColor.setRGB(colR * lum, colG * lum, colB * lum);
      this.fireworkMesh.setColorAt(activeCount, this.tmpColor);

      activeCount++;
    }

    this.fireworkMesh.count = activeCount;
    this.fireworkMesh.visible = activeCount > 0;
    if (activeCount > 0) {
      this.fireworkMesh.instanceMatrix.clearUpdateRanges();
      this.fireworkMesh.instanceMatrix.addUpdateRange(0, activeCount * 16);
      this.fireworkMesh.instanceMatrix.needsUpdate = true;

      if (this.fireworkMesh.instanceColor) {
        this.fireworkMesh.instanceColor.clearUpdateRanges();
        this.fireworkMesh.instanceColor.addUpdateRange(0, activeCount * 3);
        this.fireworkMesh.instanceColor.needsUpdate = true;
      }
    }

    // 4) Update expanding illuminated gunpowder smoke wisps (zero cost when idle)
    const smokeDrag = Math.exp(-0.95 * dt);
    let activeSmokeCount = 0;
    for (let i = 0; i < FIREWORK_SMOKE_COUNT; i++) {
      const s = this.fireworkSmokes[i];
      if (!s.active) continue;

      s.age += dt;
      if (s.age >= s.maxAge) {
        s.active = false;
        continue;
      }

      const life = s.age / s.maxAge;
      const oneMinusLife = 1.0 - life;
      s.vx = s.vx * smokeDrag + windX * 0.85 * dt;
      s.vz = s.vz * smokeDrag + windZ * 0.85 * dt;
      s.vy = s.vy * smokeDrag + 0.16 * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      s.z += s.vz * dt;
      s.rotY += s.rotSpeed * dt;

      const expandT = 1.0 - Math.pow(oneMinusLife, 2.1);
      const scale = s.startSize + (s.endSize - s.startSize) * expandT;
      const fadeIn = Math.min(1.0, life / 0.12);
      const fadeOut = Math.pow(oneMinusLife, 1.55);
      const alpha = s.baseAlpha * fadeIn * fadeOut;

      // Illuminated by bright burst palette right after detonation, cooling into moonlit slate smoke
      const flashDecay = Math.exp(-life * 4.8);
      const colR = 0.24 + (s.flashR - 0.24) * flashDecay;
      const colG = 0.3 + (s.flashG - 0.3) * flashDecay;
      const colB = 0.42 + (s.flashB - 0.42) * flashDecay;

      this.tmpPos.set(s.x, s.y, s.z);
      this.tmpEuler.set(0, s.rotY, 0, 'YXZ');
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpScale.set(scale, scale * 0.78, scale);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.fireworkSmokeMesh.setMatrixAt(activeSmokeCount, this.tmpMatrix);

      const i4 = activeSmokeCount * 4;
      this.fireworkSmokeColorAlphaArray[i4] = colR;
      this.fireworkSmokeColorAlphaArray[i4 + 1] = colG;
      this.fireworkSmokeColorAlphaArray[i4 + 2] = colB;
      this.fireworkSmokeColorAlphaArray[i4 + 3] = alpha;
      activeSmokeCount++;
    }

    this.fireworkSmokeMesh.count = activeSmokeCount;
    this.fireworkSmokeMesh.visible = activeSmokeCount > 0;
    if (activeSmokeCount > 0) {
      this.fireworkSmokeMesh.instanceMatrix.clearUpdateRanges();
      this.fireworkSmokeMesh.instanceMatrix.addUpdateRange(
        0,
        activeSmokeCount * 16,
      );
      this.fireworkSmokeMesh.instanceMatrix.needsUpdate = true;
      this.fireworkSmokeColorAlphaAttr.clearUpdateRanges();
      this.fireworkSmokeColorAlphaAttr.addUpdateRange(0, activeSmokeCount * 4);
      this.fireworkSmokeColorAlphaAttr.needsUpdate = true;
    }
  }
}
