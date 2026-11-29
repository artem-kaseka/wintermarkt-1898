import * as THREE from 'three/webgpu';

export interface PBRTextureSet {
  albedo: THREE.CanvasTexture;
  normal: THREE.CanvasTexture;
  roughness: THREE.CanvasTexture;
  emissive?: THREE.CanvasTexture;
  height?: THREE.CanvasTexture;
  mask?: THREE.CanvasTexture;
}

export interface ProceduralTextureLibrary {
  cobblestone: PBRTextureSet;
  snow: PBRTextureSet;
  spruceTimber: PBRTextureSet;
  shingleRoof: PBRTextureSet;
  fachwerkWall: PBRTextureSet;
  castIron: PBRTextureSet;
  brushedBrass: PBRTextureSet;
  firBark: PBRTextureSet;
  firNeedles: PBRTextureSet;
  gravelBallast: PBRTextureSet;
  coal: PBRTextureSet;
  fabric: PBRTextureSet;
  frostedWindow: PBRTextureSet;
  chalkboard: PBRTextureSet;
  dispose: () => void;
}

const DEFAULT_ANISOTROPY = 8;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function modInt(a: number, n: number): number {
  const r = a % n;
  return r < 0 ? r + n : r;
}

/** Deterministic integer hash in [0, 1). */
function hash2i(ix: number, iy: number, seed: number): number {
  let h = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967296;
}

function hash3i(ix: number, iy: number, iz: number, seed: number): number {
  let h =
    Math.imul(ix, 374761393) ^
    Math.imul(iy, 668265263) ^
    Math.imul(iz, 2147483647) ^
    Math.imul(seed, 1597334677);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967296;
}

/** Deterministic Mulberry32 PRNG for vector strokes and layout jitter. */
function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seamless tileable 2D value noise over [0, 1)^2 with integer period (px, py). */
function periodicValueNoise(
  u: number,
  v: number,
  periodX: number,
  periodY: number,
  seed: number,
): number {
  const x = u * periodX;
  const y = v * periodY;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);

  const ix0 = modInt(x0, periodX);
  const ix1 = modInt(x0 + 1, periodX);
  const iy0 = modInt(y0, periodY);
  const iy1 = modInt(y0 + 1, periodY);

  const n00 = hash2i(ix0, iy0, seed);
  const n10 = hash2i(ix1, iy0, seed);
  const n01 = hash2i(ix0, iy1, seed);
  const n11 = hash2i(ix1, iy1, seed);

  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

/** Seamless tileable 2D fBM in [0, 1]. */
function periodicFbm(
  u: number,
  v: number,
  basePeriodX: number,
  basePeriodY: number,
  octaves: number,
  seed: number,
  persistence = 0.5,
): number {
  let sum = 0;
  let amp = 1;
  let norm = 0;
  let px = basePeriodX;
  let py = basePeriodY;
  for (let o = 0; o < octaves; o++) {
    sum += amp * periodicValueNoise(u, v, px, py, seed + o * 101);
    norm += amp;
    amp *= persistence;
    px *= 2;
    py *= 2;
  }
  return sum / norm;
}

interface WorleySample {
  f1: number;
  f2: number;
  cellId: number;
  dx: number;
  dy: number;
}

/** Seamless tileable 2D Worley/Voronoi noise writing into a reusable target object (zero per-pixel GC). */
function periodicWorleyInto(
  out: WorleySample,
  u: number,
  v: number,
  periodX: number,
  periodY: number,
  seed: number,
  jitter = 0.88,
): void {
  const x = u * periodX;
  const y = v * periodY;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;

  let f1 = 1e9;
  let f2 = 1e9;
  let bestId = 0;
  let bestDx = 0;
  let bestDy = 0;

  for (let oy = -1; oy <= 1; oy++) {
    const cy = modInt(iy + oy, periodY);
    for (let ox = -1; ox <= 1; ox++) {
      const cx = modInt(ix + ox, periodX);
      const rx = 0.5 + (hash2i(cx, cy, seed) - 0.5) * jitter;
      const ry = 0.5 + (hash2i(cx, cy, seed + 53) - 0.5) * jitter;
      const dx = ox + rx - fx;
      const dy = oy + ry - fy;
      const distSq = dx * dx + dy * dy;
      if (distSq < f1) {
        f2 = f1;
        f1 = distSq;
        bestId = hash2i(cx, cy, seed + 131);
        bestDx = dx;
        bestDy = dy;
      } else if (distSq < f2) {
        f2 = distSq;
      }
    }
  }

  out.f1 = Math.sqrt(f1);
  out.f2 = Math.sqrt(f2);
  out.cellId = bestId;
  out.dx = bestDx;
  out.dy = bestDy;
}

function createCanvas(width: number, height: number): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Failed to acquire 2D canvas context for procedural texture synthesis.');
  }
  return { canvas, ctx };
}

function finalizeTexture(
  canvas: HTMLCanvasElement,
  isColor: boolean,
  wrapping: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = wrapping;
  tex.wrapT = wrapping;
  tex.anisotropy = DEFAULT_ANISOTROPY;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

function createGrayscaleTexture(
  data: Float32Array,
  width: number,
  height: number,
  wrapping: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  const { canvas, ctx } = createCanvas(width, height);
  const img = ctx.createImageData(width, height);
  const out = img.data;
  for (let i = 0; i < data.length; i++) {
    const v = Math.round(clamp01(data[i]) * 255);
    const o = i * 4;
    out[o] = v;
    out[o + 1] = v;
    out[o + 2] = v;
    out[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return finalizeTexture(canvas, false, wrapping);
}

/**
 * Generates a seamless tangent-space normal map from a heightfield using a wrapped 3x3 Sobel filter.
 * Honors Three.js OpenGL normal convention (+X right, +Y up in UV with flipY=true, +Z out).
 */
function createSobelNormalTexture(
  heightfield: Float32Array,
  width: number,
  height: number,
  strength: number,
  wrapping: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  const { canvas, ctx } = createCanvas(width, height);
  const img = ctx.createImageData(width, height);
  const out = img.data;

  const sample = (x: number, y: number): number => {
    const sx = wrapping === THREE.RepeatWrapping ? modInt(x, width) : clamp(x, 0, width - 1);
    const sy = wrapping === THREE.RepeatWrapping ? modInt(y, height) : clamp(y, 0, height - 1);
    return heightfield[sy * width + sx];
  };

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const tl = sample(x - 1, y - 1);
      const tc = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const ml = sample(x - 1, y);
      const mr = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const bc = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dx = tr + 2 * mr + br - (tl + 2 * ml + bl);
      const dyCanvas = bl + 2 * bc + br - (tl + 2 * tc + tr);

      let nx = -dx * strength;
      let ny = dyCanvas * strength;
      let nz = 1.0;
      const invLen = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const idx = (y * width + x) * 4;
      out[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      out[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      out[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      out[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return finalizeTexture(canvas, false, wrapping);
}

/** 1. Wet Dark Granite Cobblestones (512x512) — Seamless European Bogenpflaster arched fan paving. */
function buildCobblestoneTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  // Staggered fan-arch lattice on a 512x512 torus (4 staggered rows, 2 arches per row).
  const fanCenters: ReadonlyArray<{ cx: number; cy: number; id: number }> = [
    { cx: 0, cy: 0, id: 1 },
    { cx: 256, cy: 0, id: 2 },
    { cx: 128, cy: 128, id: 3 },
    { cx: 384, cy: 128, id: 4 },
    { cx: 0, cy: 256, id: 5 },
    { cx: 256, cy: 256, id: 6 },
    { cx: 128, cy: 384, id: 7 },
    { cx: 384, cy: 384, id: 8 },
  ];

  const archRadius = 160;
  const ringCount = 6;
  const dr = archRadius / ringCount;
  const mortarPx = 3.2;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Subtle organic edge warp so hand-dressed granite cobbles aren't mathematically rigid.
      const warpX = (periodicFbm(u, v, 16, 16, 3, 17) - 0.5) * 4.2;
      const warpY = (periodicFbm(u, v, 16, 16, 3, 41) - 0.5) * 4.2;
      const wx = x + warpX;
      const wy = y + warpY;

      // Translation-invariant toroidal selection: pick the fan center immediately below
      // the pixel (minimum positive dyUp) whose outer arch radius covers the pixel.
      let bestDy = 1e9;
      let bestDx = 0;
      let bestR = archRadius;
      let bestFanId = 0;

      for (let i = 0; i < fanCenters.length; i++) {
        const fc = fanCenters[i];
        let dx = wx - fc.cx;
        if (dx > size * 0.5) dx -= size;
        if (dx < -size * 0.5) dx += size;
        let dyUp = fc.cy - wy;
        dyUp = ((dyUp % size) + size) % size;
        const r = Math.hypot(dx, dyUp);
        if (r <= archRadius && dyUp < bestDy) {
          bestDy = dyUp;
          bestDx = dx;
          bestR = r;
          bestFanId = fc.id;
        }
      }

      const theta = Math.atan2(bestDx, Math.max(bestDy, 0.0001));
      const ringFloat = clamp(bestR / dr, 0, ringCount - 0.0001);
      const ringIdx = Math.floor(ringFloat);
      const ringFrac = ringFloat - ringIdx;
      const rMid = (ringIdx + 0.5) * dr;

      // Roughly square ~27px granite setts along each concentric arch ring.
      const stonesInRing = Math.max(3, Math.round((Math.PI * rMid) / 27));
      const stagger = (ringIdx & 1) * 0.5;
      const arcCoord = (theta / Math.PI + 0.5) * stonesInRing + stagger;
      const stoneIdx = Math.floor(arcCoord);
      const stoneFrac = arcCoord - stoneIdx;

      const stoneArcWidth = (Math.PI * rMid) / stonesInRing;
      const distEdgeR = Math.min(ringFrac, 1 - ringFrac) * dr;
      const distEdgeA = Math.min(stoneFrac, 1 - stoneFrac) * stoneArcWidth;

      // Rounded cobble corner distance
      const cornerR = Math.max(0, mortarPx + 4.5 - distEdgeR);
      const cornerA = Math.max(0, mortarPx + 4.5 - distEdgeA);
      const cornerCut = Math.hypot(cornerR, cornerA);
      const edgeDist = Math.min(distEdgeR, distEdgeA);
      const stoneMask =
        smoothstep(mortarPx * 0.55, mortarPx + 2.6, edgeDist) *
        (1 - smoothstep(4.2, 7.6, cornerCut));

      const stoneSeed = hash3i(bestFanId, ringIdx, stoneIdx, 911);
      const stoneHue = hash3i(bestFanId, ringIdx, stoneIdx, 313);
      const stoneWet = hash3i(bestFanId, ringIdx, stoneIdx, 709);

      // Granite mineral grain & micro-chipping
      const graniteFbm = periodicFbm(u, v, 24, 24, 4, 193);
      const quartzSpeck = periodicValueNoise(u, v, 96, 96, 547);
      const moistureMacro = periodicFbm(u, v, 4, 4, 3, 811);
      const wetness = clamp01(0.35 + moistureMacro * 0.45 + (stoneWet - 0.5) * 0.25);

      // Subtle domed sett profile with per-stone tilt & height variation
      const domeR = Math.sin(ringFrac * Math.PI);
      const domeA = Math.sin(stoneFrac * Math.PI);
      const dome = Math.pow(clamp01(domeR * domeA), 0.42);
      const tilt = ((stoneSeed - 0.5) * (stoneFrac - 0.5) + (stoneHue - 0.5) * (ringFrac - 0.5)) * 0.14;
      const stoneCrownH = clamp01(0.56 + dome * 0.34 + tilt + (graniteFbm - 0.5) * 0.16);
      const mortarH = 0.06 + graniteFbm * 0.08;
      const h = lerp(mortarH, stoneCrownH, stoneMask);
      height[pIdx] = h;

      // European dark alpine granite / porphyry tonal palette
      let sr: number;
      let sg: number;
      let sb: number;
      if (stoneHue < 0.35) {
        // Cool dark blue-grey granite
        sr = 52 + stoneSeed * 20;
        sg = 58 + stoneSeed * 22;
        sb = 68 + stoneSeed * 24;
      } else if (stoneHue < 0.72) {
        // Charcoal alpine basalt
        sr = 44 + stoneSeed * 22;
        sg = 47 + stoneSeed * 22;
        sb = 52 + stoneSeed * 23;
      } else {
        // Warm dark reddish-grey porphyry sett
        sr = 64 + stoneSeed * 20;
        sg = 56 + stoneSeed * 18;
        sb = 55 + stoneSeed * 18;
      }

      // Mineral grain + faint mica sparkle + wetness darkening
      const grainMod = 0.8 + graniteFbm * 0.38;
      const mica = smoothstep(0.84, 0.98, quartzSpeck) * 26;
      const wetDark = lerp(1.0, 0.64, wetness);
      const crownAO = 0.76 + dome * 0.28;
      sr = (sr * grainMod + mica) * wetDark * crownAO;
      sg = (sg * grainMod + mica) * wetDark * crownAO;
      sb = (sb * grainMod + mica * 1.08) * wetDark * crownAO;

      // Dark damp sandy mortar between stones
      const mr = (22 + graniteFbm * 14) * lerp(1.0, 0.75, wetness);
      const mg = (24 + graniteFbm * 14) * lerp(1.0, 0.75, wetness);
      const mb = (29 + graniteFbm * 16) * lerp(1.0, 0.78, wetness);

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(lerp(mr, sr, stoneMask), 0, 255));
      albedo[o + 1] = Math.round(clamp(lerp(mg, sg, stoneMask), 0, 255));
      albedo[o + 2] = Math.round(clamp(lerp(mb, sb, stoneMask), 0, 255));
      albedo[o + 3] = 255;

      // Specular roughness: damp cobble crowns 0.24..0.52, wet recessed mortar 0.16..0.30
      const stoneRough = lerp(0.54, 0.22, wetness) + (graniteFbm - 0.5) * 0.12 - dome * 0.05;
      const mortarRough = lerp(0.34, 0.15, wetness);
      roughness[pIdx] = clamp(lerp(mortarRough, stoneRough, stoneMask), 0.12, 0.72);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 3.6),
    roughness: createGrayscaleTexture(roughness, size, size),
    height: createGrayscaleTexture(height, size, size),
  };
}

/** 2. Fresh Fluffy Snow (512x512) — Wind-sculpted sastrugi ripples & granular crystal noise. */
function buildSnowTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Wind-sculpted soft ripples along diagonal wind axis (periodic integer wave counts)
      const warp = periodicFbm(u, v, 4, 4, 3, 211) * 0.35;
      const ripplePhase = (u * 3 + v * 2 + warp) * Math.PI * 2;
      const primaryRipple = Math.sin(ripplePhase) * 0.5 + 0.5;
      const secondaryRipple =
        Math.sin((u * 6 - v * 2 + warp * 1.4) * Math.PI * 2) * 0.5 + 0.5;

      const softDrifts = periodicFbm(u, v, 5, 5, 4, 223);
      const granular = periodicFbm(u, v, 32, 32, 3, 251);
      const microCrystal = periodicValueNoise(u, v, 128, 128, 277);

      const h = clamp01(
        primaryRipple * 0.34 +
          secondaryRipple * 0.12 +
          softDrifts * 0.34 +
          granular * 0.14 +
          microCrystal * 0.06,
      );
      height[pIdx] = h;

      // Subtle cool-blue trough shading, crisp pure white drift crests
      const troughAO = smoothstep(0.18, 0.85, h);
      const r = lerp(218, 248, troughAO) + (microCrystal - 0.5) * 6;
      const g = lerp(229, 251, troughAO) + (microCrystal - 0.5) * 5;
      const b = lerp(244, 255, troughAO) + (microCrystal - 0.5) * 4;

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r, 0, 255));
      albedo[o + 1] = Math.round(clamp(g, 0, 255));
      albedo[o + 2] = Math.round(clamp(b, 0, 255));
      albedo[o + 3] = 255;

      // Powder roughness with crisp crystalline micro-glint drops
      const glintDrop = smoothstep(0.86, 0.99, microCrystal) * 0.36;
      roughness[pIdx] = clamp(0.68 + (granular - 0.5) * 0.22 - glintDrop, 0.26, 0.92);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 1.9),
    roughness: createGrayscaleTexture(roughness, size, size),
    height: createGrayscaleTexture(height, size, size),
  };
}

/** 3. Aged Rough-Hewn Spruce Timber (512x512) — Chalet planks, knots, grain & crevice frost. */
function buildSpruceTimberTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const plankCount = 6;
  const knots: ReadonlyArray<{ u: number; v: number; ru: number; rv: number }> = [
    { u: 0.22, v: 0.09, ru: 0.055, rv: 0.022 },
    { u: 0.74, v: 0.26, ru: 0.048, rv: 0.02 },
    { u: 0.41, v: 0.58, ru: 0.06, rv: 0.024 },
    { u: 0.85, v: 0.75, ru: 0.044, rv: 0.019 },
    { u: 0.16, v: 0.91, ru: 0.05, rv: 0.021 },
  ];

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const plankFloat = v * plankCount;
    const plankIdx = Math.floor(plankFloat);
    const plankV = plankFloat - plankIdx;
    const plankRand = hash2i(plankIdx, 19, 307);
    const buttU = hash2i(plankIdx, 73, 311);

    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Horizontal plank bevel seam & staggered vertical butt joint
      const horizEdge = Math.min(plankV, 1 - plankV);
      const plankGap = smoothstep(0.018, 0.075, horizEdge);
      let buttDist = Math.abs(u - buttU);
      buttDist = Math.min(buttDist, 1 - buttDist);
      const buttGap = smoothstep(0.003, 0.011, buttDist);
      const seamMask = plankGap * buttGap;

      // Deflect wood fibers organically around knots
      let knotDark = 0;
      let knotDeflect = 0;
      for (let k = 0; k < knots.length; k++) {
        const kn = knots[k];
        let du = u - kn.u;
        if (du > 0.5) du -= 1;
        if (du < -0.5) du += 1;
        let dv = v - kn.v;
        if (dv > 0.5) dv -= 1;
        if (dv < -0.5) dv += 1;
        const nr = Math.hypot(du / kn.ru, dv / kn.rv);
        if (nr < 2.2) {
          knotDeflect += Math.exp(-nr * nr * 1.4) * (dv >= 0 ? 1 : -1) * 0.08;
        }
        if (nr < 1.05) {
          knotDark = Math.max(knotDark, 1 - smoothstep(0.2, 1.0, nr));
        }
      }

      // Anisotropic stretched spruce fibers & cathedral growth rings
      const grainWarp = periodicFbm(u + plankRand * 0.37, v, 4, 16, 3, 331);
      const ringCoord =
        (v + knotDeflect) * 28 + grainWarp * 3.8 + plankRand * 7.0;
      const rings = Math.sin(ringCoord * Math.PI * 2) * 0.5 + 0.5;
      const fineFiber = periodicFbm(u, v, 6, 64, 3, 353);
      const weatherPatch = periodicFbm(u, v, 8, 8, 3, 379);

      // Snow frost settled into horizontal plank crevices & upper plank ledges
      const frostNoise = periodicFbm(u, v, 14, 14, 3, 401);
      const creviceFrost =
        smoothstep(0.07, 0.012, horizEdge) *
        smoothstep(0.32, 0.72, frostNoise + (plankV < 0.14 ? 0.2 : 0.0));

      const woodH =
        0.58 +
        rings * 0.16 +
        (fineFiber - 0.5) * 0.18 -
        knotDark * 0.12 +
        (plankRand - 0.5) * 0.08;
      const h = clamp01(lerp(0.12 + creviceFrost * 0.25, woodH, seamMask));
      height[pIdx] = h;

      // Aged warm-brown weathered alpine chalet spruce palette
      const plankShade = 0.84 + plankRand * 0.32;
      let r = lerp(74, 118, rings * 0.65 + fineFiber * 0.35) * plankShade;
      let g = lerp(50, 82, rings * 0.65 + fineFiber * 0.35) * plankShade;
      let b = lerp(33, 56, rings * 0.65 + fineFiber * 0.35) * plankShade;

      // Subtle weathered grey patina & darker knots
      const patina = smoothstep(0.55, 0.9, weatherPatch) * 0.22;
      r = lerp(r, 98, patina) * (1 - knotDark * 0.52);
      g = lerp(g, 92, patina) * (1 - knotDark * 0.56);
      b = lerp(b, 88, patina) * (1 - knotDark * 0.58);

      // Recessed dark crevice shadow, then rime frost
      const creviceAO = lerp(0.34, 1.0, seamMask);
      r = lerp(r * creviceAO, 232, creviceFrost * 0.88);
      g = lerp(g * creviceAO, 240, creviceFrost * 0.9);
      b = lerp(b * creviceAO, 250, creviceFrost * 0.94);

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r, 0, 255));
      albedo[o + 1] = Math.round(clamp(g, 0, 255));
      albedo[o + 2] = Math.round(clamp(b, 0, 255));
      albedo[o + 3] = 255;

      const woodRough = 0.78 - rings * 0.1 + (fineFiber - 0.5) * 0.14 + patina * 0.08;
      roughness[pIdx] = clamp(lerp(woodRough, 0.58, creviceFrost), 0.48, 0.95);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 3.0),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 4. Snow-Laden Roof Shingles (512x512) — Overlapping Alpine wood shingles with frost edges. */
function buildShingleRoofTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const rows = 8;
  const cols = 10;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const rowFloat = v * rows;
    const rowIdx = Math.floor(rowFloat);
    const rowV = rowFloat - rowIdx; // 0 = top tucked under upper row, 1 = bottom drip lip
    const rowStagger = (rowIdx & 1) * 0.5;

    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      const colFloat = u * cols + rowStagger;
      const colIdx = modInt(Math.floor(colFloat), cols);
      const colU = colFloat - Math.floor(colFloat);

      const shingleRand = hash2i(colIdx, rowIdx, 439);
      const shingleTone = hash2i(colIdx, rowIdx, 461);

      // Slight organic variation in bottom lip length
      const lipOffset = (shingleRand - 0.5) * 0.09;
      const localV = clamp01(rowV + lipOffset);

      // Crisp side gap between shingles and deep shadow overlap under bottom lip
      const sideEdge = Math.min(colU, 1 - colU);
      const sideGap = smoothstep(0.025, 0.08, sideEdge);
      const bottomStep = smoothstep(0.99, 0.92, rowV);
      const topShadow = smoothstep(0.0, 0.22, rowV);

      // Vertical split cedar/spruce grain
      const splitGrain = periodicFbm(u + shingleRand * 0.2, v, 48, 8, 3, 479);
      const frostBreakup = periodicFbm(u, v, 10, 10, 3, 491);

      // Packed snow & rime frost clinging to the exposed shingle lips and tucked upper ledges
      const lipSnow =
        smoothstep(0.68, 0.94, localV) *
        smoothstep(0.28, 0.65, frostBreakup + (shingleRand - 0.5) * 0.25);
      const tuckFrost =
        smoothstep(0.24, 0.04, rowV) * smoothstep(0.36, 0.72, frostBreakup);
      const snowMask = clamp01(Math.max(lipSnow * 0.92, tuckFrost * 0.78));

      // Shingle slopes outward toward the bottom lip (higher height near rowV = 0.92)
      const slopeH = 0.28 + rowV * 0.56 + (splitGrain - 0.5) * 0.14;
      const h = clamp01(slopeH * lerp(0.45, 1.0, sideGap) * lerp(0.55, 1.0, bottomStep) + snowMask * 0.12);
      height[pIdx] = h;

      // Dark weathered Alpine larch/spruce shingle color
      const shade = (0.76 + shingleTone * 0.38) * lerp(0.56, 1.0, topShadow) * lerp(0.52, 1.0, sideGap);
      let r = lerp(56, 86, splitGrain) * shade;
      let g = lerp(44, 66, splitGrain) * shade;
      let b = lerp(38, 56, splitGrain) * shade;

      // Blend snow/frost edging
      r = lerp(r, 234 + frostBreakup * 16, snowMask);
      g = lerp(g, 241 + frostBreakup * 12, snowMask);
      b = lerp(b, 250 + frostBreakup * 5, snowMask);

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r, 0, 255));
      albedo[o + 1] = Math.round(clamp(g, 0, 255));
      albedo[o + 2] = Math.round(clamp(b, 0, 255));
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(lerp(0.82 - splitGrain * 0.12, 0.62, snowMask), 0.45, 0.94);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 3.4),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 5. Half-Timbered Fachwerk Plaster & Dark Oak Framing (512x512). */
function buildFachwerkTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const beamHalfW = 0.056;
  const diagHalfW = 0.036;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Horizontal beams at top/bottom edge (v=0/1) and middle transom (v=0.5)
      const distH0 = Math.min(v, 1 - v);
      const distH1 = Math.abs(v - 0.5);
      const horizBeamDist = Math.min(distH0, distH1);

      // Vertical posts at u=0/1 and u=0.5
      const distV0 = Math.min(u, 1 - u);
      const distV1 = Math.abs(u - 0.5);
      const vertBeamDist = Math.min(distV0, distV1);

      // Classic German diagonal braces (Streben) in each 0.5x0.5 bay
      const bayU = (u * 2) % 1;
      const bayV = (v * 2) % 1;
      const bayCol = Math.floor(u * 2);
      const bayRow = Math.floor(v * 2);
      const diagCoord =
        (bayCol + bayRow) % 2 === 0
          ? Math.abs(bayU - bayV) / Math.SQRT2
          : Math.abs(bayU + bayV - 1) / Math.SQRT2;
      const diagBeamDist = diagCoord * 0.5;

      const beamFactorH = 1 - smoothstep(beamHalfW - 0.008, beamHalfW + 0.004, horizBeamDist);
      const beamFactorV = 1 - smoothstep(beamHalfW - 0.008, beamHalfW + 0.004, vertBeamDist);
      const beamFactorD = 1 - smoothstep(diagHalfW - 0.007, diagHalfW + 0.004, diagBeamDist);
      const timberMask = Math.max(beamFactorH, beamFactorV, beamFactorD);

      // Subtle bevel near timber-plaster junction & plaster occlusion shadow
      const minBeamDist = Math.min(
        horizBeamDist - beamHalfW,
        vertBeamDist - beamHalfW,
        diagBeamDist - diagHalfW,
      );
      const plasterEdgeAO = smoothstep(0.0, 0.045, Math.max(0, minBeamDist));

      // Hand-troweled lime plaster stucco texture
      const stuccoMacro = periodicFbm(u, v, 6, 6, 4, 521);
      const stuccoFine = periodicFbm(u, v, 32, 32, 3, 541);
      const crackNoise = Math.abs(periodicFbm(u, v, 10, 10, 3, 563) - 0.5);
      const hairlineCrack = 1 - smoothstep(0.005, 0.018, crackNoise);

      // Dark hand-hewn oak timber grain aligned along beam axis
      const grainAlongH = periodicFbm(u, v, 6, 48, 3, 577);
      const grainAlongV = periodicFbm(u, v, 48, 6, 3, 593);
      const oakGrain = beamFactorH >= beamFactorV ? grainAlongH : grainAlongV;

      const plasterH = 0.34 + stuccoMacro * 0.14 + (stuccoFine - 0.5) * 0.08 - hairlineCrack * 0.06;
      const timberH = 0.78 + (oakGrain - 0.5) * 0.16;
      height[pIdx] = clamp01(lerp(plasterH, timberH, timberMask));

      // Warm aged cream-ochre Bavarian lime plaster
      const dampShade = lerp(0.84, 1.0, plasterEdgeAO) * (1 - hairlineCrack * 0.18);
      const pr = lerp(196, 224, stuccoMacro * 0.7 + stuccoFine * 0.3) * dampShade;
      const pg = lerp(180, 209, stuccoMacro * 0.7 + stuccoFine * 0.3) * dampShade;
      const pb = lerp(156, 184, stuccoMacro * 0.7 + stuccoFine * 0.3) * dampShade;

      // Aged smoked dark oak beams
      const tr = lerp(42, 68, oakGrain);
      const tg = lerp(30, 49, oakGrain);
      const tb = lerp(22, 36, oakGrain);

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(lerp(pr, tr, timberMask), 0, 255));
      albedo[o + 1] = Math.round(clamp(lerp(pg, tg, timberMask), 0, 255));
      albedo[o + 2] = Math.round(clamp(lerp(pb, tb, timberMask), 0, 255));
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(lerp(0.88 - stuccoFine * 0.08, 0.7 - oakGrain * 0.1, timberMask), 0.55, 0.96);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 3.2),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 6. Blackened Riveted Cast Iron (512x512) — Locomotive boiler plates & domed iron rivets. */
function buildCastIronTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const rivetCols = 8;
  const rivetRows = 8;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Boiler steel plate seams at u = 0 / 0.5 and v = 0 / 0.5
      const seamU = Math.min(Math.min(u, 1 - u), Math.abs(u - 0.5));
      const seamV = Math.min(Math.min(v, 1 - v), Math.abs(v - 0.5));
      const seamGroove =
        (1 - smoothstep(0.004, 0.013, seamU)) + (1 - smoothstep(0.004, 0.013, seamV));
      const seamMask = clamp01(seamGroove);

      // Rows of hemispherical domed rivets running alongside every plate seam
      let rivetDome = 0;
      const rivetRadius = 0.014;
      const rivetOffset = 0.032;

      // Horizontal rivet rows along v = 0+off, 0.5-off, 0.5+off, 1-off
      const hRows = [rivetOffset, 0.5 - rivetOffset, 0.5 + rivetOffset, 1 - rivetOffset];
      const cellU = ((u * rivetCols) % 1) - 0.5;
      const duH = cellU / rivetCols;
      for (let i = 0; i < hRows.length; i++) {
        const dv = v - hRows[i];
        const d = Math.hypot(duH, dv);
        if (d < rivetRadius) {
          rivetDome = Math.max(rivetDome, Math.sqrt(Math.max(0, 1 - (d / rivetRadius) ** 2)));
        }
      }

      // Vertical rivet columns along u = 0+off, 0.5-off, 0.5+off, 1-off
      const vCols = [rivetOffset, 0.5 - rivetOffset, 0.5 + rivetOffset, 1 - rivetOffset];
      const cellV = ((v * rivetRows) % 1) - 0.5;
      const dvV = cellV / rivetRows;
      for (let i = 0; i < vCols.length; i++) {
        const du = u - vCols[i];
        const d = Math.hypot(du, dvV);
        if (d < rivetRadius) {
          rivetDome = Math.max(rivetDome, Math.sqrt(Math.max(0, 1 - (d / rivetRadius) ** 2)));
        }
      }

      // Sand-cast iron micro-pitting & oil-wiped metallic patina
      const castGrain = periodicFbm(u, v, 32, 32, 4, 613);
      const oilSheen = periodicFbm(u, v, 6, 6, 3, 641);

      const h = clamp01(0.46 + (castGrain - 0.5) * 0.1 - seamMask * 0.34 + rivetDome * 0.48);
      height[pIdx] = h;

      // Oiled blackened locomotive boiler iron (subtle blue-charcoal + warm soot in seams)
      const plateShade = 0.85 + oilSheen * 0.3;
      let r = (34 + castGrain * 14) * plateShade;
      let g = (37 + castGrain * 15) * plateShade;
      let b = (43 + castGrain * 17) * plateShade;

      // Burnished rivet highlights & darkened greasy plate seams
      r = lerp(r, 64, rivetDome * 0.55) * (1 - seamMask * 0.55);
      g = lerp(g, 68, rivetDome * 0.55) * (1 - seamMask * 0.55);
      b = lerp(b, 75, rivetDome * 0.55) * (1 - seamMask * 0.52);

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r, 0, 255));
      albedo[o + 1] = Math.round(clamp(g, 0, 255));
      albedo[o + 2] = Math.round(clamp(b, 0, 255));
      albedo[o + 3] = 255;

      const baseRough = 0.42 + (castGrain - 0.5) * 0.14 - oilSheen * 0.12;
      roughness[pIdx] = clamp(
        baseRough - rivetDome * 0.14 + seamMask * 0.28,
        0.22,
        0.78,
      );
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 3.2),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 7. Brushed Brass (512x512) — Directional brushed 1898 Victorian locomotive brass fittings. */
function buildBrushedBrassTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // High-frequency horizontal brushed metal streaks + subtle polish variation
      const brushFine = periodicFbm(u, v, 4, 128, 3, 661);
      const brushMid = periodicFbm(u, v, 2, 48, 3, 683);
      const patina = periodicFbm(u, v, 6, 6, 3, 701);

      const h = clamp01(0.5 + (brushFine - 0.5) * 0.34 + (brushMid - 0.5) * 0.24);
      height[pIdx] = h;

      // Warm golden-antique 1898 brass tones
      const streak = 0.88 + brushFine * 0.18 + (brushMid - 0.5) * 0.12;
      const tarnish = smoothstep(0.64, 0.94, patina) * 0.22;
      const r = lerp(214 * streak, 146, tarnish);
      const g = lerp(170 * streak, 110, tarnish);
      const b = lerp(74 * streak, 48, tarnish);

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r, 0, 255));
      albedo[o + 1] = Math.round(clamp(g, 0, 255));
      albedo[o + 2] = Math.round(clamp(b, 0, 255));
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(0.24 + (1 - brushFine) * 0.12 + tarnish * 0.28, 0.16, 0.54);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 1.35),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 8. Nordmann Fir Bark (512x512) — Deeply fissured alpine fir bark with scaly plates. */
function buildFirBarkTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const cell: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Elongated vertical bark ridges & scaly plates
      const warpU = (periodicFbm(u, v, 8, 4, 3, 733) - 0.5) * 0.08;
      periodicWorleyInto(cell, u + warpU, v, 14, 5, 751, 0.85);
      const fissure = smoothstep(0.03, 0.22, cell.f2 - cell.f1);
      const ridgeNoise = periodicFbm(u, v, 24, 8, 4, 769);
      const frost = smoothstep(0.66, 0.88, periodicFbm(u, v, 12, 12, 3, 787)) * (1 - fissure * 0.6);

      const h = clamp01(0.14 + fissure * 0.62 + (ridgeNoise - 0.5) * 0.26);
      height[pIdx] = h;

      // Deep reddish-umber & smoked conifer bark plates
      const plateShade = 0.72 + cell.cellId * 0.36;
      let r = lerp(34, 76, fissure * 0.7 + ridgeNoise * 0.3) * plateShade;
      let g = lerp(25, 56, fissure * 0.7 + ridgeNoise * 0.3) * plateShade;
      let b = lerp(20, 44, fissure * 0.7 + ridgeNoise * 0.3) * plateShade;

      // Hint of wintry frost rime in deep vertical furrows
      r = lerp(r, 206, frost * 0.45);
      g = lerp(g, 218, frost * 0.48);
      b = lerp(b, 232, frost * 0.52);

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r, 0, 255));
      albedo[o + 1] = Math.round(clamp(g, 0, 255));
      albedo[o + 2] = Math.round(clamp(b, 0, 255));
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(0.88 - ridgeNoise * 0.1 - frost * 0.14, 0.66, 0.96);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 3.8),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 9. Nordmann Fir Layered Needles (512x512) — Seamless dense overlapping evergreen needle sprays. */
function buildFirNeedlesTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const { canvas: heightCanvas, ctx: heightCtx } = createCanvas(size, size);
  const { canvas: roughCanvas, ctx: roughCtx } = createCanvas(size, size);

  // Rich shadowy evergreen interior backdrop
  albedoCtx.fillStyle = '#0d2217';
  albedoCtx.fillRect(0, 0, size, size);
  heightCtx.fillStyle = '#1c1c1c';
  heightCtx.fillRect(0, 0, size, size);
  roughCtx.fillStyle = '#c4c4c4';
  roughCtx.fillRect(0, 0, size, size);

  const rng = createRng(189801);

  const drawWrapped = (fn: (ox: number, oy: number) => void): void => {
    for (let oy = -size; oy <= size; oy += size) {
      for (let ox = -size; ox <= size; ox += size) {
        fn(ox, oy);
      }
    }
  };

  // Paint 4 depth layers of lush Nordmann fir sprays with toroidal wrapping
  for (let layer = 0; layer < 4; layer++) {
    const sprayCount = 46 + layer * 14;
    const layerHeightBase = 70 + layer * 46;
    const layerRoughBase = 178 - layer * 18;

    for (let s = 0; s < sprayCount; s++) {
      const cx = rng() * size;
      const cy = rng() * size;
      const angle = (rng() - 0.5) * Math.PI * 2;
      const stemLen = 36 + rng() * 44;
      const needleCount = 16 + Math.floor(rng() * 14);
      const isFrosted = layer === 3 && rng() > 0.62;

      const baseR = 16 + layer * 6 + Math.floor(rng() * 12);
      const baseG = 42 + layer * 14 + Math.floor(rng() * 22);
      const baseB = 26 + layer * 9 + Math.floor(rng() * 16);

      drawWrapped((ox, oy) => {
        const sx = cx + ox;
        const sy = cy + oy;
        if (sx < -96 || sx > size + 96 || sy < -96 || sy > size + 96) {
          return;
        }

        // Woody central twig
        const ex = sx + Math.cos(angle) * stemLen;
        const ey = sy + Math.sin(angle) * stemLen;

        albedoCtx.strokeStyle = `rgb(${44 + layer * 6},${31 + layer * 4},${22 + layer * 3})`;
        albedoCtx.lineWidth = 2.4;
        albedoCtx.lineCap = 'round';
        albedoCtx.beginPath();
        albedoCtx.moveTo(sx, sy);
        albedoCtx.lineTo(ex, ey);
        albedoCtx.stroke();

        // Radiating pairs of glossy Nordmann fir needles
        for (let n = 0; n < needleCount; n++) {
          const t = n / Math.max(1, needleCount - 1);
          const px = lerp(sx, ex, t);
          const py = lerp(sy, ey, t);
          const nLen = (15 + (1 - Math.abs(t - 0.45)) * 14) * (0.8 + rng() * 0.35);

          for (const side of [-1, 1] as const) {
            const spread = angle + side * (0.48 + (1 - t) * 0.42 + (rng() - 0.5) * 0.14);
            const tipX = px + Math.cos(spread) * nLen;
            const tipY = py + Math.sin(spread) * nLen;

            const tipBoost = 1 + t * 0.28;
            const nr = clamp(Math.round(baseR * tipBoost), 0, 255);
            const ng = clamp(Math.round(baseG * tipBoost), 0, 255);
            const nb = clamp(Math.round(baseB * tipBoost), 0, 255);

            if (isFrosted && t > 0.55) {
              const grad = albedoCtx.createLinearGradient(px, py, tipX, tipY);
              grad.addColorStop(0, `rgb(${nr},${ng},${nb})`);
              grad.addColorStop(0.6, `rgb(${nr + 18},${ng + 24},${nb + 22})`);
              grad.addColorStop(1, 'rgb(228,238,248)');
              albedoCtx.strokeStyle = grad;
            } else {
              albedoCtx.strokeStyle = `rgb(${nr},${ng},${nb})`;
            }
            albedoCtx.lineWidth = 2.6 - t * 0.6;
            albedoCtx.beginPath();
            albedoCtx.moveTo(px, py);
            albedoCtx.lineTo(tipX, tipY);
            albedoCtx.stroke();

            const hVal = clamp(Math.round(layerHeightBase + t * 38), 0, 255);
            heightCtx.strokeStyle = `rgb(${hVal},${hVal},${hVal})`;
            heightCtx.lineWidth = 2.6;
            heightCtx.beginPath();
            heightCtx.moveTo(px, py);
            heightCtx.lineTo(tipX, tipY);
            heightCtx.stroke();

            const rVal = clamp(Math.round(layerRoughBase - t * 18), 96, 224);
            roughCtx.strokeStyle = `rgb(${rVal},${rVal},${rVal})`;
            roughCtx.lineWidth = 2.6;
            roughCtx.beginPath();
            roughCtx.moveTo(px, py);
            roughCtx.lineTo(tipX, tipY);
            roughCtx.stroke();
          }
        }
      });
    }
  }

  // Extract heightfield from heightCanvas for Sobel normal map
  const hData = heightCtx.getImageData(0, 0, size, size).data;
  const heightfield = new Float32Array(size * size);
  for (let i = 0; i < heightfield.length; i++) {
    heightfield[i] = hData[i * 4] / 255;
  }

  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(heightfield, size, size, 2.8),
    roughness: finalizeTexture(roughCanvas, false),
  };
}

/** 10. Gravel Ballast (512x512) — Crushed angular railway track ballast stones. */
function buildGravelBallastTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const large: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };
  const small: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Two scales of crushed angular Voronoi basalt & granite stones
      periodicWorleyInto(large, u, v, 18, 18, 821, 0.92);
      periodicWorleyInto(small, u, v, 38, 38, 853, 0.92);
      const dust = periodicFbm(u, v, 20, 20, 3, 877);

      const edgeLarge = smoothstep(0.02, 0.16, large.f2 - large.f1);
      const edgeSmall = smoothstep(0.02, 0.16, small.f2 - small.f1);

      const useLarge = large.f1 < small.f1 * 0.92 ? 1 : 0;
      const rockId = useLarge ? large.cellId : small.cellId;
      const facetH = useLarge
        ? clamp01((1 - large.f1 * 1.1) * edgeLarge)
        : clamp01((1 - small.f1 * 1.1) * edgeSmall);

      const h = clamp01(0.18 + facetH * 0.68 + (dust - 0.5) * 0.16);
      height[pIdx] = h;

      // Crushed basalt grey, railway iron-oxide brown, and light granite specks
      let r: number;
      let g: number;
      let b: number;
      if (rockId < 0.45) {
        r = 66 + rockId * 38;
        g = 64 + rockId * 36;
        b = 64 + rockId * 36;
      } else if (rockId < 0.78) {
        r = 82 + (rockId - 0.45) * 44;
        g = 74 + (rockId - 0.45) * 34;
        b = 68 + (rockId - 0.45) * 28;
      } else {
        r = 104 + (rockId - 0.78) * 60;
        g = 102 + (rockId - 0.78) * 58;
        b = 100 + (rockId - 0.78) * 58;
      }

      const shade = 0.54 + facetH * 0.56;
      const soot = 0.84 + dust * 0.28;
      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r * shade * soot, 0, 255));
      albedo[o + 1] = Math.round(clamp(g * shade * soot, 0, 255));
      albedo[o + 2] = Math.round(clamp(b * shade * soot, 0, 255));
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(0.88 - facetH * 0.12 + (dust - 0.5) * 0.08, 0.72, 0.96);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 4.0),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 11. Glistening Coal (256x256) — Faceted anthracite locomotive tender coal lumps. */
function buildCoalTextures(): PBRTextureSet {
  const size = 256;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const lump: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };
  const fracture: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      periodicWorleyInto(lump, u, v, 8, 8, 907, 0.92);
      periodicWorleyInto(fracture, u, v, 20, 20, 929, 0.9);
      const micro = periodicFbm(u, v, 16, 16, 3, 947);

      const lumpEdge = smoothstep(0.02, 0.16, lump.f2 - lump.f1);
      const planeSlope = clamp01(0.5 + lump.dx * 0.4 + lump.dy * 0.35);
      const h = clamp01(
        0.1 + lumpEdge * (0.48 + (1 - lump.f1) * 0.32) + (1 - fracture.f1) * 0.12 + (micro - 0.5) * 0.08,
      );
      height[pIdx] = h;

      // Jet anthracite black with faint graphite-indigo sheen on cleaved planes
      const glossFacet = smoothstep(0.45, 0.85, planeSlope) * lumpEdge;
      const r = 12 + glossFacet * 16 + micro * 8;
      const g = 13 + glossFacet * 18 + micro * 8;
      const b = 17 + glossFacet * 23 + micro * 10;

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(r, 0, 255));
      albedo[o + 1] = Math.round(clamp(g, 0, 255));
      albedo[o + 2] = Math.round(clamp(b, 0, 255));
      albedo[o + 3] = 255;

      // Glossy conchoidal fracture faces vs dusty matte coal crevices
      roughness[pIdx] = clamp(lerp(0.84, 0.2 + (1 - glossFacet) * 0.16, lumpEdge), 0.14, 0.9);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 4.2),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 12. Velvet / Festive Fabric (512x512) — Fine twill weave & subtle damask brocade motif. */
function buildFabricTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Fine woven warp/weft & diagonal velvet twill
      const warp = Math.sin(u * 128 * Math.PI * 2) * 0.5 + 0.5;
      const weft = Math.sin(v * 128 * Math.PI * 2) * 0.5 + 0.5;
      const twill = Math.sin((u * 64 + v * 64) * Math.PI * 2) * 0.5 + 0.5;
      const weave = warp * 0.35 + weft * 0.35 + twill * 0.3;

      // Subtle repeating Victorian diamond damask medallion
      const du = ((u * 4) % 1) - 0.5;
      const dv = ((v * 4) % 1) - 0.5;
      const diamond = Math.abs(du) + Math.abs(dv);
      const damask =
        smoothstep(0.42, 0.38, diamond) * smoothstep(0.24, 0.29, diamond) +
        smoothstep(0.14, 0.08, Math.hypot(du, dv)) * 0.65;

      // Soft gentle fabric drapery folds
      const fold = periodicFbm(u, v, 3, 2, 3, 971);
      const nap = periodicFbm(u, v, 24, 24, 2, 991);

      const h = clamp01(0.45 + weave * 0.18 + damask * 0.16 + (fold - 0.5) * 0.22);
      height[pIdx] = h;

      // Neutral light-ivory tintable base so TSL crimson/gold/gift colors stay rich & accurate
      const shade = 212 + weave * 18 + damask * 16 + (fold - 0.5) * 20 + (nap - 0.5) * 10;
      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(shade, 165, 255));
      albedo[o + 1] = Math.round(clamp(shade * 0.99, 160, 255));
      albedo[o + 2] = Math.round(clamp(shade * 0.97, 155, 255));
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(0.86 - damask * 0.14 - weave * 0.05 + (nap - 0.5) * 0.08, 0.62, 0.95);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 1.8),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/**
 * 13. Frosted Leaded Window Pane (512x512) — Diamond mullions, casement frame & crystalline ice frost.
 * Includes linear mask texture: R = glass pane transmittance, G = crystalline frost, B = mullions/frame.
 */
function buildFrostedWindowTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const { canvas: emissiveCanvas, ctx: emissiveCtx } = createCanvas(size, size);
  const { canvas: maskCanvas, ctx: maskCtx } = createCanvas(size, size);

  const albedoImg = albedoCtx.createImageData(size, size);
  const emissiveImg = emissiveCtx.createImageData(size, size);
  const maskImg = maskCtx.createImageData(size, size);

  const albedo = albedoImg.data;
  const emissive = emissiveImg.data;
  const mask = maskImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  const borderW = 0.068;
  const crossBarW = 0.022;
  const diamondLeadW = 0.014;
  const diamondFreq = 4;
  const frostWorley: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      // Outer oak casement frame
      const edgeU = Math.min(u, 1 - u);
      const edgeV = Math.min(v, 1 - v);
      const frameEdge = Math.min(edgeU, edgeV);
      const outerFrame = 1 - smoothstep(borderW - 0.008, borderW + 0.004, frameEdge);

      // Central structural timber cross mullions
      const centerBarU = 1 - smoothstep(crossBarW - 0.004, crossBarW + 0.003, Math.abs(u - 0.5));
      const centerBarV = 1 - smoothstep(crossBarW - 0.004, crossBarW + 0.003, Math.abs(v - 0.5));

      // Diagonal Victorian leaded glass diamond cames
      const d1 = Math.abs((((u + v) * diamondFreq) % 1) - 0.5);
      const d2 = Math.abs((((u - v + 4) * diamondFreq) % 1) - 0.5);
      const diamondDist = Math.min(0.5 - d1, 0.5 - d2) / diamondFreq;
      const leadCame = 1 - smoothstep(diamondLeadW * 0.45, diamondLeadW, diamondDist);

      const mullionMask = clamp01(Math.max(outerFrame, centerBarU, centerBarV, leadCame));
      const paneMask = clamp01(1 - mullionMask);

      // Dendritic crystalline frost creeping inward from frame & along diamond mullions
      periodicWorleyInto(frostWorley, u, v, 24, 24, 1013, 0.9);
      const frostFbm = periodicFbm(u, v, 12, 12, 4, 1031);
      const fernCrystal = clamp01(1 - (frostWorley.f2 - frostWorley.f1) * 2.2) * 0.55 + frostFbm * 0.45;

      const edgeProximity = 1 - smoothstep(borderW, borderW + 0.22, frameEdge);
      const mullionProximity =
        (1 - smoothstep(crossBarW, crossBarW + 0.085, Math.min(Math.abs(u - 0.5), Math.abs(v - 0.5)))) * 0.72 +
        (1 - smoothstep(diamondLeadW, diamondLeadW + 0.045, diamondDist)) * 0.55;

      const frostRaw = clamp01(edgeProximity * 1.15 + mullionProximity * 0.75 + (fernCrystal - 0.48) * 0.85);
      const frostMask = clamp01(smoothstep(0.28, 0.76, frostRaw) * paneMask);

      // Heightfield: raised frame/mullions, textured ice crystals, smooth glass panes
      const woodGrain = periodicFbm(u, v, 8, 32, 3, 1051);
      const glassH = 0.25 + frostMask * (0.14 + fernCrystal * 0.22);
      const mullionH = outerFrame > 0.5 ? 0.88 + (woodGrain - 0.5) * 0.08 : 0.72;
      height[pIdx] = clamp01(lerp(glassH, mullionH, mullionMask));

      // Albedo: dark oiled oak frame / lead cames, icy frosted rime, warm amber-tinted glass
      const frostR = 216 + fernCrystal * 32;
      const frostG = 230 + fernCrystal * 22;
      const frostB = 246 + fernCrystal * 9;

      const glassR = lerp(115, frostR, frostMask);
      const glassG = lerp(92, frostG, frostMask);
      const glassB = lerp(68, frostB, frostMask);

      const frameR = outerFrame > 0.5 ? 46 + woodGrain * 18 : 30;
      const frameG = outerFrame > 0.5 ? 34 + woodGrain * 14 : 31;
      const frameB = outerFrame > 0.5 ? 25 + woodGrain * 10 : 35;

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(lerp(glassR, frameR, mullionMask), 0, 255));
      albedo[o + 1] = Math.round(clamp(lerp(glassG, frameG, mullionMask), 0, 255));
      albedo[o + 2] = Math.round(clamp(lerp(glassB, frameB, mullionMask), 0, 255));
      albedo[o + 3] = 255;

      // Warm 2400K glowing interior base emissive map (attenuated by mullions & softly diffused by frost)
      const centerGlow = 1 - clamp01(Math.hypot(u - 0.5, v - 0.52) * 1.15);
      const glow = paneMask * (0.48 + centerGlow * 0.52) * lerp(1.0, 0.62, frostMask);
      emissive[o] = Math.round(clamp(255 * glow, 0, 255));
      emissive[o + 1] = Math.round(clamp(176 * glow, 0, 255));
      emissive[o + 2] = Math.round(clamp(82 * glow, 0, 255));
      emissive[o + 3] = 255;

      // Linear data mask: R = glass pane, G = frost density, B = mullions/frame
      mask[o] = Math.round(paneMask * 255);
      mask[o + 1] = Math.round(frostMask * 255);
      mask[o + 2] = Math.round(mullionMask * 255);
      mask[o + 3] = 255;

      // Clear glass is mirror-slick (0.08), frost crystals are rough (0.68), mullions matte (0.52)
      const paneRough = lerp(0.08, 0.72 - fernCrystal * 0.14, frostMask);
      roughness[pIdx] = clamp(lerp(paneRough, outerFrame > 0.5 ? 0.68 : 0.44, mullionMask), 0.06, 0.88);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  emissiveCtx.putImageData(emissiveImg, 0, 0);
  maskCtx.putImageData(maskImg, 0, 0);

  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 2.8),
    roughness: createGrayscaleTexture(roughness, size, size),
    emissive: finalizeTexture(emissiveCanvas, true),
    mask: finalizeTexture(maskCanvas, false),
  };
}

/**
 * 14. Chalkboard Menu (512x512) — Slate blackboard with crisp warm chalk menu lettering.
 */
function buildChalkboardTextures(): PBRTextureSet {
  const size = 512;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;
  const height = new Float32Array(size * size);
  const roughness = new Float32Array(size * size);

  // Dark weathered slate blackboard background with dusty chalk wipe smudges
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = y * size + x;

      const slateGrain = periodicFbm(u, v, 18, 18, 3, 1103);
      const wipeSmudge = periodicFbm(u, v, 4, 3, 3, 1129);
      const borderEdge = Math.min(Math.min(u, 1 - u), Math.min(v, 1 - v));
      const woodFrame = 1 - smoothstep(0.036, 0.044, borderEdge);
      const frameGrain = periodicFbm(u, v, 6, 36, 2, 1151);

      const h = lerp(0.35 + (slateGrain - 0.5) * 0.08, 0.82 + (frameGrain - 0.5) * 0.08, woodFrame);
      height[pIdx] = clamp01(h);

      const dust = smoothstep(0.45, 0.9, wipeSmudge) * 14;
      const sr = 24 + slateGrain * 11 + dust;
      const sg = 31 + slateGrain * 13 + dust;
      const sb = 28 + slateGrain * 12 + dust;

      const wr = 74 + frameGrain * 26;
      const wg = 50 + frameGrain * 18;
      const wb = 32 + frameGrain * 12;

      const o = pIdx * 4;
      albedo[o] = Math.round(clamp(lerp(sr, wr, woodFrame), 0, 255));
      albedo[o + 1] = Math.round(clamp(lerp(sg, wg, woodFrame), 0, 255));
      albedo[o + 2] = Math.round(clamp(lerp(sb, wb, woodFrame), 0, 255));
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(lerp(0.88 - slateGrain * 0.06, 0.66, woodFrame), 0.58, 0.95);
    }
  }
  albedoCtx.putImageData(albedoImg, 0, 0);

  // Ornamental chalk frame & crisp warm chalk lettering
  albedoCtx.save();
  albedoCtx.strokeStyle = 'rgba(242, 232, 206, 0.72)';
  albedoCtx.lineWidth = 2.5;
  albedoCtx.strokeRect(34, 34, size - 68, size - 68);
  albedoCtx.strokeStyle = 'rgba(235, 210, 155, 0.45)';
  albedoCtx.lineWidth = 1.25;
  albedoCtx.strokeRect(42, 42, size - 84, size - 84);

  // Corner flourishes
  const corners: ReadonlyArray<[number, number]> = [
    [46, 46],
    [size - 46, 46],
    [46, size - 46],
    [size - 46, size - 46],
  ];
  albedoCtx.fillStyle = 'rgba(244, 224, 174, 0.85)';
  for (const [cx, cy] of corners) {
    albedoCtx.beginPath();
    albedoCtx.arc(cx, cy, 4.5, 0, Math.PI * 2);
    albedoCtx.fill();
  }

  albedoCtx.textAlign = 'center';
  albedoCtx.textBaseline = 'middle';

  // Header
  albedoCtx.fillStyle = '#f6dfaa';
  albedoCtx.font = 'bold 28px Georgia, "Times New Roman", serif';
  albedoCtx.fillText('WINTERMARKT 1898', size * 0.5, 84);

  // Decorative divider
  albedoCtx.strokeStyle = 'rgba(246, 223, 170, 0.68)';
  albedoCtx.lineWidth = 1.8;
  albedoCtx.beginPath();
  albedoCtx.moveTo(86, 108);
  albedoCtx.lineTo(size - 86, 108);
  albedoCtx.stroke();

  // Headline banner featuring the exact menu items
  albedoCtx.fillStyle = '#fbf3de';
  albedoCtx.font = 'bold 21px Georgia, "Times New Roman", serif';
  albedoCtx.fillText('GLÜHWEIN 40 Pf · HEISSE SCHOKOLADE', size * 0.5, 148);
  albedoCtx.font = 'bold 22px Georgia, "Times New Roman", serif';
  albedoCtx.fillStyle = '#f5d89e';
  albedoCtx.fillText('MARONI · LEBKUCHEN', size * 0.5, 182);

  // Detailed vintage German menu list
  const entries: ReadonlyArray<{ item: string; price: string }> = [
    { item: 'GLÜHWEIN (Gewürzwein)', price: '40 Pf' },
    { item: 'HEISSE SCHOKOLADE', price: '35 Pf' },
    { item: 'GERÖSTETE MARONI', price: '25 Pf' },
    { item: 'NÜRNBERGER LEBKUCHEN', price: '30 Pf' },
    { item: 'GEBRANNTE MANDELN', price: '20 Pf' },
  ];

  albedoCtx.font = '20px Georgia, "Times New Roman", serif';
  entries.forEach((entry, idx) => {
    const rowY = 238 + idx * 42;
    albedoCtx.textAlign = 'left';
    albedoCtx.fillStyle = '#f4ecd8';
    albedoCtx.fillText(entry.item, 64, rowY);

    albedoCtx.textAlign = 'right';
    albedoCtx.fillStyle = '#f6d68e';
    albedoCtx.fillText(entry.price, size - 64, rowY);

    albedoCtx.strokeStyle = 'rgba(240, 232, 212, 0.22)';
    albedoCtx.lineWidth = 1;
    albedoCtx.setLineDash([3, 6]);
    albedoCtx.beginPath();
    albedoCtx.moveTo(66, rowY + 18);
    albedoCtx.lineTo(size - 66, rowY + 18);
    albedoCtx.stroke();
    albedoCtx.setLineDash([]);
  });

  // Footer greeting
  albedoCtx.textAlign = 'center';
  albedoCtx.fillStyle = 'rgba(246, 223, 170, 0.85)';
  albedoCtx.font = 'italic 18px Georgia, "Times New Roman", serif';
  albedoCtx.fillText('~ Frisch & Heiß aus dem Kupferkessel ~', size * 0.5, 452);
  albedoCtx.restore();

  // Slightly raise height along bright chalk strokes for subtle tactile relief
  const finalPixels = albedoCtx.getImageData(0, 0, size, size).data;
  for (let i = 0; i < height.length; i++) {
    const o = i * 4;
    const lum = (finalPixels[o] * 0.3 + finalPixels[o + 1] * 0.59 + finalPixels[o + 2] * 0.11) / 255;
    if (lum > 0.42) {
      height[i] = clamp01(height[i] + (lum - 0.42) * 0.16);
      roughness[i] = clamp(roughness[i] + 0.05, 0.58, 0.97);
    }
  }

  return {
    albedo: finalizeTexture(albedoCanvas, true, THREE.ClampToEdgeWrapping),
    normal: createSobelNormalTexture(height, size, size, 2.2, THREE.ClampToEdgeWrapping),
    roughness: createGrayscaleTexture(roughness, size, size, THREE.ClampToEdgeWrapping),
  };
}

/**
 * Generates a crisp vintage 1898 painted timber signboard texture for market stalls.
 */
export function createVintageSignTexture(
  title: string,
  subtitle?: string,
): THREE.CanvasTexture {
  const width = 512;
  const height = 256;
  const { canvas, ctx } = createCanvas(width, height);
  const img = ctx.createImageData(width, height);
  const out = img.data;

  // Deterministic seed derived from signboard text so each stall has unique wood grain
  let seed = 1898;
  for (let i = 0; i < title.length; i++) {
    seed = Math.imul(seed, 31) + title.charCodeAt(i);
  }
  if (subtitle) {
    for (let i = 0; i < subtitle.length; i++) {
      seed = Math.imul(seed, 31) + subtitle.charCodeAt(i);
    }
  }
  seed = seed >>> 0;

  // Dark painted spruce signboard plank background
  for (let y = 0; y < height; y++) {
    const v = y / height;
    const plankEdge = Math.min(Math.abs(v - 0.33), Math.abs(v - 0.67));
    const plankSeam = smoothstep(0.005, 0.018, plankEdge);

    for (let x = 0; x < width; x++) {
      const u = x / width;
      const grain = periodicFbm(u, v, 4, 24, 3, seed + 17);
      const distress = periodicFbm(u, v, 8, 6, 3, seed + 53);
      const vignette = 1 - clamp01(Math.hypot((u - 0.5) * 1.1, (v - 0.5) * 1.25) * 0.45);

      const shade = (0.78 + grain * 0.28 + (distress - 0.5) * 0.14) * vignette * lerp(0.58, 1.0, plankSeam);
      // Deep Bavarian burgundy-walnut painted timber
      const r = 64 * shade;
      const g = 28 * shade;
      const b = 22 * shade;

      const o = (y * width + x) * 4;
      out[o] = Math.round(clamp(r, 0, 255));
      out[o + 1] = Math.round(clamp(g, 0, 255));
      out[o + 2] = Math.round(clamp(b, 0, 255));
      out[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  // Double antique-gold Victorian border trim
  ctx.save();
  ctx.strokeStyle = '#d8b062';
  ctx.lineWidth = 6;
  ctx.strokeRect(14, 14, width - 28, height - 28);

  ctx.strokeStyle = 'rgba(244, 216, 144, 0.65)';
  ctx.lineWidth = 2;
  ctx.strokeRect(24, 24, width - 48, height - 48);

  // Brass corner rivets/medallions
  const rivets: ReadonlyArray<[number, number]> = [
    [32, 32],
    [width - 32, 32],
    [32, height - 32],
    [width - 32, height - 32],
  ];
  ctx.fillStyle = '#e7c676';
  for (const [rx, ry] of rivets) {
    ctx.beginPath();
    ctx.arc(rx, ry, 5.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Adaptive title font sizing so long stall titles fit crisply inside the ornamental frame
  const maxTextWidth = width - 84;
  let titleFontSize = 46;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  while (titleFontSize > 22) {
    ctx.font = `bold ${titleFontSize}px Georgia, "Times New Roman", serif`;
    if (ctx.measureText(title).width <= maxTextWidth) {
      break;
    }
    titleFontSize -= 2;
  }

  const titleY = subtitle ? height * 0.43 : height * 0.51;

  // Painted drop shadow + crisp warm cream-gold lettering
  ctx.fillStyle = 'rgba(14, 6, 4, 0.78)';
  ctx.fillText(title, width * 0.5 + 3, titleY + 3);
  ctx.fillStyle = '#f8e6bd';
  ctx.fillText(title, width * 0.5, titleY);

  if (subtitle) {
    // Ornamental center rule
    ctx.strokeStyle = 'rgba(232, 196, 118, 0.75)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(width * 0.2, height * 0.58);
    ctx.lineTo(width * 0.8, height * 0.58);
    ctx.stroke();

    let subFontSize = 24;
    while (subFontSize > 14) {
      ctx.font = `italic ${subFontSize}px Georgia, "Times New Roman", serif`;
      if (ctx.measureText(subtitle).width <= maxTextWidth) {
        break;
      }
      subFontSize -= 1;
    }

    ctx.fillStyle = 'rgba(14, 6, 4, 0.72)';
    ctx.fillText(subtitle, width * 0.5 + 2, height * 0.72 + 2);
    ctx.fillStyle = '#e6c88a';
    ctx.fillText(subtitle, width * 0.5, height * 0.72);
  }

  // Delicate frost & snow dusting along the top rim of the outdoor wooden sign
  const frostGrad = ctx.createLinearGradient(0, 0, 0, 26);
  frostGrad.addColorStop(0, 'rgba(236, 244, 255, 0.58)');
  frostGrad.addColorStop(0.55, 'rgba(220, 234, 250, 0.18)');
  frostGrad.addColorStop(1, 'rgba(220, 234, 250, 0)');
  ctx.fillStyle = frostGrad;
  ctx.fillRect(0, 0, width, 26);
  ctx.restore();

  return finalizeTexture(canvas, true, THREE.ClampToEdgeWrapping);
}

function disposeTextureSet(set: PBRTextureSet): void {
  set.albedo.dispose();
  set.normal.dispose();
  set.roughness.dispose();
  set.emissive?.dispose();
  set.height?.dispose();
  set.mask?.dispose();
}

/**
 * Synthesizes the complete deterministic Wintermarkt 1898 procedural PBR texture library.
 */
export function createProceduralTextureLibrary(): ProceduralTextureLibrary {
  const cobblestone = buildCobblestoneTextures();
  const snow = buildSnowTextures();
  const spruceTimber = buildSpruceTimberTextures();
  const shingleRoof = buildShingleRoofTextures();
  const fachwerkWall = buildFachwerkTextures();
  const castIron = buildCastIronTextures();
  const brushedBrass = buildBrushedBrassTextures();
  const firBark = buildFirBarkTextures();
  const firNeedles = buildFirNeedlesTextures();
  const gravelBallast = buildGravelBallastTextures();
  const coal = buildCoalTextures();
  const fabric = buildFabricTextures();
  const frostedWindow = buildFrostedWindowTextures();
  const chalkboard = buildChalkboardTextures();

  const allSets: readonly PBRTextureSet[] = [
    cobblestone,
    snow,
    spruceTimber,
    shingleRoof,
    fachwerkWall,
    castIron,
    brushedBrass,
    firBark,
    firNeedles,
    gravelBallast,
    coal,
    fabric,
    frostedWindow,
    chalkboard,
  ];

  return {
    cobblestone,
    snow,
    spruceTimber,
    shingleRoof,
    fachwerkWall,
    castIron,
    brushedBrass,
    firBark,
    firNeedles,
    gravelBallast,
    coal,
    fabric,
    frostedWindow,
    chalkboard,
    dispose(): void {
      for (const set of allSets) {
        disposeTextureSet(set);
      }
    },
  };
}
