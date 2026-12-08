import * as THREE from 'three/webgpu';
import {
  hydrateCanvasTextureFromUrl,
  resolveNanoBananaSignUrl,
} from './NanoBananaSignage';

const pendingSignHydrations = new Set<Promise<boolean>>();

/**
 * Resolves once all in-flight Nano Banana 3 vintage signboard texture hydrations
 * initiated by `createVintageSignTexture` have settled.
 */
export async function awaitPendingVintageSignHydrations(): Promise<void> {
  if (pendingSignHydrations.size === 0) return;
  await Promise.allSettled(Array.from(pendingSignHydrations));
}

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
  /** Baked 512x512 linear data texture covering [-30, 30]m plaza: RGB = warm bounce GI, A = contact AO. */
  plazaLightAO: THREE.DataTexture;
  dispose: () => void;
}

const DEFAULT_ANISOTROPY = 4;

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

  let ix0: number;
  let ix1: number;
  if ((periodX & (periodX - 1)) === 0) {
    const maskX = periodX - 1;
    ix0 = x0 & maskX;
    ix1 = (ix0 + 1) & maskX;
  } else {
    ix0 = x0 >= 0 && x0 < periodX ? x0 : modInt(x0, periodX);
    ix1 = ix0 + 1 === periodX ? 0 : ix0 + 1;
  }

  let iy0: number;
  let iy1: number;
  if ((periodY & (periodY - 1)) === 0) {
    const maskY = periodY - 1;
    iy0 = y0 & maskY;
    iy1 = (iy0 + 1) & maskY;
  } else {
    iy0 = y0 >= 0 && y0 < periodY ? y0 : modInt(y0, periodY);
    iy1 = iy0 + 1 === periodY ? 0 : iy0 + 1;
  }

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
  const count = width * height;
  for (let i = 0; i < count; i++) {
    const v = (clamp01(data[i]) * 255 + 0.5) | 0;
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
 * Box-filtered downsampling of a scalar Float32Array into a crisp, anti-aliased grayscale
 * roughness texture (reduces VRAM by 4x while pre-filtering specular micro-variance).
 */
function createDownsampledGrayscaleTexture(
  data: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  wrapping: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  if (srcW === dstW && srcH === dstH) {
    return createGrayscaleTexture(data, srcW, srcH, wrapping);
  }
  const { canvas, ctx } = createCanvas(dstW, dstH);
  const img = ctx.createImageData(dstW, dstH);
  const out = img.data;
  const stepX = Math.max(1, (srcW / dstW) | 0);
  const stepY = Math.max(1, (srcH / dstH) | 0);
  const invSamples = 1 / (stepX * stepY);

  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = dy * stepY;
    const dstRow = dy * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = dx * stepX;
      let sum = 0;
      for (let ky = 0; ky < stepY; ky++) {
        const sRow = (sy0 + ky) * srcW + sx0;
        for (let kx = 0; kx < stepX; kx++) {
          sum += data[sRow + kx];
        }
      }
      const v = (clamp01(sum * invSamples) * 255 + 0.5) | 0;
      const o = (dstRow + dx) * 4;
      out[o] = v;
      out[o + 1] = v;
      out[o + 2] = v;
      out[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return finalizeTexture(canvas, false, wrapping);
}

/**
 * Box-filtered downsampling packing up to 3 linear maps into RGBA (R=height, G=roughness, B=aux).
 * Standard Three.js roughnessMap reads .g, while TSL shaders unpack height (.r) & aux (.b) in 1 fetch.
 */
function createDownsampledPackedTexture(
  rData: Float32Array,
  gData: Float32Array,
  bData: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  wrapping: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  const { canvas, ctx } = createCanvas(dstW, dstH);
  const img = ctx.createImageData(dstW, dstH);
  const out = img.data;
  const stepX = Math.max(1, (srcW / dstW) | 0);
  const stepY = Math.max(1, (srcH / dstH) | 0);
  const invSamples = 1 / (stepX * stepY);

  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = dy * stepY;
    const dstRow = dy * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = dx * stepX;
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      for (let ky = 0; ky < stepY; ky++) {
        const sRow = (sy0 + ky) * srcW + sx0;
        for (let kx = 0; kx < stepX; kx++) {
          const idx = sRow + kx;
          sumR += rData[idx];
          sumG += gData[idx];
          sumB += bData[idx];
        }
      }
      const o = (dstRow + dx) * 4;
      out[o] = (clamp01(sumR * invSamples) * 255 + 0.5) | 0;
      out[o + 1] = (clamp01(sumG * invSamples) * 255 + 0.5) | 0;
      out[o + 2] = (clamp01(sumB * invSamples) * 255 + 0.5) | 0;
      out[o + 3] = 255;
    }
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
  const isRepeat = wrapping === THREE.RepeatWrapping;
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = 0; y < height; y++) {
    const yPrev = y === 0 ? (isRepeat ? maxY : 0) : y - 1;
    const yNext = y === maxY ? (isRepeat ? 0 : maxY) : y + 1;
    const rowPrev = yPrev * width;
    const rowCurr = y * width;
    const rowNext = yNext * width;

    for (let x = 0; x < width; x++) {
      const xPrev = x === 0 ? (isRepeat ? maxX : 0) : x - 1;
      const xNext = x === maxX ? (isRepeat ? 0 : maxX) : x + 1;

      const tl = heightfield[rowPrev + xPrev];
      const tc = heightfield[rowPrev + x];
      const tr = heightfield[rowPrev + xNext];
      const ml = heightfield[rowCurr + xPrev];
      const mr = heightfield[rowCurr + xNext];
      const bl = heightfield[rowNext + xPrev];
      const bc = heightfield[rowNext + x];
      const br = heightfield[rowNext + xNext];

      const dx = tr + 2 * mr + br - (tl + 2 * ml + bl);
      const dyCanvas = bl + 2 * bc + br - (tl + 2 * tc + tr);

      const nxRaw = -dx * strength;
      const nyRaw = dyCanvas * strength;
      const invLen = 1 / Math.sqrt(nxRaw * nxRaw + nyRaw * nyRaw + 1.0);
      const nx = nxRaw * invLen;
      const ny = nyRaw * invLen;
      const nz = invLen;

      const idx = (rowCurr + x) * 4;
      out[idx] = ((nx * 0.5 + 0.5) * 255 + 0.5) | 0;
      out[idx + 1] = ((ny * 0.5 + 0.5) * 255 + 0.5) | 0;
      out[idx + 2] = ((nz * 0.5 + 0.5) * 255 + 0.5) | 0;
      out[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return finalizeTexture(canvas, false, wrapping);
}

/**
 * Box-filters a high-res heightfield down to dstW x dstH and runs Sobel normal extraction.
 * Ideal for secondary or glass/slate surfaces where 512/256 normals save VRAM without losing relief.
 */
function createDownsampledSobelNormalTexture(
  heightfield: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  strength: number,
  wrapping: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  if (srcW === dstW && srcH === dstH) {
    return createSobelNormalTexture(heightfield, srcW, srcH, strength, wrapping);
  }
  const down = new Float32Array(dstW * dstH);
  const stepX = Math.max(1, (srcW / dstW) | 0);
  const stepY = Math.max(1, (srcH / dstH) | 0);
  const invSamples = 1 / (stepX * stepY);
  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = dy * stepY;
    const dstRow = dy * dstW;
    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = dx * stepX;
      let sum = 0;
      for (let ky = 0; ky < stepY; ky++) {
        const sRow = (sy0 + ky) * srcW + sx0;
        for (let kx = 0; kx < stepX; kx++) {
          sum += heightfield[sRow + kx];
        }
      }
      down[dstRow + dx] = sum * invSamples;
    }
  }
  return createSobelNormalTexture(down, dstW, dstH, strength, wrapping);
}

/**
 * 1. Damp 1898 European Granite & Bavarian Porphyry Cobblestones (1024x1024 albedo & normal,
 * 512x512 packed R=height G=roughness B=moisture). Seamless arched-fan Bogenpflaster with earthy
 * charcoal/slate/basalt/porphyry stones, dark sandy mortar, soft realistic bevels & matte stone base
 * (0.72..0.92) modulated in world-space by TSL wet-puddle masking.
 */
function buildCobblestoneTextures(
  height: Float32Array,
  roughness: Float32Array,
  moisture: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  // Staggered fan-arch lattice on a 1024x1024 torus (4 staggered rows, 2 arches per row).
  const fanCenters: ReadonlyArray<{ cx: number; cy: number; id: number }> = [
    { cx: 0, cy: 0, id: 1 },
    { cx: 512, cy: 0, id: 2 },
    { cx: 256, cy: 256, id: 3 },
    { cx: 768, cy: 256, id: 4 },
    { cx: 0, cy: 512, id: 5 },
    { cx: 512, cy: 512, id: 6 },
    { cx: 256, cy: 768, id: 7 },
    { cx: 768, cy: 768, id: 8 },
  ];

  const archRadius = 320;
  const archRadiusSq = archRadius * archRadius;
  const ringCount = 6;
  const dr = archRadius / ringCount;
  const invDr = 1 / dr;
  const mortarPx = 5.8;
  const halfSize = size * 0.5;
  const invSize = 1 / size;
  const twoPi = Math.PI * 2;

  // Precompute per-ring stone counts and arc widths once instead of per pixel
  const stonesInRingLut = new Int32Array(ringCount);
  const stoneArcWidthLut = new Float32Array(ringCount);
  for (let r = 0; r < ringCount; r++) {
    const rMid = (r + 0.5) * dr;
    const count = Math.max(3, Math.round((Math.PI * rMid) / 54));
    stonesInRingLut[r] = count;
    stoneArcWidthLut[r] = (Math.PI * rMid) / count;
  }

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Subtle organic stone-setting warp so dressed setts look hand-laid
      const warpX = (periodicFbm(u, v, 16, 16, 2, 17) - 0.5) * 7.2;
      const warpY = (periodicFbm(u, v, 16, 16, 2, 41) - 0.5) * 7.2;
      const wx = x + warpX;
      const wy = y + warpY;

      let bestDy = 1e9;
      let bestDx = 0;
      let bestRSq = archRadiusSq;
      let bestFanId = 0;

      for (let i = 0; i < fanCenters.length; i++) {
        const fc = fanCenters[i];
        let dyUp = fc.cy - wy;
        while (dyUp < 0) dyUp += size;
        while (dyUp >= size) dyUp -= size;
        if (dyUp >= bestDy || dyUp > archRadius) continue;

        let dx = wx - fc.cx;
        if (dx > halfSize) dx -= size;
        else if (dx < -halfSize) dx += size;

        const rSq = dx * dx + dyUp * dyUp;
        if (rSq <= archRadiusSq) {
          bestDy = dyUp;
          bestDx = dx;
          bestRSq = rSq;
          bestFanId = fc.id;
        }
      }

      const bestR = Math.sqrt(bestRSq);
      const theta = Math.atan2(bestDx, bestDy > 0.0001 ? bestDy : 0.0001);
      const ringFloat = clamp(bestR * invDr, 0, ringCount - 0.0001);
      const ringIdx = ringFloat | 0;
      const ringFrac = ringFloat - ringIdx;

      const stonesInRing = stonesInRingLut[ringIdx];
      const stagger = (ringIdx & 1) * 0.5;
      const arcCoord = (theta / Math.PI + 0.5) * stonesInRing + stagger;
      const stoneIdx = Math.floor(arcCoord);
      const stoneFrac = arcCoord - stoneIdx;

      const stoneArcWidth = stoneArcWidthLut[ringIdx];
      const distEdgeR = (ringFrac < 1 - ringFrac ? ringFrac : 1 - ringFrac) * dr;
      const distEdgeA = (stoneFrac < 1 - stoneFrac ? stoneFrac : 1 - stoneFrac) * stoneArcWidth;

      // Soft hand-hewn edge irregularity along dressed sett shoulders
      const nearBevel = distEdgeR < mortarPx + 17.0 || distEdgeA < mortarPx + 17.0;
      let chipNoise = 0.5;
      let effEdgeR = distEdgeR;
      let effEdgeA = distEdgeA;
      if (nearBevel) {
        chipNoise = periodicFbm(u, v, 32, 32, 2, 59);
        const chipJitter = (chipNoise - 0.5) * 4.0;
        effEdgeR = distEdgeR + chipJitter;
        effEdgeA = distEdgeA - chipJitter * 0.85;
      }

      const cornerR = mortarPx + 8.4 - effEdgeR;
      const cornerA = mortarPx + 8.4 - effEdgeA;
      let cornerCut = 0;
      if (cornerR > 0 || cornerA > 0) {
        const cr = cornerR > 0 ? cornerR : 0;
        const ca = cornerA > 0 ? cornerA : 0;
        cornerCut = Math.sqrt(cr * cr + ca * ca);
      }
      const edgeDist = effEdgeR < effEdgeA ? effEdgeR : effEdgeA;
      const stoneMask =
        smoothstep(mortarPx * 0.45, mortarPx + 5.2, edgeDist) *
        (1 - smoothstep(7.2, 14.2, cornerCut));

      const stoneSeed = hash3i(bestFanId, ringIdx, stoneIdx, 911);
      const stoneHue = hash3i(bestFanId, ringIdx, stoneIdx, 313);
      const stoneWet = hash3i(bestFanId, ringIdx, stoneIdx, 709);
      const stoneSettle = hash3i(bestFanId, ringIdx, stoneIdx, 463);

      // Natural mineral grain & low-frequency moisture susceptibility
      const graniteFbm = periodicFbm(u, v, 32, 32, 3, 193);
      const feldsparSpeck = periodicValueNoise(u, v, 128, 128, 547);
      const fineGrit = periodicValueNoise(u, v, 256, 256, 607);
      const moistureMacro = periodicFbm(u, v, 4, 4, 2, 811);
      const stoneMoist = clamp01(0.32 + moistureMacro * 0.36 + (stoneWet - 0.5) * 0.34);

      // Gentle traffic-worn domed granite crown + soft realistic hand-dressed bevels (no sharp metallic ridges)
      const domeR = Math.sin(ringFrac * Math.PI);
      const domeA = Math.sin(stoneFrac * Math.PI);
      const domeRaw = clamp01(domeR * domeA);
      const dome = (domeRaw * 1.18) / (domeRaw + 0.34);
      const bevelBand =
        smoothstep(mortarPx * 0.55, mortarPx + 6.4, edgeDist) *
        (1 - smoothstep(mortarPx + 6.0, mortarPx + 15.0, edgeDist));
      const tilt =
        ((stoneSeed - 0.5) * (stoneFrac - 0.5) + (stoneHue - 0.5) * (ringFrac - 0.5)) * 0.12;
      const settleOffset = (stoneSettle - 0.5) * 0.055;

      const chiselWave =
        Math.sin(
          (stoneFrac * 3.8 + ringFrac * 1.4 + graniteFbm * 1.6 + stoneSeed * 5.0) * twoPi,
        ) *
          0.5 +
        0.5;
      const microChisel =
        (graniteFbm - 0.5) * 0.095 +
        (feldsparSpeck - 0.5) * 0.036 +
        (chiselWave - 0.5) * (0.016 + bevelBand * 0.032);
      const chipDivot = bevelBand * smoothstep(0.62, 0.92, chipNoise) * 0.085;
      const stoneCrownH = clamp01(
        0.52 + dome * 0.32 + tilt + settleOffset + microChisel - chipDivot,
      );

      // Earthy recessed mortar bed with fine sand & micro-pebble grit
      let pebbleBump = 0;
      if (stoneMask < 0.99) {
        const mortarPebble = periodicValueNoise(u, v, 128, 128, 631);
        pebbleBump =
          smoothstep(0.68, 0.96, mortarPebble) * 0.048 +
          smoothstep(0.72, 0.96, fineGrit) * 0.024;
      }
      const mortarH = 0.04 + graniteFbm * 0.042 + pebbleBump;
      height[pIdx] = lerp(mortarH, stoneCrownH, stoneMask);

      // Authentic earthy 1898 European granite & Bavarian porphyry (warm-charcoal, muted slate, dusty basalt)
      let sr: number;
      let sg: number;
      let sb: number;
      if (stoneHue < 0.26) {
        // Muted warm-charcoal granite
        sr = 46 + stoneSeed * 15;
        sg = 44 + stoneSeed * 14;
        sb = 43 + stoneSeed * 14;
      } else if (stoneHue < 0.5) {
        // Dusty Alpine basalt
        sr = 41 + stoneSeed * 14;
        sg = 44 + stoneSeed * 15;
        sb = 50 + stoneSeed * 16;
      } else if (stoneHue < 0.72) {
        // Muted weathered slate-grey stone
        sr = 52 + stoneSeed * 16;
        sg = 52 + stoneSeed * 16;
        sb = 54 + stoneSeed * 17;
      } else if (stoneHue < 0.9) {
        // Dusty Bavarian rose-brown porphyry
        sr = 68 + stoneSeed * 17;
        sg = 55 + stoneSeed * 14;
        sb = 50 + stoneSeed * 13;
      } else {
        // Earthy weathered buff-ochre granite
        sr = 66 + stoneSeed * 15;
        sg = 60 + stoneSeed * 14;
        sb = 52 + stoneSeed * 12;
      }

      // Natural subtle mineral grain (avoid harsh metallic salt-and-pepper sparkle)
      const grainMod = 0.85 + graniteFbm * 0.26 + (feldsparSpeck - 0.5) * 0.1;
      const biotiteDark = 1 - smoothstep(0.18, 0.03, feldsparSpeck) * 0.24;
      const warmFeldspar = smoothstep(0.76, 0.94, feldsparSpeck) * 9.5;
      const subtleQuartz = smoothstep(0.88, 0.99, fineGrit) * 11;

      const crownAO = 0.76 + dome * 0.26;
      const subtleEdgeWear = chipDivot * 16;
      sr = (sr * grainMod * biotiteDark + warmFeldspar * 1.1 + subtleQuartz + subtleEdgeWear) * crownAO;
      sg = (sg * grainMod * biotiteDark + warmFeldspar * 0.98 + subtleQuartz + subtleEdgeWear) * crownAO;
      sb = (sb * grainMod * biotiteDark + warmFeldspar * 0.88 + subtleQuartz + subtleEdgeWear) * crownAO;

      // Recessed earthy dark damp mortar with subtle mineral sand grit
      const mortarCreviceAO = 0.62 + smoothstep(0, mortarPx + 2.8, edgeDist) * 0.38;
      const gritLift = pebbleBump * 175;
      const mr = (21 + graniteFbm * 10 + gritLift * 1.05) * mortarCreviceAO;
      const mg = (20 + graniteFbm * 10 + gritLift * 1.0) * mortarCreviceAO;
      const mb = (20 + graniteFbm * 10 + gritLift * 0.96) * mortarCreviceAO;

      let outR = lerp(mr, sr, stoneMask);
      let outG = lerp(mg, sg, stoneMask);
      let outB = lerp(mb, sb, stoneMask);

      // Subtle tucked winter slush/frost dust strictly in sheltered mortar-bevel corners (never bright white lines)
      let dustMask = 0;
      if (bevelBand > 0.04) {
        const dustNoise = periodicFbm(u, v, 16, 16, 2, 739);
        dustMask =
          bevelBand *
          smoothstep(0.62, 0.92, dustNoise + (fineGrit - 0.5) * 0.16) *
          (1 - stoneMoist * 0.7) *
          0.16;
        outR = lerp(outR, 146 + fineGrit * 16, dustMask);
        outG = lerp(outG, 152 + fineGrit * 16, dustMask);
        outB = lerp(outB, 162 + fineGrit * 14, dustMask);
      }

      const o = pIdx * 4;
      albedo[o] = (clamp(outR, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(outG, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(outB, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Realistic dry matte stone roughness base (0.74..0.88 on stone, 0.86..0.94 in mortar);
      // TSL world-space wet-puddle masking modulates down to ~0.36 in damp patches!
      const stoneRough =
        0.82 +
        (graniteFbm - 0.5) * 0.1 -
        dome * 0.065 +
        bevelBand * 0.055 +
        chipDivot * 0.14;
      const mortarRough = 0.89 + pebbleBump * 0.85;
      roughness[pIdx] = clamp(lerp(mortarRough, stoneRough, stoneMask), 0.7, 0.95);
      moisture[pIdx] = stoneMoist;
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 3.4),
    // Channel-packed 512x512 linear map: R=height, G=roughness, B=per-stone moisture
    roughness: createDownsampledPackedTexture(height, roughness, moisture, size, size, 512, 512),
  };
}

/**
 * 2. Fresh Wind-Sculpted Alpine Snow (1024x1024 albedo & normal, 512x512 packed R=height G=roughness) —
 * Soft asymmetric wind-carved sastrugi drifts & fine matte granular powder relief (no baked glossy dots).
 */
function buildSnowTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
  const twoPi = Math.PI * 2;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Soft wind-sculpted Alpine sastrugi drifts + fine powdery granular texture (power-of-2 periods for speed)
      const warp = (periodicFbm(u, v, 4, 4, 3, 211) - 0.5) * 0.44;
      const phase1 = (u * 3 + v * 2 + warp) * twoPi;
      const primarySastrugi = Math.sin(phase1 + 0.42 * Math.sin(phase1)) * 0.5 + 0.5;
      const phase2 = (u * 6 - v * 2 + warp * 1.3) * twoPi;
      const secondarySastrugi = Math.sin(phase2 + 0.28 * Math.sin(phase2)) * 0.5 + 0.5;

      const softDrifts = periodicFbm(u, v, 4, 4, 4, 223);
      const granular = periodicFbm(u, v, 32, 32, 3, 251);
      const microPowder = periodicValueNoise(u, v, 128, 128, 277);
      const ultraFine = periodicValueNoise(u, v, 256, 256, 293);

      const h = clamp01(
        primarySastrugi * 0.34 +
          secondarySastrugi * 0.14 +
          softDrifts * 0.32 +
          granular * 0.13 +
          microPowder * 0.05 +
          ultraFine * 0.02,
      );
      height[pIdx] = h;

      // Subtle cool-blue sastrugi trough ambient occlusion vs clean non-clipping Alpine powder crests
      const troughAO = smoothstep(0.14, 0.86, h);
      const powderVar = (microPowder - 0.5) * 4.5 + (ultraFine - 0.5) * 3.0;
      const r = lerp(203, 236, troughAO) + powderVar;
      const g = lerp(216, 240, troughAO) + powderVar * 0.92;
      const b = lerp(234, 247, troughAO) + powderVar * 0.78;

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Natural velvety-matte powder snow (0.76..0.90) with slightly wind-glazed crests (0.62..0.72)
      const windGlaze = smoothstep(0.58, 0.92, primarySastrugi) * 0.12;
      roughness[pIdx] = clamp(
        0.82 + (granular - 0.5) * 0.14 + (microPowder - 0.5) * 0.06 - windGlaze,
        0.62,
        0.92,
      );
    }
  }

  // Box-filter smooth snow albedo to 512x512 while keeping wind-sculpted sastrugi normal at crisp 1024x1024
  albedoCtx.putImageData(albedoImg, 0, 0);
  const { canvas: albedo512, ctx: albedo512Ctx } = createCanvas(512, 512);
  albedo512Ctx.drawImage(albedoCanvas, 0, 0, 512, 512);
  albedoCanvas.width = 0;
  albedoCanvas.height = 0;
  return {
    albedo: finalizeTexture(albedo512, true),
    normal: createSobelNormalTexture(height, size, size, 2.15),
    // Channel-packed 512x512 linear map: R=height, G=roughness, B=roughness
    roughness: createDownsampledPackedTexture(height, roughness, roughness, size, size, 512, 512),
  };
}

/**
 * 3. Photorealistic 1898 Weathered Alpine Spruce & Aged Walnut Timber (1024x1024 albedo & normal,
 * 512x512 roughness) — Rich muted dark walnut, aged cedar & weathered silver-brown planks with
 * organic fine fibrous wood grain, subtle irregular knots, darkened shadowed tongue-and-groove joints
 * (ZERO white seam lines), forged iron nails & matte weathered roughness (0.74..0.92).
 */
function buildSpruceTimberTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
  const twoPi = Math.PI * 2;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const plankCount = 6;
  // Subtle irregular knots (small, asymmetric, non-symmetrical placement — zero bullseye targets)
  const knots: ReadonlyArray<{ u: number; v: number; invRu: number; invRv: number; tilt: number }> = [
    { u: 0.19, v: 0.088, invRu: 1 / 0.032, invRv: 1 / 0.013, tilt: 0.18 },
    { u: 0.72, v: 0.268, invRu: 1 / 0.028, invRv: 1 / 0.012, tilt: -0.22 },
    { u: 0.44, v: 0.574, invRu: 1 / 0.036, invRv: 1 / 0.014, tilt: 0.14 },
    { u: 0.83, v: 0.758, invRu: 1 / 0.026, invRv: 1 / 0.011, tilt: -0.16 },
  ];

  // Subtle weathered iron nail heads flanking plank butt joints
  const nailRu = 0.0038;
  const nailRv = 0.023;
  const invNailRu = 1 / nailRu;
  const invNailRv = 1 / nailRv;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const plankFloat = v * plankCount;
    const plankIdx = plankFloat | 0;
    const plankV = plankFloat - plankIdx;
    const plankRand = hash2i(plankIdx, 19, 307);
    const plankSilver = hash2i(plankIdx, 47, 317);
    const plankFreq = 6.5 + hash2i(plankIdx, 83, 337) * 5.5; // distinct irregular grain spacing per plank
    const plankUOff = hash2i(plankIdx, 97, 349);
    const buttU = hash2i(plankIdx, 73, 311);
    const midStudU = buttU >= 0.5 ? buttU - 0.5 : buttU + 0.5;

    // Darkened recessed tongue-and-groove horizontal plank joint (NO white frost seams!)
    const horizEdge = plankV < 1 - plankV ? plankV : 1 - plankV;
    const plankGap = smoothstep(0.01, 0.052, horizEdge);
    // Soft organic crevice ambient shadowing hugging the recessed board joint
    const seamShadowBand = smoothstep(0.0, 0.11, horizEdge);
    // Slight damp weathering darkening & marginally lower roughness near lower plank edges
    const plankBottomDamp = smoothstep(0.76, 0.96, plankV) * plankGap;

    // Muted dark walnut / aged cedar / Alpine silver-brown tonal variety per board
    const plankShade = 0.82 + plankRand * 0.28;
    const silverShift = plankSilver * 0.24;

    const dvNailTop = (plankV - 0.24) * invNailRv;
    const dvNailBot = (plankV - 0.76) * invNailRv;
    const absDvTop = Math.abs(dvNailTop);
    const absDvBot = Math.abs(dvNailBot);
    const dvNailTopSq = dvNailTop * dvNailTop;
    const dvNailBotSq = dvNailBot * dvNailBot;
    const nearNailRow = dvNailTopSq < 2.25 || dvNailBotSq < 2.25;
    const dripTop = plankV > 0.24 && plankV < 0.52 ? 1 - (plankV - 0.24) / 0.28 : 0;
    const dripBot = plankV > 0.76 && plankV < 0.98 ? 1 - (plankV - 0.76) / 0.22 : 0;
    const nailDripV = dripTop > dripBot ? dripTop : dripBot;

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Darkened vertical staggered butt joint
      let buttDist = Math.abs(u - buttU);
      if (1 - buttDist < buttDist) buttDist = 1 - buttDist;
      const buttSeam = smoothstep(0.0018, 0.0068, buttDist);
      const buttShadow = smoothstep(0.0, 0.016, buttDist);
      const seamMask = plankGap * buttSeam;

      // Weathered forged square nail heads & dark iron-tannin fiber stain
      let nailMask = 0;
      let nailDimple = 0;
      let nailStreak = 0;
      if (nearNailRow || nailDripV > 0) {
        let minDu = 1.0;
        const nU0 = buttU - 0.016;
        const nU1 = buttU + 0.016;
        const nU2 = midStudU;
        let du0 = Math.abs(u - (nU0 < 0 ? nU0 + 1 : nU0));
        if (1 - du0 < du0) du0 = 1 - du0;
        if (du0 < minDu) minDu = du0;
        let du1 = Math.abs(u - (nU1 >= 1 ? nU1 - 1 : nU1));
        if (1 - du1 < du1) du1 = 1 - du1;
        if (du1 < minDu) minDu = du1;
        let du2 = Math.abs(u - nU2);
        if (1 - du2 < du2) du2 = 1 - du2;
        if (du2 < minDu) minDu = du2;

        if (minDu < nailRu * 2.4) {
          const sdu = minDu * invNailRu;
          const sduSq = sdu * sdu;
          if (nearNailRow) {
            const bestDvSq = dvNailTopSq < dvNailBotSq ? dvNailTopSq : dvNailBotSq;
            const bestAbsDv = absDvTop < absDvBot ? absDvTop : absDvBot;
            const nDistSq = sduSq + bestDvSq;
            if (nDistSq < 2.25) {
              const nDist = Math.sqrt(nDistSq);
              const cheb = sdu > bestAbsDv ? sdu : bestAbsDv;
              const forgedDist = cheb * 0.56 + nDist * 0.44;
              nailMask = 1 - smoothstep(0.54, 0.92, forgedDist);
              nailDimple = (1 - smoothstep(0.66, 1.45, nDist)) * (1 - nailMask);
            }
          }
          if (nailDripV > 0 && sdu < 1.15) {
            nailStreak = nailDripV * nailDripV * (1 - sdu / 1.15) * 0.28;
          }
        }
      }

      // Organic noise-warped wood fibers & subtle irregular knots (NO zebra stripes, NO bullseyes)
      const uBoard = u + plankUOff;
      const macroWarp = periodicFbm(uBoard, v, 4, 8, 3, 331);
      const fiberStreak = periodicFbm(uBoard, v, 8, 64, 3, 353);
      const fineFiber = periodicFbm(uBoard, v, 16, 128, 2, 367);
      const microSplinter = periodicValueNoise(uBoard, v, 32, 256, 373);
      const weatherPatch = periodicFbm(u, v, 8, 8, 3, 379);
      const checkCrack =
        smoothstep(0.91, 0.992, periodicValueNoise(uBoard, v, 4, 128, 389)) * 0.52;

      let knotDark = 0;
      let knotDeflect = 0;
      for (let k = 0; k < knots.length; k++) {
        const kn = knots[k];
        let dv = v - kn.v;
        if (dv > 0.5) dv -= 1;
        else if (dv < -0.5) dv += 1;
        const sdv = dv * kn.invRv;
        if (sdv * sdv >= 5.5) continue;

        let du = u - kn.u;
        if (du > 0.5) du -= 1;
        else if (du < -0.5) du += 1;
        const sdu = (du + dv * kn.tilt) * kn.invRu;
        const nrSq = sdu * sdu + sdv * sdv;
        if (nrSq < 5.5) {
          knotDeflect += Math.exp(-nrSq * 1.4) * (dv >= 0 ? 1 : -1) * 0.045;
          if (nrSq < 1.35) {
            // Irregular asymmetric knot perimeter broken up by wood-grain noise
            const nr = Math.sqrt(nrSq) + (fiberStreak - 0.5) * 0.34 + (macroWarp - 0.5) * 0.22;
            const kMask = 1 - smoothstep(0.18, 0.96, nr);
            if (kMask > knotDark) {
              knotDark = kMask;
            }
          }
        }
      }

      // Organic wandering tangential spruce grain (low contrast, non-periodic per plank)
      const cathedralCoord =
        (plankV * 0.85 + knotDeflect * 4.5 + (macroWarp - 0.5) * 0.95) * plankFreq +
        Math.sin((uBoard * 2.0 + plankRand) * twoPi) * 0.55;
      const softGrain = Math.sin(cathedralCoord * twoPi) * 0.5 + 0.5;
      const latewoodBand = smoothstep(0.68, 0.96, softGrain) * 0.35;

      // Subtle hand-hewn broadaxe undulations along plank length
      const adzeUndul = (periodicFbm(uBoard, v, 16, 4, 2, 397) - 0.5) * 0.045;
      const effNailStreak = nailStreak * (0.65 + fiberStreak * 0.65);

      const woodH =
        0.58 +
        (fiberStreak - 0.5) * 0.14 +
        (fineFiber - 0.5) * 0.09 +
        (microSplinter - 0.5) * 0.045 -
        latewoodBand * 0.045 +
        adzeUndul -
        knotDark * 0.11 -
        checkCrack * 0.13 -
        nailDimple * 0.08 +
        (plankRand - 0.5) * 0.05;
      let finalH = lerp(0.08, woodH, seamMask);
      if (nailMask > 0) {
        finalH = lerp(finalH, 0.72 + (microSplinter - 0.5) * 0.04, nailMask);
      }
      height[pIdx] = clamp01(finalH);

      // Photorealistic 1898 weathered dark walnut, aged cedar & Alpine silver-brown palette (ZERO orange varnish)
      const fiberMix = fiberStreak * 0.48 + fineFiber * 0.32 + softGrain * 0.12 + microSplinter * 0.08;
      let r = lerp(52, 92, fiberMix) * plankShade * (1 - latewoodBand * 0.22);
      let g = lerp(42, 76, fiberMix) * plankShade * (1 - latewoodBand * 0.24);
      let b = lerp(33, 60, fiberMix) * plankShade * (1 - latewoodBand * 0.26);

      // Aged sun-and-snow Alpine silver-brown patina on weathered outer fibers
      const silverWeather = clamp01(
        silverShift + smoothstep(0.52, 0.88, weatherPatch) * 0.26 * (0.6 + fineFiber * 0.4),
      );
      r = lerp(r, 82 * plankShade, silverWeather);
      g = lerp(g, 76 * plankShade, silverWeather);
      b = lerp(b, 69 * plankShade, silverWeather);

      // Subtle damp darkening near bottom edge of planks + natural dark knot heartwood & checks
      const knotFactor = 1 - knotDark * 0.46;
      const crackDark = clamp(1 - checkCrack * 0.48 - effNailStreak - nailDimple * 0.2, 0.24, 1.0);
      const dampDark = 1 - plankBottomDamp * 0.18;
      r *= knotFactor * crackDark * dampDark;
      g *= knotFactor * crackDark * dampDark;
      b *= knotFactor * crackDark * dampDark;

      // Dark forged iron nail caps
      if (nailMask > 0) {
        const ironHi = 0.82 + microSplinter * 0.26;
        r = lerp(r, 27 * ironHi, nailMask);
        g = lerp(g, 28 * ironHi, nailMask);
        b = lerp(b, 30 * ironHi, nailMask);
      }

      // Deep darkened shadowed plank joints (NO white mortar/frost lines!)
      const jointShadow = lerp(0.14, 1.0, seamMask) * lerp(0.74, 1.0, seamShadowBand) * lerp(0.8, 1.0, buttShadow);
      r *= jointShadow;
      g *= jointShadow;
      b *= jointShadow;

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Realistic matte weathered roughness (0.74..0.92), slight dampness near plank bottoms (0.70..0.75)
      let woodRough =
        0.85 +
        (fineFiber - 0.5) * 0.08 +
        (fiberStreak - 0.5) * 0.06 -
        latewoodBand * 0.04 +
        silverWeather * 0.04 +
        checkCrack * 0.06 -
        plankBottomDamp * 0.1;
      if (nailMask > 0) {
        woodRough = lerp(woodRough, 0.58, nailMask);
      }
      // Keep joint shadow recesses deep matte
      woodRough = lerp(0.92, woodRough, seamMask);
      roughness[pIdx] = clamp(woodRough, 0.72, 0.94);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 2.7),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 512, 512),
  };
}

/**
 * 4. Frosted & Moss-Creviced Roof Shingles (1024x1024) — Hand-split Alpine cedar/slate shakes
 * with sharper tile-lip normal edges, sheltered moss/lichen crevice pockets, icy drip glaze & frost rime.
 */
function buildShingleRoofTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const rows = 8;
  const cols = 10;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const rowFloat = v * rows;
    const rowIdx = rowFloat | 0;
    const rowV = rowFloat - rowIdx; // 0 = top tucked under upper course, 1 = bottom drip lip
    const rowStagger = (rowIdx & 1) * 0.5;
    // Sharper crisp stepped tile-lip overhang drop-off at bottom edge of each course
    const bottomStep = smoothstep(0.994, 0.938, rowV);
    const lipBevelHighlight = smoothstep(0.87, 0.94, rowV) * bottomStep;
    // Deep undercut cast shadow directly beneath the overlapping upper tile course
    const topShadow = smoothstep(0.0, 0.25, rowV);
    const tuckFactor = smoothstep(0.28, 0.03, rowV);

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      const colFloat = u * cols + rowStagger;
      const colFloor = Math.floor(colFloat);
      const colIdx = modInt(colFloor, cols);
      const colU = colFloat - colFloor;

      const shingleRand = hash2i(colIdx, rowIdx, 439);
      const shingleTone = hash2i(colIdx, rowIdx, 461);
      const shingleSilver = hash2i(colIdx, rowIdx, 467);

      // Slight organic hand-split bottom lip variation + individual tile camber/tilt
      const lipOffset = (shingleRand - 0.5) * 0.095;
      const localV = clamp01(rowV + lipOffset);
      const tileTilt = (shingleRand - 0.5) * (colU - 0.5) * 0.14;

      // Sharper dark side cleft between hand-split shingles
      const sideEdge = colU < 1 - colU ? colU : 1 - colU;
      const sideGap = smoothstep(0.018, 0.064, sideEdge);
      const sideCrevice = 1 - smoothstep(0.015, 0.13, sideEdge);

      // Hand-split vertical cedar/slate cleavage grain, frost breakup & organic moss patches
      const splitGrain = periodicFbm(u + shingleRand * 0.23, v, 64, 10, 3, 479);
      const splitCleft = periodicValueNoise(u + shingleTone * 0.17, v, 128, 16, 487);
      const frostBreakup = periodicFbm(u, v, 12, 12, 3, 491);
      const mossNoise = periodicFbm(u, v, 10, 10, 3, 503);
      const snowCrystal = periodicValueNoise(u, v, 256, 256, 509);

      // Crisp drifted pillow snow ridges clinging selectively to drip ledges & tucked overlaps
      const lipSnow =
        smoothstep(0.68, 0.93, localV) *
        smoothstep(0.34, 0.68, frostBreakup + (shingleRand - 0.5) * 0.26);
      const tuckFrost = tuckFactor * smoothstep(0.38, 0.74, frostBreakup);
      const snowMask = clamp01(
        lipSnow * 0.9 > tuckFrost * 0.74 ? lipSnow * 0.9 : tuckFrost * 0.74,
      );

      // Delicate crystalline frost rime tracing shadowed side crevices & upper laps
      const frostCrevice =
        clamp01(sideCrevice * 0.75 + tuckFactor * 0.55) *
        smoothstep(0.44, 0.82, frostBreakup + (snowCrystal - 0.5) * 0.24) *
        (1 - snowMask * 0.85) *
        0.58;

      // Cold-hardy Alpine moss & pale winter lichen tucked into damp shadowed upper/side crevices
      const mossPatch =
        clamp01(tuckFactor * 0.95 + sideCrevice * 0.62) *
        smoothstep(0.46, 0.79, mossNoise + (splitGrain - 0.5) * 0.2) *
        (1 - snowMask * 0.88) *
        (1 - frostCrevice * 0.6);
      const lichenSpot =
        mossPatch * smoothstep(0.66, 0.9, splitCleft + (frostBreakup - 0.5) * 0.3);

      // Translucent refrozen icy glaze band along exposed bottom tile drip lips
      const iceGlaze =
        smoothstep(0.81, 0.96, localV) *
        (1 - snowMask * 0.78) *
        smoothstep(0.24, 0.68, frostBreakup + 0.14);

      // Sharper overlapping sloped tile heightfield with crisp drip-lip shoulder, moss tufts & snow pillow
      const splitRidge = (splitGrain - 0.5) * 0.17 + (splitCleft - 0.5) * 0.08;
      const slopeH = 0.16 + rowV * 0.66 + splitRidge + tileTilt + lipBevelHighlight * 0.04;
      const mossTuft = mossPatch * (0.045 + splitCleft * 0.035);
      const snowPillow = snowMask * (0.14 + snowCrystal * 0.038);
      height[pIdx] = clamp01(
        slopeH * lerp(0.24, 1.0, sideGap) * lerp(0.32, 1.0, bottomStep) + mossTuft + snowPillow,
      );

      // Weathered Alpine cedar shakes blended with cool slate-grey aged roof tiles
      const shade =
        (0.7 + shingleTone * 0.42) *
        lerp(0.34, 1.0, topShadow) *
        lerp(0.36, 1.0, sideGap) *
        (1 + lipBevelHighlight * 0.08);
      const fiberMix = splitGrain * 0.7 + splitCleft * 0.3;
      const isSlateTone = shingleSilver > 0.62;
      let r = (isSlateTone ? lerp(46, 76, fiberMix) : lerp(52, 90, fiberMix)) * shade;
      let g = (isSlateTone ? lerp(48, 79, fiberMix) : lerp(39, 68, fiberMix)) * shade;
      let b = (isSlateTone ? lerp(54, 88, fiberMix) : lerp(33, 56, fiberMix)) * shade;

      // High-altitude weathered silver-grey ridge fibers
      const silverMix = smoothstep(0.5, 0.88, fiberMix) * (0.16 + shingleSilver * 0.24);
      r = lerp(r, 110 * shade, silverMix);
      g = lerp(g, 111 * shade, silverMix);
      b = lerp(b, 114 * shade, silverMix);

      // Sheltered velvety Alpine moss & frosty sage-lichen crevices
      if (mossPatch > 0.01) {
        const mr = lerp(36, 86, lichenSpot) * (0.72 + splitCleft * 0.4);
        const mg = lerp(54, 102, lichenSpot) * (0.72 + splitCleft * 0.4);
        const mb = lerp(32, 78, lichenSpot) * (0.72 + splitCleft * 0.4);
        r = lerp(r, mr, mossPatch * 0.82);
        g = lerp(g, mg, mossPatch * 0.82);
        b = lerp(b, mb, mossPatch * 0.82);
      }

      // Darken with cool specular blue tint under refrozen drip-edge ice glaze
      r = lerp(r, r * 0.72 + 20, iceGlaze * 0.74);
      g = lerp(g, g * 0.8 + 32, iceGlaze * 0.74);
      b = lerp(b, b * 0.9 + 52, iceGlaze * 0.74);

      // Crystalline frost rime tucked inside crevices
      if (frostCrevice > 0.01) {
        r = lerp(r, 198 + snowCrystal * 26, frostCrevice);
        g = lerp(g, 214 + snowCrystal * 22, frostCrevice);
        b = lerp(b, 234 + snowCrystal * 14, frostCrevice);
      }

      // Blend crisp drifted snow ridges with cool shadow depth & crystal sparkle (non-clipping headroom)
      const snowShade = 0.9 + snowMask * 0.08;
      r = lerp(r, (216 + frostBreakup * 18 + (snowCrystal - 0.5) * 10) * snowShade, snowMask);
      g = lerp(g, (226 + frostBreakup * 14 + (snowCrystal - 0.5) * 8) * snowShade, snowMask);
      b = lerp(b, (240 + frostBreakup * 8 + (snowCrystal - 0.5) * 5) * snowShade, snowMask);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Matte weathered Alpine slate & cedar shingles (0.74..0.92), velvety moss (0.93),
      // soft satin refrozen drip lip (0.50..0.60 — zero glossy glare stipple), crisp snow (0.68)
      const baseTileRough = (isSlateTone ? 0.82 : 0.88) - fiberMix * 0.08;
      const mossRough = lerp(baseTileRough, 0.93, mossPatch);
      const glazeRough = lerp(mossRough, 0.52, iceGlaze);
      const rimeRough = lerp(glazeRough, 0.72, frostCrevice);
      roughness[pIdx] = clamp(lerp(rimeRough, 0.68, snowMask), 0.48, 0.95);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 512, 512, 3.2),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 512, 512),
  };
}

/**
 * 5. Half-Timbered Fachwerk (1024x1024) — Bavarian hand-troweled limewash plaster micro-relief,
 * aged warm ochre eave/beam patina & sharper dark chamfered cross-braced oak timbers with mortise pegs.
 */
function buildFachwerkTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
  const twoPi = Math.PI * 2;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const beamHalfW = 0.056;
  const diagHalfW = 0.036;
  const invSqrt2 = Math.SQRT1_2;
  const pegR = 0.0095;
  const pegRSq = pegR * pegR;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const distH0 = v < 1 - v ? v : 1 - v;
    const distH1 = Math.abs(v - 0.5);
    const horizBeamDist = distH0 < distH1 ? distH0 : distH1;
    const beamFactorH = 1 - smoothstep(beamHalfW - 0.0045, beamHalfW + 0.0028, horizBeamDist);
    // Crisp 45-degree chamfer bevel along horizontal oak beam edges
    const chamferH =
      smoothstep(beamHalfW - 0.015, beamHalfW - 0.002, horizBeamDist) * beamFactorH;
    const bayV = (v * 2) % 1;
    const bayRow = (v * 2) | 0;
    const hBeamDelta = horizBeamDist - beamHalfW;
    // Aged rainwater patina & warm eave overhang weathering directly beneath horizontal beams
    const underBeamZone =
      bayV > beamHalfW * 2 && bayV < 0.4
        ? smoothstep(0.4, beamHalfW * 2 + 0.012, bayV)
        : 0;
    // Soft warm limewash glow near upper eaves/window sills inside each plaster bay
    const bayCenterV = 1 - Math.abs(bayV - 0.5) * 2;

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Vertical posts at u=0/1 and u=0.5
      const distV0 = u < 1 - u ? u : 1 - u;
      const distV1 = Math.abs(u - 0.5);
      const vertBeamDist = distV0 < distV1 ? distV0 : distV1;

      // Classic German diagonal braces (Streben) in each 0.5x0.5 bay
      const bayU = (u * 2) % 1;
      const bayCol = (u * 2) | 0;
      const isDiagPos = ((bayCol + bayRow) & 1) === 0;
      const diagCoord = isDiagPos
        ? Math.abs(bayU - bayV) * invSqrt2
        : Math.abs(bayU + bayV - 1) * invSqrt2;
      const diagBeamDist = diagCoord * 0.5;

      const beamFactorV = 1 - smoothstep(beamHalfW - 0.0045, beamHalfW + 0.0028, vertBeamDist);
      const beamFactorD = 1 - smoothstep(diagHalfW - 0.004, diagHalfW + 0.0028, diagBeamDist);
      const chamferV =
        smoothstep(beamHalfW - 0.015, beamHalfW - 0.002, vertBeamDist) * beamFactorV;
      const chamferD =
        smoothstep(diagHalfW - 0.012, diagHalfW - 0.002, diagBeamDist) * beamFactorD;

      let timberMask = beamFactorH > beamFactorV ? beamFactorH : beamFactorV;
      if (beamFactorD > timberMask) timberMask = beamFactorD;

      let plasterH = 0;
      let pr = 0;
      let pg = 0;
      let pb = 0;
      let plasterRough = 0.88;
      if (timberMask < 1) {
        const vBeamDelta = vertBeamDist - beamHalfW;
        const dBeamDelta = diagBeamDist - diagHalfW;
        let minBeamDist = hBeamDelta < vBeamDelta ? hBeamDelta : vBeamDelta;
        if (dBeamDelta < minBeamDist) minBeamDist = dBeamDelta;
        const plasterEdgeAO = smoothstep(0.0, 0.052, minBeamDist > 0 ? minBeamDist : 0);

        // Hand-troweled Bavarian limewash plaster micro-relief: dual crossed mason trowel fans + lime-sand grit
        const stuccoMacro = periodicFbm(u, v, 6, 6, 3, 521);
        const stuccoFine = periodicFbm(u, v, 48, 48, 3, 541);
        const limeBrush = periodicFbm(u, v, 16, 64, 2, 547);
        const limeGrit = periodicValueNoise(u, v, 192, 192, 557);

        const trowelPhaseA = (u * 5.0 + v * 3.0 + stuccoMacro * 1.5) * twoPi;
        const trowelPhaseB = (u * 3.0 - v * 6.0 + stuccoMacro * 1.15) * twoPi;
        const trowelArcA = Math.sin(trowelPhaseA + 0.3 * Math.sin(trowelPhaseA)) * 0.5 + 0.5;
        const trowelArcB = Math.sin(trowelPhaseB) * 0.5 + 0.5;
        const trowelRidge =
          smoothstep(0.6, 0.96, trowelArcA) * 0.056 +
          smoothstep(0.68, 0.97, trowelArcB) * 0.032;

        const crackNoise = Math.abs(periodicFbm(u, v, 12, 12, 3, 563) - 0.5);
        const hairlineCrack = 1 - smoothstep(0.0038, 0.014, crackNoise);

        // Aged rainwater drip staining directly beneath horizontal oak beams + subtle lower-bay foundation grime
        let weatherStain = 0;
        if (underBeamZone > 0) {
          const dripStreaks = periodicFbm(u, v, 32, 8, 2, 569);
          weatherStain = underBeamZone * (0.42 + dripStreaks * 0.58) * 0.34;
        }
        const lowerBayGrime = smoothstep(0.76, 0.96, bayV) * (0.14 + stuccoMacro * 0.14);

        plasterH =
          0.26 +
          stuccoMacro * 0.11 +
          trowelRidge +
          (stuccoFine - 0.5) * 0.08 +
          (limeBrush - 0.5) * 0.028 +
          (limeGrit - 0.5) * 0.032 -
          hairlineCrack * 0.065;

        // Aged historical Bavarian limewash plaster with subtle rainwater staining & warm ambient bay grime
        const dampShade =
          lerp(0.66, 1.0, plasterEdgeAO) *
          (1 - hairlineCrack * 0.24) *
          (1 - weatherStain * 0.72) *
          (1 - lowerBayGrime * 0.48);
        const bayWarmth = clamp01(bayCenterV * 0.58 + (1 - plasterEdgeAO) * 0.32);
        const stuccoMix =
          stuccoMacro * 0.5 + stuccoFine * 0.28 + limeBrush * 0.12 + limeGrit * 0.1;
        pr = lerp(192, 224, stuccoMix) * dampShade * lerp(0.98, 1.02, bayWarmth);
        pg = lerp(180, 211, stuccoMix) * dampShade * (1 - weatherStain * 0.14 - lowerBayGrime * 0.06);
        pb = lerp(156, 186, stuccoMix) * dampShade * (1 - weatherStain * 0.24 - lowerBayGrime * 0.14);
        const ridgeLift = trowelRidge * 72;
        pr += ridgeLift;
        pg += ridgeLift * 0.94;
        pb += ridgeLift * 0.86;

        plasterRough = 0.91 - stuccoFine * 0.06 - trowelRidge * 0.4 + limeGrit * 0.05;
      }

      let timberH = 0.84;
      let tr = 0;
      let tg = 0;
      let tb = 0;
      let timberRough = 0.78;
      if (timberMask > 0) {
        // Orientation-aligned weathered dark oak beams (horizontal, vertical, or diagonal Strebe)
        let oakGrain: number;
        let activeChamfer: number;
        if (beamFactorH >= beamFactorV && beamFactorH >= beamFactorD) {
          oakGrain = periodicFbm(u, v, 8, 64, 3, 577);
          activeChamfer = chamferH;
        } else if (beamFactorV >= beamFactorD) {
          oakGrain = periodicFbm(u, v, 64, 8, 3, 593);
          activeChamfer = chamferV;
        } else {
          const diagU = isDiagPos ? (u + v) * 0.5 : (u - v + 1) * 0.5;
          const diagV = isDiagPos ? (u - v + 1) * 0.5 : (u + v) * 0.5;
          oakGrain = periodicFbm(diagU, diagV, 8, 64, 3, 601);
          activeChamfer = chamferD;
        }

        const oakMicro = periodicValueNoise(u, v, 128, 128, 619);
        const adzeHeft = periodicFbm(u, v, 16, 16, 2, 613);

        // Wooden mortise-and-tenon oak pegs (Holznägel) at structural beam intersections
        let pegMask = 0;
        if (horizBeamDist < beamHalfW && vertBeamDist < beamHalfW) {
          const pu = vertBeamDist - 0.022;
          const pv = horizBeamDist - 0.022;
          const pdSq = pu * pu + pv * pv;
          if (pdSq < pegRSq) {
            pegMask = 1 - smoothstep(pegR * 0.54, pegR, Math.sqrt(pdSq));
          }
        }

        timberH =
          0.86 -
          activeChamfer * 0.24 +
          (oakGrain - 0.5) * 0.14 +
          (adzeHeft - 0.5) * 0.045 +
          (oakMicro - 0.5) * 0.04 +
          pegMask * 0.065;

        // Crisp dark weathered smoked-oak timbers contrasting authentically against aged lime plaster
        const chamferLit = 1 + activeChamfer * 0.14;
        tr = lerp(28, 52, oakGrain) * chamferLit;
        tg = lerp(21, 39, oakGrain) * chamferLit;
        tb = lerp(16, 29, oakGrain) * chamferLit;
        if (pegMask > 0) {
          tr = lerp(tr, 48 + oakMicro * 14, pegMask);
          tg = lerp(tg, 35 + oakMicro * 10, pegMask);
          tb = lerp(tb, 25 + oakMicro * 8, pegMask);
        }
        timberRough = 0.82 - oakGrain * 0.09 - activeChamfer * 0.04;
      }

      height[pIdx] = clamp01(lerp(plasterH, timberH, timberMask));

      const o = pIdx * 4;
      albedo[o] = (clamp(lerp(pr, tr, timberMask), 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(lerp(pg, tg, timberMask), 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(lerp(pb, tb, timberMask), 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(lerp(plasterRough, timberRough, timberMask), 0.72, 0.95);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 512, 512, 3.4),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 512, 512),
  };
}

/**
 * 6. Hand-Forged Sand-Cast Blackened Iron (512x512) — Smooth forged wrought/cast iron micro-grain,
 * gentle hammer undulations, fine sand-cast micro-pitting & oil-wiped blackened patina (no baked
 * polka-dot rivets or repeating grid seams so lampposts, fire baskets & locomotive plates read cleanly).
 */
function buildCastIronTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const hammerCell: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Smooth broad forged hammer undulations + fine sand-cast iron pebble micro-grain & subtle pitting
      periodicWorleyInto(hammerCell, u, v, 14, 14, 623, 0.86);
      const hammerDish = clamp01(1 - hammerCell.f1 * 1.35);
      const hammerSoft = hammerDish * hammerDish;
      const castGrain = periodicFbm(u, v, 32, 32, 3, 613);
      const castFine = periodicFbm(u, v, 96, 96, 2, 631);
      const pitFine = periodicValueNoise(u, v, 192, 192, 647);
      const pitMask = smoothstep(0.83, 0.98, pitFine);
      const oilSheen = periodicFbm(u, v, 6, 6, 3, 641);

      height[pIdx] = clamp01(
        0.5 -
          hammerSoft * 0.036 +
          (castGrain - 0.5) * 0.065 +
          (castFine - 0.5) * 0.035 -
          pitMask * 0.055,
      );

      // Deep oiled blackened 1898 cast iron with subtle charcoal-blue & faint warm forge-scale patina
      const plateShade = 0.84 + oilSheen * 0.28 + (1 - hammerSoft) * 0.05;
      const pitDark = 1 - pitMask * 0.26;
      const grainMix = castGrain * 0.65 + castFine * 0.35;
      let r = (24 + grainMix * 13) * plateShade * pitDark;
      let g = (26 + grainMix * 14) * plateShade * pitDark;
      let b = (31 + grainMix * 16) * plateShade * pitDark;

      // Subtle warm dark mill-scale tint in deepest matte recesses
      const millScale = smoothstep(0.55, 0.9, 1 - oilSheen) * 0.16;
      r = lerp(r, 38, millScale);
      g = lerp(g, 31, millScale);
      b = lerp(b, 27, millScale);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Authentic blackened forged wrought iron roughness (0.44..0.62) with matte micro-pits
      const baseRough =
        0.52 +
        (castGrain - 0.5) * 0.09 +
        (castFine - 0.5) * 0.05 -
        oilSheen * 0.06 +
        pitMask * 0.09;
      roughness[pIdx] = clamp(baseRough, 0.44, 0.62);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 256, 256, 1.6),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 256, 256),
  };
}

/**
 * 7. Satin-Buffed Antique Brass (512x512) — Fine silky directional brushed micro-anisotropy
 * & warm aged 1898 Victorian bronze tarnish patina for locomotive fittings, lanterns & bells.
 */
function buildBrushedBrassTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Delicate silky horizontal brushed micro-anisotropy (avoids corrugated corduroy ridges)
      const brushUltra = periodicValueNoise(u, v, 2, 256, 653);
      const brushFine = periodicFbm(u, v, 4, 128, 3, 661);
      const brushMid = periodicFbm(u, v, 2, 48, 3, 683);
      const crossBuff = periodicValueNoise(u, v, 32, 8, 691);
      const patinaMacro = periodicFbm(u, v, 6, 6, 3, 701);
      const patinaSpeck = periodicFbm(u, v, 24, 24, 2, 719);

      const anisoGroove =
        (brushUltra - 0.5) * 0.06 +
        (brushFine - 0.5) * 0.085 +
        (brushMid - 0.5) * 0.05 +
        (crossBuff - 0.5) * 0.015;
      const tarnish = clamp01(
        smoothstep(0.56, 0.92, patinaMacro + (patinaSpeck - 0.5) * 0.24) * 0.36,
      );

      height[pIdx] = clamp01(0.5 + anisoGroove - tarnish * 0.025);

      // Aged 1898 satin-buffed brass (0.28..0.44) grading into subtle warm bronze tarnish (no chrome plastic!)
      const microGlint = smoothstep(0.8, 0.97, brushUltra) * 0.03;
      const streak = 0.93 + brushFine * 0.08 + (brushMid - 0.5) * 0.05 + microGlint;
      let r = lerp(206 * streak, 114, tarnish);
      let g = lerp(164 * streak, 82, tarnish);
      let b = lerp(74 * streak, 37, tarnish);

      // Subtle antique bronze-umber patina in heaviest tarnished crevices
      const deepOxide = smoothstep(0.24, 0.36, tarnish) * smoothstep(0.62, 0.9, patinaSpeck) * 0.22;
      r = lerp(r, 82, deepOxide);
      g = lerp(g, 80, deepOxide);
      b = lerp(b, 50, deepOxide);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(
        0.31 + (1 - brushFine) * 0.06 + (1 - brushUltra) * 0.03 + tarnish * 0.22,
        0.28,
        0.48,
      );
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 256, 256, 0.55),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 256, 256),
  };
}

/**
 * 8. Norway Spruce / Nordmann Fir Bark (512x512 albedo, 256x256 normal & roughness) —
 * Deep vertical charcoal-umber bark fissures & weathered reddish-umber scaly conifer bark plates
 * (ZERO bright white tile-grout furrow lines!).
 */
function buildFirBarkTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const cell: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Elongated vertical Norway spruce bark plates & vertical fibrous ridges (zero hexagonal bathroom tiles)
      const warpU = (periodicFbm(u, v, 8, 4, 3, 733) - 0.5) * 0.065;
      periodicWorleyInto(cell, u + warpU, v, 24, 4, 751, 0.88);
      const fissure = smoothstep(0.04, 0.24, cell.f2 - cell.f1);
      const verticalFiber = periodicFbm(u + warpU * 0.5, v, 32, 4, 4, 769);
      const fineScale = periodicFbm(u, v, 64, 16, 2, 787);

      const barkRelief = fissure * 0.58 + verticalFiber * 0.32 + fineScale * 0.1;
      height[pIdx] = clamp01(0.14 + barkRelief * 0.74);

      // Deep dark charcoal-umber vertical fissures contrasting with warm weathered conifer bark plates
      const plateShade = 0.78 + cell.cellId * 0.28;
      const creviceAO = lerp(0.32, 1.0, fissure);
      const barkMix = verticalFiber * 0.62 + fineScale * 0.24 + fissure * 0.14;
      const r = lerp(34, 68, barkMix) * plateShade * creviceAO;
      const g = lerp(25, 50, barkMix) * plateShade * creviceAO;
      const b = lerp(19, 38, barkMix) * plateShade * creviceAO;

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(0.91 - verticalFiber * 0.07 + (1 - fissure) * 0.05, 0.8, 0.97);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 256, 256, 2.5),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 256, 256),
  };
}

/**
 * 9. Deep Norway Spruce / Nordmann Fir Layered Needles (1024x1024 albedo, 512x512 normal & roughness) —
 * Lush deep saturated Alpine forest evergreen (#091f13..#1f5834) feathery needle sprig clusters with
 * crisp needle-to-shadow contrast and high matte-waxy conifer roughness (0.84..0.94) — zero grey-sage wash!
 */
function buildFirNeedlesTextures(
  heightfield: Float32Array,
  roughfield: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const { canvas: heightCanvas, ctx: heightCtx } = createCanvas(size, size);
  const { canvas: roughCanvas, ctx: roughCtx } = createCanvas(size, size);

  // Deep shadowy pine interior backdrop (#06150c) for crisp needle depth contrast
  albedoCtx.fillStyle = '#06150c';
  albedoCtx.fillRect(0, 0, size, size);
  heightCtx.fillStyle = '#121212';
  heightCtx.fillRect(0, 0, size, size);
  roughCtx.fillStyle = '#ededed';
  roughCtx.fillRect(0, 0, size, size);

  albedoCtx.lineCap = 'round';
  heightCtx.lineCap = 'round';
  roughCtx.lineCap = 'round';

  const rng = createRng(189807);
  const margin = 156;

  // Paint 5 rich overlapping depth layers of feathery Norway spruce needle sprigs with toroidal wrapping
  for (let layer = 0; layer < 5; layer++) {
    const sprayCount = 72 + layer * 18;
    const layerHeightBase = 44 + layer * 44;
    const layerRoughBase = 238 - layer * 5;
    const twigR = 22 + layer * 2;
    const twigG = 19 + layer * 2;
    const twigB = 13 + layer * 2;
    const twigStroke = `rgb(${twigR},${twigG},${twigB})`;

    for (let s = 0; s < sprayCount; s++) {
      const cx = rng() * size;
      const cy = rng() * size;
      const angle = (rng() - 0.5) * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      const stemLen = 58 + rng() * 68;
      const needleCount = 22 + Math.floor(rng() * 14);

      // Rich saturated Alpine Norway spruce pine-emerald palette (strong G-to-R/B conifer depth!)
      const baseR = 6 + layer * 3 + Math.floor(rng() * 7);
      const baseG = 24 + layer * 11 + Math.floor(rng() * 14);
      const baseB = 14 + layer * 6 + Math.floor(rng() * 9);
      const invNeedleDenom = 1 / Math.max(1, needleCount - 1);

      const nLens = new Float32Array(needleCount);
      const nLeftA = new Float32Array(needleCount);
      const nRightA = new Float32Array(needleCount);
      const nTone = new Float32Array(needleCount);
      for (let n = 0; n < needleCount; n++) {
        const t = n * invNeedleDenom;
        const envelope = 0.55 + 0.45 * Math.sin(t * Math.PI * 0.88 + 0.18);
        nLens[n] = (22 + envelope * 20) * (0.78 + rng() * 0.36);
        const splay = 0.45 + (1 - t) * 0.38;
        nLeftA[n] = angle - (splay + (rng() - 0.5) * 0.16);
        nRightA[n] = angle + (splay + (rng() - 0.5) * 0.16);
        nTone[n] = 0.82 + t * 0.3 + (rng() - 0.5) * 0.16;
      }

      for (let oy = -size; oy <= size; oy += size) {
        const sy = cy + oy;
        if (sy < -margin || sy > size + margin) continue;

        for (let ox = -size; ox <= size; ox += size) {
          const sx = cx + ox;
          if (sx < -margin || sx > size + margin) continue;

          const ex = sx + cosA * stemLen;
          const ey = sy + sinA * stemLen;
          albedoCtx.strokeStyle = twigStroke;
          albedoCtx.lineWidth = 1.8;
          albedoCtx.beginPath();
          albedoCtx.moveTo(sx, sy);
          albedoCtx.lineTo(ex, ey);
          albedoCtx.stroke();

          heightCtx.lineWidth = 2.2;
          roughCtx.lineWidth = 2.4;

          for (let n = 0; n < needleCount; n++) {
            const t = n * invNeedleDenom;
            const px = lerp(sx, ex, t);
            const py = lerp(sy, ey, t);
            const nLen = nLens[n];
            const tipLX = px + Math.cos(nLeftA[n]) * nLen;
            const tipLY = py + Math.sin(nLeftA[n]) * nLen;
            const tipRX = px + Math.cos(nRightA[n]) * nLen;
            const tipRY = py + Math.sin(nRightA[n]) * nLen;

            const tone = nTone[n];
            const nr = (clamp(baseR * tone, 4, 34) + 0.5) | 0;
            const ng = (clamp(baseG * tone, 16, 92) + 0.5) | 0;
            const nb = (clamp(baseB * tone, 10, 54) + 0.5) | 0;

            albedoCtx.lineWidth = 2.1 - t * 0.55;
            albedoCtx.strokeStyle = `rgb(${nr},${ng},${nb})`;
            albedoCtx.beginPath();
            albedoCtx.moveTo(px, py);
            albedoCtx.lineTo(tipLX, tipLY);
            albedoCtx.moveTo(px, py);
            albedoCtx.lineTo(tipRX, tipRY);
            albedoCtx.stroke();

            const hVal = (clamp(layerHeightBase + t * 36, 0, 255) + 0.5) | 0;
            heightCtx.strokeStyle = `rgb(${hVal},${hVal},${hVal})`;
            heightCtx.beginPath();
            heightCtx.moveTo(px, py);
            heightCtx.lineTo(tipLX, tipLY);
            heightCtx.moveTo(px, py);
            heightCtx.lineTo(tipRX, tipRY);
            heightCtx.stroke();

            const rVal = (clamp(layerRoughBase - t * 6, 214, 240) + 0.5) | 0;
            roughCtx.strokeStyle = `rgb(${rVal},${rVal},${rVal})`;
            roughCtx.beginPath();
            roughCtx.moveTo(px, py);
            roughCtx.lineTo(tipLX, tipLY);
            roughCtx.moveTo(px, py);
            roughCtx.lineTo(tipRX, tipRY);
            roughCtx.stroke();
          }
        }
      }
    }
  }

  // Extract heightfield & roughness into reusable scratch buffers and release scratch canvases immediately
  const hData = heightCtx.getImageData(0, 0, size, size).data;
  const rData = roughCtx.getImageData(0, 0, size, size).data;
  const totalPixels = size * size;
  const inv255 = 1 / 255;
  for (let i = 0; i < totalPixels; i++) {
    const o = i * 4;
    heightfield[i] = hData[o] * inv255;
    roughfield[i] = rData[o] * inv255;
  }
  heightCanvas.width = 0;
  heightCanvas.height = 0;
  roughCanvas.width = 0;
  roughCanvas.height = 0;

  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(heightfield, size, size, 512, 512, 3.0),
    roughness: createDownsampledGrayscaleTexture(roughfield, size, size, 512, 512),
  };
}

/** 10. Gravel Ballast (512x512) — Crushed angular railway track ballast stones. */
function buildGravelBallastTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const large: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };
  const small: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Two scales of crushed angular Voronoi basalt & granite stones
      periodicWorleyInto(large, u, v, 18, 18, 821, 0.92);
      periodicWorleyInto(small, u, v, 38, 38, 853, 0.92);
      const dust = periodicFbm(u, v, 20, 20, 3, 877);

      const useLarge = large.f1 < small.f1 * 0.92;
      const rockId = useLarge ? large.cellId : small.cellId;
      const facetH = useLarge
        ? clamp01((1 - large.f1 * 1.1) * smoothstep(0.02, 0.16, large.f2 - large.f1))
        : clamp01((1 - small.f1 * 1.1) * smoothstep(0.02, 0.16, small.f2 - small.f1));

      height[pIdx] = clamp01(0.18 + facetH * 0.68 + (dust - 0.5) * 0.16);

      // Crushed basalt grey, railway iron-oxide brown, and light granite specks
      let r: number;
      let g: number;
      let b: number;
      if (rockId < 0.45) {
        r = 66 + rockId * 38;
        g = 64 + rockId * 36;
        b = 64 + rockId * 36;
      } else if (rockId < 0.78) {
        const d = rockId - 0.45;
        r = 82 + d * 44;
        g = 74 + d * 34;
        b = 68 + d * 28;
      } else {
        const d = rockId - 0.78;
        r = 104 + d * 60;
        g = 102 + d * 58;
        b = 100 + d * 58;
      }

      const factor = (0.54 + facetH * 0.56) * (0.84 + dust * 0.28);
      const o = pIdx * 4;
      albedo[o] = (clamp(r * factor, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g * factor, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b * factor, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(0.9 - facetH * 0.1 + (dust - 0.5) * 0.08, 0.76, 0.96);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 256, 256, 3.0),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 256, 256),
  };
}

/** 11. Glistening Coal (512x512 albedo, 256x256 normal & roughness) — Faceted anthracite tender coal lumps. */
function buildCoalTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const lump: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };
  const fracture: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      periodicWorleyInto(lump, u, v, 8, 8, 907, 0.92);
      periodicWorleyInto(fracture, u, v, 20, 20, 929, 0.9);
      const micro = periodicFbm(u, v, 16, 16, 3, 947);

      const lumpEdge = smoothstep(0.02, 0.16, lump.f2 - lump.f1);
      const planeSlope = clamp01(0.5 + lump.dx * 0.4 + lump.dy * 0.35);
      height[pIdx] = clamp01(
        0.1 + lumpEdge * (0.48 + (1 - lump.f1) * 0.32) + (1 - fracture.f1) * 0.12 + (micro - 0.5) * 0.08,
      );

      // Jet anthracite black with subtle graphite-slate sheen on conchoidal cleavage planes
      const glossFacet = smoothstep(0.45, 0.85, planeSlope) * lumpEdge;
      const r = 13 + glossFacet * 14 + micro * 7;
      const g = 14 + glossFacet * 15 + micro * 7;
      const b = 17 + glossFacet * 19 + micro * 9;

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Satin conchoidal fracture faces vs dusty matte coal crevices
      roughness[pIdx] = clamp(lerp(0.88, 0.28 + (1 - glossFacet) * 0.16, lumpEdge), 0.24, 0.92);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 256, 256, 3.6),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 256, 256),
  };
}

/** 12. Velvet / Festive Fabric (512x512) — Fine twill weave & subtle damask brocade motif. */
function buildFabricTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  // Precompute x-only warp oscillation once instead of 512x per row
  const warpLut = new Float32Array(size);
  const twoPi = Math.PI * 2;
  for (let x = 0; x < size; x++) {
    warpLut[x] = (Math.sin(x * invSize * 128 * twoPi) * 0.5 + 0.5) * 0.35;
  }

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const weftTerm = (Math.sin(v * 128 * twoPi) * 0.5 + 0.5) * 0.35;
    const dv = ((v * 4) % 1) - 0.5;
    const absDv = Math.abs(dv);
    const dvSq = dv * dv;

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Fine woven warp/weft & diagonal velvet twill
      const twill = Math.sin((u * 64 + v * 64) * twoPi) * 0.5 + 0.5;
      const weave = warpLut[x] + weftTerm + twill * 0.3;

      // Subtle repeating Victorian diamond damask medallion
      const du = ((u * 4) % 1) - 0.5;
      const diamond = Math.abs(du) + absDv;
      const medallionDistSq = du * du + dvSq;
      const medallion =
        medallionDistSq < 0.0196
          ? smoothstep(0.14, 0.08, Math.sqrt(medallionDistSq)) * 0.65
          : 0;
      const damask =
        smoothstep(0.42, 0.38, diamond) * smoothstep(0.24, 0.29, diamond) + medallion;

      // Soft gentle fabric drapery folds
      const fold = periodicFbm(u, v, 3, 2, 3, 971);
      const nap = periodicFbm(u, v, 24, 24, 2, 991);

      height[pIdx] = clamp01(0.45 + weave * 0.18 + damask * 0.16 + (fold - 0.5) * 0.22);

      // Neutral light-ivory tintable base so TSL crimson/gold/gift colors stay rich & accurate
      const shade = 212 + weave * 18 + damask * 16 + (fold - 0.5) * 20 + (nap - 0.5) * 10;
      const o = pIdx * 4;
      albedo[o] = (clamp(shade, 165, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(shade * 0.99, 160, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(shade * 0.97, 155, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(0.9 - damask * 0.11 - weave * 0.04 + (nap - 0.5) * 0.06, 0.72, 0.96);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 256, 256, 1.5),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 256, 256),
  };
}

/**
 * 13. Frosted Leaded Window Pane (1024x1024 albedo, 512x512 normal/roughness/mask — drops unused
 * 1024 emissive map for 18 MB VRAM savings). Dark crisp chamfered oak casement & wooden muntin
 * bars, delicate corner frost crystals, swagged backlit lace curtains & warm interior vignette depth.
 * Includes linear mask texture: R = glass pane transmittance, G = crystalline frost, B = mullions/frame.
 */
function buildFrostedWindowTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  // 1024x1024 interior emissive canvas (pre-allocated for in-place Nano Banana 3 WebGPU upgrade)
  const { canvas: emissiveCanvas, ctx: emissiveCtx } = createCanvas(size, size);
  const emissiveImg = emissiveCtx.createImageData(size, size);
  const emissive = emissiveImg.data;

  // Compact 512x512 mask canvas written via 2x2 downsampled arrays (R=pane, G=frost, B=mullion)
  const maskSize = 512;
  const { canvas: maskCanvas, ctx: maskCtx } = createCanvas(maskSize, maskSize);
  const maskImg = maskCtx.createImageData(maskSize, maskSize);
  const maskOut = maskImg.data;
  const maskG = new Float32Array(maskSize * maskSize);
  const maskB = new Float32Array(maskSize * maskSize);
  const maskPane = new Float32Array(maskSize * maskSize);

  const borderW = 0.068;
  const crossBarW = 0.022;
  const subMuntinW = 0.0095;
  const archBarW = 0.014;
  const diamondLeadW = 0.0085;
  const diamondFreq = 4;
  const frostWorley: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  // Segmental Alpine upper transom arch centered at (0.5, 0.566), radius 0.456
  const archCy = 0.566;
  const archRadius = 0.456;
  const twoPi = Math.PI * 2;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const my = y >> 1;
    const mRow = my * maskSize;
    const edgeV = v < 1 - v ? v : 1 - v;
    const absVHalf = Math.abs(v - 0.5);
    const centerBarV = 1 - smoothstep(crossBarW - 0.0035, crossBarW + 0.0025, absVHalf);
    // Horizontal lower/upper wooden muntin bars dividing the window into crisp historic casement panes
    const subBarVDist = Math.min(Math.abs(v - 0.27), Math.abs(v - 0.74));
    const subBarV = 1 - smoothstep(subMuntinW - 0.002, subMuntinW + 0.002, subBarVDist);
    const archDy = v - archCy;
    const archDySq = archDy * archDy;
    const inArchBand = v >= borderW * 0.7 && v <= 0.44;

    // Swagged Alpine lace curtain drape profile along left & right sides (v=0 is top, v=1 is bottom)
    const curtainNormV = clamp01((v - 0.08) / 0.84);
    const curtainEdgeDist = 0.275 - 0.115 * Math.sin(curtainNormV * Math.PI);
    const topValanceWave = 0.15 + Math.sin(v * 20) * 0.006;

    // Warm room interior vignette & soft candle/lamp orbs
    const dvLamp1 = v - 0.37;
    const dvLamp2 = v - 0.64;
    const dvLamp3 = v - 0.68;
    const dvRoom = v - 0.54;
    const dvRoomSq = dvRoom * dvRoom;

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Outer chamfered dark oak casement frame
      const edgeU = u < 1 - u ? u : 1 - u;
      const frameEdge = edgeU < edgeV ? edgeU : edgeV;
      const outerFrame = 1 - smoothstep(borderW - 0.0055, borderW + 0.003, frameEdge);
      const frameBevel = smoothstep(borderW - 0.015, borderW - 0.002, frameEdge) * outerFrame;

      // Central structural timber cross mullions + vertical wooden muntin bars
      const absUHalf = Math.abs(u - 0.5);
      const centerBarU = 1 - smoothstep(crossBarW - 0.0035, crossBarW + 0.0025, absUHalf);
      const subBarUDist = Math.min(Math.abs(u - 0.275), Math.abs(u - 0.725));
      const subBarU = 1 - smoothstep(subMuntinW - 0.002, subMuntinW + 0.002, subBarUDist);

      // Graceful curved upper transom arch bar
      let archDist = 1.0;
      let archBar = 0;
      if (inArchBand) {
        const archDx = u - 0.5;
        const r = Math.sqrt(archDx * archDx + archDySq);
        archDist = Math.abs(r - archRadius);
        archBar = 1 - smoothstep(archBarW * 0.55, archBarW, archDist);
      }

      // Fine dark leaded diamond cames strictly in the upper arched transom
      let leadCame = 0;
      let diamondDist = 1.0;
      if (v < 0.5) {
        const d1 = Math.abs((((u + v) * diamondFreq) % 1) - 0.5);
        const d2 = Math.abs((((u - v + 4) * diamondFreq) % 1) - 0.5);
        const distD1 = (0.5 - d1) / diamondFreq;
        const distD2 = (0.5 - d2) / diamondFreq;
        diamondDist = distD1 < distD2 ? distD1 : distD2;
        leadCame = (1 - smoothstep(diamondLeadW * 0.42, diamondLeadW, diamondDist)) * 0.88;
      }

      const woodMuntin = Math.max(outerFrame, centerBarU, centerBarV, subBarU, subBarV, archBar);
      const mullionMask = clamp01(Math.max(woodMuntin, leadCame));
      const paneMask = clamp01(1 - mullionMask);

      let frostMask = 0;
      let fernCrystal = 0;
      let glassH = 0.22;
      let glassR = 96;
      let glassG = 72;
      let glassB = 48;
      let emitR = 0;
      let emitG = 0;
      let emitB = 0;
      let paneRough = 0.07;

      if (paneMask > 0) {
        // Subtle corner frost crystals concentrated around glass pane corners & muntin borders
        const cornerBias =
          (1 - smoothstep(borderW, borderW + 0.22, edgeU)) *
          (1 - smoothstep(borderW, borderW + 0.22, edgeV));
        const edgeProximity = 1 - smoothstep(borderW, borderW + 0.16, frameEdge);
        const minMuntinDist = Math.min(absUHalf, absVHalf, subBarUDist, subBarVDist);
        const muntinProximity =
          (1 - smoothstep(subMuntinW, subMuntinW + 0.065, minMuntinDist)) * 0.55 +
          (1 - smoothstep(archBarW, archBarW + 0.055, archDist)) * 0.45 +
          (1 - smoothstep(diamondLeadW, diamondLeadW + 0.035, diamondDist)) * 0.35;

        const frostBound = cornerBias * 1.1 + edgeProximity * 0.78 + muntinProximity * 0.62;
        if (frostBound > 0.09) {
          const shearA_U = u + (v - 0.5) * 0.58;
          const shearA_V = v - (u - 0.5) * 0.58;
          const shearB_U = u - (v - 0.5) * 0.58;
          const shearB_V = v + (u - 0.5) * 0.58;

          const frondA = periodicFbm(shearA_U, shearA_V, 16, 64, 2, 1019);
          const frondB = periodicFbm(shearB_U, shearB_V, 64, 16, 2, 1039);
          const dendrite = frondA > frondB ? frondA : frondB;
          const fineBarbs = periodicValueNoise(u, v, 256, 256, 1061);

          periodicWorleyInto(frostWorley, u, v, 32, 32, 1013, 0.9);
          const facetVein = clamp01(1 - (frostWorley.f2 - frostWorley.f1) * 2.4);
          fernCrystal = clamp01(dendrite * 0.52 + facetVein * 0.34 + fineBarbs * 0.14);

          const frostRaw = clamp01(
            cornerBias * 0.92 +
              edgeProximity * 0.68 +
              mullionMask * 0.15 +
              muntinProximity * 0.52 +
              (fernCrystal - 0.48) * 0.88,
          );
          frostMask = clamp01(smoothstep(0.32, 0.76, frostRaw) * paneMask);
        }

        // Delicate backlit Alpine lace curtain silhouettes with fine scalloped hems & eyelet weave
        const sideCurtain = 1 - smoothstep(curtainEdgeDist - 0.05, curtainEdgeDist + 0.028, edgeU);
        const valanceScallop =
          topValanceWave + Math.abs(Math.sin(u * 8 * Math.PI)) * 0.022;
        const topValance = 1 - smoothstep(valanceScallop - 0.02, valanceScallop + 0.014, v);
        const curtainArea = sideCurtain > topValance ? sideCurtain : topValance;

        let laceMask = 0;
        if (curtainArea > 0.02) {
          const pleat = Math.sin(u * 56 * Math.PI) * 0.5 + 0.5;
          const eyelet =
            Math.sin(u * 144 * twoPi) * Math.sin(v * 144 * twoPi) * 0.5 + 0.5;
          const laceWeave = 0.42 + pleat * 0.36 + eyelet * 0.22;
          laceMask = curtainArea * laceWeave * 0.72;
        }

        // Warm interior room depth vignette + soft cozy candle/lamp bokeh behind glass
        const duRoom = u - 0.5;
        const roomVig = 1 - clamp01(Math.sqrt(duRoom * duRoom * 1.1 + dvRoomSq * 1.15) * 1.15);
        const dLamp1 = Math.sqrt((u - 0.49) * (u - 0.49) + dvLamp1 * dvLamp1);
        const dLamp2 = Math.sqrt((u - 0.34) * (u - 0.34) + dvLamp2 * dvLamp2);
        const dLamp3 = Math.sqrt((u - 0.67) * (u - 0.67) + dvLamp3 * dvLamp3);
        const bokeh =
          (1 - smoothstep(0.04, 0.18, dLamp1)) * 0.5 +
          (1 - smoothstep(0.03, 0.13, dLamp2)) * 0.28 +
          (1 - smoothstep(0.025, 0.12, dLamp3)) * 0.25;

        glassH = 0.22 + frostMask * (0.1 + fernCrystal * 0.24);

        const vigScale = 0.58 + roomVig * 0.54;
        const baseR = (lerp(96, 168, laceMask * 0.62) + bokeh * 58) * vigScale;
        const baseG = (lerp(72, 138, laceMask * 0.62) + bokeh * 40) * vigScale;
        const baseB = (lerp(48, 96, laceMask * 0.62) + bokeh * 16) * vigScale;

        // Delicate crystalline corner frost feathers
        const frostR = 208 + fernCrystal * 38;
        const frostG = 222 + fernCrystal * 26;
        const frostB = 240 + fernCrystal * 12;
        glassR = lerp(baseR, frostR, frostMask);
        glassG = lerp(baseG, frostG, frostMask);
        glassB = lerp(baseB, frostB, frostMask);

        const glowScale = paneMask * (1 - frostMask * 0.45);
        emitR = (baseR * 1.15 + bokeh * 80) * glowScale;
        emitG = (baseG * 0.96 + bokeh * 52) * glowScale;
        emitB = (baseB * 0.62 + bokeh * 18) * glowScale;

        paneRough = lerp(0.06, 0.68 - fernCrystal * 0.16, frostMask);
      }

      // Crisp dark weathered oak casement & wooden muntin bars vs dark aged lead cames
      let mullionH = 0.72;
      let frameR = 24;
      let frameG = 24;
      let frameB = 27;
      if (mullionMask > 0 && woodMuntin > 0.45) {
        const woodGrain = periodicFbm(u, v, 8, 64, 2, 1051);
        mullionH = 0.9 - frameBevel * 0.15 + (woodGrain - 0.5) * 0.06;
        const bevelHi = 1 + frameBevel * 0.12;
        frameR = (32 + woodGrain * 15) * bevelHi;
        frameG = (24 + woodGrain * 11) * bevelHi;
        frameB = (18 + woodGrain * 8) * bevelHi;
      }

      height[pIdx] = clamp01(lerp(glassH, mullionH, mullionMask));

      const o = pIdx * 4;
      albedo[o] = (clamp(lerp(glassR, frameR, mullionMask), 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(lerp(glassG, frameG, mullionMask), 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(lerp(glassB, frameB, mullionMask), 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      emissive[o] = (clamp(emitR * (1 - mullionMask), 0, 255) + 0.5) | 0;
      emissive[o + 1] = (clamp(emitG * (1 - mullionMask), 0, 255) + 0.5) | 0;
      emissive[o + 2] = (clamp(emitB * (1 - mullionMask), 0, 255) + 0.5) | 0;
      emissive[o + 3] = 255;

      roughness[pIdx] = clamp(
        lerp(paneRough, woodMuntin > 0.45 ? 0.78 : 0.46, mullionMask),
        0.05,
        0.88,
      );

      // Accumulate 2x2 box average into 512x512 mask buffers
      const mIdx = mRow + (x >> 1);
      maskPane[mIdx] += paneMask * 0.25;
      maskG[mIdx] += frostMask * 0.25;
      maskB[mIdx] += mullionMask * 0.25;
    }
  }

  for (let i = 0; i < maskSize * maskSize; i++) {
    const o = i * 4;
    maskOut[o] = (clamp01(maskPane[i]) * 255 + 0.5) | 0;
    maskOut[o + 1] = (clamp01(maskG[i]) * 255 + 0.5) | 0;
    maskOut[o + 2] = (clamp01(maskB[i]) * 255 + 0.5) | 0;
    maskOut[o + 3] = 255;
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  emissiveCtx.putImageData(emissiveImg, 0, 0);
  maskCtx.putImageData(maskImg, 0, 0);

  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createDownsampledSobelNormalTexture(height, size, size, 512, 512, 3.6),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 512, 512),
    emissive: finalizeTexture(emissiveCanvas, true),
    mask: finalizeTexture(maskCanvas, false),
  };
}

/**
 * 14. Authentic 1898 Chalkboard Menu (512x512 albedo, 256x256 normal & roughness) —
 * Dusty weathered dark slate blackboard with damp-cloth wipe smudges, dark walnut frame,
 * 1898 Victorian ornamental chalk border & nostalgic handwritten-feel German Christmas market menu.
 */
function buildChalkboardTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  // Dusty dark weathered slate blackboard with realistic erased chalk haze & dark walnut frame
  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const borderV = v < 1 - v ? v : 1 - v;
    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      const borderU = u < 1 - u ? u : 1 - u;
      const borderEdge = borderU < borderV ? borderU : borderV;
      const woodFrame = 1 - smoothstep(0.036, 0.044, borderEdge);

      let slateH = 0.35;
      let sr = 22;
      let sg = 27;
      let sb = 25;
      let slateRough = 0.9;
      if (woodFrame < 1) {
        const slateGrain = periodicFbm(u, v, 16, 16, 3, 1103);
        const wipeSweep = periodicFbm(u, v, 4, 2, 3, 1129);
        const centerHaze =
          (1 - clamp01(Math.hypot(u - 0.5, v - 0.5) * 1.45)) * smoothstep(0.32, 0.84, wipeSweep);
        const dust = smoothstep(0.42, 0.88, wipeSweep) * 14 + centerHaze * 10;
        slateH = 0.35 + (slateGrain - 0.5) * 0.06;
        sr = 21 + slateGrain * 9 + dust;
        sg = 26 + slateGrain * 11 + dust * 1.03;
        sb = 24 + slateGrain * 10 + dust * 0.98;
        slateRough = 0.9 - slateGrain * 0.05;
      }

      let frameH = 0.82;
      let wr = 54;
      let wg = 40;
      let wb = 29;
      if (woodFrame > 0) {
        const frameGrain = periodicFbm(u, v, 8, 32, 2, 1151);
        frameH = 0.82 + (frameGrain - 0.5) * 0.07;
        wr = 52 + frameGrain * 20;
        wg = 39 + frameGrain * 15;
        wb = 28 + frameGrain * 11;
      }

      height[pIdx] = clamp01(lerp(slateH, frameH, woodFrame));

      const o = pIdx * 4;
      albedo[o] = (clamp(lerp(sr, wr, woodFrame), 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(lerp(sg, wg, woodFrame), 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(lerp(sb, wb, woodFrame), 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(lerp(slateRough, 0.78, woodFrame), 0.72, 0.96);
    }
  }
  albedoCtx.putImageData(albedoImg, 0, 0);

  // Hand-drawn 1898 ornamental chalk border & nostalgic Victorian handwritten market menu
  albedoCtx.save();
  albedoCtx.strokeStyle = 'rgba(242, 232, 206, 0.74)';
  albedoCtx.lineWidth = 2.4;
  albedoCtx.strokeRect(32, 32, size - 64, size - 64);
  albedoCtx.strokeStyle = 'rgba(235, 210, 155, 0.48)';
  albedoCtx.lineWidth = 1.25;
  albedoCtx.strokeRect(41, 41, size - 82, size - 82);

  // Ornamental 1898 Victorian corner scroll arcs & holly stars
  const corners: ReadonlyArray<[number, number, number, number]> = [
    [41, 41, 1, 1],
    [size - 41, 41, -1, 1],
    [41, size - 41, 1, -1],
    [size - 41, size - 41, -1, -1],
  ];
  albedoCtx.strokeStyle = 'rgba(244, 224, 174, 0.78)';
  albedoCtx.fillStyle = 'rgba(244, 224, 174, 0.84)';
  albedoCtx.lineWidth = 1.6;
  for (const [cx, cy, dx, dy] of corners) {
    albedoCtx.beginPath();
    albedoCtx.arc(cx + dx * 8, cy + dy * 8, 3.6, 0, Math.PI * 2);
    albedoCtx.fill();
    albedoCtx.beginPath();
    albedoCtx.moveTo(cx + dx * 16, cy + dy * 4);
    albedoCtx.quadraticCurveTo(cx + dx * 4, cy + dy * 4, cx + dx * 4, cy + dy * 16);
    albedoCtx.stroke();
  }

  albedoCtx.textAlign = 'center';
  albedoCtx.textBaseline = 'middle';

  // Top banner: Wintermarkt 1898 with subtle hand-lettered italic serif elegance
  albedoCtx.fillStyle = '#f5dea6';
  albedoCtx.font = 'bold 26px Georgia, "Times New Roman", serif';
  albedoCtx.fillText('✦  WINTERMARKT 1898  ✦', size * 0.5, 76);

  // Ornamental Victorian laurel divider
  albedoCtx.strokeStyle = 'rgba(246, 223, 170, 0.65)';
  albedoCtx.lineWidth = 1.5;
  albedoCtx.beginPath();
  albedoCtx.moveTo(76, 102);
  albedoCtx.lineTo(size * 0.5 - 24, 102);
  albedoCtx.moveTo(size * 0.5 + 24, 102);
  albedoCtx.lineTo(size - 76, 102);
  albedoCtx.stroke();
  albedoCtx.fillStyle = '#f5d48c';
  albedoCtx.font = 'italic 16px Georgia, "Times New Roman", serif';
  albedoCtx.fillText('1898', size * 0.5, 102);

  // Nostalgic handwritten-style headline specialties
  albedoCtx.fillStyle = '#fbf3de';
  albedoCtx.font = 'italic bold 22px Georgia, "Times New Roman", serif';
  albedoCtx.fillText('Spezialitäten aus dem Wintermarkt', size * 0.5, 136);

  // Classic 1898 German Christmas market menu items (Glühwein, Maroni, Lebkuchen, Bratwurst)
  const entries: ReadonlyArray<{ item: string; note: string; price: string }> = [
    { item: 'Glühwein', note: 'Heißer Gewürzwein', price: '40 Pf' },
    { item: 'Maroni', note: 'Frisch geröstet', price: '25 Pf' },
    { item: 'Lebkuchen', note: 'Nürnberger Art', price: '30 Pf' },
    { item: 'Bratwurst', note: 'Vom Buchenholzrost', price: '45 Pf' },
    { item: 'Heisse Schokolade', note: 'Mit Sahnehaube', price: '35 Pf' },
  ];

  entries.forEach((entry, idx) => {
    const rowY = 186 + idx * 50;
    albedoCtx.textAlign = 'left';
    albedoCtx.fillStyle = '#f8f0dc';
    albedoCtx.font = 'italic bold 22px Georgia, "Times New Roman", serif';
    albedoCtx.fillText(entry.item, 62, rowY);

    albedoCtx.fillStyle = 'rgba(232, 222, 198, 0.72)';
    albedoCtx.font = 'italic 14px Georgia, "Times New Roman", serif';
    albedoCtx.fillText(entry.note, 64, rowY + 18);

    albedoCtx.textAlign = 'right';
    albedoCtx.fillStyle = '#f5d48a';
    albedoCtx.font = 'bold 21px Georgia, "Times New Roman", serif';
    albedoCtx.fillText(entry.price, size - 62, rowY + 3);

    if (idx < entries.length - 1) {
      albedoCtx.strokeStyle = 'rgba(240, 232, 212, 0.22)';
      albedoCtx.lineWidth = 1;
      albedoCtx.setLineDash([3, 6]);
      albedoCtx.beginPath();
      albedoCtx.moveTo(62, rowY + 30);
      albedoCtx.lineTo(size - 62, rowY + 30);
      albedoCtx.stroke();
      albedoCtx.setLineDash([]);
    }
  });

  // Footer flourish
  albedoCtx.textAlign = 'center';
  albedoCtx.fillStyle = 'rgba(246, 223, 170, 0.82)';
  albedoCtx.font = 'italic 16px Georgia, "Times New Roman", serif';
  albedoCtx.fillText('~ Frisch & Heiß · Frohe Weihnachten 1898 ~', size * 0.5, 456);
  albedoCtx.restore();

  // Modulate bright chalk strokes with dusty slate grain so text reads like authentic hand-rubbed chalk!
  const finalImg = albedoCtx.getImageData(0, 0, size, size);
  const finalPixels = finalImg.data;
  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    for (let x = 0; x < size; x++) {
      const i = rowOff + x;
      const o = i * 4;
      const lum = (finalPixels[o] * 0.3 + finalPixels[o + 1] * 0.59 + finalPixels[o + 2] * 0.11) / 255;
      if (lum > 0.34) {
        const u = x * invSize;
        const chalkTooth = 0.78 + periodicValueNoise(u, v, 128, 128, 1171) * 0.26;
        finalPixels[o] = (clamp(finalPixels[o] * chalkTooth, 0, 255) + 0.5) | 0;
        finalPixels[o + 1] = (clamp(finalPixels[o + 1] * chalkTooth, 0, 255) + 0.5) | 0;
        finalPixels[o + 2] = (clamp(finalPixels[o + 2] * chalkTooth, 0, 255) + 0.5) | 0;
        height[i] = clamp01(height[i] + (lum - 0.34) * 0.12);
        roughness[i] = clamp(roughness[i] + 0.04, 0.72, 0.97);
      }
    }
  }
  albedoCtx.putImageData(finalImg, 0, 0);

  return {
    albedo: finalizeTexture(albedoCanvas, true, THREE.ClampToEdgeWrapping),
    normal: createDownsampledSobelNormalTexture(height, size, size, 256, 256, 2.0, THREE.ClampToEdgeWrapping),
    roughness: createDownsampledGrayscaleTexture(roughness, size, size, 256, 256, THREE.ClampToEdgeWrapping),
  };
}

/** Oriented 2D box signed distance (< 0 inside box, > 0 outside) in world XZ coordinates. */
function sdOrientedBox2D(
  px: number,
  pz: number,
  cx: number,
  cz: number,
  cosYaw: number,
  sinYaw: number,
  halfW: number,
  halfD: number,
): number {
  const dx = px - cx;
  const dz = pz - cz;
  const lx = dx * cosYaw - dz * sinYaw;
  const lz = dx * sinYaw + dz * cosYaw;
  const qx = Math.abs(lx) - halfW;
  const qz = Math.abs(lz) - halfD;
  const ox = qx > 0 ? qx : 0;
  const oz = qz > 0 ? qz : 0;
  const inside = qx > qz ? qx : qz;
  return Math.sqrt(ox * ox + oz * oz) + (inside < 0 ? inside : 0);
}

/** Squared distance from 2D point (px, pz) to segment (ax, az)-(bx, bz). */
function distSqToSegment2D(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number,
): number {
  const abx = bx - ax;
  const abz = bz - az;
  const apx = px - ax;
  const apz = pz - az;
  const denom = abx * abx + abz * abz;
  const t = denom > 1e-6 ? clamp01((apx * abx + apz * abz) / denom) : 0;
  const dx = px - (ax + abx * t);
  const dz = pz - (az + abz * t);
  return dx * dx + dz * dz;
}

/**
 * 15. Baked Plaza Warm Bounce GI & Contact Ambient Occlusion Map (512x512 linear DataTexture).
 * Covers the 60m x 60m town square: x in [-30, 30], z in [-30, 30], u = (x + 30) / 60, v = (z + 30) / 60.
 *   - RGB: Soft baked warm tungsten & fire-pit bounce radiance across all stalls, tree, braziers & 12 streetlamps.
 *   - A:   Contact Ambient Occlusion (1.0 = open snow/plaza, 0.28 = deep grounded contact shadow).
 * Uses straight RGBA DataTexture (flipY = false, NoColorSpace) for lossless alpha-channel precision across WebGPU & WebGL2.
 */
function buildPlazaLightAOTexture(): THREE.DataTexture {
  const size = 512;
  const data = new Uint8Array(size * size * 4);
  const invSize = 1 / size;

  interface StallSpec {
    x: number;
    z: number;
    cosY: number;
    sinY: number;
    halfW: number;
    halfD: number;
    frontX: number;
    frontZ: number;
    r: number;
    g: number;
    b: number;
    intensity: number;
    radius: number;
  }

  const rawStalls: ReadonlyArray<{
    x: number;
    z: number;
    yaw: number;
    w: number;
    d: number;
    rgb: [number, number, number];
    intensity: number;
    radius: number;
  }> = [
    // Stall 1 — Glühwein & Hot Cocoa Tavern
    { x: -11.5, z: -5.5, yaw: Math.atan2(11.5, 5.5), w: 4.4, d: 2.8, rgb: [1.0, 0.6, 0.23], intensity: 0.92, radius: 7.4 },
    // Stall 2 — Glasbläserei Ornaments
    { x: -7.5, z: -12.5, yaw: Math.atan2(7.5, 12.5), w: 4.2, d: 2.7, rgb: [1.0, 0.72, 0.36], intensity: 0.86, radius: 7.0 },
    // Stall 3 — Holzspielzeug & Carousel
    { x: 7.5, z: -12.5, yaw: Math.atan2(-7.5, 12.5), w: 4.2, d: 2.7, rgb: [1.0, 0.66, 0.29], intensity: 0.86, radius: 7.0 },
    // Stall 4 — Maroni & Lebkuchen Bakery
    { x: 11.5, z: -5.5, yaw: Math.atan2(-11.5, 5.5), w: 4.4, d: 2.8, rgb: [1.0, 0.62, 0.25], intensity: 0.9, radius: 7.4 },
    // Stall 5 — Winterlaternen & Beeswax Candles (extra lush golden glow)
    { x: -11.0, z: 7.0, yaw: Math.atan2(11.0, -7.0), w: 4.2, d: 2.7, rgb: [1.0, 0.64, 0.24], intensity: 1.08, radius: 8.2 },
    // Stall 6 — Winterbahn Ticket Kiosk
    { x: 12.5, z: 13.5, yaw: 0, w: 4.6, d: 2.6, rgb: [1.0, 0.68, 0.31], intensity: 0.88, radius: 7.2 },
  ];

  const stalls: StallSpec[] = rawStalls.map((s) => {
    const cosY = Math.cos(s.yaw);
    const sinY = Math.sin(s.yaw);
    return {
      x: s.x,
      z: s.z,
      cosY,
      sinY,
      halfW: s.w * 0.5,
      halfD: s.d * 0.5,
      frontX: s.x + sinY * (s.d * 0.5 + 1.1),
      frontZ: s.z + cosY * (s.d * 0.5 + 1.1),
      r: s.rgb[0],
      g: s.rgb[1],
      b: s.rgb[2],
      intensity: s.intensity,
      radius: s.radius,
    };
  });

  // 4 Wrought-iron fire baskets + Stall 4 chestnut brazier (rich fiery orange-amber glow)
  const fireSources: ReadonlyArray<{ x: number; z: number; radius: number; intensity: number; baseR: number }> = [
    { x: -6.2, z: -2.6, radius: 6.4, intensity: 1.18, baseR: 0.58 },
    { x: 6.2, z: -2.6, radius: 6.4, intensity: 1.18, baseR: 0.58 },
    { x: -5.8, z: 5.4, radius: 6.4, intensity: 1.18, baseR: 0.58 },
    { x: 6.0, z: 8.2, radius: 6.4, intensity: 1.18, baseR: 0.58 },
    { x: 8.9, z: -4.2, radius: 5.8, intensity: 1.08, baseR: 0.55 }, // Stall 4 Maroni brazier
  ];

  // Ring of 12 Victorian streetlamps + 3 Winterbahn station platform canopy lanterns
  const lampSources: ReadonlyArray<{ x: number; z: number; radius: number; intensity: number; hasPost: boolean }> = [
    { x: -5.6, z: -5.6, radius: 5.5, intensity: 0.58, hasPost: true },
    { x: 0.0, z: -7.8, radius: 5.5, intensity: 0.58, hasPost: true },
    { x: 5.6, z: -5.6, radius: 5.5, intensity: 0.58, hasPost: true },
    { x: -15.8, z: -9.8, radius: 6.0, intensity: 0.64, hasPost: true },
    { x: 15.8, z: -9.8, radius: 6.0, intensity: 0.64, hasPost: true },
    { x: -16.2, z: 1.2, radius: 6.0, intensity: 0.64, hasPost: true },
    { x: 16.2, z: 1.2, radius: 6.0, intensity: 0.64, hasPost: true },
    { x: -5.6, z: 8.8, radius: 5.6, intensity: 0.6, hasPost: true },
    { x: 4.8, z: 12.6, radius: 5.6, intensity: 0.6, hasPost: true },
    { x: 17.8, z: 13.8, radius: 5.8, intensity: 0.62, hasPost: true },
    { x: -15.5, z: 12.2, radius: 6.0, intensity: 0.64, hasPost: true },
    { x: 0.0, z: 14.2, radius: 5.8, intensity: 0.62, hasPost: true },
    // Winterbahn station canopy overhead pools along x in [7.5, 17.5], z ~ 16.5
    { x: 9.0, z: 16.4, radius: 5.4, intensity: 0.68, hasPost: false },
    { x: 12.5, z: 16.4, radius: 5.8, intensity: 0.78, hasPost: false },
    { x: 16.0, z: 16.4, radius: 5.4, intensity: 0.68, hasPost: false },
  ];

  // Grounded circular prop clusters (snowmen, firewood piles, pub barrels, signposts, canopy posts, switchbox)
  const s1Cos = stalls[0].cosY;
  const s1Sin = stalls[0].sinY;
  const propAOList: ReadonlyArray<{ x: number; z: number; innerR: number; outerR: number; minAO: number }> = [
    // Snowmen
    { x: 3.8, z: -11.2, innerR: 0.42, outerR: 1.15, minAO: 0.42 },
    { x: -13.8, z: 3.2, innerR: 0.42, outerR: 1.15, minAO: 0.42 },
    { x: -4.2, z: 12.6, innerR: 0.42, outerR: 1.15, minAO: 0.42 },
    // Firewood piles
    { x: -14.6, z: -6.2, innerR: 0.62, outerR: 1.45, minAO: 0.36 },
    { x: 14.6, z: -6.2, innerR: 0.62, outerR: 1.45, minAO: 0.36 },
    { x: -14.0, z: 7.6, innerR: 0.62, outerR: 1.45, minAO: 0.36 },
    { x: 8.2, z: 11.4, innerR: 0.62, outerR: 1.45, minAO: 0.36 },
    // Signposts & tree switchbox
    { x: -3.6, z: 5.2, innerR: 0.18, outerR: 0.68, minAO: 0.54 },
    { x: 4.2, z: -6.4, innerR: 0.18, outerR: 0.68, minAO: 0.54 },
    { x: 0.0, z: 3.6, innerR: 0.28, outerR: 0.85, minAO: 0.44 },
    // Station canopy iron posts
    { x: 8.3, z: 16.95, innerR: 0.16, outerR: 0.62, minAO: 0.48 },
    { x: 11.0, z: 16.95, innerR: 0.16, outerR: 0.62, minAO: 0.48 },
    { x: 14.0, z: 16.95, innerR: 0.16, outerR: 0.62, minAO: 0.48 },
    { x: 16.7, z: 16.95, innerR: 0.16, outerR: 0.62, minAO: 0.48 },
    // Stall 1 outdoor pub barrels (local [-2.85,1.45], [-2.35,2.75], [2.85,2.45])
    { x: -11.5 + -2.85 * s1Cos + 1.45 * s1Sin, z: -5.5 - -2.85 * s1Sin + 1.45 * s1Cos, innerR: 0.34, outerR: 0.92, minAO: 0.44 },
    { x: -11.5 + -2.35 * s1Cos + 2.75 * s1Sin, z: -5.5 - -2.35 * s1Sin + 2.75 * s1Cos, innerR: 0.34, outerR: 0.92, minAO: 0.44 },
    { x: -11.5 + 2.85 * s1Cos + 2.45 * s1Sin, z: -5.5 - 2.85 * s1Sin + 2.45 * s1Cos, innerR: 0.34, outerR: 0.92, minAO: 0.44 },
    // North Town Gate Clock Tower foundation
    { x: 0.0, z: -27.2, innerR: 2.2, outerR: 4.0, minAO: 0.28 },
  ];

  // Canonical 32-point closed narrow-gauge railway track loop (matches track_spline.json)
  const trackPts: ReadonlyArray<[number, number]> = [
    [-4.5, -18.47], [-11.8, -18.5], [-16.7, -18.5], [-20.2, -17.53],
    [-22.7, -14.95], [-23.6, -11.45], [-23.6, -4.15], [-23.6, 3.12],
    [-23.6, 10.42], [-22.56, 13.87], [-19.94, 16.35], [-16.43, 17.2],
    [-11.59, 16.79], [-7.95, 16.57], [-4.33, 16.97], [-0.83, 18.0],
    [3.99, 18.5], [8.85, 18.5], [12.5, 18.5], [16.15, 18.5],
    [19.71, 17.92], [22.47, 15.6], [23.6, 10.96], [23.6, 3.66],
    [23.6, -3.63], [23.6, -10.93], [22.94, -14.48], [19.56, -17.84],
    [16.01, -18.5], [11.15, -18.5], [5.07, -18.5], [0.27, -17.76],
  ];

  for (let iz = 0; iz < size; iz++) {
    const v = (iz + 0.5) * invSize;
    const wz = v * 60.0 - 30.0;
    const absZ = Math.abs(wz);
    const rowOff = iz * size;

    for (let ix = 0; ix < size; ix++) {
      const u = (ix + 0.5) * invSize;
      const wx = u * 60.0 - 30.0;
      const absX = Math.abs(wx);

      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let ao = 1.0;

      // 1) Central 14m Hero Christmas Tree (0, 0) — smooth broad golden fairy-light halo & planter contact AO
      const treeRSq = wx * wx + wz * wz;
      if (treeRSq < 256.0) {
        const treeR = Math.sqrt(treeRSq);
        // Octagonal planter base (r ~ 3.4m) + soft lower evergreen bough overhang shadow out to r ~ 5.0m
        const planterAO = lerp(0.28, 1.0, smoothstep(3.15, 4.15, treeR));
        const canopyAO = lerp(0.76, 1.0, smoothstep(3.4, 5.4, treeR));
        const treeAO = planterAO < canopyAO ? planterAO : canopyAO;
        if (treeAO < ao) ao = treeAO;

        // Smooth Gaussian-like warm 2550K fairy-light bath across the central promenade (no sharp circular disc)
        const treeEnv = 1 - smoothstep(3.0, 15.8, treeR);
        const treePhys = 1 / (1 + (treeR / 6.8) * (treeR / 6.8));
        const underPlanterAtten = smoothstep(2.6, 4.0, treeR) * 0.52 + 0.48;
        const treeGlow = treeEnv * treePhys * underPlanterAtten * 0.88;
        rSum += treeGlow * 1.0;
        gSum += treeGlow * 0.72;
        bSum += treeGlow * 0.34;
      }

      // 2) All 6 Market Stalls — broad soft directional warm tungsten pools + crisp oriented-box contact AO
      for (let i = 0; i < stalls.length; i++) {
        const st = stalls[i];
        const dxCenter = wx - st.x;
        const dzCenter = wz - st.z;
        const distCenterSq = dxCenter * dxCenter + dzCenter * dzCenter;

        const softRadius = st.radius * 1.24;
        const maxR = softRadius + 3.2;
        if (distCenterSq < maxR * maxR) {
          // Oriented footprint contact AO
          const boxSdf = sdOrientedBox2D(
            wx,
            wz,
            st.x,
            st.z,
            st.cosY,
            st.sinY,
            st.halfW,
            st.halfD,
          );
          if (boxSdf < 1.15) {
            const stAO = lerp(0.28, 1.0, smoothstep(-0.15, 1.1, boxSdf));
            if (stAO < ao) ao = stAO;
          }

          // Smooth physical inverse-square-like front pool (softens harsh bullseye edge while keeping warm richness)
          const dfx = wx - st.frontX;
          const dfz = wz - st.frontZ;
          const frontDistSq = dfx * dfx + dfz * dfz;
          const radSq = softRadius * softRadius;
          if (frontDistSq < radSq) {
            const frontDist = Math.sqrt(frontDistSq);
            const env = 1 - smoothstep(softRadius * 0.12, softRadius, frontDist);
            const phys = 1 / (1 + (frontDist / (st.radius * 0.56)) * (frontDist / (st.radius * 0.56)));
            const localZ = dxCenter * st.sinY + dzCenter * st.cosY;
            const backWallShadow = smoothstep(-st.halfD - 0.6, 0.35, localZ);
            const gVal = env * phys * st.intensity * 0.76 * (0.2 + backWallShadow * 0.8);
            rSum += gVal * st.r;
            gSum += gVal * st.g;
            bSum += gVal * st.b;
          }

          // Broad eave ambient halo smoothly connecting stall perimeter to plaza
          if (distCenterSq < 36.0) {
            const distC = Math.sqrt(distCenterSq);
            const eaveT = 1 - distC / 6.0;
            const eaveGlow = eaveT * eaveT * 0.22 * st.intensity;
            rSum += eaveGlow * st.r;
            gSum += eaveGlow * st.g;
            bSum += eaveGlow * st.b;
          }
        }
      }

      // 3) Winterbahn Station Boarding Platform (x in [7.5, 17.5], z in [15.4, 17.6]) contact AO
      if (wx > 6.2 && wx < 18.8 && wz > 14.0 && wz < 19.0) {
        const platSdf = sdOrientedBox2D(wx, wz, 12.5, 16.5, 1.0, 0.0, 5.0, 1.1);
        if (platSdf < 0.95) {
          const platAO = lerp(0.32, 1.0, smoothstep(-0.1, 0.92, platSdf));
          if (platAO < ao) ao = platAO;
        }
      }

      // 4) 4 Fire Baskets + Stall 4 Chestnut Brazier — soft painterly 2050K ember pools (zero circular hotspot disc)
      for (let i = 0; i < fireSources.length; i++) {
        const fp = fireSources[i];
        const dx = wx - fp.x;
        const dz = wz - fp.z;
        const dSq = dx * dx + dz * dz;
        const softR = fp.radius * 1.25;
        const radSq = softR * softR;
        if (dSq < radSq) {
          const d = Math.sqrt(dSq);
          const env = 1 - smoothstep(softR * 0.1, softR, d);
          const phys = 1 / (1 + (d / 2.55) * (d / 2.55));
          const fireGlow = env * phys * fp.intensity * 0.82;
          rSum += fireGlow * 1.0;
          gSum += fireGlow * 0.46;
          bSum += fireGlow * 0.13;

          if (d < 1.3) {
            const baseAO = lerp(0.36, 1.0, smoothstep(fp.baseR * 0.75, 1.25, d));
            if (baseAO < ao) ao = baseAO;
          }
        }
      }

      // 5) 12 Victorian Streetlamps & Station Canopy Pools — broad soft overlapping lantern wash + pedestal AO
      for (let i = 0; i < lampSources.length; i++) {
        const lp = lampSources[i];
        const dx = wx - lp.x;
        const dz = wz - lp.z;
        const dSq = dx * dx + dz * dz;
        const softR = lp.radius * 1.28;
        const radSq = softR * softR;
        if (dSq < radSq) {
          const d = Math.sqrt(dSq);
          const env = 1 - smoothstep(softR * 0.1, softR, d);
          const phys = 1 / (1 + (d / 3.1) * (d / 3.1));
          const lampGlow = env * phys * lp.intensity * 0.72;
          rSum += lampGlow * 1.0;
          gSum += lampGlow * 0.68;
          bSum += lampGlow * 0.32;

          if (lp.hasPost && d < 0.98) {
            const postAO = lerp(0.42, 1.0, smoothstep(0.28, 0.92, d));
            if (postAO < ao) ao = postAO;
          }
        }
      }

      // 6) Grounded prop clusters (snowmen, firewood piles, barrels, signposts, canopy posts, clock tower)
      for (let i = 0; i < propAOList.length; i++) {
        const pr = propAOList[i];
        const dx = wx - pr.x;
        const dz = wz - pr.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < pr.outerR * pr.outerR) {
          const d = Math.sqrt(dSq);
          const propAO = lerp(pr.minAO, 1.0, smoothstep(pr.innerR, pr.outerR, d));
          if (propAO < ao) ao = propAO;
        }
      }

      // 7) Perimeter Building Foundations (|x| > 26.5 || |z| > 26.5) AO + soft warm facade window spill
      const edgeDist = absX > absZ ? absX : absZ;
      if (edgeDist > 21.5) {
        // Foundation contact shadow along the 24 perimeter townhouse walls
        const perimAO = lerp(1.0, 0.28, smoothstep(24.4, 26.8, edgeDist));
        if (perimAO < ao) ao = perimAO;

        // Soft warm townhouse ground-floor window bounce spilling ~4m inward onto snowbanks
        const facadeSpill = smoothstep(21.8, 25.8, edgeDist) * (1 - smoothstep(26.4, 29.2, edgeDist));
        if (facadeSpill > 0) {
          const alongCoord = absX > absZ ? wz : wx;
          const bayMod = 0.55 + 0.45 * (Math.sin(alongCoord * 0.82) * 0.5 + 0.5);
          const winBounce = facadeSpill * bayMod * 0.28;
          rSum += winBounce * 1.0;
          gSum += winBounce * 0.62;
          bSum += winBounce * 0.24;
        }
      }

      // 8) Narrow-Gauge Track Ballast Ribbon subtle contact grounding (skip interior plaza fast)
      if (absX > 15.2 || absZ > 15.0) {
        let minTrackSq = 9.0;
        for (let i = 0; i < trackPts.length; i++) {
          const a = trackPts[i];
          const b = trackPts[(i + 1) % trackPts.length];
          const dSq = distSqToSegment2D(wx, wz, a[0], a[1], b[0], b[1]);
          if (dSq < minTrackSq) minTrackSq = dSq;
        }
        if (minTrackSq < 2.25) {
          const td = Math.sqrt(minTrackSq);
          const ballastAO = lerp(0.76, 1.0, smoothstep(0.42, 1.45, td));
          ao *= ballastAO;
        }
      }

      // Hue-preserving luminance shoulder compression so overlapping warm pools & fire cores
      // blend seamlessly without clipping Red or shifting 2000K fire-amber toward flat yellow
      const maxC = rSum > gSum ? (rSum > bSum ? rSum : bSum) : (gSum > bSum ? gSum : bSum);
      const compress = maxC > 0 ? 1.0 / (1.0 + maxC * 0.62) : 0;
      const rEnc = clamp01(rSum * compress);
      const gEnc = clamp01(gSum * compress);
      const bEnc = clamp01(bSum * compress);
      const aoFinal = clamp(ao, 0.28, 1.0);

      const o = (rowOff + ix) * 4;
      data[o] = (rEnc * 255 + 0.5) | 0;
      data[o + 1] = (gEnc * 255 + 0.5) | 0;
      data[o + 2] = (bEnc * 255 + 0.5) | 0;
      data[o + 3] = (aoFinal * 255 + 0.5) | 0;
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.flipY = false;
  tex.anisotropy = DEFAULT_ANISOTROPY;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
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
  const invWidth = 1 / width;
  const invHeight = 1 / height;
  for (let y = 0; y < height; y++) {
    const v = y * invHeight;
    const rowOff = y * width;
    const plankEdge = Math.min(Math.abs(v - 0.33), Math.abs(v - 0.67));
    const plankSeamScale = lerp(0.58, 1.0, smoothstep(0.005, 0.018, plankEdge));
    const vigY = (v - 0.5) * 1.25;
    const vigYSq = vigY * vigY;

    for (let x = 0; x < width; x++) {
      const u = x * invWidth;
      const grain = periodicFbm(u, v, 4, 24, 3, seed + 17);
      const distress = periodicFbm(u, v, 8, 6, 3, seed + 53);
      const vigX = (u - 0.5) * 1.1;
      const vignette = 1 - clamp01(Math.sqrt(vigX * vigX + vigYSq) * 0.45);

      const shade = (0.78 + grain * 0.28 + (distress - 0.5) * 0.14) * vignette * plankSeamScale;
      // Deep Bavarian burgundy-walnut painted timber
      const o = (rowOff + x) * 4;
      out[o] = (clamp(64 * shade, 0, 255) + 0.5) | 0;
      out[o + 1] = (clamp(28 * shade, 0, 255) + 0.5) | 0;
      out[o + 2] = (clamp(22 * shade, 0, 255) + 0.5) | 0;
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

  const tex = finalizeTexture(canvas, true, THREE.ClampToEdgeWrapping);
  const artUrl = resolveNanoBananaSignUrl(title);
  if (artUrl) {
    const pending = hydrateCanvasTextureFromUrl(tex, artUrl).finally(() => {
      pendingSignHydrations.delete(pending);
    });
    pendingSignHydrations.add(pending);
  }
  return tex;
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
  // Reuse three 1024x1024 scratch Float32Arrays across all builders and drop on return (zero leaks)
  const scratchHeight = new Float32Array(1024 * 1024);
  const scratchRoughness = new Float32Array(1024 * 1024);
  const scratchAux = new Float32Array(1024 * 1024);

  const cobblestone = buildCobblestoneTextures(scratchHeight, scratchRoughness, scratchAux);
  const snow = buildSnowTextures(scratchHeight, scratchRoughness);
  const spruceTimber = buildSpruceTimberTextures(scratchHeight, scratchRoughness);
  const shingleRoof = buildShingleRoofTextures(scratchHeight, scratchRoughness);
  const fachwerkWall = buildFachwerkTextures(scratchHeight, scratchRoughness);
  const castIron = buildCastIronTextures(scratchHeight, scratchRoughness);
  const brushedBrass = buildBrushedBrassTextures(scratchHeight, scratchRoughness);
  const firBark = buildFirBarkTextures(scratchHeight, scratchRoughness);
  const firNeedles = buildFirNeedlesTextures(scratchHeight, scratchRoughness);
  const gravelBallast = buildGravelBallastTextures(scratchHeight, scratchRoughness);
  const coal = buildCoalTextures(scratchHeight, scratchRoughness);
  const fabric = buildFabricTextures(scratchHeight, scratchRoughness);
  const frostedWindow = buildFrostedWindowTextures(scratchHeight, scratchRoughness);
  const chalkboard = buildChalkboardTextures(scratchHeight, scratchRoughness);
  const plazaLightAO = buildPlazaLightAOTexture();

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
    plazaLightAO,
    dispose(): void {
      for (const set of allSets) {
        disposeTextureSet(set);
      }
      plazaLightAO.dispose();
    },
  };
}
