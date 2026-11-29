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
 * 1. Wet Dark Granite & Basalt Cobblestones (1024x1024) — Seamless European Bogenpflaster
 * arched-fan paving with hand-chipped bevels, quartz/mica mineral grain, deep damp mortar & subtle rime.
 */
function buildCobblestoneTextures(
  height: Float32Array,
  roughness: Float32Array,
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
  const mortarPx = 6.0;
  const halfSize = size * 0.5;
  const invSize = 1 / size;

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

      // Multi-scale organic warp + hand-split edge chipping so dressed setts look hand-hewn
      const warpX = (periodicFbm(u, v, 16, 16, 2, 17) - 0.5) * 7.8;
      const warpY = (periodicFbm(u, v, 16, 16, 2, 41) - 0.5) * 7.8;
      const wx = x + warpX;
      const wy = y + warpY;

      // Translation-invariant toroidal selection: reject dyUp >= bestDy and rSq > archRadiusSq before sqrt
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

      // Roughly square ~54px hand-dressed granite/basalt setts along each arch ring
      const stonesInRing = stonesInRingLut[ringIdx];
      const stagger = (ringIdx & 1) * 0.5;
      const arcCoord = (theta / Math.PI + 0.5) * stonesInRing + stagger;
      const stoneIdx = Math.floor(arcCoord);
      const stoneFrac = arcCoord - stoneIdx;

      const stoneArcWidth = stoneArcWidthLut[ringIdx];
      const distEdgeR = (ringFrac < 1 - ringFrac ? ringFrac : 1 - ringFrac) * dr;
      const distEdgeA = (stoneFrac < 1 - stoneFrac ? stoneFrac : 1 - stoneFrac) * stoneArcWidth;

      // Micro-chipping along dressed sett bevels (skip deep inside smooth cobble crowns)
      const nearBevel = distEdgeR < mortarPx + 17.5 || distEdgeA < mortarPx + 17.5;
      let chipNoise = 0.5;
      let effEdgeR = distEdgeR;
      let effEdgeA = distEdgeA;
      if (nearBevel) {
        chipNoise = periodicFbm(u, v, 48, 48, 2, 59);
        const chipJitter = (chipNoise - 0.5) * 4.4;
        effEdgeR = distEdgeR + chipJitter;
        effEdgeA = distEdgeA - chipJitter * 0.85;
      }

      // Rounded & chipped cobble corner distance
      const cornerR = mortarPx + 8.5 - effEdgeR;
      const cornerA = mortarPx + 8.5 - effEdgeA;
      let cornerCut = 0;
      if (cornerR > 0 || cornerA > 0) {
        const cr = cornerR > 0 ? cornerR : 0;
        const ca = cornerA > 0 ? cornerA : 0;
        cornerCut = Math.sqrt(cr * cr + ca * ca);
      }
      const edgeDist = effEdgeR < effEdgeA ? effEdgeR : effEdgeA;
      const stoneMask =
        smoothstep(mortarPx * 0.52, mortarPx + 4.8, edgeDist) *
        (1 - smoothstep(7.8, 14.5, cornerCut));

      const stoneSeed = hash3i(bestFanId, ringIdx, stoneIdx, 911);
      const stoneHue = hash3i(bestFanId, ringIdx, stoneIdx, 313);
      const stoneWet = hash3i(bestFanId, ringIdx, stoneIdx, 709);

      // Multi-scale mineral grain, quartz/mica flecks & wet surface variation
      const graniteFbm = periodicFbm(u, v, 32, 32, 3, 193);
      const feldsparSpeck = periodicValueNoise(u, v, 128, 128, 547);
      const quartzPin = periodicValueNoise(u, v, 256, 256, 607);
      const moistureMacro = periodicFbm(u, v, 4, 4, 2, 811);
      const wetness = clamp01(0.38 + moistureMacro * 0.44 + (stoneWet - 0.5) * 0.24);

      // Steep chipped bevel shoulder + domed worn sett crown + subtle per-stone tilt
      const domeR = Math.sin(ringFrac * Math.PI);
      const domeA = Math.sin(stoneFrac * Math.PI);
      const domeRaw = clamp01(domeR * domeA);
      const dome = Math.sqrt(domeRaw); // fast crisp rounded bevel shoulder (approx pow 0.5)
      const bevelBand = smoothstep(mortarPx * 0.65, mortarPx + 6.5, edgeDist) *
        (1 - smoothstep(mortarPx + 5.5, mortarPx + 14.5, edgeDist));
      const tilt =
        ((stoneSeed - 0.5) * (stoneFrac - 0.5) + (stoneHue - 0.5) * (ringFrac - 0.5)) * 0.14;
      const microChisel = (graniteFbm - 0.5) * 0.14 + (feldsparSpeck - 0.5) * 0.055;
      const chipDivot = bevelBand * smoothstep(0.62, 0.92, chipNoise) * 0.11;
      const stoneCrownH = clamp01(0.54 + dome * 0.37 + tilt + microChisel - chipDivot);
      const mortarH = 0.03 + graniteFbm * 0.075 + feldsparSpeck * 0.025;
      height[pIdx] = lerp(mortarH, stoneCrownH, stoneMask);

      // Authentic European dark Alpine basalt / blue-grey granite / charcoal slate / iron porphyry
      let sr: number;
      let sg: number;
      let sb: number;
      if (stoneHue < 0.28) {
        // Wet blue-grey Alpine basalt
        sr = 46 + stoneSeed * 20;
        sg = 54 + stoneSeed * 22;
        sb = 66 + stoneSeed * 25;
      } else if (stoneHue < 0.58) {
        // Deep charcoal slate
        sr = 39 + stoneSeed * 20;
        sg = 42 + stoneSeed * 20;
        sb = 48 + stoneSeed * 22;
      } else if (stoneHue < 0.8) {
        // Classic speckled grey granite
        sr = 56 + stoneSeed * 22;
        sg = 58 + stoneSeed * 22;
        sb = 62 + stoneSeed * 23;
      } else {
        // Warm iron-tinted Alpine porphyry granite
        sr = 68 + stoneSeed * 22;
        sg = 56 + stoneSeed * 19;
        sb = 52 + stoneSeed * 18;
      }

      // Mineral grain + feldspar flecks + pinpoint quartz/mica sparkle + biotite dark specks
      const grainMod = 0.78 + graniteFbm * 0.36 + (feldsparSpeck - 0.5) * 0.14;
      const biotiteDark = 1 - smoothstep(0.16, 0.03, feldsparSpeck) * 0.28;
      const mica =
        smoothstep(0.84, 0.98, feldsparSpeck) * 20 +
        smoothstep(0.87, 0.99, quartzPin) * 38;
      const wetDark = lerp(1.0, 0.62, wetness);
      const crownAO = 0.72 + dome * 0.32;
      // Subtle pale fracture edge highlight on chipped bevels
      const chipHighlight = chipDivot * 115;
      sr = (sr * grainMod * biotiteDark + mica + chipHighlight) * wetDark * crownAO;
      sg = (sg * grainMod * biotiteDark + mica + chipHighlight * 1.02) * wetDark * crownAO;
      sb = (sb * grainMod * biotiteDark + mica * 1.1 + chipHighlight * 1.06) * wetDark * crownAO;

      // Deeply recessed dark damp sandy mortar crevices
      const mortarCreviceAO = 0.68 + smoothstep(0, mortarPx + 2.5, edgeDist) * 0.32;
      const mortarWet = lerp(1.0, 0.72, wetness);
      const mr = (17 + graniteFbm * 13 + feldsparSpeck * 4) * mortarWet * mortarCreviceAO;
      const mg = (19 + graniteFbm * 13 + feldsparSpeck * 4) * mortarWet * mortarCreviceAO;
      const mb = (24 + graniteFbm * 15 + feldsparSpeck * 5) * mortarWet * mortarCreviceAO;

      let outR = lerp(mr, sr, stoneMask);
      let outG = lerp(mg, sg, stoneMask);
      let outB = lerp(mb, sb, stoneMask);

      // Subtle crystalline frosty rime clinging selectively along cool stone bevel edges
      let rimeMask = 0;
      if (bevelBand > 0.02) {
        const rimeNoise = periodicFbm(u, v, 24, 24, 2, 739);
        rimeMask =
          bevelBand *
          smoothstep(0.46, 0.84, rimeNoise + (quartzPin - 0.5) * 0.22) *
          (1 - wetness * 0.65) *
          0.55;
        outR = lerp(outR, 198 + quartzPin * 34, rimeMask);
        outG = lerp(outG, 214 + quartzPin * 28, rimeMask);
        outB = lerp(outB, 234 + quartzPin * 18, rimeMask);
      }

      const o = pIdx * 4;
      albedo[o] = (clamp(outR, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(outG, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(outB, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Specular roughness: traffic-polished wet crowns 0.18..0.46, crisp rime edges, wet damp mortar 0.14..0.28
      const stoneRough =
        lerp(0.5, 0.18, wetness) +
        (graniteFbm - 0.5) * 0.12 -
        dome * 0.06 +
        chipDivot * 0.35;
      const mortarRough = lerp(0.32, 0.14, wetness);
      const baseRough = lerp(mortarRough, stoneRough, stoneMask);
      roughness[pIdx] = clamp(lerp(baseRough, 0.62, rimeMask), 0.12, 0.74);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 5.2),
    roughness: createGrayscaleTexture(roughness, size, size),
    height: createGrayscaleTexture(height, size, size),
  };
}

/** 2. Fresh Fluffy Snow (512x512) — Wind-sculpted sastrugi ripples & granular crystal noise. */
function buildSnowTextures(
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
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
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

/**
 * 3. Aged Rough-Hewn Alpine Spruce/Larch Timber (1024x1024) — Weathered chalet planks with organic
 * growth rings, amber/walnut stain variation, wrought-iron nail heads, tongue-and-groove seams & ledge frost.
 */
function buildSpruceTimberTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const plankCount = 6;
  const knots: ReadonlyArray<{ u: number; v: number; invRu: number; invRv: number }> = [
    { u: 0.22, v: 0.085, invRu: 1 / 0.052, invRv: 1 / 0.021 },
    { u: 0.74, v: 0.255, invRu: 1 / 0.046, invRv: 1 / 0.019 },
    { u: 0.41, v: 0.425, invRu: 1 / 0.042, invRv: 1 / 0.018 },
    { u: 0.58, v: 0.585, invRu: 1 / 0.058, invRv: 1 / 0.023 },
    { u: 0.85, v: 0.745, invRu: 1 / 0.044, invRv: 1 / 0.019 },
    { u: 0.16, v: 0.915, invRu: 1 / 0.05, invRv: 1 / 0.02 },
    { u: 0.64, v: 0.092, invRu: 1 / 0.036, invRv: 1 / 0.015 },
  ];

  // Nail parameters in UV space (radius ~0.0046 horizontally, scaled vertically by plankCount)
  const nailRu = 0.0048;
  const nailRv = 0.028; // in plankV [0..1]
  const invNailRu = 1 / nailRu;
  const invNailRv = 1 / nailRv;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const plankFloat = v * plankCount;
    const plankIdx = plankFloat | 0;
    const plankV = plankFloat - plankIdx;
    const plankRand = hash2i(plankIdx, 19, 307);
    const plankWarmth = hash2i(plankIdx, 47, 317);
    const buttU = hash2i(plankIdx, 73, 311);
    const midStudU = buttU >= 0.5 ? buttU - 0.5 : buttU + 0.5;

    // Tongue-and-groove horizontal bevel seam (deep recessed shadow + crisp upper bevel highlight)
    const horizEdge = plankV < 1 - plankV ? plankV : 1 - plankV;
    const plankGap = smoothstep(0.014, 0.068, horizEdge);
    const upperBevelLift = smoothstep(0.03, 0.075, plankV) * (1 - smoothstep(0.075, 0.13, plankV));
    const frostCreviceEdge = smoothstep(0.115, 0.012, plankV) * 0.92 + smoothstep(0.045, 0.01, 1 - plankV) * 0.45;
    const upperLedgeBias = plankV < 0.13 ? 0.24 : 0.0;

    // Plank-to-plank warm honey-amber / aged spruce / rich smoked walnut variation
    const plankShade = 0.78 + plankRand * 0.38;
    const amberShiftR = lerp(0.92, 1.14, plankWarmth);
    const amberShiftG = lerp(0.88, 1.06, plankWarmth);
    const amberShiftB = lerp(0.84, 0.96, plankWarmth);

    // Precompute vertical proximity to the two nail rows per plank (plankV = 0.24 and 0.76)
    const dvNailTop = (plankV - 0.24) * invNailRv;
    const dvNailBot = (plankV - 0.76) * invNailRv;
    const dvNailTopSq = dvNailTop * dvNailTop;
    const dvNailBotSq = dvNailBot * dvNailBot;
    const nearNailRow = dvNailTopSq < 2.25 || dvNailBotSq < 2.25;
    // Iron-oxide weather drip streak subtly trailing below each nail head
    const dripTop = plankV > 0.24 && plankV < 0.44 ? 1 - (plankV - 0.24) * 5.0 : 0;
    const dripBot = plankV > 0.76 && plankV < 0.96 ? 1 - (plankV - 0.76) * 5.0 : 0;
    const nailDripV = dripTop > dripBot ? dripTop : dripBot;

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Staggered vertical butt joint seam
      let buttDist = Math.abs(u - buttU);
      if (1 - buttDist < buttDist) buttDist = 1 - buttDist;
      const buttSeam = smoothstep(0.0022, 0.0085, buttDist);
      const seamMask = plankGap * buttSeam;

      // Wrought-iron nail heads flanking vertical butt joints & mid-span stud
      let nailMask = 0;
      let nailDimple = 0;
      let nailStreak = 0;
      if (nearNailRow || nailDripV > 0) {
        // 3 nail columns per plank: left of butt joint, right of butt joint, and mid-span stud
        let minDu = 1.0;
        const nU0 = buttU - 0.017;
        const nU1 = buttU + 0.017;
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

        if (minDu < nailRu * 2.2) {
          const sdu = minDu * invNailRu;
          const sduSq = sdu * sdu;
          if (nearNailRow) {
            const bestDvSq = dvNailTopSq < dvNailBotSq ? dvNailTopSq : dvNailBotSq;
            const nDistSq = sduSq + bestDvSq;
            if (nDistSq < 2.25) {
              const nDist = Math.sqrt(nDistSq);
              // Forged slightly squarish iron nail head + hammered wood dimple around collar
              nailMask = 1 - smoothstep(0.62, 0.96, nDist);
              nailDimple = (1 - smoothstep(0.7, 1.5, nDist)) * (1 - nailMask);
            }
          }
          if (nailDripV > 0 && sdu < 0.95) {
            nailStreak = nailDripV * (1 - sdu / 0.95) * 0.28;
          }
        }
      }

      // Deflect wood fibers organically around timber knots
      let knotDark = 0;
      let knotRing = 0;
      let knotDeflect = 0;
      for (let k = 0; k < knots.length; k++) {
        const kn = knots[k];
        let dv = v - kn.v;
        if (dv > 0.5) dv -= 1;
        else if (dv < -0.5) dv += 1;
        const sdv = dv * kn.invRv;
        const sdvSq = sdv * sdv;
        if (sdvSq >= 4.84) continue;

        let du = u - kn.u;
        if (du > 0.5) du -= 1;
        else if (du < -0.5) du += 1;
        const sdu = du * kn.invRu;
        const nrSq = sdu * sdu + sdvSq;
        if (nrSq < 4.84) {
          knotDeflect += Math.exp(-nrSq * 1.4) * (dv >= 0 ? 1 : -1) * 0.085;
          if (nrSq < 1.15) {
            const nr = Math.sqrt(nrSq);
            const kMask = 1 - smoothstep(0.18, 1.0, nr);
            if (kMask > knotDark) {
              knotDark = kMask;
              knotRing = Math.sin(nr * 19.0) * 0.5 + 0.5;
            }
          }
        }
      }

      // Anisotropic stretched spruce fibers, cathedral growth rings & fine longitudinal checks
      const grainWarp = periodicFbm(u + plankRand * 0.37, v, 4, 16, 3, 331);
      const ringCoord = (v + knotDeflect) * 30 + grainWarp * 4.1 + plankRand * 7.0;
      const ringSin = Math.sin(ringCoord * Math.PI * 2);
      const rings = ringSin * 0.5 + 0.5;
      // Sharp latewood growth band ridges
      const latewood = smoothstep(0.68, 0.95, rings);
      const fineFiber = periodicFbm(u, v, 8, 96, 3, 353);
      const microFiber = periodicValueNoise(u, v, 16, 256, 367);
      const weatherPatch = periodicFbm(u, v, 8, 8, 2, 379);
      const checkCrack = smoothstep(0.91, 0.99, periodicValueNoise(u, v, 4, 128, 389)) * 0.55;

      // Crystalline snow frost settled along horizontal plank ledges & tongue-and-groove crevices
      let creviceFrost = 0;
      let frostSpark = 0;
      if (frostCreviceEdge > 0.01) {
        const frostNoise = periodicFbm(u, v, 16, 16, 2, 401);
        frostSpark = periodicValueNoise(u, v, 192, 192, 419);
        creviceFrost =
          clamp01(frostCreviceEdge) *
          smoothstep(0.3, 0.72, frostNoise + upperLedgeBias + (frostSpark - 0.5) * 0.2);
      }

      const woodH =
        0.56 +
        rings * 0.14 -
        latewood * 0.04 +
        (fineFiber - 0.5) * 0.16 +
        (microFiber - 0.5) * 0.065 +
        upperBevelLift * 0.055 -
        knotDark * (0.14 - knotRing * 0.05) -
        checkCrack * 0.12 -
        nailDimple * 0.1 +
        (plankRand - 0.5) * 0.07;
      let finalH = lerp(0.08 + creviceFrost * 0.24, woodH, seamMask);
      if (nailMask > 0) {
        finalH = lerp(finalH, 0.74 + (microFiber - 0.5) * 0.04, nailMask);
      }
      height[pIdx] = clamp01(finalH);

      // Aged Alpine larch / weathered chalet spruce palette with plank-to-plank amber & walnut stain
      const grainMix = rings * 0.54 + fineFiber * 0.34 + microFiber * 0.12;
      let r = lerp(66, 122, grainMix) * plankShade * amberShiftR * (1 - latewood * 0.14);
      let g = lerp(43, 83, grainMix) * plankShade * amberShiftG * (1 - latewood * 0.16);
      let b = lerp(27, 54, grainMix) * plankShade * amberShiftB * (1 - latewood * 0.18);

      // Weathered silver-grey alpine patina, dark checking cracks, iron drip & ringed knots
      const patina = smoothstep(0.56, 0.9, weatherPatch) * 0.24;
      const knotFactor = 1 - knotDark * (0.56 - knotRing * 0.18);
      const crackDark = 1 - checkCrack * 0.45 - nailStreak - nailDimple * 0.22;
      r = lerp(r, 102, patina) * knotFactor * crackDark;
      g = lerp(g, 95, patina) * knotFactor * crackDark;
      b = lerp(b, 90, patina) * knotFactor * crackDark;

      // Dark forged wrought-iron nail heads
      if (nailMask > 0) {
        const ironHi = 0.85 + microFiber * 0.3;
        r = lerp(r, 34 * ironHi, nailMask);
        g = lerp(g, 36 * ironHi, nailMask);
        b = lerp(b, 41 * ironHi, nailMask);
      }

      // Recessed dark tongue-and-groove shadow + crisp crystalline ledge frost
      const creviceAO = lerp(0.26, 1.0, seamMask);
      r = lerp(r * creviceAO, 228 + frostSpark * 22, creviceFrost * 0.9);
      g = lerp(g * creviceAO, 238 + frostSpark * 16, creviceFrost * 0.92);
      b = lerp(b * creviceAO, 250 + frostSpark * 5, creviceFrost * 0.95);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      let woodRough =
        0.79 - rings * 0.11 + (fineFiber - 0.5) * 0.14 + patina * 0.09 + checkCrack * 0.14;
      if (nailMask > 0) {
        woodRough = lerp(woodRough, 0.42, nailMask);
      }
      roughness[pIdx] = clamp(lerp(woodRough, 0.54 - frostSpark * 0.1, creviceFrost), 0.36, 0.96);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 4.6),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/**
 * 4. Snow-Laden Roof Shingles (1024x1024) — Hand-split Alpine cedar shakes with deeper overlap
 * shadow relief, silver-brown weathered fibers, icy glaze drip edges & crisp drifted snow ridges.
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
    const bottomStep = smoothstep(0.992, 0.915, rowV);
    // Deeper cast shadow relief directly beneath the overlapping shake course above
    const topShadow = smoothstep(0.0, 0.28, rowV);
    const tuckFactor = smoothstep(0.26, 0.04, rowV);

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

      // Slight organic hand-split bottom lip variation + split edge roughness
      const lipOffset = (shingleRand - 0.5) * 0.1;
      const localV = clamp01(rowV + lipOffset);

      // Crisp dark side gap between hand-split cedar shakes
      const sideEdge = colU < 1 - colU ? colU : 1 - colU;
      const sideGap = smoothstep(0.02, 0.072, sideEdge);

      // Hand-split vertical cedar shake ridges & fibrous splinters
      const splitGrain = periodicFbm(u + shingleRand * 0.23, v, 64, 10, 3, 479);
      const splitCleft = periodicValueNoise(u + shingleTone * 0.17, v, 128, 16, 487);
      const frostBreakup = periodicFbm(u, v, 12, 12, 3, 491);
      const snowCrystal = periodicValueNoise(u, v, 256, 256, 509);

      // Crisp drifted pillow snow ridges clinging to shake drip ledges & tucked upper overlaps
      const lipSnow =
        smoothstep(0.64, 0.91, localV) *
        smoothstep(0.28, 0.64, frostBreakup + (shingleRand - 0.5) * 0.26);
      const tuckFrost = tuckFactor * smoothstep(0.34, 0.72, frostBreakup);
      const snowMask = clamp01(
        lipSnow * 0.94 > tuckFrost * 0.8 ? lipSnow * 0.94 : tuckFrost * 0.8,
      );

      // Translucent refrozen icy glaze band along exposed bottom drip edges
      const iceGlaze =
        smoothstep(0.8, 0.96, localV) *
        (1 - snowMask * 0.75) *
        smoothstep(0.25, 0.7, frostBreakup + 0.12);

      // Overlapping sloped shake heightfield with hand-split fibrous relief & pillowed snow ridges
      const splitRidge = (splitGrain - 0.5) * 0.16 + (splitCleft - 0.5) * 0.075;
      const slopeH = 0.22 + rowV * 0.6 + splitRidge;
      const snowPillow = snowMask * (0.14 + snowCrystal * 0.035);
      height[pIdx] = clamp01(
        slopeH * lerp(0.32, 1.0, sideGap) * lerp(0.45, 1.0, bottomStep) + snowPillow,
      );

      // Weathered Alpine silver-brown hand-split cedar shakes
      const shade =
        (0.72 + shingleTone * 0.4) *
        lerp(0.44, 1.0, topShadow) *
        lerp(0.42, 1.0, sideGap);
      const fiberMix = splitGrain * 0.72 + splitCleft * 0.28;
      let r = lerp(52, 88, fiberMix) * shade;
      let g = lerp(40, 68, fiberMix) * shade;
      let b = lerp(34, 58, fiberMix) * shade;

      // High-altitude weathered silver-grey cedar ridge fibers
      const silverMix = smoothstep(0.48, 0.88, fiberMix) * (0.18 + shingleSilver * 0.28);
      r = lerp(r, 114 * shade, silverMix);
      g = lerp(g, 112 * shade, silverMix);
      b = lerp(b, 110 * shade, silverMix);

      // Darken slightly with icy blue tint under refrozen drip-edge glaze
      r = lerp(r, r * 0.76 + 22, iceGlaze * 0.72);
      g = lerp(g, g * 0.82 + 34, iceGlaze * 0.72);
      b = lerp(b, b * 0.9 + 52, iceGlaze * 0.72);

      // Blend crisp drifted snow ridges with subtle cool shadow depth & crystal sparkle
      const snowShade = 0.92 + snowMask * 0.08;
      r = lerp(r, (230 + frostBreakup * 16 + (snowCrystal - 0.5) * 10) * snowShade, snowMask);
      g = lerp(g, (238 + frostBreakup * 12 + (snowCrystal - 0.5) * 8) * snowShade, snowMask);
      b = lerp(b, (249 + frostBreakup * 6 + (snowCrystal - 0.5) * 5) * snowShade, snowMask);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Hand-split cedar 0.72..0.92, icy glaze edges glossy 0.18..0.28, crisp snow 0.58
      const woodRough = 0.84 - fiberMix * 0.14;
      const glazeRough = lerp(woodRough, 0.2, iceGlaze);
      roughness[pIdx] = clamp(
        lerp(glazeRough, 0.58 - smoothstep(0.84, 0.98, snowCrystal) * 0.18, snowMask),
        0.16,
        0.95,
      );
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 5.0),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/**
 * 5. Half-Timbered Fachwerk (1024x1024) — Bavarian hand-troweled lime plaster with trowel arcs,
 * under-beam weather staining & dark chamfered cross-braced oak timbers with mortise pegs.
 */
function buildFachwerkTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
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
    const beamFactorH = 1 - smoothstep(beamHalfW - 0.005, beamHalfW + 0.003, horizBeamDist);
    // 45-degree chamfer bevel along horizontal beam edges
    const chamferH = smoothstep(beamHalfW - 0.014, beamHalfW - 0.002, horizBeamDist) * beamFactorH;
    const bayV = (v * 2) % 1;
    const bayRow = (v * 2) | 0;
    const hBeamDelta = horizBeamDist - beamHalfW;
    // Rain-wash weather staining & overhang drip directly beneath horizontal oak beams
    const underBeamZone =
      bayV > beamHalfW * 2 && bayV < 0.36
        ? smoothstep(0.36, beamHalfW * 2 + 0.015, bayV)
        : 0;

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

      const beamFactorV = 1 - smoothstep(beamHalfW - 0.005, beamHalfW + 0.003, vertBeamDist);
      const beamFactorD = 1 - smoothstep(diagHalfW - 0.0045, diagHalfW + 0.003, diagBeamDist);
      const chamferV = smoothstep(beamHalfW - 0.014, beamHalfW - 0.002, vertBeamDist) * beamFactorV;
      const chamferD = smoothstep(diagHalfW - 0.011, diagHalfW - 0.002, diagBeamDist) * beamFactorD;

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
        const plasterEdgeAO = smoothstep(0.0, 0.048, minBeamDist > 0 ? minBeamDist : 0);

        // Sweeping hand-troweled Bavarian lime plaster arcs & mineral lime-sand grit
        const stuccoMacro = periodicFbm(u, v, 6, 6, 3, 521);
        const stuccoFine = periodicFbm(u, v, 48, 48, 3, 541);
        const limeGrit = periodicValueNoise(u, v, 192, 192, 557);
        const trowelPhase = (u * 5.0 + v * 3.0 + stuccoMacro * 1.45) * Math.PI * 2;
        const trowelArc = Math.sin(trowelPhase) * 0.5 + 0.5;
        const trowelRidge = smoothstep(0.62, 0.96, trowelArc) * 0.045;

        const crackNoise = Math.abs(periodicFbm(u, v, 12, 12, 3, 563) - 0.5);
        const hairlineCrack = 1 - smoothstep(0.004, 0.015, crackNoise);

        // Weather staining & vertical rain-wash streaks beneath horizontal beams
        let weatherStain = 0;
        if (underBeamZone > 0) {
          const dripStreaks = periodicFbm(u, v, 32, 6, 2, 569);
          weatherStain = underBeamZone * (0.35 + dripStreaks * 0.65) * 0.24;
        }

        plasterH =
          0.32 +
          stuccoMacro * 0.13 +
          trowelRidge +
          (stuccoFine - 0.5) * 0.075 +
          (limeGrit - 0.5) * 0.032 -
          hairlineCrack * 0.065;

        const dampShade =
          lerp(0.78, 1.0, plasterEdgeAO) * (1 - hairlineCrack * 0.2) * (1 - weatherStain);
        const stuccoMix = stuccoMacro * 0.58 + stuccoFine * 0.3 + limeGrit * 0.12;
        pr = lerp(196, 228, stuccoMix) * dampShade;
        pg = lerp(180, 213, stuccoMix) * dampShade * (1 - weatherStain * 0.08);
        pb = lerp(154, 188, stuccoMix) * dampShade * (1 - weatherStain * 0.12);
        plasterRough = 0.89 - stuccoFine * 0.07 + limeGrit * 0.05;
      }

      let timberH = 0.8;
      let tr = 0;
      let tg = 0;
      let tb = 0;
      let timberRough = 0.68;
      if (timberMask > 0) {
        // Orientation-aligned aged oak grain (horizontal, vertical, or diagonal Strebe)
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

        // Wooden mortise-and-tenon oak pegs (Holznägel) at structural beam intersections
        let pegMask = 0;
        if (horizBeamDist < beamHalfW && vertBeamDist < beamHalfW) {
          const pu = vertBeamDist - 0.022;
          const pv = horizBeamDist - 0.022;
          const pdSq = pu * pu + pv * pv;
          if (pdSq < pegRSq) {
            pegMask = 1 - smoothstep(pegR * 0.58, pegR, Math.sqrt(pdSq));
          }
        }

        // Protruding oak beam with crisp 45-degree chamfer bevel along edges
        timberH =
          0.82 -
          activeChamfer * 0.24 +
          (oakGrain - 0.5) * 0.14 +
          (oakMicro - 0.5) * 0.04 +
          pegMask * 0.07;

        const chamferLit = 1 + activeChamfer * 0.14;
        tr = lerp(38, 68, oakGrain) * chamferLit;
        tg = lerp(26, 48, oakGrain) * chamferLit;
        tb = lerp(19, 34, oakGrain) * chamferLit;
        if (pegMask > 0) {
          tr = lerp(tr, 54 + oakMicro * 16, pegMask);
          tg = lerp(tg, 38 + oakMicro * 12, pegMask);
          tb = lerp(tb, 26 + oakMicro * 8, pegMask);
        }
        timberRough = 0.7 - oakGrain * 0.11 - activeChamfer * 0.05;
      }

      height[pIdx] = clamp01(lerp(plasterH, timberH, timberMask));

      const o = pIdx * 4;
      albedo[o] = (clamp(lerp(pr, tr, timberMask), 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(lerp(pg, tg, timberMask), 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(lerp(pb, tb, timberMask), 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(lerp(plasterRough, timberRough, timberMask), 0.54, 0.96);
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 4.8),
    roughness: createGrayscaleTexture(roughness, size, size),
  };
}

/** 6. Blackened Riveted Cast Iron (512x512) — Locomotive boiler plates & domed iron rivets. */
function buildCastIronTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 512;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const albedoImg = albedoCtx.createImageData(size, size);
  const albedo = albedoImg.data;

  const rivetCols = 8;
  const rivetRows = 8;
  const rivetRadius = 0.014;
  const rivetRadiusSq = rivetRadius * rivetRadius;
  const invRivetRadiusSq = 1 / rivetRadiusSq;
  const rivetOffset = 0.032;
  const rivetLines = [
    rivetOffset,
    0.5 - rivetOffset,
    0.5 + rivetOffset,
    1 - rivetOffset,
  ] as const;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const seamV = Math.min(v < 1 - v ? v : 1 - v, Math.abs(v - 0.5));
    const seamGrooveV = 1 - smoothstep(0.004, 0.013, seamV);

    // Precompute vertical rivet proximity once per row (eliminates per-pixel array allocs & checks)
    let nearestHRowDvSq = rivetRadiusSq;
    for (let i = 0; i < 4; i++) {
      const dv = v - rivetLines[i];
      const dvSq = dv * dv;
      if (dvSq < nearestHRowDvSq) nearestHRowDvSq = dvSq;
    }
    const nearHRow = nearestHRowDvSq < rivetRadiusSq;
    const cellV = ((v * rivetRows) % 1) - 0.5;
    const dvV = cellV / rivetRows;
    const dvVSq = dvV * dvV;
    const canHitVCol = dvVSq < rivetRadiusSq;

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Boiler steel plate seams at u = 0 / 0.5 and v = 0 / 0.5
      const seamU = Math.min(u < 1 - u ? u : 1 - u, Math.abs(u - 0.5));
      const seamMask = clamp01(1 - smoothstep(0.004, 0.013, seamU) + seamGrooveV);

      // Hemispherical domed rivets running alongside every plate seam
      let rivetDome = 0;
      if (nearHRow) {
        const duH = (((u * rivetCols) % 1) - 0.5) / rivetCols;
        const dSq = duH * duH + nearestHRowDvSq;
        if (dSq < rivetRadiusSq) {
          rivetDome = Math.sqrt(1 - dSq * invRivetRadiusSq);
        }
      }

      if (canHitVCol) {
        for (let i = 0; i < 4; i++) {
          const du = u - rivetLines[i];
          const dSq = du * du + dvVSq;
          if (dSq < rivetRadiusSq) {
            const dome = Math.sqrt(1 - dSq * invRivetRadiusSq);
            if (dome > rivetDome) rivetDome = dome;
          }
        }
      }

      // Sand-cast iron micro-pitting & oil-wiped metallic patina
      const castGrain = periodicFbm(u, v, 32, 32, 4, 613);
      const oilSheen = periodicFbm(u, v, 6, 6, 3, 641);

      height[pIdx] = clamp01(
        0.46 + (castGrain - 0.5) * 0.1 - seamMask * 0.34 + rivetDome * 0.48,
      );

      // Oiled blackened locomotive boiler iron (subtle blue-charcoal + warm soot in seams)
      const plateShade = 0.85 + oilSheen * 0.3;
      let r = (34 + castGrain * 14) * plateShade;
      let g = (37 + castGrain * 15) * plateShade;
      let b = (43 + castGrain * 17) * plateShade;

      // Burnished rivet highlights & darkened greasy plate seams
      const seamDark = 1 - seamMask * 0.55;
      r = lerp(r, 64, rivetDome * 0.55) * seamDark;
      g = lerp(g, 68, rivetDome * 0.55) * seamDark;
      b = lerp(b, 75, rivetDome * 0.55) * (1 - seamMask * 0.52);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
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

      // High-frequency horizontal brushed metal streaks + subtle polish variation
      const brushFine = periodicFbm(u, v, 4, 128, 3, 661);
      const brushMid = periodicFbm(u, v, 2, 48, 3, 683);
      const patina = periodicFbm(u, v, 6, 6, 3, 701);

      height[pIdx] = clamp01(
        0.5 + (brushFine - 0.5) * 0.34 + (brushMid - 0.5) * 0.24,
      );

      // Warm golden-antique 1898 brass tones
      const streak = 0.88 + brushFine * 0.18 + (brushMid - 0.5) * 0.12;
      const tarnish = smoothstep(0.64, 0.94, patina) * 0.22;
      const r = lerp(214 * streak, 146, tarnish);
      const g = lerp(170 * streak, 110, tarnish);
      const b = lerp(74 * streak, 48, tarnish);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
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

      // Elongated vertical bark ridges & scaly plates
      const warpU = (periodicFbm(u, v, 8, 4, 3, 733) - 0.5) * 0.08;
      periodicWorleyInto(cell, u + warpU, v, 14, 5, 751, 0.85);
      const fissure = smoothstep(0.03, 0.22, cell.f2 - cell.f1);
      const ridgeNoise = periodicFbm(u, v, 24, 8, 4, 769);
      const frost = smoothstep(0.66, 0.88, periodicFbm(u, v, 12, 12, 3, 787)) * (1 - fissure * 0.6);

      height[pIdx] = clamp01(0.14 + fissure * 0.62 + (ridgeNoise - 0.5) * 0.26);

      // Deep reddish-umber & smoked conifer bark plates
      const plateShade = 0.72 + cell.cellId * 0.36;
      const barkMix = fissure * 0.7 + ridgeNoise * 0.3;
      let r = lerp(34, 76, barkMix) * plateShade;
      let g = lerp(25, 56, barkMix) * plateShade;
      let b = lerp(20, 44, barkMix) * plateShade;

      // Hint of wintry frost rime in deep vertical furrows
      r = lerp(r, 206, frost * 0.45);
      g = lerp(g, 218, frost * 0.48);
      b = lerp(b, 232, frost * 0.52);

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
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
function buildFirNeedlesTextures(heightfield: Float32Array): PBRTextureSet {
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

  albedoCtx.lineCap = 'round';
  heightCtx.lineWidth = 2.6;
  roughCtx.lineWidth = 2.6;

  const rng = createRng(189801);
  const margin = 96;

  // Paint 4 depth layers of lush Nordmann fir sprays with toroidal wrapping
  for (let layer = 0; layer < 4; layer++) {
    const sprayCount = 46 + layer * 14;
    const layerHeightBase = 70 + layer * 46;
    const layerRoughBase = 178 - layer * 18;
    const twigStroke = `rgb(${44 + layer * 6},${31 + layer * 4},${22 + layer * 3})`;

    for (let s = 0; s < sprayCount; s++) {
      const cx = rng() * size;
      const cy = rng() * size;
      const angle = (rng() - 0.5) * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      const stemLen = 36 + rng() * 44;
      const needleCount = 16 + Math.floor(rng() * 14);
      const isFrosted = layer === 3 && rng() > 0.62;

      const baseR = 16 + layer * 6 + Math.floor(rng() * 12);
      const baseG = 42 + layer * 14 + Math.floor(rng() * 22);
      const baseB = 26 + layer * 9 + Math.floor(rng() * 16);
      const invNeedleDenom = 1 / Math.max(1, needleCount - 1);

      for (let oy = -size; oy <= size; oy += size) {
        const sy = cy + oy;
        if (sy < -margin || sy > size + margin) continue;

        for (let ox = -size; ox <= size; ox += size) {
          const sx = cx + ox;
          if (sx < -margin || sx > size + margin) continue;

          // Woody central twig
          const ex = sx + cosA * stemLen;
          const ey = sy + sinA * stemLen;

          albedoCtx.strokeStyle = twigStroke;
          albedoCtx.lineWidth = 2.4;
          albedoCtx.beginPath();
          albedoCtx.moveTo(sx, sy);
          albedoCtx.lineTo(ex, ey);
          albedoCtx.stroke();

          // Radiating pairs of glossy Nordmann fir needles
          for (let n = 0; n < needleCount; n++) {
            const t = n * invNeedleDenom;
            const px = lerp(sx, ex, t);
            const py = lerp(sy, ey, t);
            const nLen = (15 + (1 - Math.abs(t - 0.45)) * 14) * (0.8 + rng() * 0.35);

            const spreadLeft = angle - (0.48 + (1 - t) * 0.42 + (rng() - 0.5) * 0.14);
            const spreadRight = angle + (0.48 + (1 - t) * 0.42 + (rng() - 0.5) * 0.14);
            const tipLX = px + Math.cos(spreadLeft) * nLen;
            const tipLY = py + Math.sin(spreadLeft) * nLen;
            const tipRX = px + Math.cos(spreadRight) * nLen;
            const tipRY = py + Math.sin(spreadRight) * nLen;

            const tipBoost = 1 + t * 0.28;
            const nr = (clamp(baseR * tipBoost, 0, 255) + 0.5) | 0;
            const ng = (clamp(baseG * tipBoost, 0, 255) + 0.5) | 0;
            const nb = (clamp(baseB * tipBoost, 0, 255) + 0.5) | 0;
            albedoCtx.lineWidth = 2.6 - t * 0.6;

            if (isFrosted && t > 0.55) {
              const gradL = albedoCtx.createLinearGradient(px, py, tipLX, tipLY);
              gradL.addColorStop(0, `rgb(${nr},${ng},${nb})`);
              gradL.addColorStop(0.6, `rgb(${nr + 18},${ng + 24},${nb + 22})`);
              gradL.addColorStop(1, 'rgb(228,238,248)');
              albedoCtx.strokeStyle = gradL;
              albedoCtx.beginPath();
              albedoCtx.moveTo(px, py);
              albedoCtx.lineTo(tipLX, tipLY);
              albedoCtx.stroke();

              const gradR = albedoCtx.createLinearGradient(px, py, tipRX, tipRY);
              gradR.addColorStop(0, `rgb(${nr},${ng},${nb})`);
              gradR.addColorStop(0.6, `rgb(${nr + 18},${ng + 24},${nb + 22})`);
              gradR.addColorStop(1, 'rgb(228,238,248)');
              albedoCtx.strokeStyle = gradR;
              albedoCtx.beginPath();
              albedoCtx.moveTo(px, py);
              albedoCtx.lineTo(tipRX, tipRY);
              albedoCtx.stroke();
            } else {
              albedoCtx.strokeStyle = `rgb(${nr},${ng},${nb})`;
              albedoCtx.beginPath();
              albedoCtx.moveTo(px, py);
              albedoCtx.lineTo(tipLX, tipLY);
              albedoCtx.moveTo(px, py);
              albedoCtx.lineTo(tipRX, tipRY);
              albedoCtx.stroke();
            }

            // Batch both needles of the pair into a single height & roughness draw call
            const hVal = (clamp(layerHeightBase + t * 38, 0, 255) + 0.5) | 0;
            heightCtx.strokeStyle = `rgb(${hVal},${hVal},${hVal})`;
            heightCtx.beginPath();
            heightCtx.moveTo(px, py);
            heightCtx.lineTo(tipLX, tipLY);
            heightCtx.moveTo(px, py);
            heightCtx.lineTo(tipRX, tipRY);
            heightCtx.stroke();

            const rVal = (clamp(layerRoughBase - t * 18, 96, 224) + 0.5) | 0;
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

  // Extract heightfield from heightCanvas into reusable scratch buffer for Sobel normal map
  const hData = heightCtx.getImageData(0, 0, size, size).data;
  const totalPixels = size * size;
  const inv255 = 1 / 255;
  for (let i = 0; i < totalPixels; i++) {
    heightfield[i] = hData[i * 4] * inv255;
  }

  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(heightfield, size, size, 2.8),
    roughness: finalizeTexture(roughCanvas, false),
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
function buildCoalTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 256;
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

      // Jet anthracite black with faint graphite-indigo sheen on cleaved planes
      const glossFacet = smoothstep(0.45, 0.85, planeSlope) * lumpEdge;
      const r = 12 + glossFacet * 16 + micro * 8;
      const g = 13 + glossFacet * 18 + micro * 8;
      const b = 17 + glossFacet * 23 + micro * 10;

      const o = pIdx * 4;
      albedo[o] = (clamp(r, 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(g, 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(b, 0, 255) + 0.5) | 0;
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
 * 13. Frosted Leaded Window Pane (1024x1024) — Chamfered oak casement, arched & diamond leaded
 * mullions, delicate fern-like dendritic rime frost, swagged lace curtains & soft lamp bokeh silhouettes.
 * Includes linear mask texture: R = glass pane transmittance, G = crystalline frost, B = mullions/frame.
 */
function buildFrostedWindowTextures(
  height: Float32Array,
  roughness: Float32Array,
): PBRTextureSet {
  const size = 1024;
  const invSize = 1 / size;
  const { canvas: albedoCanvas, ctx: albedoCtx } = createCanvas(size, size);
  const { canvas: emissiveCanvas, ctx: emissiveCtx } = createCanvas(size, size);
  const { canvas: maskCanvas, ctx: maskCtx } = createCanvas(size, size);

  const albedoImg = albedoCtx.createImageData(size, size);
  const emissiveImg = emissiveCtx.createImageData(size, size);
  const maskImg = maskCtx.createImageData(size, size);

  const albedo = albedoImg.data;
  const emissive = emissiveImg.data;
  const mask = maskImg.data;

  const borderW = 0.068;
  const crossBarW = 0.02;
  const archBarW = 0.013;
  const diamondLeadW = 0.0115;
  const diamondFreq = 4;
  const frostWorley: WorleySample = { f1: 0, f2: 0, cellId: 0, dx: 0, dy: 0 };

  // Segmental Alpine upper transom arch centered at (0.5, 0.566), radius 0.456
  const archCy = 0.566;
  const archRadius = 0.456;
  const twoPi = Math.PI * 2;

  for (let y = 0; y < size; y++) {
    const v = y * invSize;
    const rowOff = y * size;
    const edgeV = v < 1 - v ? v : 1 - v;
    const absVHalf = Math.abs(v - 0.5);
    const centerBarV = 1 - smoothstep(crossBarW - 0.0035, crossBarW + 0.0025, absVHalf);
    const archDy = v - archCy;
    const archDySq = archDy * archDy;
    const inArchBand = v >= borderW * 0.7 && v <= 0.44;

    // Swagged Alpine lace curtain drape profile along left & right sides (v=0 is top, v=1 is bottom)
    const curtainNormV = clamp01((v - 0.08) / 0.84);
    const curtainEdgeDist = 0.255 - 0.115 * Math.sin(curtainNormV * Math.PI);
    const topValanceWave = 0.145 + Math.sin(v * 20) * 0.006;

    // Interior soft warm lamp & candle bokeh vertical deltas
    const dvLamp1 = v - 0.36;
    const dvLamp2 = v - 0.65;
    const dvLamp3 = v - 0.69;
    const dvGlow = v - 0.52;
    const dvGlowSq = dvGlow * dvGlow;

    for (let x = 0; x < size; x++) {
      const u = x * invSize;
      const pIdx = rowOff + x;

      // Outer chamfered oak casement frame
      const edgeU = u < 1 - u ? u : 1 - u;
      const frameEdge = edgeU < edgeV ? edgeU : edgeV;
      const outerFrame = 1 - smoothstep(borderW - 0.006, borderW + 0.003, frameEdge);
      const frameBevel = smoothstep(borderW - 0.015, borderW - 0.002, frameEdge) * outerFrame;

      // Central structural timber cross mullions
      const absUHalf = Math.abs(u - 0.5);
      const centerBarU = 1 - smoothstep(crossBarW - 0.0035, crossBarW + 0.0025, absUHalf);

      // Graceful curved upper transom arch bar
      let archDist = 1.0;
      let archBar = 0;
      if (inArchBand) {
        const archDx = u - 0.5;
        const r = Math.sqrt(archDx * archDx + archDySq);
        archDist = Math.abs(r - archRadius);
        archBar = 1 - smoothstep(archBarW * 0.55, archBarW, archDist);
      }

      // Crisp dark-lead Victorian diamond glass cames + subtle solder joint bosses
      const d1 = Math.abs((((u + v) * diamondFreq) % 1) - 0.5);
      const d2 = Math.abs((((u - v + 4) * diamondFreq) % 1) - 0.5);
      const distD1 = (0.5 - d1) / diamondFreq;
      const distD2 = (0.5 - d2) / diamondFreq;
      const diamondDist = distD1 < distD2 ? distD1 : distD2;
      const leadCame = 1 - smoothstep(diamondLeadW * 0.42, diamondLeadW, diamondDist);
      const solderNode =
        1 - smoothstep(diamondLeadW * 0.9, diamondLeadW * 1.6, Math.sqrt(distD1 * distD1 + distD2 * distD2));

      let mullionMask = outerFrame > centerBarU ? outerFrame : centerBarU;
      if (centerBarV > mullionMask) mullionMask = centerBarV;
      if (archBar > mullionMask) mullionMask = archBar;
      if (leadCame > mullionMask) mullionMask = leadCame;
      mullionMask = clamp01(mullionMask);
      const paneMask = clamp01(1 - mullionMask);

      let frostMask = 0;
      let fernCrystal = 0;
      let glassH = 0.24;
      let glassR = 112;
      let glassG = 86;
      let glassB = 60;
      let glow = 0;
      let paneRough = 0.07;

      if (paneMask > 0) {
        const edgeProximity = 1 - smoothstep(borderW, borderW + 0.25, frameEdge);
        const minCenterDist = absUHalf < absVHalf ? absUHalf : absVHalf;
        const mullionProximity =
          (1 - smoothstep(crossBarW, crossBarW + 0.085, minCenterDist)) * 0.68 +
          (1 - smoothstep(archBarW, archBarW + 0.07, archDist)) * 0.62 +
          (1 - smoothstep(diamondLeadW, diamondLeadW + 0.045, diamondDist)) * 0.52;

        // Only compute dendritic frost ferns & Worley crystal facets where frost can grow (fast!)
        const frostBound = edgeProximity * 1.15 + mullionProximity * 0.72;
        if (frostBound > 0.08) {
          const shearA_U = u + (v - 0.5) * 0.58;
          const shearA_V = v - (u - 0.5) * 0.58;
          const shearB_U = u - (v - 0.5) * 0.58;
          const shearB_V = v + (u - 0.5) * 0.58;

          // Dual 60-degree sheared anisotropic crystal fronds + Worley ice facets
          const frondA = periodicFbm(shearA_U, shearA_V, 12, 72, 2, 1019);
          const frondB = periodicFbm(shearB_U, shearB_V, 72, 12, 2, 1039);
          const dendrite = frondA > frondB ? frondA : frondB;
          const fineBarbs = periodicValueNoise(u, v, 192, 192, 1061);

          periodicWorleyInto(frostWorley, u, v, 28, 28, 1013, 0.9);
          const facetVein = clamp01(1 - (frostWorley.f2 - frostWorley.f1) * 2.5);
          fernCrystal = clamp01(dendrite * 0.52 + facetVein * 0.34 + fineBarbs * 0.14);

          const frostRaw = clamp01(
            edgeProximity * 1.12 +
              mullionProximity * 0.7 +
              (fernCrystal - 0.44) * 0.94,
          );
          frostMask = clamp01(smoothstep(0.28, 0.74, frostRaw) * paneMask);
        }

        // Subtle warm interior swagged lace curtain silhouettes behind the glass
        const sideCurtain = 1 - smoothstep(curtainEdgeDist - 0.055, curtainEdgeDist + 0.03, edgeU);
        const valanceScallop =
          topValanceWave + Math.abs(Math.sin(u * 8 * Math.PI)) * 0.022;
        const topValance = 1 - smoothstep(valanceScallop - 0.02, valanceScallop + 0.015, v);
        const curtainArea = sideCurtain > topValance ? sideCurtain : topValance;

        let laceMask = 0;
        if (curtainArea > 0.02) {
          const pleat = Math.sin(u * 56 * Math.PI) * 0.5 + 0.5;
          const eyelet =
            (Math.sin(u * 144 * twoPi) * Math.sin(v * 144 * twoPi)) * 0.5 + 0.5;
          const laceWeave = 0.45 + pleat * 0.35 + eyelet * 0.2;
          laceMask = curtainArea * laceWeave * 0.65;
        }

        // Soft warm interior candle/lamp bokeh orbs behind the glass
        const dLamp1 = Math.sqrt((u - 0.49) * (u - 0.49) + dvLamp1 * dvLamp1);
        const dLamp2 = Math.sqrt((u - 0.34) * (u - 0.34) + dvLamp2 * dvLamp2);
        const dLamp3 = Math.sqrt((u - 0.67) * (u - 0.67) + dvLamp3 * dvLamp3);
        const bokeh =
          (1 - smoothstep(0.04, 0.17, dLamp1)) * 0.55 +
          (1 - smoothstep(0.03, 0.12, dLamp2)) * 0.32 +
          (1 - smoothstep(0.025, 0.11, dLamp3)) * 0.28;

        glassH = 0.24 + frostMask * (0.12 + fernCrystal * 0.26);

        // Warm interior glass base tinted by backlit cream lace & glowing bokeh orbs
        const baseR = lerp(108, 178, laceMask * 0.6) + bokeh * 62;
        const baseG = lerp(82, 146, laceMask * 0.6) + bokeh * 44;
        const baseB = lerp(56, 102, laceMask * 0.6) + bokeh * 18;

        // Crystalline ice-white dendritic frost feathers
        const frostR = 214 + fernCrystal * 38;
        const frostG = 228 + fernCrystal * 26;
        const frostB = 246 + fernCrystal * 9;
        glassR = lerp(baseR, frostR, frostMask);
        glassG = lerp(baseG, frostG, frostMask);
        glassB = lerp(baseB, frostB, frostMask);

        const duGlow = u - 0.5;
        const centerGlow = 1 - clamp01(Math.sqrt(duGlow * duGlow + dvGlowSq) * 1.12);
        glow =
          paneMask *
          clamp01(0.42 + centerGlow * 0.45 + bokeh * 0.42) *
          lerp(1.0, 0.68, laceMask) *
          lerp(1.0, 0.58, frostMask);
        paneRough = lerp(0.06, 0.72 - fernCrystal * 0.18, frostMask);
      }

      // Weathered chamfered oak casement frame vs dark aged lead cames & solder bosses
      let mullionH = 0.72 + solderNode * 0.08;
      let frameR = 26 + solderNode * 14;
      let frameG = 28 + solderNode * 14;
      let frameB = 33 + solderNode * 16;
      if (mullionMask > 0 && outerFrame > 0.5) {
        const woodGrain = periodicFbm(u, v, 8, 48, 2, 1051);
        mullionH = 0.9 - frameBevel * 0.16 + (woodGrain - 0.5) * 0.08;
        const bevelHi = 1 + frameBevel * 0.15;
        frameR = (44 + woodGrain * 20) * bevelHi;
        frameG = (32 + woodGrain * 15) * bevelHi;
        frameB = (23 + woodGrain * 11) * bevelHi;
      }

      height[pIdx] = clamp01(lerp(glassH, mullionH, mullionMask));

      const o = pIdx * 4;
      albedo[o] = (clamp(lerp(glassR, frameR, mullionMask), 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(lerp(glassG, frameG, mullionMask), 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(lerp(glassB, frameB, mullionMask), 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      // Warm 2400K glowing interior base emissive map (with lace curtain & bokeh modulation)
      emissive[o] = (clamp(255 * glow, 0, 255) + 0.5) | 0;
      emissive[o + 1] = (clamp(178 * glow, 0, 255) + 0.5) | 0;
      emissive[o + 2] = (clamp(84 * glow, 0, 255) + 0.5) | 0;
      emissive[o + 3] = 255;

      // Linear data mask: R = glass pane, G = frost density, B = mullions/frame
      mask[o] = (paneMask * 255 + 0.5) | 0;
      mask[o + 1] = (frostMask * 255 + 0.5) | 0;
      mask[o + 2] = (mullionMask * 255 + 0.5) | 0;
      mask[o + 3] = 255;

      // Mirror-slick clear glass (0.06), textured frost crystals (0.54..0.72), aged lead (0.38) & oak (0.68)
      roughness[pIdx] = clamp(
        lerp(paneRough, outerFrame > 0.5 ? 0.68 : 0.38, mullionMask),
        0.05,
        0.88,
      );
    }
  }

  albedoCtx.putImageData(albedoImg, 0, 0);
  emissiveCtx.putImageData(emissiveImg, 0, 0);
  maskCtx.putImageData(maskImg, 0, 0);

  return {
    albedo: finalizeTexture(albedoCanvas, true),
    normal: createSobelNormalTexture(height, size, size, 4.2),
    roughness: createGrayscaleTexture(roughness, size, size),
    emissive: finalizeTexture(emissiveCanvas, true),
    mask: finalizeTexture(maskCanvas, false),
  };
}

/**
 * 14. Chalkboard Menu (512x512) — Slate blackboard with crisp warm chalk menu lettering.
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

  // Dark weathered slate blackboard background with dusty chalk wipe smudges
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
      let sr = 24;
      let sg = 31;
      let sb = 28;
      let slateRough = 0.88;
      if (woodFrame < 1) {
        const slateGrain = periodicFbm(u, v, 18, 18, 3, 1103);
        const wipeSmudge = periodicFbm(u, v, 4, 3, 3, 1129);
        const dust = smoothstep(0.45, 0.9, wipeSmudge) * 14;
        slateH = 0.35 + (slateGrain - 0.5) * 0.08;
        sr = 24 + slateGrain * 11 + dust;
        sg = 31 + slateGrain * 13 + dust;
        sb = 28 + slateGrain * 12 + dust;
        slateRough = 0.88 - slateGrain * 0.06;
      }

      let frameH = 0.82;
      let wr = 74;
      let wg = 50;
      let wb = 32;
      if (woodFrame > 0) {
        const frameGrain = periodicFbm(u, v, 6, 36, 2, 1151);
        frameH = 0.82 + (frameGrain - 0.5) * 0.08;
        wr = 74 + frameGrain * 26;
        wg = 50 + frameGrain * 18;
        wb = 32 + frameGrain * 12;
      }

      height[pIdx] = clamp01(lerp(slateH, frameH, woodFrame));

      const o = pIdx * 4;
      albedo[o] = (clamp(lerp(sr, wr, woodFrame), 0, 255) + 0.5) | 0;
      albedo[o + 1] = (clamp(lerp(sg, wg, woodFrame), 0, 255) + 0.5) | 0;
      albedo[o + 2] = (clamp(lerp(sb, wb, woodFrame), 0, 255) + 0.5) | 0;
      albedo[o + 3] = 255;

      roughness[pIdx] = clamp(lerp(slateRough, 0.66, woodFrame), 0.58, 0.95);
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
  const totalPixels = size * size;
  for (let i = 0; i < totalPixels; i++) {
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

      // 1) Central 14m Hero Christmas Tree (0, 0) — broad golden fairy-light radiance & planter contact AO
      const treeRSq = wx * wx + wz * wz;
      if (treeRSq < 196.0) {
        const treeR = Math.sqrt(treeRSq);
        // Octagonal planter base (r ~ 3.4m) + soft lower evergreen bough overhang shadow out to r ~ 5.0m
        const planterAO = lerp(0.28, 1.0, smoothstep(3.15, 4.15, treeR));
        const canopyAO = lerp(0.76, 1.0, smoothstep(3.4, 5.4, treeR));
        const treeAO = planterAO < canopyAO ? planterAO : canopyAO;
        if (treeAO < ao) ao = treeAO;

        // Broad warm 2550K fairy-light halo bathing the central promenade
        const treeFalloff = 1 - smoothstep(2.4, 13.5, treeR);
        const treeSmooth = treeFalloff * treeFalloff;
        const underPlanterAtten = smoothstep(2.6, 3.85, treeR) * 0.55 + 0.45;
        const treeGlow = treeSmooth * underPlanterAtten * 0.96;
        rSum += treeGlow * 1.0;
        gSum += treeGlow * 0.72;
        bSum += treeGlow * 0.34;
      }

      // 2) All 6 Market Stalls — directional front warm tungsten pools + crisp oriented-box contact AO
      for (let i = 0; i < stalls.length; i++) {
        const st = stalls[i];
        const dxCenter = wx - st.x;
        const dzCenter = wz - st.z;
        const distCenterSq = dxCenter * dxCenter + dzCenter * dzCenter;

        // Fast cull outside light pool radius
        const maxR = st.radius + 3.0;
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

          // Directional warm light pool radiating outward in front of the stall service counter
          const dfx = wx - st.frontX;
          const dfz = wz - st.frontZ;
          const frontDistSq = dfx * dfx + dfz * dfz;
          const radSq = st.radius * st.radius;
          if (frontDistSq < radSq) {
            const frontDist = Math.sqrt(frontDistSq);
            const t = 1 - frontDist / st.radius;
            const falloff = t * t * (3 - 2 * t) * t;
            // Suppress direct spill behind the closed rear timber wall
            const localZ = dxCenter * st.sinY + dzCenter * st.cosY;
            const backWallShadow = smoothstep(-st.halfD - 0.6, 0.3, localZ);
            const gVal = falloff * st.intensity * (0.18 + backWallShadow * 0.82);
            rSum += gVal * st.r;
            gSum += gVal * st.g;
            bSum += gVal * st.b;
          }

          // Soft eave ambient halo right around stall perimeter
          if (distCenterSq < 25.0) {
            const distC = Math.sqrt(distCenterSq);
            const eaveT = 1 - distC * 0.2;
            const eaveGlow = eaveT * eaveT * 0.24 * st.intensity;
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

      // 4) 4 Fire Baskets + Stall 4 Chestnut Brazier — rich fiery 2000K orange-amber pools + base AO
      for (let i = 0; i < fireSources.length; i++) {
        const fp = fireSources[i];
        const dx = wx - fp.x;
        const dz = wz - fp.z;
        const dSq = dx * dx + dz * dz;
        const radSq = fp.radius * fp.radius;
        if (dSq < radSq) {
          const d = Math.sqrt(dSq);
          // Intense fiery inner core + soft broad ember spill
          const tCore = clamp01(1 - d / (fp.radius * 0.42));
          const tWide = 1 - d / fp.radius;
          const fireGlow = (tCore * tCore * 0.65 + tWide * tWide * tWide * 0.62) * fp.intensity;
          rSum += fireGlow * 1.0;
          gSum += fireGlow * 0.44;
          bSum += fireGlow * 0.11;

          // Tight grounded shadow directly beneath iron tripod / ash pan
          if (d < 1.3) {
            const baseAO = lerp(0.36, 1.0, smoothstep(fp.baseR * 0.75, 1.25, d));
            if (baseAO < ao) ao = baseAO;
          }
        }
      }

      // 5) 12 Victorian Streetlamps & Station Canopy Pools + pedestal contact AO
      for (let i = 0; i < lampSources.length; i++) {
        const lp = lampSources[i];
        const dx = wx - lp.x;
        const dz = wz - lp.z;
        const dSq = dx * dx + dz * dz;
        const radSq = lp.radius * lp.radius;
        if (dSq < radSq) {
          const d = Math.sqrt(dSq);
          const t = 1 - d / lp.radius;
          const lampGlow = t * t * (3 - 2 * t) * lp.intensity;
          rSum += lampGlow * 1.0;
          gSum += lampGlow * 0.68;
          bSum += lampGlow * 0.31;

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
  // Reuse one 1024x1024 scratch Float32Array pair across all builders and drop on return
  const scratchHeight = new Float32Array(1024 * 1024);
  const scratchRoughness = new Float32Array(1024 * 1024);

  const cobblestone = buildCobblestoneTextures(scratchHeight, scratchRoughness);
  const snow = buildSnowTextures(scratchHeight, scratchRoughness);
  const spruceTimber = buildSpruceTimberTextures(scratchHeight, scratchRoughness);
  const shingleRoof = buildShingleRoofTextures(scratchHeight, scratchRoughness);
  const fachwerkWall = buildFachwerkTextures(scratchHeight, scratchRoughness);
  const castIron = buildCastIronTextures(scratchHeight, scratchRoughness);
  const brushedBrass = buildBrushedBrassTextures(scratchHeight, scratchRoughness);
  const firBark = buildFirBarkTextures(scratchHeight, scratchRoughness);
  const firNeedles = buildFirNeedlesTextures(scratchHeight);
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
