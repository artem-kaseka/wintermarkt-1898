import * as THREE from 'three/webgpu';
import type { PBRTextureSet, ProceduralTextureLibrary } from './ProceduralTextures';

export interface NanoBananaPBRUpgradeResult {
  loaded: number;
  failed: string[];
}

type PBRMaterialKey =
  | 'cobblestone'
  | 'spruceTimber'
  | 'shingleRoof'
  | 'fachwerkWall'
  | 'firBark'
  | 'fabric'
  | 'frostedWindow'
  | 'snow';

type PBRChannelKey = 'albedo' | 'normal' | 'roughness' | 'emissive' | 'mask';

interface PBRTextureUpgradeEntry {
  readonly material: PBRMaterialKey;
  readonly channel: PBRChannelKey;
  readonly filename: string;
  readonly isColor: boolean;
  readonly createIfMissing?: boolean;
}

const MAX_CANVAS_DIM = 1024;
const DEFAULT_ANISOTROPY = 4;

/**
 * Manifest of Nano Banana 3 seamless PBR textures under `public/textures/pbr/`.
 *
 * Channel conventions match `ProceduralTextures.ts` and `TSLShaders.ts`:
 * - `cobblestone_roughness.webp`: packed linear RGB (`R=height`, `G=roughness`, `B=moisture`)
 * - `snow_roughness.webp`: packed linear RGB (`R=height`, `G=roughness`, `B=roughness`)
 * - `frosted_window_mask.webp`: packed linear RGB (`R=glass pane`, `G=frost crystal`, `B=mullion/frame`)
 * - All normal maps: OpenGL tangent-space (+X right, +Y up with `flipY=true`, +Z out, flat = 128,128,255)
 */
export const NANO_BANANA_PBR_MANIFEST: readonly PBRTextureUpgradeEntry[] = [
  // 1. Cobblestone street paving
  { material: 'cobblestone', channel: 'albedo', filename: 'cobblestone_albedo.webp', isColor: true },
  { material: 'cobblestone', channel: 'normal', filename: 'cobblestone_normal.webp', isColor: false },
  { material: 'cobblestone', channel: 'roughness', filename: 'cobblestone_roughness.webp', isColor: false },

  // 2. Aged Alpine spruce horizontal chalet planks
  { material: 'spruceTimber', channel: 'albedo', filename: 'spruce_timber_albedo.webp', isColor: true },
  { material: 'spruceTimber', channel: 'normal', filename: 'spruce_timber_normal.webp', isColor: false },
  { material: 'spruceTimber', channel: 'roughness', filename: 'spruce_timber_roughness.webp', isColor: false },

  // 3. Weathered Bavarian cedar/slate roof shingles with winter hoarfrost
  { material: 'shingleRoof', channel: 'albedo', filename: 'shingle_roof_albedo.webp', isColor: true },
  { material: 'shingleRoof', channel: 'normal', filename: 'shingle_roof_normal.webp', isColor: false },
  { material: 'shingleRoof', channel: 'roughness', filename: 'shingle_roof_roughness.webp', isColor: false },

  // 4. Historic 1898 Bavarian cream-ochre limewash stucco plaster
  { material: 'fachwerkWall', channel: 'albedo', filename: 'fachwerk_wall_albedo.webp', isColor: true },
  { material: 'fachwerkWall', channel: 'normal', filename: 'fachwerk_wall_normal.webp', isColor: false },
  { material: 'fachwerkWall', channel: 'roughness', filename: 'fachwerk_wall_roughness.webp', isColor: false },

  // 5. Alpine Norway spruce tree bark
  { material: 'firBark', channel: 'albedo', filename: 'fir_bark_albedo.webp', isColor: true },
  { material: 'firBark', channel: 'normal', filename: 'fir_bark_normal.webp', isColor: false },
  { material: 'firBark', channel: 'roughness', filename: 'fir_bark_roughness.webp', isColor: false },

  // 6. Neutral light-grey 1898 woven winter wool/velvet (tint-safe)
  { material: 'fabric', channel: 'albedo', filename: 'fabric_wool_albedo.webp', isColor: true },
  { material: 'fabric', channel: 'normal', filename: 'fabric_wool_normal.webp', isColor: false },
  { material: 'fabric', channel: 'roughness', filename: 'fabric_wool_roughness.webp', isColor: false },

  // 7. Frosted 1898 leaded mullioned Bavarian cottage window
  { material: 'frostedWindow', channel: 'albedo', filename: 'frosted_window_albedo.webp', isColor: true },
  { material: 'frostedWindow', channel: 'normal', filename: 'frosted_window_normal.webp', isColor: false },
  { material: 'frostedWindow', channel: 'roughness', filename: 'frosted_window_roughness.webp', isColor: false },
  {
    material: 'frostedWindow',
    channel: 'emissive',
    filename: 'frosted_window_emissive.webp',
    isColor: true,
    createIfMissing: true,
  },
  { material: 'frostedWindow', channel: 'mask', filename: 'frosted_window_mask.webp', isColor: false },

  // 8. Wind-sculpted Alpine fresh winter snow
  { material: 'snow', channel: 'albedo', filename: 'snow_albedo.webp', isColor: true },
  { material: 'snow', channel: 'normal', filename: 'snow_normal.webp', isColor: false },
  { material: 'snow', channel: 'roughness', filename: 'snow_roughness.webp', isColor: false },
] as const;

type DecodedImage =
  | { kind: 'bitmap'; source: ImageBitmap; width: number; height: number }
  | { kind: 'element'; source: HTMLImageElement; width: number; height: number };

function resolvePBRBaseUrl(): string {
  const base = (import.meta.env.BASE_URL || '/').replace(/\/?$/, '/');
  return `${base}textures/pbr/`;
}

function loadViaImageElement(url: string): Promise<DecodedImage> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';
    img.onload = () => {
      const width = img.naturalWidth || img.width;
      const height = img.naturalHeight || img.height;
      if (width <= 0 || height <= 0) {
        reject(new Error(`Decoded empty image from ${url}`));
        return;
      }
      resolve({ kind: 'element', source: img, width, height });
    };
    img.onerror = () => reject(new Error(`Failed to load image ${url}`));
    img.src = url;
  });
}

async function fetchDecodedImage(url: string): Promise<DecodedImage> {
  if (typeof fetch === 'function' && typeof createImageBitmap === 'function') {
    const res = await fetch(url, { credentials: 'same-origin' });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} loading ${url}`);
    }
    const blob = await res.blob();
    let bitmap: ImageBitmap;
    try {
      // Preserve exact sRGB/linear byte values with zero implicit ICC/alpha premultiplication drift
      bitmap = await createImageBitmap(blob, {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
      });
    } catch {
      bitmap = await createImageBitmap(blob);
    }
    if (bitmap.width <= 0 || bitmap.height <= 0) {
      bitmap.close();
      throw new Error(`Decoded empty bitmap from ${url}`);
    }
    return { kind: 'bitmap', source: bitmap, width: bitmap.width, height: bitmap.height };
  }
  return loadViaImageElement(url);
}

function releaseDecodedImage(decoded: DecodedImage): void {
  if (decoded.kind === 'bitmap') {
    decoded.source.close();
  }
}

function paintOntoCanvasTexture(
  tex: THREE.CanvasTexture,
  decoded: DecodedImage,
  isColor: boolean,
): void {
  const canvas = tex.image as HTMLCanvasElement | undefined;
  if (!canvas || typeof canvas.getContext !== 'function') {
    throw new Error('Target texture does not wrap a writable HTMLCanvasElement.');
  }

  // Keep existing GPU-allocated canvas dimensions intact so Three.js WebGPURenderer's
  // copyExternalImageToTexture always uploads the full [0,1]^2 frame without cropping
  // or GPUTexture size mismatch if the texture was already rendered on an earlier frame.
  let targetW = canvas.width;
  let targetH = canvas.height;
  if (targetW <= 0 || targetH <= 0) {
    targetW = Math.min(decoded.width, MAX_CANVAS_DIM);
    targetH = Math.min(decoded.height, MAX_CANVAS_DIM);
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Failed to acquire 2D canvas context for Nano Banana PBR upgrade.');
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.clearRect(0, 0, targetW, targetH);
  ctx.drawImage(decoded.source, 0, 0, targetW, targetH);

  // Preserve exact ProceduralTextures.ts colorSpace and trigger re-upload + mipmap regen
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
}

function createOptionalCanvasTexture(
  decoded: DecodedImage,
  template: THREE.CanvasTexture,
  isColor: boolean,
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = Math.min(decoded.width, MAX_CANVAS_DIM);
  canvas.height = Math.min(decoded.height, MAX_CANVAS_DIM);
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Failed to acquire 2D canvas context for optional Nano Banana PBR texture.');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(decoded.source, 0, 0, canvas.width, canvas.height);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = template.wrapS ?? THREE.RepeatWrapping;
  tex.wrapT = template.wrapT ?? THREE.RepeatWrapping;
  tex.repeat.copy(template.repeat);
  tex.anisotropy = template.anisotropy || DEFAULT_ANISOTROPY;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.flipY = template.flipY;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Asynchronously upgrades Wintermarkt 1898's procedural PBR CanvasTextures in-place with
 * photorealistic seamless Nano Banana 3 WebP texture sets from `public/textures/pbr/`.
 *
 * Paints directly onto each existing `THREE.CanvasTexture`'s canvas and sets `needsUpdate = true`
 * so every live Three.js WebGPU TSL shader node keeps its exact texture reference seamlessly.
 * Any missing or failed texture silently retains its procedural fallback.
 */
export async function upgradeProceduralTexturesWithNanoBanana(
  lib: ProceduralTextureLibrary,
): Promise<NanoBananaPBRUpgradeResult> {
  const baseUrl = resolvePBRBaseUrl();
  let loaded = 0;
  const failed: string[] = [];

  await Promise.all(
    NANO_BANANA_PBR_MANIFEST.map(async (entry) => {
      const key = `${entry.material}.${entry.channel}`;
      const set: PBRTextureSet | undefined = lib[entry.material];
      if (!set) {
        failed.push(key);
        return;
      }

      const existingTex = set[entry.channel];
      if (!existingTex && !entry.createIfMissing) {
        return;
      }

      const url = `${baseUrl}${entry.filename}`;
      let decoded: DecodedImage | null = null;
      try {
        decoded = await fetchDecodedImage(url);
        if (existingTex) {
          paintOntoCanvasTexture(existingTex, decoded, entry.isColor);
        } else if (entry.createIfMissing) {
          set[entry.channel] = createOptionalCanvasTexture(decoded, set.albedo, entry.isColor);
        }
        loaded += 1;
      } catch {
        failed.push(key);
      } finally {
        if (decoded) {
          releaseDecodedImage(decoded);
        }
      }
    }),
  );

  return { loaded, failed };
}
