import * as THREE from 'three/webgpu';
import type { ProceduralTextureLibrary } from './ProceduralTextures';

/**
 * Relative asset paths (under Vite `public/`) for Nano Banana 3 hand-painted
 * 1898 Bavarian Wintermarkt signage, chalkboard menu, and Rathaus clock artwork.
 */
export const NANO_BANANA_SIGNAGE_PATHS = {
  archway: 'textures/art/archway_wintermarkt_1898.webp',
  chalkboardAlbedo: 'textures/art/chalkboard_menu_1898.webp',
  chalkboardRoughness: 'textures/art/chalkboard_menu_1898_roughness.webp',
  chalkboardNormal: 'textures/art/chalkboard_menu_1898_normal.webp',
  rathausClock: 'textures/art/rathaus_clock_1898.webp',
  gluhwein: 'textures/art/sign_gluhwein.webp',
  glasblaserei: 'textures/art/sign_glasblaserei.webp',
  spielzeug: 'textures/art/sign_spielzeug.webp',
  lebkuchen: 'textures/art/sign_lebkuchen.webp',
  laternen: 'textures/art/sign_laternen.webp',
  winterbahn: 'textures/art/sign_winterbahn.webp',
} as const;

const MAX_HYDRATED_CANVAS_DIM = 1024;

interface SignRule {
  readonly keywords: readonly string[];
  readonly relPath: string;
}

/**
 * Ordered matching rules (more specific compound names precede generic prefixes).
 * Titles are diacritic-folded and lowercased before matching.
 */
const SIGN_TITLE_RULES: readonly SignRule[] = [
  {
    keywords: ['winterbahn', 'bahnhof', 'station', 'stall6', 'stall 6', 'fahrkarten'],
    relPath: NANO_BANANA_SIGNAGE_PATHS.winterbahn,
  },
  {
    keywords: ['winterlaternen', 'laternen', 'laterne', 'lantern', 'stall5', 'stall 5', 'messingsterne'],
    relPath: NANO_BANANA_SIGNAGE_PATHS.laternen,
  },
  {
    keywords: ['wintermarkt', 'archway', 'entrance', 'willkommen'],
    relPath: NANO_BANANA_SIGNAGE_PATHS.archway,
  },
  {
    keywords: ['gluhwein', 'gluehwein', 'kakao', 'gewurzwein', 'stall1', 'stall 1'],
    relPath: NANO_BANANA_SIGNAGE_PATHS.gluhwein,
  },
  {
    keywords: ['glasblaserei', 'glasblaeserei', 'ornament', 'christbaumschmuck', 'stall2', 'stall 2'],
    relPath: NANO_BANANA_SIGNAGE_PATHS.glasblaserei,
  },
  {
    keywords: ['holzspielzeug', 'spielzeug', 'nussknacker', 'erzgebirge', 'toy', 'stall3', 'stall 3'],
    relPath: NANO_BANANA_SIGNAGE_PATHS.spielzeug,
  },
  {
    keywords: ['maroni', 'lebkuchen', 'kastanien', 'nurnberger', 'bakery', 'stall4', 'stall 4'],
    relPath: NANO_BANANA_SIGNAGE_PATHS.lebkuchen,
  },
];

function normalizeTitleKey(raw: string): string {
  return raw
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/ß/g, 'ss')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

/**
 * Resolves a sign title (or stall/archway identifier) to its Nano Banana 3
 * hand-painted WebP path relative to `public/` (e.g. `textures/art/sign_gluhwein.webp`),
 * or `null` if no custom painted artwork is registered for that title.
 */
export function resolveNanoBananaSignUrl(title: string): string | null {
  const normalized = normalizeTitleKey(title);
  if (normalized.length === 0) {
    return null;
  }

  for (const rule of SIGN_TITLE_RULES) {
    for (const kw of rule.keywords) {
      if (normalized.includes(kw)) {
        return rule.relPath;
      }
    }
  }
  return null;
}

function buildPublicAssetUrl(relPath: string): string {
  if (/^(?:https?:|data:|blob:)/i.test(relPath)) {
    return relPath;
  }
  const base = import.meta.env.BASE_URL || '/';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  const cleanRel = relPath.replace(/^\/+/, '');
  if (cleanRel.startsWith(normalizedBase.replace(/^\/+/, '')) && normalizedBase !== '/') {
    return `/${cleanRel}`;
  }
  return `${normalizedBase}${cleanRel}`;
}

interface DecodedImageResult {
  readonly width: number;
  readonly height: number;
  drawTo(ctx: CanvasRenderingContext2D, width: number, height: number): void;
  release(): void;
}

const blobCache = new Map<string, Promise<Blob | null>>();

function fetchImageBlobSafe(url: string): Promise<Blob | null> {
  const cached = blobCache.get(url);
  if (cached) {
    return cached;
  }

  const pending = (async (): Promise<Blob | null> => {
    try {
      const response = await fetch(url, { cache: 'default' });
      if (!response.ok) {
        return null;
      }
      const contentType = (response.headers.get('content-type') ?? '').toLowerCase();
      // Guard against Vite dev-server SPA HTML 200 fallback responses for missing assets
      if (contentType.includes('text/html') || contentType.includes('application/json')) {
        return null;
      }
      const blob = await response.blob();
      if (blob.size < 32) {
        return null;
      }
      if (blob.type && blob.type.toLowerCase().includes('text/html')) {
        return null;
      }
      return blob;
    } catch {
      return null;
    }
  })();

  blobCache.set(url, pending);
  return pending;
}

async function decodeImageFromUrl(url: string): Promise<DecodedImageResult | null> {
  const blob = await fetchImageBlobSafe(url);
  if (!blob) {
    return null;
  }

  if (typeof createImageBitmap === 'function') {
    try {
      const bitmap = await createImageBitmap(blob);
      if (bitmap.width > 0 && bitmap.height > 0) {
        return {
          width: bitmap.width,
          height: bitmap.height,
          drawTo(ctx, w, h) {
            ctx.drawImage(bitmap, 0, 0, w, h);
          },
          release() {
            bitmap.close();
          },
        };
      }
      bitmap.close();
    } catch {
      // Fall back to HTMLImageElement below
    }
  }

  return await new Promise<DecodedImageResult | null>((resolve) => {
    const objectUrl = URL.createObjectURL(blob);
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      if (w > 0 && h > 0) {
        resolve({
          width: w,
          height: h,
          drawTo(ctx, targetW, targetH) {
            ctx.drawImage(img, 0, 0, targetW, targetH);
          },
          release() {
            URL.revokeObjectURL(objectUrl);
          },
        });
      } else {
        URL.revokeObjectURL(objectUrl);
        resolve(null);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      resolve(null);
    };
    img.src = objectUrl;
  });
}

function computeTargetDimensions(
  srcW: number,
  srcH: number,
  maxDim: number,
): { width: number; height: number } {
  const longest = Math.max(srcW, srcH);
  if (longest <= maxDim) {
    return {
      width: Math.max(1, Math.round(srcW)),
      height: Math.max(1, Math.round(srcH)),
    };
  }
  const scale = maxDim / longest;
  return {
    width: Math.max(1, Math.round(srcW * scale)),
    height: Math.max(1, Math.round(srcH * scale)),
  };
}

/**
 * Asynchronously loads `import.meta.env.BASE_URL + relPath` and paints it onto
 * an existing `THREE.CanvasTexture`, upgrading its canvas resolution cleanly up to
 * 1024px (disposing any prior GPU texture allocation before resizing for WebGPU
 * safety) and setting `tex.needsUpdate = true`.
 *
 * Silently preserves the existing procedural canvas and returns `false` if the
 * asset is absent or fails to decode.
 */
export async function hydrateCanvasTextureFromUrl(
  tex: THREE.CanvasTexture,
  relPath: string,
): Promise<boolean> {
  if (!tex || !relPath) {
    return false;
  }

  const canvas = tex.image;
  if (!(canvas instanceof HTMLCanvasElement)) {
    return false;
  }

  const url = buildPublicAssetUrl(relPath);
  const decoded = await decodeImageFromUrl(url);
  if (!decoded) {
    return false;
  }

  try {
    const { width: targetW, height: targetH } = computeTargetDimensions(
      decoded.width,
      decoded.height,
      MAX_HYDRATED_CANVAS_DIM,
    );

    const sizeChanged = canvas.width !== targetW || canvas.height !== targetH;
    if (sizeChanged) {
      // Three.js WebGPURenderer requires destroying any previously allocated GPUTexture
      // before changing canvas dimensions so copyExternalImageToTexture allocates the new size;
      // NodeSampledTexture / NodeSampler automatically rebind textureNode.value on the next frame.
      tex.dispose();
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return false;
    }

    ctx.save();
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    decoded.drawTo(ctx, targetW, targetH);
    ctx.restore();

    tex.needsUpdate = true;
    return true;
  } catch {
    return false;
  } finally {
    decoded.release();
  }
}

async function loadArtCanvasTexture(
  relPath: string,
  options: {
    readonly isColor: boolean;
    readonly flipY: boolean;
    readonly anisotropy?: number;
  },
): Promise<THREE.CanvasTexture | null> {
  const url = buildPublicAssetUrl(relPath);
  const decoded = await decodeImageFromUrl(url);
  if (!decoded) {
    return null;
  }

  try {
    const { width, height } = computeTargetDimensions(
      decoded.width,
      decoded.height,
      MAX_HYDRATED_CANVAS_DIM,
    );
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return null;
    }

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    decoded.drawTo(ctx, width, height);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = options.isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.flipY = options.flipY;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.anisotropy = options.anisotropy ?? 8;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = true;
    tex.needsUpdate = true;
    return tex;
  } catch {
    return null;
  } finally {
    decoded.release();
  }
}

// ---------------------------------------------------------------------------
// Exact Centered Planar UV Projection for Rathaus & Station Clock Dial Meshes
// ---------------------------------------------------------------------------

interface DialTriangle {
  readonly v0: number;
  readonly v1: number;
  readonly v2: number;
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly area: number;
}

interface DialCluster {
  readonly triangles: DialTriangle[];
  centerX: number;
  centerY: number;
  centerZ: number;
}

function isClockDialMaterial(mat: THREE.Material | null | undefined): boolean {
  if (!mat) return false;
  const n = (mat.name ?? '').toLowerCase();
  return (
    n === 'mat_clockdial' ||
    n.includes('clockdial') ||
    n.includes('clock_dial') ||
    n.includes('clockface') ||
    n.includes('clock_face')
  );
}

function isClockDialMesh(mesh: THREE.Mesh): boolean {
  const n = (mesh.name ?? '').toLowerCase();
  return (
    n.includes('clockdial') ||
    n.includes('clock_dial') ||
    n.includes('clockface') ||
    n.includes('clock_face') ||
    n.includes('rathaus_clock')
  );
}

function isArchwaySignMaterial(mat: THREE.Material | null | undefined): boolean {
  if (!mat) return false;
  const n = (mat.name ?? '').toLowerCase();
  return n === 'mat_sign_wintermarktarch' || n.includes('wintermarktarch');
}

/**
 * Recomputes crisp, dead-center, un-mirrored `[0, 1] x [0, 1]` circular planar UVs
 * for every physically distinct clock dial inside `mesh` (handling both unbatched
 * meshes and `Batched_Mat_ClockDial` meshes combining the Rathaus tower clock and
 * double-sided Winterbahn station clock).
 */
function reprojectClockDialPlanarUVs(
  mesh: THREE.Mesh,
  targetMatIndices: ReadonlySet<number> | null,
): void {
  const origGeo = mesh.geometry;
  if (!origGeo) return;

  // Ensure non-indexed so cap faces and side rims never share UV vertices
  if (origGeo.index !== null) {
    const nonIndexed = origGeo.toNonIndexed();
    mesh.geometry = nonIndexed;
    origGeo.dispose();
  }

  const geo = mesh.geometry;
  const posAttr = geo.getAttribute('position');
  if (!posAttr || posAttr.count < 3) return;

  let uvAttr = geo.getAttribute('uv') as THREE.BufferAttribute | undefined;
  if (!uvAttr || uvAttr.count !== posAttr.count) {
    uvAttr = new THREE.BufferAttribute(new Float32Array(posAttr.count * 2), 2);
    geo.setAttribute('uv', uvAttr);
  }

  // Determine vertex ranges belonging to the clock dial material
  const ranges: Array<{ start: number; end: number }> = [];
  if (targetMatIndices && geo.groups.length > 0) {
    for (const grp of geo.groups) {
      if (grp.materialIndex !== undefined && targetMatIndices.has(grp.materialIndex)) {
        const start = grp.start;
        const end = Math.min(posAttr.count, grp.start + grp.count);
        if (end - start >= 3) {
          ranges.push({ start, end });
        }
      }
    }
  } else {
    ranges.push({ start: 0, end: posAttr.count });
  }

  if (ranges.length === 0) return;

  const p0 = new THREE.Vector3();
  const p1 = new THREE.Vector3();
  const p2 = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const cross = new THREE.Vector3();

  // 1. Collect all clock-dial triangles and spatially cluster distinct clock dials
  const clusters: DialCluster[] = [];
  const CLUSTER_RADIUS_SQ = 3.2 * 3.2;

  for (const range of ranges) {
    const triEnd = range.end - ((range.end - range.start) % 3);
    for (let i = range.start; i < triEnd; i += 3) {
      p0.fromBufferAttribute(posAttr, i);
      p1.fromBufferAttribute(posAttr, i + 1);
      p2.fromBufferAttribute(posAttr, i + 2);
      e1.subVectors(p1, p0);
      e2.subVectors(p2, p0);
      cross.crossVectors(e1, e2);
      const twiceArea = cross.length();
      if (!Number.isFinite(twiceArea) || twiceArea < 1e-8) {
        continue;
      }
      const invLen = 1 / twiceArea;
      const tri: DialTriangle = {
        v0: i,
        v1: i + 1,
        v2: i + 2,
        cx: (p0.x + p1.x + p2.x) / 3,
        cy: (p0.y + p1.y + p2.y) / 3,
        cz: (p0.z + p1.z + p2.z) / 3,
        nx: cross.x * invLen,
        ny: cross.y * invLen,
        nz: cross.z * invLen,
        area: twiceArea * 0.5,
      };

      let matchedCluster: DialCluster | null = null;
      for (const cl of clusters) {
        const dx = tri.cx - cl.centerX;
        const dy = tri.cy - cl.centerY;
        const dz = tri.cz - cl.centerZ;
        if (dx * dx + dy * dy + dz * dz <= CLUSTER_RADIUS_SQ) {
          matchedCluster = cl;
          break;
        }
      }

      if (matchedCluster) {
        const n = matchedCluster.triangles.length;
        matchedCluster.triangles.push(tri);
        const invN = 1 / (n + 1);
        matchedCluster.centerX = (matchedCluster.centerX * n + tri.cx) * invN;
        matchedCluster.centerY = (matchedCluster.centerY * n + tri.cy) * invN;
        matchedCluster.centerZ = (matchedCluster.centerZ * n + tri.cz) * invN;
      } else {
        clusters.push({
          triangles: [tri],
          centerX: tri.cx,
          centerY: tri.cy,
          centerZ: tri.cz,
        });
      }
    }
  }

  // Transform world Up (+Y) into mesh-local space so XII always aligns upright
  mesh.updateMatrixWorld(true);
  const worldQuat = new THREE.Quaternion();
  mesh.getWorldQuaternion(worldQuat);
  const localWorldUp = new THREE.Vector3(0, 1, 0)
    .applyQuaternion(worldQuat.invert())
    .normalize();

  // 2. For each independent clock dial cluster, find its dominant cap normal axis
  //    and project every front/back face vertex onto a centered [0, 1] x [0, 1] disc.
  const axisN = new THREE.Vector3();
  const outN = new THREE.Vector3();
  const rightVec = new THREE.Vector3();
  const dialUpVec = new THREE.Vector3();
  const relPos = new THREE.Vector3();
  const capCenter = new THREE.Vector3();

  for (const cl of clusters) {
    // Cluster triangle normals (modulo sign) by total area to isolate circular cap axis
    const normalBins: Array<{ dir: THREE.Vector3; area: number }> = [];
    for (const tri of cl.triangles) {
      let bestBin: { dir: THREE.Vector3; area: number } | null = null;
      for (const bin of normalBins) {
        const d = tri.nx * bin.dir.x + tri.ny * bin.dir.y + tri.nz * bin.dir.z;
        if (Math.abs(d) > 0.94) {
          bestBin = bin;
          break;
        }
      }
      if (bestBin) {
        bestBin.area += tri.area;
      } else {
        normalBins.push({
          dir: new THREE.Vector3(tri.nx, tri.ny, tri.nz).normalize(),
          area: tri.area,
        });
      }
    }

    if (normalBins.length === 0) continue;
    normalBins.sort((a, b) => b.area - a.area);
    axisN.copy(normalBins[0].dir).normalize();

    // Canonical basis on axisN to measure exact circular cap center and radius
    rightVec.crossVectors(localWorldUp, axisN);
    if (rightVec.lengthSq() < 1e-4) {
      rightVec.set(1, 0, 0);
    } else {
      rightVec.normalize();
    }
    dialUpVec.crossVectors(axisN, rightVec).normalize();

    let minR = Infinity;
    let maxR = -Infinity;
    let minU = Infinity;
    let maxU = -Infinity;
    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    let capVertCount = 0;

    for (const tri of cl.triangles) {
      const align = Math.abs(tri.nx * axisN.x + tri.ny * axisN.y + tri.nz * axisN.z);
      if (align < 0.72) continue;
      for (const vi of [tri.v0, tri.v1, tri.v2]) {
        p0.fromBufferAttribute(posAttr, vi);
        sumX += p0.x;
        sumY += p0.y;
        sumZ += p0.z;
        capVertCount++;
        const pr = p0.dot(rightVec);
        const pu = p0.dot(dialUpVec);
        if (pr < minR) minR = pr;
        if (pr > maxR) maxR = pr;
        if (pu < minU) minU = pu;
        if (pu > maxU) maxU = pu;
      }
    }

    if (capVertCount === 0 || !Number.isFinite(minR)) continue;

    // Derive dead-center point in the dial plane using exact min/max bounds along Right & DialUp
    const avgAxis =
      (sumX * axisN.x + sumY * axisN.y + sumZ * axisN.z) / capVertCount;
    const midR = 0.5 * (minR + maxR);
    const midU = 0.5 * (minU + maxU);
    capCenter
      .set(0, 0, 0)
      .addScaledVector(axisN, avgAxis)
      .addScaledVector(rightVec, midR)
      .addScaledVector(dialUpVec, midU);

    const radius = Math.max(0.05, 0.5 * Math.max(maxR - minR, maxU - minU));
    const invDiameter = 1 / (2 * radius);

    // Assign exact centered planar UVs (per cap face direction so double-sided dials never mirror!)
    for (const tri of cl.triangles) {
      const dotAxis = tri.nx * axisN.x + tri.ny * axisN.y + tri.nz * axisN.z;
      if (Math.abs(dotAxis) < 0.72) {
        // Thin cylindrical side rim: sample clean outer bezel border pixel (zero numeral stretch)
        uvAttr.setXY(tri.v0, 0.5, 0.015);
        uvAttr.setXY(tri.v1, 0.5, 0.015);
        uvAttr.setXY(tri.v2, 0.5, 0.015);
        continue;
      }

      outN.copy(axisN).multiplyScalar(dotAxis >= 0 ? 1 : -1);
      rightVec.crossVectors(localWorldUp, outN);
      if (rightVec.lengthSq() < 1e-4) {
        rightVec.set(1, 0, 0);
      } else {
        rightVec.normalize();
      }
      dialUpVec.crossVectors(outN, rightVec).normalize();

      for (const vi of [tri.v0, tri.v1, tri.v2]) {
        p0.fromBufferAttribute(posAttr, vi);
        relPos.subVectors(p0, capCenter);
        const u = THREE.MathUtils.clamp(0.5 + relPos.dot(rightVec) * invDiameter, 0, 1);
        const v = THREE.MathUtils.clamp(0.5 + relPos.dot(dialUpVec) * invDiameter, 0, 1);
        uvAttr.setXY(vi, u, v);
      }
    }
  }

  uvAttr.needsUpdate = true;
}

function applyTextureToStandardMaterial(
  mat: THREE.Material,
  tex: THREE.CanvasTexture,
  options: {
    readonly emissiveHex: number;
    readonly emissiveIntensity: number;
    readonly roughness?: number;
    readonly metalness?: number;
    readonly clearStaleDetailMaps?: boolean;
  },
): boolean {
  const std = mat as THREE.MeshStandardMaterial;
  if (!('map' in std)) {
    return false;
  }
  std.map = tex;
  if (std.color) {
    std.color.setHex(0xffffff);
  }
  if ('emissiveMap' in std) {
    std.emissiveMap = tex;
  }
  if (std.emissive) {
    std.emissive.setHex(options.emissiveHex);
  }
  if ('emissiveIntensity' in std) {
    std.emissiveIntensity = options.emissiveIntensity;
  }
  if (options.roughness !== undefined && 'roughness' in std) {
    std.roughness = options.roughness;
  }
  if (options.metalness !== undefined && 'metalness' in std) {
    std.metalness = options.metalness;
  }
  if (options.clearStaleDetailMaps) {
    // Clear any GLB-baked procedural lettering normal/AO/ORM maps so old text reliefs
    // cannot ghost over the newly painted Nano Banana 3 artwork.
    if ('normalMap' in std) std.normalMap = null;
    if ('aoMap' in std) std.aoMap = null;
    if ('roughnessMap' in std) std.roughnessMap = null;
    if ('metalnessMap' in std) std.metalnessMap = null;
  }
  std.needsUpdate = true;
  return true;
}

/**
 * Upgrades the procedural A-frame chalkboard menu (`lib.chalkboard.albedo` &
 * `lib.chalkboard.roughness`), the Rathaus / Winterbahn clock dials (`Mat_ClockDial`,
 * with exact centered planar `[0,1]x[0,1]` UV re-projection and zero hands baked in),
 * and any GLB-embedded South Archway banner (`Mat_Sign_WintermarktArch`) with
 * Nano Banana 3 hand-painted 1898 Bavarian artwork.
 *
 * Gracefully falls back to the existing procedural/GLB textures for any asset that
 * fails to load.
 */
export async function upgradeChalkboardAndClockWithNanoBanana(
  lib: ProceduralTextureLibrary,
  scene: THREE.Scene,
): Promise<{ upgraded: string[]; failed: string[] }> {
  const upgraded: string[] = [];
  const failed: string[] = [];

  // Collect scene clock-dial and GLB archway-sign targets synchronously before awaiting loads
  const clockMeshes: Array<{
    mesh: THREE.Mesh;
    matIndices: Set<number> | null;
    materials: THREE.Material[];
  }> = [];
  const clockMaterialSet = new Set<THREE.Material>();

  const archMaterialSet = new Set<THREE.Material>();
  let archExistingFlipY = false;

  scene.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;

    if (Array.isArray(obj.material)) {
      const matchedIndices = new Set<number>();
      const matchedMats: THREE.Material[] = [];
      obj.material.forEach((mat, idx) => {
        if (isClockDialMaterial(mat)) {
          matchedIndices.add(idx);
          matchedMats.push(mat);
          clockMaterialSet.add(mat);
        }
        if (isArchwaySignMaterial(mat)) {
          const existingMap = (mat as THREE.MeshStandardMaterial).map;
          if (existingMap) archExistingFlipY = existingMap.flipY;
          archMaterialSet.add(mat);
        }
      });
      if (matchedIndices.size > 0) {
        clockMeshes.push({ mesh: obj, matIndices: matchedIndices, materials: matchedMats });
      }
    } else if (obj.material) {
      if (isClockDialMaterial(obj.material) || isClockDialMesh(obj)) {
        clockMaterialSet.add(obj.material);
        clockMeshes.push({ mesh: obj, matIndices: null, materials: [obj.material] });
      }
      if (isArchwaySignMaterial(obj.material)) {
        const existingMap = (obj.material as THREE.MeshStandardMaterial).map;
        if (existingMap) archExistingFlipY = existingMap.flipY;
        archMaterialSet.add(obj.material);
      }
    }
  });

  // Load all artwork textures in parallel
  const [chalkAlbedoOk, chalkRoughOk, chalkNormalOk, clockTex, archTex] = await Promise.all([
    hydrateCanvasTextureFromUrl(
      lib.chalkboard.albedo,
      NANO_BANANA_SIGNAGE_PATHS.chalkboardAlbedo,
    ),
    hydrateCanvasTextureFromUrl(
      lib.chalkboard.roughness,
      NANO_BANANA_SIGNAGE_PATHS.chalkboardRoughness,
    ),
    hydrateCanvasTextureFromUrl(
      lib.chalkboard.normal,
      NANO_BANANA_SIGNAGE_PATHS.chalkboardNormal,
    ),
    clockMeshes.length > 0
      ? loadArtCanvasTexture(NANO_BANANA_SIGNAGE_PATHS.rathausClock, {
          isColor: true,
          flipY: true,
          anisotropy: 8,
        })
      : Promise.resolve(null),
    archMaterialSet.size > 0
      ? loadArtCanvasTexture(NANO_BANANA_SIGNAGE_PATHS.archway, {
          isColor: true,
          flipY: archExistingFlipY,
          anisotropy: 8,
        })
      : Promise.resolve(null),
  ]);

  if (chalkAlbedoOk) {
    upgraded.push('chalkboard_menu_1898');
  } else {
    failed.push('chalkboard_menu_1898');
  }

  if (chalkRoughOk) {
    upgraded.push('chalkboard_menu_1898_roughness');
  } else {
    failed.push('chalkboard_menu_1898_roughness');
  }

  if (chalkNormalOk) {
    upgraded.push('chalkboard_menu_1898_normal');
  }

  if (clockMeshes.length > 0) {
    if (clockTex) {
      for (const entry of clockMeshes) {
        reprojectClockDialPlanarUVs(entry.mesh, entry.matIndices);
      }
      let appliedCount = 0;
      for (const mat of clockMaterialSet) {
        if (
          applyTextureToStandardMaterial(mat, clockTex, {
            emissiveHex: 0xffe6b8,
            emissiveIntensity: 0.68,
            roughness: 0.34,
          })
        ) {
          appliedCount++;
        }
      }
      if (appliedCount > 0) {
        upgraded.push('rathaus_clock_1898');
      } else {
        clockTex.dispose();
        failed.push('rathaus_clock_1898');
      }
    } else {
      failed.push('rathaus_clock_1898');
    }
  }

  if (archMaterialSet.size > 0) {
    if (archTex) {
      let appliedCount = 0;
      for (const mat of archMaterialSet) {
        if (
          applyTextureToStandardMaterial(mat, archTex, {
            emissiveHex: 0xffdfa6,
            emissiveIntensity: 0.42,
            roughness: 0.56,
            metalness: 0.06,
            clearStaleDetailMaps: true,
          })
        ) {
          appliedCount++;
        }
      }
      if (appliedCount > 0) {
        upgraded.push('archway_wintermarkt_1898_glb');
      } else {
        archTex.dispose();
        failed.push('archway_wintermarkt_1898_glb');
      }
    } else {
      failed.push('archway_wintermarkt_1898_glb');
    }
  }

  return { upgraded, failed };
}
