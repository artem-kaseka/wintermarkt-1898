import * as THREE from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  clamp,
  dot,
  float,
  materialRoughness,
  max,
  mix,
  normalMap,
  normalWorld,
  normalize,
  positionWorld,
  smoothstep,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { GLTFLoader, type GLTF } from 'three/addons/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import type { TSLShaderBundle } from '../types/MarketTypes';

// ---------------------------------------------------------------------------
// Public Types & Interfaces
// ---------------------------------------------------------------------------

export type CharacterArchetypeKey = 'santa' | 'lady' | 'gentleman' | 'child';

export type CharacterHatStyle =
  | 'top-hat'
  | 'bonnet'
  | 'beanie'
  | 'tyrolean'
  | 'fur-cap'
  | 'conductor-cap'
  | 'chef-cap'
  | 'bowler'
  | 'none';

export interface CharacterTextureBundle {
  woolNormal: THREE.Texture;
  woolGrain: THREE.Texture;
  velvetNormal: THREE.Texture;
  velvetGrain: THREE.Texture;
  knitNormal: THREE.Texture;
  knitGrain: THREE.Texture;
  furNormal: THREE.Texture;
  furGrain: THREE.Texture;
  leatherNormal: THREE.Texture;
  /** Optional procedural calfskin scuff/pebble grain map (falls back to internal map if omitted). */
  leatherGrain?: THREE.Texture;
  /** Optional procedural micro-pore human skin normal map (falls back to internal map if omitted). */
  skinNormal?: THREE.Texture;
  /** Optional procedural fine hair/satin strand normal & grain maps (fall back to internal maps if omitted). */
  hairNormal?: THREE.Texture;
  hairGrain?: THREE.Texture;
}

export interface CharacterPack {
  santa: THREE.Object3D;
  lady: THREE.Object3D;
  gentleman: THREE.Object3D;
  child: THREE.Object3D;
  dispose(): void;
}

export interface BoneSlot {
  bone: THREE.Bone;
  restPos: THREE.Vector3;
  restQuat: THREE.Quaternion;
  restWorldQuat: THREE.Quaternion;
  invRestWorldQuat: THREE.Quaternion;
  neutralWorldQuat: THREE.Quaternion;
  invNeutralWorldQuat: THREE.Quaternion;
  adductQuat: THREE.Quaternion | null;
}

export interface CharacterBones {
  hips: BoneSlot | null;
  spine: BoneSlot | null;
  chest: BoneSlot | null;
  neck: BoneSlot | null;
  head: BoneSlot | null;
  jaw: BoneSlot | null;
  eyelidL: BoneSlot | null;
  eyelidR: BoneSlot | null;
  shoulderL: BoneSlot | null;
  upperArmL: BoneSlot | null;
  forearmL: BoneSlot | null;
  handL: BoneSlot | null;
  shoulderR: BoneSlot | null;
  upperArmR: BoneSlot | null;
  forearmR: BoneSlot | null;
  handR: BoneSlot | null;
  thighL: BoneSlot | null;
  shinL: BoneSlot | null;
  footL: BoneSlot | null;
  thighR: BoneSlot | null;
  shinR: BoneSlot | null;
  footR: BoneSlot | null;
  coatFront: BoneSlot | null;
  coatBack: BoneSlot | null;
  coatL: BoneSlot | null;
  coatR: BoneSlot | null;
  scarf1: BoneSlot | null;
  scarf2: BoneSlot | null;
  hatTail1: BoneSlot | null;
  hatTail2: BoneSlot | null;
  all: BoneSlot[];
}

export interface SkinnedCharacterOptions {
  name: string;
  archetype: CharacterArchetypeKey;
  coatColor: number;
  coatSecondaryColor?: number;
  scarfColor?: number;
  hatStyle?: CharacterHatStyle;
  hatColor?: number;
  hatBandColor?: number;
  hairColor?: number;
  skinColor?: number;
  beardColor?: number;
  apronColor?: number;
  waistcoatColor?: number;
  mittenColor?: number;
  trouserColor?: number;
  spectacles?: boolean;
  scale?: number;
  /** Only true for Hero Santa (strictly 1 shadow-casting coat SkinnedMesh!) */
  castShadow?: boolean;
}

export interface SkinnedCharacterHandle {
  root: THREE.Group;
  archetype: CharacterArchetypeKey;
  bones: CharacterBones;
  handMountL: THREE.Group;
  handMountR: THREE.Group;
  mouthLocalY: number;
  mouthLocalZ: number;
  scale: number;
  skeletons: THREE.Skeleton[];
  poseBoneCharSpace(
    slot: BoneSlot | null,
    rx: number,
    ry: number,
    rz: number,
    order?: THREE.EulerOrder,
  ): void;
  offsetHips(dx: number, dy: number, dz: number): void;
  scaleBelly(sx: number, sy: number, sz: number): void;
  resetPose(): void;
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Module-Level Scratch Math Objects (Strictly Zero Per-Frame Allocations)
// ---------------------------------------------------------------------------

const _tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
const _tmpQChar = new THREE.Quaternion();
const _tmpAxisZ = new THREE.Vector3(0, 0, 1);
const _tmpBoneDir = new THREE.Vector3();
const _tmpWorldPos = new THREE.Vector3();
const _identityBindMat = new THREE.Matrix4();
const _mergeRelMat = new THREE.Matrix4();
const _mergeNormMat = new THREE.Matrix3();
const _mergeVec = new THREE.Vector3();
const _mergeCol = new THREE.Color();

/**
 * Conservative character-space bounding sphere for automatic WebGPU frustum culling
 * on all 28-bone SkinnedMeshes (encloses top hats, waving arms & tall pole-lanterns
 * with wide margin so characters never clip at viewport edges while off-screen actors cull cleanly).
 */
const SKINNED_CHAR_BOUNDING_SPHERE = new THREE.Sphere(new THREE.Vector3(0, 1.0, 0), 2.4);

// Little-endian 'glTF' magic header (0x46546c67)
const GLB_MAGIC = 0x46546c67;

function resolveAssetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  const cleanRel = relativePath.replace(/^\/+/, '');
  if (typeof window !== 'undefined' && window.location?.href) {
    return new URL(`${normalizedBase}${cleanRel}`, window.location.origin).href;
  }
  return `${normalizedBase}${cleanRel}`;
}

function mixHexColor(a: number, b: number, t: number): number {
  const ar = (a >> 16) & 0xff;
  const ag = (a >> 8) & 0xff;
  const ab = a & 0xff;
  const br = (b >> 16) & 0xff;
  const bg = (b >> 8) & 0xff;
  const bb = b & 0xff;
  const r = Math.round(ar + (br - ar) * t);
  const g = Math.round(ag + (bg - ag) * t);
  const bl = Math.round(ab + (bb - ab) * t);
  return (r << 16) | (g << 8) | bl;
}

// ---------------------------------------------------------------------------
// Safe GLB Character Library Loader (Draco-Compressed, Never Throws)
// ---------------------------------------------------------------------------

export async function loadCharacterPackSafe(): Promise<CharacterPack | null> {
  const glbUrl = resolveAssetUrl('models/characters.glb');
  const modelsDir = resolveAssetUrl('models/');
  const dracoDir = resolveAssetUrl('draco/');

  const loader = new GLTFLoader();
  const dracoLoader = new DRACOLoader();
  dracoLoader.setDecoderPath(dracoDir);
  loader.setDRACOLoader(dracoLoader);

  try {
    const res = await fetch(glbUrl, { cache: 'no-cache' });
    if (!res.ok) return null;

    const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
    if (contentType.includes('text/html')) return null;

    const buffer = await res.arrayBuffer();
    if (buffer.byteLength < 12) return null;

    const headerView = new DataView(buffer, 0, 12);
    if (headerView.getUint32(0, true) !== GLB_MAGIC) return null;

    const gltf = await new Promise<GLTF>((resolve, reject) => {
      loader.parse(
        buffer,
        modelsDir,
        (parsed) => resolve(parsed),
        (err) => reject(err),
      );
    });

    const santa = gltf.scene.getObjectByName('Arch_Santa');
    const lady = gltf.scene.getObjectByName('Arch_Lady');
    const gentleman = gltf.scene.getObjectByName('Arch_Gentleman');
    const child = gltf.scene.getObjectByName('Arch_Child');

    const disposeSceneResources = (): void => {
      const seenGeo = new Set<THREE.BufferGeometry>();
      const seenMat = new Set<THREE.Material>();
      const seenSkel = new Set<THREE.Skeleton>();
      gltf.scene.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          if (obj.geometry && !seenGeo.has(obj.geometry)) {
            seenGeo.add(obj.geometry);
            obj.geometry.dispose();
          }
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) {
            if (m && !seenMat.has(m)) {
              seenMat.add(m);
              m.dispose();
            }
          }
        }
        if (obj instanceof THREE.SkinnedMesh && obj.skeleton && !seenSkel.has(obj.skeleton)) {
          seenSkel.add(obj.skeleton);
          obj.skeleton.dispose();
        }
      });
    };

    if (!santa || !lady || !gentleman || !child) {
      disposeSceneResources();
      return null;
    }

    // Normalize archetype templates at local origin with clean rest world matrices
    for (const arch of [santa, lady, gentleman, child]) {
      arch.position.set(0, 0, 0);
      arch.rotation.set(0, 0, 0);
      arch.scale.set(1, 1, 1);
      arch.updateMatrixWorld(true);
    }

    let disposed = false;
    return {
      santa,
      lady,
      gentleman,
      child,
      dispose(): void {
        if (disposed) return;
        disposed = true;
        disposeSceneResources();
      },
    };
  } catch {
    return null;
  } finally {
    dracoLoader.dispose();
  }
}

// ---------------------------------------------------------------------------
// Procedural Fallback Micro-Detail Maps (Skin Pores, Hair Strands, Leather Scuff)
// ---------------------------------------------------------------------------

function hash2DChar(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function tiledNoiseChar(u: number, v: number, period: number, seed: number): number {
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
  const n00 = hash2DChar(x0, y0, seed);
  const n10 = hash2DChar(x1, y0, seed);
  const n01 = hash2DChar(x0, y1, seed);
  const n11 = hash2DChar(x1, y1, seed);
  return (n00 + (n10 - n00) * sx) + ((n01 + (n11 - n01) * sx) - (n00 + (n10 - n00) * sx)) * sy;
}

function buildCharacterDetailTextures(
  size: number,
  heightFn: (x: number, y: number) => number,
  normalStrength: number,
  repeatX: number,
  repeatY: number,
): { normal: THREE.DataTexture; grain: THREE.DataTexture } {
  const h = new Float32Array(size * size);
  const grainData = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const hv = THREE.MathUtils.clamp(heightFn(x, y), 0, 1);
      const idx = y * size + x;
      h[idx] = hv;
      const g = Math.round(hv * 255);
      const off = idx * 4;
      grainData[off] = g;
      grainData[off + 1] = g;
      grainData[off + 2] = g;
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
      const dx =
        (h[ym * size + xp] + 2 * h[y * size + xp] + h[yp * size + xp] -
          (h[ym * size + xm] + 2 * h[y * size + xm] + h[yp * size + xm])) *
        normalStrength;
      const dy =
        (h[yp * size + xm] + 2 * h[yp * size + x] + h[yp * size + xp] -
          (h[ym * size + xm] + 2 * h[ym * size + x] + h[ym * size + xp])) *
        normalStrength;
      const invLen = 1.0 / Math.hypot(dx, dy, 1.0);
      const off = (y * size + x) * 4;
      normalData[off] = Math.round(((-dx * invLen) * 0.5 + 0.5) * 255);
      normalData[off + 1] = Math.round(((-dy * invLen) * 0.5 + 0.5) * 255);
      normalData[off + 2] = Math.round((invLen * 0.5 + 0.5) * 255);
      normalData[off + 3] = 255;
    }
  }
  const configure = (data: Uint8Array): THREE.DataTexture => {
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
  };
  return { normal: configure(normalData), grain: configure(grainData) };
}

type CharacterFabricFamily = 'wool' | 'velvet' | 'knit' | 'fur' | 'leather' | 'hair';

export interface GarmentSurfaceSpec {
  hexColor: number;
  roughness: number;
  metalness: number;
  sheenStrength: number;
  snowDust: number;
  normalStrength: number;
  grainContrast: number;
  uvScale: number;
  /** 0 = tailored wool/velvet/leather/hair weave, 1 = lofty knit/shearling fur/beard */
  coarseWeight: number;
}

// ---------------------------------------------------------------------------
// Cached Per-Character WebGPU TSL Material Library (Shared WGSL Pipeline Templates!)
// ---------------------------------------------------------------------------
// CRITICAL PERFORMANCE DESIGN:
// Every fabric material uses the EXACT SAME TSL node graph with `uniform(...)` values
// (ZERO literal `vec3(r, g, b)` or float constants baked into WGSL, and ZERO `userData`
// materialReferences that could fail during Three.js WebGPU's shadow-pass override!).
// All ~85+ clothing/hair/hat/fur/leather/skin material instances emit byte-for-byte
// identical WGSL per family so WebGPU compiles ONLY ~6 shader programs total!

export class CharacterMaterialLibrary {
  private readonly shaders: TSLShaderBundle;
  private readonly textures: CharacterTextureBundle;
  private readonly cache = new Map<string, THREE.MeshStandardNodeMaterial>();
  private readonly owned: THREE.MeshStandardNodeMaterial[] = [];
  private readonly ownedTextures: THREE.Texture[] = [];
  private disposed = false;

  // Resolved micro-detail maps (either passed via bundle or generated once & owned here)
  private readonly leatherGrainTex: THREE.Texture;
  private readonly skinNormalTex: THREE.Texture;
  private readonly hairNormalTex: THREE.Texture;
  private readonly hairGrainTex: THREE.Texture;

  // Texture lookup tables per fabric family (identical sampler configs -> identical WGSL!)
  private readonly fabricNormals: Record<CharacterFabricFamily, THREE.Texture>;
  private readonly fabricGrains: Record<CharacterFabricFamily, THREE.Texture>;
  private readonly skinEmissiveNode: THREE.MeshStandardNodeMaterial['emissiveNode'];
  private readonly skinRoughnessNode: THREE.MeshStandardNodeMaterial['roughnessNode'];

  // Shared untinted singleton materials (compiled once, reused across all 28 characters)
  public readonly matUnifiedGarment: THREE.MeshStandardNodeMaterial;
  public readonly matEyes: THREE.MeshStandardNodeMaterial;
  public readonly matBoots: THREE.MeshStandardNodeMaterial;
  public readonly matFurTrim: THREE.MeshStandardNodeMaterial;
  public readonly matTrousersDark: THREE.MeshStandardNodeMaterial;
  public readonly matGlass: THREE.MeshStandardNodeMaterial;

  constructor(shaders: TSLShaderBundle, textures: CharacterTextureBundle) {
    this.shaders = shaders;
    this.textures = textures;

    // Generate any optional micro-detail textures once (128x128 lightweight maps -> ~64 KB each)
    if (textures.skinNormal) {
      this.skinNormalTex = textures.skinNormal;
    } else {
      const skinDetail = buildCharacterDetailTextures(
        128,
        (x, y) => {
          const u = x / 128;
          const v = y / 128;
          // Fine organic dermal micro-pores + gentle subtle cheek/brow grain (non-noisy, velvety)
          const poreA = tiledNoiseChar(u, v, 32, 411) * 0.45;
          const poreB = tiledNoiseChar(u, v, 64, 439) * 0.35;
          const dimple = Math.max(0, 0.55 - tiledNoiseChar(u, v, 48, 463)) * 0.30;
          return 0.50 + (poreA + poreB - 0.40) * 0.36 - dimple * 0.25;
        },
        0.95,
        5,
        5,
      );
      skinDetail.grain.dispose();
      this.skinNormalTex = skinDetail.normal;
      this.ownedTextures.push(skinDetail.normal);
    }

    if (textures.leatherGrain) {
      this.leatherGrainTex = textures.leatherGrain;
    } else {
      const leathDetail = buildCharacterDetailTextures(
        128,
        (x, y) => {
          const u = x / 128;
          const v = y / 128;
          const pebble = tiledNoiseChar(u, v, 28, 613) * 0.44;
          const scuff = tiledNoiseChar(u, v, 8, 641) * 0.36;
          const crease = Math.sin((v * 10 + scuff * 1.4) * Math.PI * 2) * 0.08;
          return 0.24 + pebble + scuff + crease;
        },
        1.1,
        3,
        3,
      );
      leathDetail.normal.dispose();
      this.leatherGrainTex = leathDetail.grain;
      this.ownedTextures.push(leathDetail.grain);
    }

    if (textures.hairNormal && textures.hairGrain) {
      this.hairNormalTex = textures.hairNormal;
      this.hairGrainTex = textures.hairGrain;
    } else {
      const hairDetail = buildCharacterDetailTextures(
        128,
        (x, y) => {
          const u = x / 128;
          const v = y / 128;
          // Fine directional combed hair strands / grosgrain satin weave along V
          const wave = tiledNoiseChar(u, v, 6, 821) * 0.45;
          const strandA = Math.sin((u * 46 + wave * 2.2) * Math.PI * 2) * 0.24;
          const strandB = Math.cos((u * 88 - v * 3 + wave) * Math.PI * 2) * 0.14;
          const clump = (tiledNoiseChar(u, v, 16, 853) - 0.5) * 0.24;
          return 0.50 + strandA + strandB + clump;
        },
        1.35,
        4,
        3,
      );
      this.hairNormalTex = textures.hairNormal ?? hairDetail.normal;
      this.hairGrainTex = textures.hairGrain ?? hairDetail.grain;
      if (!textures.hairNormal) this.ownedTextures.push(hairDetail.normal);
      else hairDetail.normal.dispose();
      if (!textures.hairGrain) this.ownedTextures.push(hairDetail.grain);
      else hairDetail.grain.dispose();
    }

    // Texture maps per fabric family (all share identical sampler flags & WGSL structure -> 1 GPU fragment program!)
    this.fabricNormals = {
      wool: textures.woolNormal,
      velvet: textures.velvetNormal,
      knit: textures.knitNormal,
      fur: textures.furNormal,
      leather: textures.leatherNormal,
      hair: this.hairNormalTex,
    };
    this.fabricGrains = {
      wool: textures.woolGrain,
      velvet: textures.velvetGrain,
      knit: textures.knitGrain,
      fur: textures.furGrain,
      leather: this.leatherGrainTex,
      hair: this.hairGrainTex,
    };

    // Build shared photorealistic human skin template (1 WGSL pipeline for all skin tones!)
    {
      const viewDir = normalize(cameraPosition.sub(positionWorld));
      const ndotv = max(dot(normalWorld, viewDir), 0.0);
      const oneMinus = float(1.0).sub(ndotv);
      const sheen = oneMinus.mul(oneMinus);
      const rim = sheen.mul(oneMinus);
      // Gentle natural warm subcutaneous bounce on lantern-facing cheeks/ears — strictly zero neon orange!
      const lanternWrap = max(dot(normalWorld, normalize(vec3(0.20, 0.34, 0.84))), 0.0)
        .mul(0.45)
        .add(0.55);
      const warmSSS = vec3(0.056, 0.022, 0.015)
        .mul(lanternWrap.mul(0.38).add(sheen.mul(0.62)))
        .mul(0.42);
      const ambientRim = this.shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.032);
      this.skinEmissiveNode = ambientRim.add(warmSSS);

      // Subtle micro-roughness variation across skin pores (velvety 0.72..0.80 matte finish)
      const poreSample = texture(this.skinNormalTex, uv().mul(vec2(5.0, 5.0))).b;
      this.skinRoughnessNode = clamp(
        materialRoughness.add(float(0.95).sub(poreSample).mul(0.24)),
        0.70,
        0.84,
      );
    }

    // 0. Unified Multi-PBR Garment TSL Material shared by ALL 28 characters' merged garment+hat SkinnedMeshes!
    //    Drives wool, velvet, knit, shearling fur, calfskin leather, hair, beard & antique brass in 1 WGSL pipeline!
    this.matUnifiedGarment = this.createUnifiedGarmentMaterial();

    // 1. Photorealistic corneal eyes (`Mat_Eyes`: pure white tint * baked sclera/iris/limbal/pupil COLOR_0!)
    this.matEyes = this.createEyesMaterial();

    // 2. Authentic scuffed Victorian calfskin leather boots & Santa's belt (`Mat_Boots`, roughness 0.34..0.46)
    this.matBoots = this.createFabricMaterial('Skinned_BootsLeather', 'leather', 0x1a1514, 0.39, {
      normalScale: 0.28,
      grainRepeat: [3.2, 3.2],
      grainContrast: 0.16,
      roughVar: 0.14,
      snowDust: 0.04,
      rimStrength: 0.055,
      sheenColor: 0x382c26,
      sheenStrength: 0.04,
      sheenRimBoost: 0.25,
    });

    // 3. Curly snow-white shearling fur trim (`Mat_FurTrim`)
    this.matFurTrim = this.createFabricMaterial('Skinned_ShearlingFur', 'fur', 0xf0f2f7, 0.92, {
      normalScale: 0.48,
      grainRepeat: [2.6, 2.6],
      grainContrast: 0.24,
      roughVar: 0.08,
      snowDust: 0.10,
      rimStrength: 0.09,
      sheenColor: 0xdce4f2,
      sheenStrength: 0.10,
      sheenRimBoost: 0.15,
    });

    // 4. Shared dark Victorian tailored wool trousers (`Mat_Trousers`)
    this.matTrousersDark = this.createFabricMaterial('Skinned_TrousersDark', 'wool', 0x22252e, 0.85, {
      normalScale: 0.32,
      grainRepeat: [3.0, 3.0],
      grainContrast: 0.20,
      roughVar: 0.09,
      snowDust: 0.0,
      rimStrength: 0.055,
      sheenColor: 0x3b404e,
      sheenStrength: 0.05,
      sheenRimBoost: 0.10,
    });

    // 5. Translucent brass-framed spectacle glass lenses (`Mat_Glass`)
    this.matGlass = this.createGlassMaterial();
  }

  private track(mat: THREE.MeshStandardNodeMaterial): THREE.MeshStandardNodeMaterial {
    this.owned.push(mat);
    return mat;
  }

  /**
   * Single shared WebGPU TSL NodeMaterial for consolidated per-character garment+hat SkinnedMeshes.
   * Reads per-vertex `aCharColor` (vec3), `aCharPbr` (roughness, metalness, sheen, snowDust),
   * and `aCharTexMix` (normalStrength, grainContrast, uvScale, coarseWeight).
   * 100% shadow-pass safe (zero materialReference; Hero Santa casts full silhouette in 1 draw call).
   */
  private createUnifiedGarmentMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'Skinned_UnifiedGarmentTSL';
    mat.roughness = 1.0;
    mat.metalness = 1.0;
    mat.envMapIntensity = 1.05;
    mat.side = THREE.FrontSide;

    const vColor = varying(attribute('aCharColor', 'vec3'), 'vCharColor');
    const vPbr = varying(attribute('aCharPbr', 'vec4'), 'vCharPbr');
    const vTex = varying(attribute('aCharTexMix', 'vec4'), 'vCharTexMix');

    const baseRough = vPbr.x;
    const baseMetal = vPbr.y;
    const sheenStrength = vPbr.z;
    const snowDustAmt = vPbr.w;

    const normStrength = vTex.x;
    const grainContrast = vTex.y;
    const uvScale = vTex.z;
    const coarseWeight = vTex.w;

    const uvFine = uv().mul(uvScale);
    const uvCoarse = uv().mul(uvScale.mul(0.86));

    const fineNormal = texture(this.textures.woolNormal, uvFine).rgb;
    const coarseNormal = texture(this.textures.furNormal, uvCoarse).rgb;
    const blendedNormal = mix(fineNormal, coarseNormal, coarseWeight);
    mat.normalNode = normalMap(blendedNormal, vec2(normStrength, normStrength));

    const fineGrain = texture(this.textures.woolGrain, uvFine).r;
    const coarseGrain = texture(this.textures.furGrain, uvCoarse).r;
    const grainSample = mix(fineGrain, coarseGrain, coarseWeight);

    const grainMod = grainSample.mul(grainContrast).add(float(1.0).sub(grainContrast.mul(0.5)));
    const grained = vColor.mul(grainMod);

    // Realistic light snow dusting strictly on upper shoulders/hats when snowing
    const snowMask = smoothstep(0.75, 0.97, normalWorld.y)
      .mul(this.shaders.uniforms.snowCoverage)
      .mul(snowDustAmt);
    mat.colorNode = mix(grained, vec3(0.91, 0.94, 0.99), snowMask);

    // Tactile micro-roughness (weave recesses subtly rougher, raised fibers/calfskin highlights smoother)
    mat.roughnessNode = clamp(
      baseRough.add(float(0.5).sub(grainSample).mul(0.11)),
      0.16,
      0.97,
    );
    mat.metalnessNode = baseMetal;

    // Photorealistic edge-grazing velvet/wool/fur peach-fuzz sheen + cool twilight ambient rim
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    const dielectricMask = float(1.0).sub(baseMetal);
    const sheenTint = mix(vColor, vec3(0.90, 0.88, 0.86), 0.28);
    const fabricSheen = sheenTint
      .mul(sheen.add(rim.mul(0.24)))
      .mul(sheenStrength)
      .mul(dielectricMask);
    const ambientRim = this.shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.068);
    mat.emissiveNode = ambientRim.add(fabricSheen);

    return this.track(mat);
  }

  /**
   * Resolves per-vertex color & multi-PBR surface parameters for any opaque garment/hat/brass slot
   * so all non-skin/non-eye/non-glass primitives merge into 1 unified SkinnedMesh per character.
   */
  public resolveGarmentSurface(
    slotName: string,
    opts: SkinnedCharacterOptions,
  ): GarmentSurfaceSpec | null {
    const isSanta = opts.archetype === 'santa';
    const hatStyle: CharacterHatStyle = opts.hatStyle ?? 'none';

    switch (slotName) {
      case 'Mat_Hair':
        return {
          hexColor: opts.hairColor ?? (isSanta ? 0xf3f5fa : 0x4b2f1c),
          roughness: 0.62,
          metalness: 0.0,
          sheenStrength: 0.075,
          snowDust: 0.05,
          normalStrength: 0.26,
          grainContrast: 0.20,
          uvScale: 3.2,
          coarseWeight: 0.35,
        };
      case 'Mat_Beard':
        return {
          hexColor: opts.beardColor ?? (isSanta ? 0xf4f6fb : 0x4b2f1c),
          roughness: 0.88,
          metalness: 0.0,
          sheenStrength: 0.095,
          snowDust: 0.02,
          normalStrength: 0.42,
          grainContrast: 0.20,
          uvScale: 2.8,
          coarseWeight: 1.0,
        };
      case 'Mat_Coat':
        return isSanta
          ? {
              hexColor: opts.coatColor,
              roughness: 0.74,
              metalness: 0.0,
              sheenStrength: 0.16,
              snowDust: 0.14,
              normalStrength: 0.34,
              grainContrast: 0.24,
              uvScale: 2.6,
              coarseWeight: 0.20,
            }
          : {
              hexColor: opts.coatColor,
              roughness: 0.84,
              metalness: 0.0,
              sheenStrength: 0.075,
              snowDust: 0.13,
              normalStrength: 0.38,
              grainContrast: 0.26,
              uvScale: 3.0,
              coarseWeight: 0.0,
            };
      case 'Mat_CoatSecondary': {
        const defaultSec =
          opts.archetype === 'child'
            ? 0x5c3c24
            : opts.archetype === 'lady'
              ? mixHexColor(opts.coatColor, 0x160c14, 0.26)
              : mixHexColor(opts.coatColor, 0x101216, 0.30);
        return {
          hexColor: opts.coatSecondaryColor ?? defaultSec,
          roughness: 0.80,
          metalness: 0.0,
          sheenStrength: 0.065,
          snowDust: 0.05,
          normalStrength: 0.32,
          grainContrast: 0.22,
          uvScale: 3.2,
          coarseWeight: 0.0,
        };
      }
      case 'Mat_FurTrim':
        return {
          hexColor: 0xf0f2f7,
          roughness: 0.92,
          metalness: 0.0,
          sheenStrength: 0.10,
          snowDust: 0.10,
          normalStrength: 0.48,
          grainContrast: 0.24,
          uvScale: 2.6,
          coarseWeight: 1.0,
        };
      case 'Mat_Scarf':
        return {
          hexColor: opts.scarfColor ?? 0xc42536,
          roughness: 0.90,
          metalness: 0.0,
          sheenStrength: 0.085,
          snowDust: 0.08,
          normalStrength: 0.44,
          grainContrast: 0.28,
          uvScale: 2.6,
          coarseWeight: 0.85,
        };
      case 'Mat_Waistcoat':
        return {
          hexColor: opts.waistcoatColor ?? 0x764c26,
          roughness: 0.72,
          metalness: 0.0,
          sheenStrength: 0.07,
          snowDust: 0.0,
          normalStrength: 0.26,
          grainContrast: 0.22,
          uvScale: 3.6,
          coarseWeight: 0.0,
        };
      case 'Mat_Trousers':
        return isSanta
          ? {
              hexColor: opts.trouserColor ?? 0x860e1a,
              roughness: 0.74,
              metalness: 0.0,
              sheenStrength: 0.14,
              snowDust: 0.04,
              normalStrength: 0.32,
              grainContrast: 0.22,
              uvScale: 2.8,
              coarseWeight: 0.20,
            }
          : {
              hexColor: opts.trouserColor ?? 0x22252e,
              roughness: 0.85,
              metalness: 0.0,
              sheenStrength: 0.05,
              snowDust: 0.0,
              normalStrength: 0.32,
              grainContrast: 0.20,
              uvScale: 3.0,
              coarseWeight: 0.0,
            };
      case 'Mat_Boots':
        return {
          hexColor: 0x1a1514,
          roughness: 0.39,
          metalness: 0.0,
          sheenStrength: 0.04,
          snowDust: 0.04,
          normalStrength: 0.22,
          grainContrast: 0.14,
          uvScale: 3.2,
          coarseWeight: 0.0,
        };
      case 'Mat_Mittens':
        return isSanta
          ? {
              hexColor: opts.mittenColor ?? 0x1d2d20,
              roughness: 0.43,
              metalness: 0.0,
              sheenStrength: 0.045,
              snowDust: 0.02,
              normalStrength: 0.22,
              grainContrast: 0.14,
              uvScale: 3.0,
              coarseWeight: 0.0,
            }
          : {
              hexColor: opts.mittenColor ?? opts.scarfColor ?? 0x6b2824,
              roughness: 0.90,
              metalness: 0.0,
              sheenStrength: 0.085,
              snowDust: 0.06,
              normalStrength: 0.42,
              grainContrast: 0.26,
              uvScale: 2.6,
              coarseWeight: 0.85,
            };
      case 'Mat_Hat': {
        const hatHex = opts.hatColor ?? opts.coatColor;
        if (isSanta) {
          return {
            hexColor: hatHex,
            roughness: 0.74,
            metalness: 0.0,
            sheenStrength: 0.16,
            snowDust: 0.14,
            normalStrength: 0.34,
            grainContrast: 0.24,
            uvScale: 2.6,
            coarseWeight: 0.20,
          };
        }
        if (hatStyle === 'beanie') {
          return {
            hexColor: hatHex,
            roughness: 0.90,
            metalness: 0.0,
            sheenStrength: 0.085,
            snowDust: 0.12,
            normalStrength: 0.44,
            grainContrast: 0.28,
            uvScale: 2.6,
            coarseWeight: 0.85,
          };
        }
        if (hatStyle === 'fur-cap') {
          return {
            hexColor: hatHex,
            roughness: 0.92,
            metalness: 0.0,
            sheenStrength: 0.09,
            snowDust: 0.14,
            normalStrength: 0.46,
            grainContrast: 0.24,
            uvScale: 2.6,
            coarseWeight: 1.0,
          };
        }
        return {
          hexColor: hatHex,
          roughness: 0.78,
          metalness: 0.0,
          sheenStrength: 0.065,
          snowDust: 0.15,
          normalStrength: 0.24,
          grainContrast: 0.16,
          uvScale: 3.6,
          coarseWeight: 0.0,
        };
      }
      case 'Mat_HatBand':
        return {
          hexColor: isSanta
            ? (opts.hatBandColor ?? 0x1b5c26)
            : (opts.hatBandColor ?? opts.scarfColor ?? 0xc42536),
          roughness: 0.54,
          metalness: 0.0,
          sheenStrength: 0.08,
          snowDust: 0.02,
          normalStrength: 0.16,
          grainContrast: 0.12,
          uvScale: 3.8,
          coarseWeight: 0.0,
        };
      case 'Mat_Apron':
        return {
          hexColor: opts.apronColor ?? 0xe4dcc8,
          roughness: 0.89,
          metalness: 0.0,
          sheenStrength: 0.04,
          snowDust: 0.0,
          normalStrength: 0.22,
          grainContrast: 0.18,
          uvScale: 3.8,
          coarseWeight: 0.0,
        };
      case 'Mat_Brass':
        return {
          hexColor: 0xcda557,
          roughness: 0.28,
          metalness: 0.90,
          sheenStrength: 0.0,
          snowDust: 0.0,
          normalStrength: 0.10,
          grainContrast: 0.08,
          uvScale: 3.6,
          coarseWeight: 0.0,
        };
      default:
        return null;
    }
  }

  private createEyesMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'Skinned_PhotorealEyes';
    mat.color = new THREE.Color(0xffffff);
    mat.vertexColors = true;
    mat.roughness = 0.08;
    mat.metalness = 0.0;
    mat.side = THREE.FrontSide;

    // Realistic wet corneal catchlight: tiny crisp warm lantern pinpoint (zero oversized anime glare!)
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const glintDirA = normalize(viewDir.add(vec3(0.22, 0.34, 0.20)));
    const glintDirB = normalize(viewDir.add(vec3(-0.26, -0.18, 0.22)));
    const glintA = smoothstep(0.976, 0.997, dot(normalWorld, glintDirA));
    const glintB = smoothstep(0.986, 0.998, dot(normalWorld, glintDirB)).mul(0.22);
    mat.emissiveNode = vec3(0.76, 0.69, 0.58).mul(glintA.add(glintB));

    return this.track(mat);
  }

  private createGlassMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'Skinned_SpectacleGlass';
    mat.color = new THREE.Color(0xfff6e6);
    mat.roughness = 0.06;
    mat.metalness = 0.10;
    mat.transparent = true;
    mat.opacity = 0.22;
    mat.depthWrite = false;
    mat.side = THREE.DoubleSide;

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const edgeGlint = oneMinus.mul(oneMinus);
    const sparkDir = normalize(viewDir.add(vec3(0.32, 0.44, 0.16)));
    const spark = smoothstep(0.92, 0.99, dot(normalWorld, sparkDir));
    mat.emissiveNode = vec3(0.96, 0.86, 0.68).mul(edgeGlint.mul(0.22).add(spark.mul(0.68)));

    return this.track(mat);
  }

  private createFabricMaterial(
    name: string,
    family: CharacterFabricFamily,
    hexColor: number,
    roughness: number,
    opts?: {
      normalScale?: number;
      grainRepeat?: [number, number];
      grainContrast?: number;
      roughVar?: number;
      snowDust?: number;
      rimStrength?: number;
      sheenColor?: number;
      sheenStrength?: number;
      sheenRimBoost?: number;
    },
  ): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = name;
    mat.color = new THREE.Color(hexColor);
    mat.vertexColors = false;
    mat.roughness = roughness;
    // Physically accurate dielectric metalness = 0.0 across all cloth/fur/leather/hair
    // (also prevents splitting WebGPU's numeric on/off material cache key!).
    mat.metalness = 0.0;
    mat.side = THREE.FrontSide;

    mat.normalMap = this.fabricNormals[family];
    const ns = opts?.normalScale ?? 0.34;
    mat.normalScale = new THREE.Vector2(ns, ns);

    // Pack all per-material parameters into uniform() nodes so EVERY fabric/coat/knit/velvet/fur/leather/hair
    // material emits the EXACT SAME WGSL shader string (1 shared GPU fragment program, shadow-pass safe!).
    const [gx, gy] = opts?.grainRepeat ?? [2.8, 2.8];
    const uBaseColor = uniform(new THREE.Color(hexColor));
    const uSheenColor = uniform(new THREE.Color(opts?.sheenColor ?? hexColor));
    const uParamsA = uniform(
      new THREE.Vector4(gx, gy, opts?.grainContrast ?? 0.24, opts?.snowDust ?? 0.0),
    );
    const uParamsB = uniform(
      new THREE.Vector4(
        opts?.rimStrength ?? 0.065,
        opts?.sheenStrength ?? 0.06,
        opts?.sheenRimBoost ?? 0.15,
        opts?.roughVar ?? 0.08,
      ),
    );
    const uRoughBase = uniform(roughness);

    const grainMap = this.fabricGrains[family];
    const grainSample = texture(grainMap, uv().mul(uParamsA.xy)).r;
    const grainMod = grainSample.mul(uParamsA.z).add(float(1.0).sub(uParamsA.z.mul(0.5)));
    const grained = uBaseColor.mul(grainMod);

    // Realistic light snow dusting strictly on upper shoulders/hats when snowing
    const snowMask = smoothstep(0.75, 0.97, normalWorld.y)
      .mul(this.shaders.uniforms.snowCoverage)
      .mul(uParamsA.w);
    mat.colorNode = mix(grained, vec3(0.91, 0.94, 0.99), snowMask);

    // Tactile fabric micro-roughness (weave recesses slightly rougher, raised fibers/scuffs subtly smoother)
    mat.roughnessNode = clamp(
      uRoughBase.add(float(0.5).sub(grainSample).mul(uParamsB.w)),
      0.18,
      0.98,
    );

    // Photorealistic edge-grazing velvet/wool peach-fuzz sheen + cool twilight rim
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    const ambientRim = this.shaders.uniforms.ambientTint.rgb.mul(rim).mul(uParamsB.x);
    const fabricSheen = uSheenColor.mul(sheen.add(rim.mul(uParamsB.z))).mul(uParamsB.y);
    mat.emissiveNode = ambientRim.add(fabricSheen);

    return this.track(mat);
  }

  public getSkinMaterial(skinHex: number): THREE.MeshStandardNodeMaterial {
    const key = `skin:${skinHex.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    // Preserves baked COLOR_0 rosy winter blush, nose tip, lips & orbital AO.
    // Shares ONE single WGSL pipeline across every skin tone via shared node refs!
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = `Skinned_Skin_${skinHex.toString(16)}`;
    mat.color = new THREE.Color(skinHex);
    mat.vertexColors = true;
    mat.roughness = 0.76;
    mat.metalness = 0.0;
    mat.side = THREE.FrontSide;
    mat.normalMap = this.skinNormalTex;
    mat.normalScale = new THREE.Vector2(0.14, 0.14);
    mat.emissiveNode = this.skinEmissiveNode;
    mat.roughnessNode = this.skinRoughnessNode;

    this.cache.set(key, this.track(mat));
    return mat;
  }

  public getCoatMaterial(coatHex: number, isVelvet: boolean): THREE.MeshStandardNodeMaterial {
    const key = `${isVelvet ? 'velvet' : 'wool'}:${coatHex.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = isVelvet
      ? this.createFabricMaterial(`Skinned_Velvet_${coatHex.toString(16)}`, 'velvet', coatHex, 0.74, {
          normalScale: 0.34,
          grainRepeat: [2.6, 2.6],
          grainContrast: 0.24,
          roughVar: 0.12,
          snowDust: 0.14,
          rimStrength: 0.08,
          sheenColor: mixHexColor(coatHex, 0xe84852, 0.42),
          sheenStrength: 0.16,
          sheenRimBoost: 0.42,
        })
      : this.createFabricMaterial(`Skinned_Coat_${coatHex.toString(16)}`, 'wool', coatHex, 0.84, {
          normalScale: 0.38,
          grainRepeat: [3.0, 3.0],
          grainContrast: 0.26,
          roughVar: 0.10,
          snowDust: 0.13,
          rimStrength: 0.068,
          sheenColor: mixHexColor(coatHex, 0xd8dce8, 0.22),
          sheenStrength: 0.075,
          sheenRimBoost: 0.18,
        });

    this.cache.set(key, mat);
    return mat;
  }

  public getCoatSecondaryMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `sec:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_CoatSec_${hexColor.toString(16)}`, 'wool', hexColor, 0.80, {
      normalScale: 0.32,
      grainRepeat: [3.2, 3.2],
      grainContrast: 0.22,
      roughVar: 0.09,
      snowDust: 0.05,
      rimStrength: 0.065,
      sheenColor: mixHexColor(hexColor, 0xd8dce8, 0.20),
      sheenStrength: 0.065,
      sheenRimBoost: 0.15,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getKnitMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `knit:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Knit_${hexColor.toString(16)}`, 'knit', hexColor, 0.90, {
      normalScale: 0.44,
      grainRepeat: [2.4, 2.8],
      grainContrast: 0.28,
      roughVar: 0.10,
      snowDust: 0.08,
      rimStrength: 0.07,
      sheenColor: mixHexColor(hexColor, 0xf2eee4, 0.28),
      sheenStrength: 0.085,
      sheenRimBoost: 0.18,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getHatMaterial(
    hexColor: number,
    style: CharacterHatStyle,
    isSanta: boolean,
  ): THREE.MeshStandardNodeMaterial {
    if (isSanta) {
      return this.getCoatMaterial(hexColor, true);
    }
    if (style === 'beanie') {
      return this.getKnitMaterial(hexColor);
    }
    if (style === 'fur-cap') {
      const key = `hatfur:${hexColor.toString(16)}`;
      const cached = this.cache.get(key);
      if (cached) return cached;
      const mat = this.createFabricMaterial(`Skinned_HatFur_${hexColor.toString(16)}`, 'fur', hexColor, 0.92, {
        normalScale: 0.46,
        grainRepeat: [2.6, 2.6],
        grainContrast: 0.24,
        roughVar: 0.08,
        snowDust: 0.14,
        rimStrength: 0.085,
        sheenColor: mixHexColor(hexColor, 0xd8dce8, 0.25),
        sheenStrength: 0.085,
        sheenRimBoost: 0.18,
      });
      this.cache.set(key, mat);
      return mat;
    }

    const key = `hat:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Hat_${hexColor.toString(16)}`, 'wool', hexColor, 0.78, {
      normalScale: 0.24,
      grainRepeat: [3.6, 3.6],
      grainContrast: 0.16,
      roughVar: 0.08,
      snowDust: 0.15,
      rimStrength: 0.065,
      sheenColor: mixHexColor(hexColor, 0xd8dce8, 0.22),
      sheenStrength: 0.065,
      sheenRimBoost: 0.16,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getHatBandMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `band:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_HatBand_${hexColor.toString(16)}`, 'hair', hexColor, 0.54, {
      normalScale: 0.16,
      grainRepeat: [4.0, 2.0],
      grainContrast: 0.12,
      roughVar: 0.08,
      snowDust: 0.02,
      rimStrength: 0.065,
      sheenColor: mixHexColor(hexColor, 0xf2e8d4, 0.24),
      sheenStrength: 0.08,
      sheenRimBoost: 0.22,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getHairMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `hair:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Hair_${hexColor.toString(16)}`, 'hair', hexColor, 0.62, {
      normalScale: 0.28,
      grainRepeat: [3.2, 2.2],
      grainContrast: 0.22,
      roughVar: 0.12,
      snowDust: 0.05,
      rimStrength: 0.065,
      sheenColor: mixHexColor(hexColor, 0xe8d8c0, 0.26),
      sheenStrength: 0.075,
      sheenRimBoost: 0.22,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getBeardMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `beard:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Beard_${hexColor.toString(16)}`, 'fur', hexColor, 0.88, {
      normalScale: 0.42,
      grainRepeat: [2.8, 2.8],
      grainContrast: 0.20,
      roughVar: 0.08,
      snowDust: 0.02,
      rimStrength: 0.09,
      sheenColor: mixHexColor(hexColor, 0xf4f6fc, 0.35),
      sheenStrength: 0.095,
      sheenRimBoost: 0.18,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getWaistcoatMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `waist:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Waistcoat_${hexColor.toString(16)}`, 'wool', hexColor, 0.72, {
      normalScale: 0.26,
      grainRepeat: [3.6, 3.6],
      grainContrast: 0.22,
      roughVar: 0.08,
      snowDust: 0.0,
      rimStrength: 0.06,
      sheenColor: mixHexColor(hexColor, 0xe8d4b0, 0.22),
      sheenStrength: 0.07,
      sheenRimBoost: 0.18,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getApronMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `apron:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    // Warm unbleached natural linen apron (slightly toned down to prevent bright stall-light blowout!)
    const mat = this.createFabricMaterial(`Skinned_Apron_${hexColor.toString(16)}`, 'wool', hexColor, 0.89, {
      normalScale: 0.22,
      grainRepeat: [3.8, 3.8],
      grainContrast: 0.18,
      roughVar: 0.08,
      snowDust: 0.0,
      rimStrength: 0.05,
      sheenColor: mixHexColor(hexColor, 0xd8cbb8, 0.30),
      sheenStrength: 0.04,
      sheenRimBoost: 0.10,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getMittenMaterial(hexColor: number, isLeather: boolean): THREE.MeshStandardNodeMaterial {
    if (isLeather) {
      const key = `mitleath:${hexColor.toString(16)}`;
      const cached = this.cache.get(key);
      if (cached) return cached;
      const mat = this.createFabricMaterial(`Skinned_MittenLeather_${hexColor.toString(16)}`, 'leather', hexColor, 0.43, {
        normalScale: 0.24,
        grainRepeat: [3.0, 3.0],
        grainContrast: 0.14,
        roughVar: 0.12,
        snowDust: 0.02,
        rimStrength: 0.06,
        sheenColor: mixHexColor(hexColor, 0x483c34, 0.30),
        sheenStrength: 0.045,
        sheenRimBoost: 0.22,
      });
      this.cache.set(key, mat);
      return mat;
    }
    return this.getKnitMaterial(hexColor);
  }

  public resolveMaterialSlot(
    slotName: string,
    opts: SkinnedCharacterOptions,
  ): THREE.Material | null {
    const isSanta = opts.archetype === 'santa';
    const hatStyle: CharacterHatStyle = opts.hatStyle ?? 'none';

    switch (slotName) {
      case 'Mat_Skin':
        return this.getSkinMaterial(opts.skinColor ?? (isSanta ? 0xf5bda3 : 0xf0baa0));
      case 'Mat_Eyes':
        return this.matEyes;
      case 'Mat_Hair':
        return this.getHairMaterial(opts.hairColor ?? (isSanta ? 0xf3f5fa : 0x4b2f1c));
      case 'Mat_Beard':
        return this.getBeardMaterial(opts.beardColor ?? (isSanta ? 0xf4f6fb : 0x4b2f1c));
      case 'Mat_Coat':
        return this.getCoatMaterial(opts.coatColor, isSanta);
      case 'Mat_CoatSecondary': {
        const defaultSec =
          opts.archetype === 'child'
            ? 0x5c3c24 // carved wood duffle toggles
            : opts.archetype === 'lady'
              ? mixHexColor(opts.coatColor, 0x160c14, 0.26) // deeper velvet capelet & sash
              : mixHexColor(opts.coatColor, 0x101216, 0.30); // tailored lapels & cuffs
        return this.getCoatSecondaryMaterial(opts.coatSecondaryColor ?? defaultSec);
      }
      case 'Mat_FurTrim':
        return this.matFurTrim;
      case 'Mat_Scarf':
        return this.getKnitMaterial(opts.scarfColor ?? 0xc42536);
      case 'Mat_Waistcoat':
        return this.getWaistcoatMaterial(opts.waistcoatColor ?? 0x764c26);
      case 'Mat_Trousers':
        if (isSanta) {
          return this.getCoatMaterial(opts.trouserColor ?? 0x860e1a, true);
        }
        return this.matTrousersDark;
      case 'Mat_Boots':
        return this.matBoots;
      case 'Mat_Mittens':
        if (isSanta) {
          return this.getMittenMaterial(opts.mittenColor ?? 0x1d2d20, true);
        }
        return this.getMittenMaterial(opts.mittenColor ?? opts.scarfColor ?? 0x6b2824, false);
      case 'Mat_Hat':
        return this.getHatMaterial(opts.hatColor ?? opts.coatColor, hatStyle, isSanta);
      case 'Mat_HatBand':
        if (isSanta) {
          // On Arch_Santa, Mat_HatBand is Santa's evergreen holly leaves!
          return this.getHatBandMaterial(opts.hatBandColor ?? 0x1b5c26);
        }
        return this.getHatBandMaterial(opts.hatBandColor ?? opts.scarfColor ?? 0xc42536);
      case 'Mat_Apron':
        return this.getApronMaterial(opts.apronColor ?? 0xe4dcc8);
      case 'Mat_Brass':
        return this.shaders.materials.brushedBrass;
      case 'Mat_Glass':
        return this.matGlass;
      default:
        return null;
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (let i = 0; i < this.owned.length; i++) {
      this.owned[i].dispose();
    }
    this.owned.length = 0;
    for (let i = 0; i < this.ownedTextures.length; i++) {
      this.ownedTextures[i].dispose();
    }
    this.ownedTextures.length = 0;
    this.cache.clear();
  }
}

// ---------------------------------------------------------------------------
// Archetype Cloning, Skeleton Deduplication & 28-Bone Character-Space Engine
// ---------------------------------------------------------------------------

const HAT_NODE_MAP: Record<Exclude<CharacterHatStyle, 'none'>, string> = {
  'top-hat': 'Hat_TopHat',
  bowler: 'Hat_Bowler',
  'fur-cap': 'Hat_FurCap',
  tyrolean: 'Hat_Tyrolean',
  'chef-cap': 'Hat_ChefCap',
  'conductor-cap': 'Hat_ConductorCap',
  bonnet: 'Hat_Bonnet',
  beanie: 'Hat_Beanie',
};

const ALL_HAT_NAMES = new Set<string>(Object.values(HAT_NODE_MAP));

const CANONICAL_BONE_NAMES = new Set<string>([
  'Hips',
  'Spine',
  'Chest',
  'Neck',
  'Head',
  'Jaw',
  'Eyelid_L',
  'Eyelid_R',
  'Shoulder_L',
  'UpperArm_L',
  'Forearm_L',
  'Hand_L',
  'Shoulder_R',
  'UpperArm_R',
  'Forearm_R',
  'Hand_R',
  'Thigh_L',
  'Shin_L',
  'Foot_L',
  'Thigh_R',
  'Shin_R',
  'Foot_R',
  'CoatFront',
  'CoatBack',
  'Coat_L',
  'Coat_R',
  'Scarf_1',
  'Scarf_2',
  'HatTail_1',
  'HatTail_2',
]);

/**
 * Normalizes GLTFLoader's `createUniqueName` deduplication suffixes (`Hips_1`,
 * `UpperArm_L_3`, `Scarf_1_2`, `Hat_FurCap_2`, etc.) back to the canonical
 * Blender node/bone name.
 */
function canonicalBoneName(rawName: string): string {
  if (CANONICAL_BONE_NAMES.has(rawName)) return rawName;
  const stripped = rawName.replace(/_\d+$/, '');
  if (CANONICAL_BONE_NAMES.has(stripped)) return stripped;
  return rawName;
}

function canonicalHatName(rawName: string): string | null {
  if (ALL_HAT_NAMES.has(rawName)) return rawName;
  const stripped = rawName.replace(/_\d+$/, '');
  if (ALL_HAT_NAMES.has(stripped)) return stripped;
  return null;
}

function canonicalAttachmentName(rawName: string): string {
  return rawName.replace(/_\d+$/, '');
}

/** Relaxed downward arm angle out from vertical (natural tailored hang clearing coats/skirts cleanly) */
const TARGET_ARM_REST_OUT_RAD: Record<CharacterArchetypeKey, number> = {
  santa: 0.165, // ~9.5° relaxed drape clearing Santa's velvet robe
  lady: 0.175, // ~10.0° graceful drape clearing Victorian promenade skirt
  gentleman: 0.115, // ~6.6° crisp tailored coat silhouette
  child: 0.155, // ~8.9° cozy Alpine duffle coat silhouette
};

/** Exact palm center offset along Hand_L/R bone +Y axis (from blender/generate_characters.py mitten pouch) */
const HAND_PALM_OFFSET_Y: Record<CharacterArchetypeKey, number> = {
  santa: 0.066,
  lady: 0.052,
  gentleman: 0.059,
  child: 0.046,
};

const MOUTH_Z_OFFSET: Record<CharacterArchetypeKey, number> = {
  santa: 0.15,
  lady: 0.125,
  gentleman: 0.135,
  child: 0.115,
};

function resolveSelectedHatName(
  archetype: CharacterArchetypeKey,
  hatStyle: CharacterHatStyle | undefined,
): string | null {
  if (archetype === 'santa' || !hatStyle || hatStyle === 'none') return null;
  if (archetype === 'lady') {
    return hatStyle === 'fur-cap' ? 'Hat_FurCap' : 'Hat_Bonnet';
  }
  if (archetype === 'child') {
    return hatStyle === 'fur-cap' ? 'Hat_FurCap' : 'Hat_Beanie';
  }
  // Gentleman supports all 6 gentleman hats
  const candidate = HAT_NODE_MAP[hatStyle];
  if (
    candidate === 'Hat_TopHat' ||
    candidate === 'Hat_Bowler' ||
    candidate === 'Hat_FurCap' ||
    candidate === 'Hat_Tyrolean' ||
    candidate === 'Hat_ChefCap' ||
    candidate === 'Hat_ConductorCap'
  ) {
    return candidate;
  }
  return 'Hat_Bowler';
}

function getSourceMaterialName(mat: THREE.Material | THREE.Material[]): string {
  if (Array.isArray(mat)) {
    return mat[0]?.name ?? '';
  }
  return mat?.name ?? '';
}

export function cloneSkinnedCharacter(
  pack: CharacterPack,
  matLib: CharacterMaterialLibrary,
  opts: SkinnedCharacterOptions,
): SkinnedCharacterHandle {
  const template = pack[opts.archetype];
  const clonedArch = SkeletonUtils.clone(template);
  clonedArch.name = `${opts.name}_Rig`;
  clonedArch.position.set(0, 0, 0);
  clonedArch.rotation.set(0, 0, 0);
  clonedArch.scale.set(1, 1, 1);

  const root = new THREE.Group();
  root.name = opts.name;
  const scale = opts.scale ?? 1.0;
  root.scale.setScalar(scale);

  // Keep clonedArch detached at identity (scale = 1) during bind-pose merging & rest-pose capture!
  // 1. Prune unused switchable hats (direct children of Head bone!), optional beard, and optional apron
  const desiredHat = resolveSelectedHatName(opts.archetype, opts.hatStyle);
  const toRemove: THREE.Object3D[] = [];
  let headBoneNode: THREE.Bone | null = null;

  clonedArch.traverse((obj) => {
    if (obj === clonedArch) return;
    if (obj instanceof THREE.Bone && canonicalBoneName(obj.name) === 'Head') {
      headBoneNode = obj;
    }
    const baseAttachment = canonicalAttachmentName(obj.name);
    if (baseAttachment === 'FacialHair_Beard' && opts.beardColor === undefined) {
      if (!(obj.parent && canonicalAttachmentName(obj.parent.name) === 'FacialHair_Beard')) {
        toRemove.push(obj);
      }
      return;
    }
    if (baseAttachment === 'Apron_Artisan' && opts.apronColor === undefined) {
      if (!(obj.parent && canonicalAttachmentName(obj.parent.name) === 'Apron_Artisan')) {
        toRemove.push(obj);
      }
    }
  });

  if (headBoneNode) {
    for (const child of (headBoneNode as THREE.Bone).children) {
      const hatBase = canonicalHatName(child.name);
      if (hatBase && hatBase !== desiredHat) {
        toRemove.push(child);
      }
    }
  }
  for (let i = 0; i < toRemove.length; i++) {
    const node = toRemove[i];
    if (node.parent) node.parent.remove(node);
  }

  // Optional brass spectacles for bearded/elder shopkeepers (e.g., Erzgebirge Toymaker)
  if (opts.spectacles && opts.archetype !== 'santa' && headBoneNode) {
    let srcSpecs: THREE.Object3D | null = null;
    pack.santa.traverse((o) => {
      if (!srcSpecs && canonicalAttachmentName(o.name) === 'Santa_Spectacles') {
        srcSpecs = o;
      }
    });
    if (srcSpecs) {
      const specsClone = (srcSpecs as THREE.Object3D).clone(true);
      specsClone.name = `${opts.name}_Spectacles`;
      specsClone.position.set(0, -0.004, -0.004);
      specsClone.scale.setScalar(0.95);
      (headBoneNode as THREE.Bone).add(specsClone);
    }
  }

  // 2. Runtime Multi-PBR SkinnedMesh Consolidation (60 FPS unlock!):
  //    Merge ALL opaque garments (coat, secondary, fur trim, scarf, waistcoat, trousers, boots,
  //    mittens, hair, beard, apron, brass, plus the selected Head-bone Hat & spectacle brass frame!)
  //    into ONE indexed SkinnedMesh per character using `matLib.matUnifiedGarment`!
  //    Keep `Mat_Skin`, `Mat_Eyes`, and translucent `Mat_Glass` separate for razor-sharp facial shading.
  clonedArch.updateMatrixWorld(true);

  let sharedSkeleton: THREE.Skeleton | null = null;
  clonedArch.traverse((obj) => {
    if (!sharedSkeleton && obj instanceof THREE.SkinnedMesh && obj.skeleton) {
      sharedSkeleton = obj.skeleton;
    }
  });

  const sharedBoneIndexMap = new Map<THREE.Bone, number>();
  if (sharedSkeleton) {
    const skel = sharedSkeleton as THREE.Skeleton;
    for (let bi = 0; bi < skel.bones.length; bi++) {
      sharedBoneIndexMap.set(skel.bones[bi], bi);
    }
  }
  const headBoneIndex =
    headBoneNode !== null ? (sharedBoneIndexMap.get(headBoneNode) ?? -1) : -1;

  const isDescendantOf = (node: THREE.Object3D, ancestor: THREE.Object3D | null): boolean => {
    if (!ancestor) return false;
    let cur = node.parent;
    while (cur) {
      if (cur === ancestor) return true;
      cur = cur.parent;
    }
    return false;
  };

  interface GarmentMergeSource {
    mesh: THREE.Mesh;
    isSkinned: boolean;
    spec: GarmentSurfaceSpec;
    matrix: THREE.Matrix4;
    boneRemap: Uint16Array | null;
  }

  const garmentSources: GarmentMergeSource[] = [];
  const redundantSkeletonSet = new Set<THREE.Skeleton>();
  const ownedGeometries: THREE.BufferGeometry[] = [];
  let assignedFallbackCoatShadow = false;

  clonedArch.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;

    const origMatName = getSourceMaterialName(obj.material);
    const isSeparateSlot =
      origMatName === 'Mat_Skin' ||
      origMatName === 'Mat_Eyes' ||
      origMatName === 'Mat_Glass';
    const garmentSpec =
      !isSeparateSlot && sharedSkeleton
        ? matLib.resolveGarmentSurface(origMatName, opts)
        : null;

    if (garmentSpec && sharedSkeleton) {
      if (obj instanceof THREE.SkinnedMesh && obj.skeleton) {
        const srcBones = obj.skeleton.bones;
        const remap = new Uint16Array(srcBones.length);
        let allMapped = true;
        for (let bi = 0; bi < srcBones.length; bi++) {
          const mappedIdx = sharedBoneIndexMap.get(srcBones[bi]);
          if (mappedIdx === undefined) {
            allMapped = false;
            break;
          }
          remap[bi] = mappedIdx;
        }
        if (allMapped) {
          garmentSources.push({
            mesh: obj,
            isSkinned: true,
            spec: garmentSpec,
            matrix: obj.bindMatrix.clone(),
            boneRemap: remap,
          });
          if (obj.skeleton !== sharedSkeleton) {
            redundantSkeletonSet.add(obj.skeleton);
          }
          return;
        }
      } else if (headBoneIndex >= 0 && isDescendantOf(obj, headBoneNode)) {
        // Bake rigid Head-bone Hat / Spectacle Brass Frame directly onto Head bone!
        garmentSources.push({
          mesh: obj,
          isSkinned: false,
          spec: garmentSpec,
          matrix: obj.matrixWorld.clone(),
          boneRemap: null,
        });
        return;
      }
    }

    // Separate kept meshes: Mat_Skin, Mat_Eyes, Mat_Glass (and any unmerged fallback)
    const mapped = matLib.resolveMaterialSlot(origMatName, opts);
    if (mapped) {
      obj.material = mapped;
    }

    const isEyeOrGlass = origMatName === 'Mat_Eyes' || origMatName === 'Mat_Glass';
    if (
      garmentSources.length === 0 &&
      opts.castShadow &&
      origMatName === 'Mat_Coat' &&
      !assignedFallbackCoatShadow
    ) {
      obj.castShadow = true;
      assignedFallbackCoatShadow = true;
    } else {
      obj.castShadow = false;
    }
    obj.receiveShadow = !isEyeOrGlass;

    if (obj instanceof THREE.SkinnedMesh) {
      obj.boundingSphere = SKINNED_CHAR_BOUNDING_SPHERE;
      obj.frustumCulled = true;

      if (sharedSkeleton && obj.skeleton !== sharedSkeleton) {
        const srcBones = obj.skeleton.bones;
        const skel = sharedSkeleton as THREE.Skeleton;
        if (srcBones.length === skel.bones.length) {
          let sameBones = true;
          for (let bi = 0; bi < skel.bones.length; bi++) {
            if (srcBones[bi] !== skel.bones[bi]) {
              sameBones = false;
              break;
            }
          }
          if (sameBones) {
            redundantSkeletonSet.add(obj.skeleton);
            obj.bind(skel, obj.bindMatrix);
          }
        }
      }
    }
  });

  // Build ONE indexed multi-PBR SkinnedMesh for all merged garments + hat + brass hardware
  if (garmentSources.length > 0 && sharedSkeleton) {
    let totalVerts = 0;
    let totalIndices = 0;
    for (let s = 0; s < garmentSources.length; s++) {
      const geo = garmentSources[s].mesh.geometry;
      const posAttr = geo.getAttribute('position');
      if (!posAttr || posAttr.count === 0) continue;
      totalVerts += posAttr.count;
      totalIndices += geo.index ? geo.index.count : posAttr.count;
    }

    if (totalVerts > 0 && totalIndices > 0) {
      const positions = new Float32Array(totalVerts * 3);
      const normals = new Float32Array(totalVerts * 3);
      const uvs = new Float32Array(totalVerts * 2);
      const skinIndices = new Uint16Array(totalVerts * 4);
      const skinWeights = new Float32Array(totalVerts * 4);
      const charColors = new Float32Array(totalVerts * 3);
      const charPbr = new Float32Array(totalVerts * 4);
      const charTexMix = new Float32Array(totalVerts * 4);
      const indices =
        totalVerts <= 65535
          ? new Uint16Array(totalIndices)
          : new Uint32Array(totalIndices);

      let vCursor = 0;
      let iCursor = 0;

      for (let s = 0; s < garmentSources.length; s++) {
        const src = garmentSources[s];
        const geo = src.mesh.geometry;
        const posAttr = geo.getAttribute('position');
        if (!posAttr || posAttr.count === 0) continue;

        const normAttr = geo.getAttribute('normal');
        const uvAttr = geo.getAttribute('uv');
        const siAttr = src.isSkinned ? geo.getAttribute('skinIndex') : null;
        const swAttr = src.isSkinned ? geo.getAttribute('skinWeight') : null;
        const vCount = posAttr.count;

        _mergeRelMat.copy(src.matrix);
        _mergeNormMat.getNormalMatrix(_mergeRelMat);
        _mergeCol.setHex(src.spec.hexColor);
        const cr = _mergeCol.r;
        const cg = _mergeCol.g;
        const cb = _mergeCol.b;
        const {
          roughness,
          metalness,
          sheenStrength,
          snowDust,
          normalStrength,
          grainContrast,
          uvScale,
          coarseWeight,
        } = src.spec;

        for (let vi = 0; vi < vCount; vi++) {
          const vOut = vCursor + vi;
          const o2 = vOut * 2;
          const o3 = vOut * 3;
          const o4 = vOut * 4;

          _mergeVec
            .set(posAttr.getX(vi), posAttr.getY(vi), posAttr.getZ(vi))
            .applyMatrix4(_mergeRelMat);
          positions[o3] = _mergeVec.x;
          positions[o3 + 1] = _mergeVec.y;
          positions[o3 + 2] = _mergeVec.z;

          if (normAttr) {
            _mergeVec
              .set(normAttr.getX(vi), normAttr.getY(vi), normAttr.getZ(vi))
              .applyMatrix3(_mergeNormMat);
            const lenSq = _mergeVec.lengthSq();
            if (lenSq > 1e-10) {
              _mergeVec.divideScalar(Math.sqrt(lenSq));
            } else {
              _mergeVec.set(0, 1, 0);
            }
          } else {
            _mergeVec.set(0, 1, 0);
          }
          normals[o3] = _mergeVec.x;
          normals[o3 + 1] = _mergeVec.y;
          normals[o3 + 2] = _mergeVec.z;

          if (uvAttr) {
            uvs[o2] = uvAttr.getX(vi);
            uvs[o2 + 1] = uvAttr.getY(vi);
          }

          if (src.isSkinned && siAttr && swAttr && src.boneRemap) {
            const remap = src.boneRemap;
            skinIndices[o4] = remap[siAttr.getX(vi)] ?? 0;
            skinIndices[o4 + 1] = remap[siAttr.getY(vi)] ?? 0;
            skinIndices[o4 + 2] = remap[siAttr.getZ(vi)] ?? 0;
            skinIndices[o4 + 3] = remap[siAttr.getW(vi)] ?? 0;
            skinWeights[o4] = swAttr.getX(vi);
            skinWeights[o4 + 1] = swAttr.getY(vi);
            skinWeights[o4 + 2] = swAttr.getZ(vi);
            skinWeights[o4 + 3] = swAttr.getW(vi);
          } else {
            skinIndices[o4] = headBoneIndex;
            skinIndices[o4 + 1] = 0;
            skinIndices[o4 + 2] = 0;
            skinIndices[o4 + 3] = 0;
            skinWeights[o4] = 1.0;
            skinWeights[o4 + 1] = 0.0;
            skinWeights[o4 + 2] = 0.0;
            skinWeights[o4 + 3] = 0.0;
          }

          charColors[o3] = cr;
          charColors[o3 + 1] = cg;
          charColors[o3 + 2] = cb;

          charPbr[o4] = roughness;
          charPbr[o4 + 1] = metalness;
          charPbr[o4 + 2] = sheenStrength;
          charPbr[o4 + 3] = snowDust;

          charTexMix[o4] = normalStrength;
          charTexMix[o4 + 1] = grainContrast;
          charTexMix[o4 + 2] = uvScale;
          charTexMix[o4 + 3] = coarseWeight;
        }

        if (geo.index) {
          const idxAttr = geo.index;
          for (let ii = 0; ii < idxAttr.count; ii++) {
            indices[iCursor++] = idxAttr.getX(ii) + vCursor;
          }
        } else {
          for (let vi = 0; vi < vCount; vi++) {
            indices[iCursor++] = vCursor + vi;
          }
        }

        vCursor += vCount;
      }

      const mergedGeo = new THREE.BufferGeometry();
      mergedGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      mergedGeo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
      mergedGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      mergedGeo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
      mergedGeo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
      mergedGeo.setAttribute('aCharColor', new THREE.BufferAttribute(charColors, 3));
      mergedGeo.setAttribute('aCharPbr', new THREE.BufferAttribute(charPbr, 4));
      mergedGeo.setAttribute('aCharTexMix', new THREE.BufferAttribute(charTexMix, 4));
      mergedGeo.setIndex(new THREE.BufferAttribute(indices, 1));
      mergedGeo.computeBoundingBox();
      mergedGeo.boundingSphere = SKINNED_CHAR_BOUNDING_SPHERE;
      ownedGeometries.push(mergedGeo);

      const unifiedMesh = new THREE.SkinnedMesh(mergedGeo, matLib.matUnifiedGarment);
      unifiedMesh.name = `${opts.name}_Garments`;
      // Strict shadow budget: ONLY Hero Santa has castShadow = true (1 single full-garment shadow caster!)
      unifiedMesh.castShadow = Boolean(opts.castShadow);
      unifiedMesh.receiveShadow = true;
      unifiedMesh.boundingSphere = SKINNED_CHAR_BOUNDING_SPHERE;
      unifiedMesh.frustumCulled = true;
      clonedArch.add(unifiedMesh);
      unifiedMesh.bind(sharedSkeleton as THREE.Skeleton, _identityBindMat);

      // Remove merged source sub-meshes & prune now-empty wrapper groups (e.g. Hat_*, Apron_*, Beard)
      for (let s = 0; s < garmentSources.length; s++) {
        const m = garmentSources[s].mesh;
        const parent = m.parent;
        if (parent) {
          parent.remove(m);
          if (
            parent !== clonedArch &&
            parent !== headBoneNode &&
            parent.children.length === 0 &&
            parent.parent
          ) {
            parent.parent.remove(parent);
          }
        }
      }
    }
  }

  // Dispose redundant cloned skeletons that were consolidated into sharedSkeleton
  for (const redSkel of redundantSkeletonSet) {
    redSkel.dispose();
  }

  const skeletons: THREE.Skeleton[] = [];
  const skelSet = new Set<THREE.Skeleton>();
  clonedArch.traverse((obj) => {
    if (obj instanceof THREE.SkinnedMesh && obj.skeleton && !skelSet.has(obj.skeleton)) {
      skelSet.add(obj.skeleton);
      skeletons.push(obj.skeleton);
    }
  });

  // 3. Cache all 28 bone rest local + world orientations cleanly in character space (still at scale = 1!)
  clonedArch.updateMatrixWorld(true);

  const boneMap = new Map<string, THREE.Bone>();
  clonedArch.traverse((obj) => {
    if (obj instanceof THREE.Bone) {
      boneMap.set(canonicalBoneName(obj.name), obj);
    }
  });

  // Compute exact A-pose -> relaxed-vertical adduction quaternions for Left & Right arms
  const targetOutRad = TARGET_ARM_REST_OUT_RAD[opts.archetype];
  let qAdductL = new THREE.Quaternion();
  let qAdductR = new THREE.Quaternion();

  const uaLBone = boneMap.get('UpperArm_L');
  if (uaLBone) {
    const rw = new THREE.Quaternion();
    uaLBone.getWorldQuaternion(rw);
    _tmpBoneDir.set(0, 1, 0).applyQuaternion(rw);
    const restOutL = Math.atan2(_tmpBoneDir.x, -_tmpBoneDir.y);
    const deltaL = Math.max(0, restOutL - targetOutRad);
    qAdductL.setFromAxisAngle(_tmpAxisZ, -deltaL);
  }
  const uaRBone = boneMap.get('UpperArm_R');
  if (uaRBone) {
    const rw = new THREE.Quaternion();
    uaRBone.getWorldQuaternion(rw);
    _tmpBoneDir.set(0, 1, 0).applyQuaternion(rw);
    const restOutR = Math.atan2(-_tmpBoneDir.x, -_tmpBoneDir.y);
    const deltaR = Math.max(0, restOutR - targetOutRad);
    qAdductR.setFromAxisAngle(_tmpAxisZ, +deltaR);
  }

  const allSlots: BoneSlot[] = [];
  const buildSlot = (
    boneName: string,
    postAdductQuat: THREE.Quaternion | null = null,
    isUpperArmAdductor = false,
  ): BoneSlot | null => {
    const bone = boneMap.get(boneName);
    if (!bone) return null;
    const restPos = bone.position.clone();
    const restQuat = bone.quaternion.clone();
    const restWorldQuat = new THREE.Quaternion();
    bone.getWorldQuaternion(restWorldQuat);
    const invRestWorldQuat = restWorldQuat.clone().invert();

    const neutralWorldQuat = postAdductQuat
      ? postAdductQuat.clone().multiply(restWorldQuat)
      : restWorldQuat.clone();
    const invNeutralWorldQuat = neutralWorldQuat.clone().invert();

    const slot: BoneSlot = {
      bone,
      restPos,
      restQuat,
      restWorldQuat,
      invRestWorldQuat,
      neutralWorldQuat,
      invNeutralWorldQuat,
      adductQuat: isUpperArmAdductor && postAdductQuat ? postAdductQuat.clone() : null,
    };
    allSlots.push(slot);
    return slot;
  };

  const bones: CharacterBones = {
    hips: buildSlot('Hips'),
    spine: buildSlot('Spine'),
    chest: buildSlot('Chest'),
    neck: buildSlot('Neck'),
    head: buildSlot('Head'),
    jaw: buildSlot('Jaw'),
    eyelidL: buildSlot('Eyelid_L'),
    eyelidR: buildSlot('Eyelid_R'),
    shoulderL: buildSlot('Shoulder_L'),
    upperArmL: buildSlot('UpperArm_L', qAdductL, true),
    forearmL: buildSlot('Forearm_L', qAdductL, false),
    handL: buildSlot('Hand_L', qAdductL, false),
    shoulderR: buildSlot('Shoulder_R'),
    upperArmR: buildSlot('UpperArm_R', qAdductR, true),
    forearmR: buildSlot('Forearm_R', qAdductR, false),
    handR: buildSlot('Hand_R', qAdductR, false),
    thighL: buildSlot('Thigh_L'),
    shinL: buildSlot('Shin_L'),
    footL: buildSlot('Foot_L'),
    thighR: buildSlot('Thigh_R'),
    shinR: buildSlot('Shin_R'),
    footR: buildSlot('Foot_R'),
    coatFront: buildSlot('CoatFront'),
    coatBack: buildSlot('CoatBack'),
    coatL: buildSlot('Coat_L'),
    coatR: buildSlot('Coat_R'),
    scarf1: buildSlot('Scarf_1'),
    scarf2: buildSlot('Scarf_2'),
    hatTail1: buildSlot('HatTail_1'),
    hatTail2: buildSlot('HatTail_2'),
    all: allSlots,
  };

  // 4. Mount clean character-space palm sockets onto Hand_L & Hand_R bones
  const palmY = HAND_PALM_OFFSET_Y[opts.archetype];
  const handMountL = new THREE.Group();
  handMountL.name = `${opts.name}_HandMountL`;
  if (bones.handL) {
    handMountL.position.set(0, palmY, 0);
    handMountL.quaternion.copy(bones.handL.invNeutralWorldQuat);
    bones.handL.bone.add(handMountL);
  } else {
    clonedArch.add(handMountL);
  }

  const handMountR = new THREE.Group();
  handMountR.name = `${opts.name}_HandMountR`;
  if (bones.handR) {
    handMountR.position.set(0, palmY, 0);
    handMountR.quaternion.copy(bones.handR.invNeutralWorldQuat);
    bones.handR.bone.add(handMountR);
  } else {
    clonedArch.add(handMountR);
  }

  // 5. Measure exact mouth coordinates (for cold-air breath wisps!)
  let mouthLocalY = 1.50 * scale;
  if (bones.jaw) {
    bones.jaw.bone.getWorldPosition(_tmpWorldPos);
    mouthLocalY = (_tmpWorldPos.y - 0.032) * scale;
  } else if (bones.head) {
    bones.head.bone.getWorldPosition(_tmpWorldPos);
    mouthLocalY = (_tmpWorldPos.y + 0.05) * scale;
  }
  const mouthLocalZ = MOUTH_Z_OFFSET[opts.archetype] * scale;

  // 6. Zero-allocation posing API
  const poseBoneCharSpace = (
    slot: BoneSlot | null,
    rx: number,
    ry: number,
    rz: number,
    order: THREE.EulerOrder = 'YXZ',
  ): void => {
    if (!slot) return;
    _tmpEuler.set(rx, ry, rz, order);
    _tmpQChar.setFromEuler(_tmpEuler);

    if (slot.adductQuat) {
      // UpperArm: L = L0 * invRw * (qChar * qAdduct) * Rw
      slot.bone.quaternion
        .copy(slot.restQuat)
        .multiply(slot.invRestWorldQuat)
        .multiply(_tmpQChar)
        .multiply(slot.adductQuat)
        .multiply(slot.restWorldQuat);
    } else {
      // All other bones (including Forearm & Hand using post-adduction neutralWorldQuat!):
      // L = L0 * invNeutralRw * qChar * neutralRw
      slot.bone.quaternion
        .copy(slot.restQuat)
        .multiply(slot.invNeutralWorldQuat)
        .multiply(_tmpQChar)
        .multiply(slot.neutralWorldQuat);
    }
  };

  const offsetHips = (dx: number, dy: number, dz: number): void => {
    const h = bones.hips;
    if (!h) return;
    h.bone.position.set(h.restPos.x + dx, h.restPos.y + dy, h.restPos.z + dz);
  };

  const scaleBelly = (sx: number, sy: number, sz: number): void => {
    // Expand/jiggle Spine while counter-scaling Chest so shoulders, arms & head never distort!
    const sp = bones.spine;
    const ch = bones.chest;
    if (!sp) return;
    sp.bone.scale.set(sx, sy, sz);
    if (ch) {
      ch.bone.scale.set(
        sx > 0.1 ? 1 / sx : 1,
        sy > 0.1 ? 1 / sy : 1,
        sz > 0.1 ? 1 / sz : 1,
      );
    }
  };

  const resetPose = (): void => {
    for (let i = 0; i < allSlots.length; i++) {
      const s = allSlots[i];
      s.bone.position.copy(s.restPos);
      s.bone.scale.set(1, 1, 1);
      if (s.adductQuat) {
        s.bone.quaternion
          .copy(s.restQuat)
          .multiply(s.invRestWorldQuat)
          .multiply(s.adductQuat)
          .multiply(s.restWorldQuat);
      } else {
        s.bone.quaternion.copy(s.restQuat);
      }
    }
  };

  // Initialize into relaxed hanging pose (not A-pose!) and attach rig into scaled root group
  resetPose();
  root.add(clonedArch);

  let disposed = false;
  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    for (let i = 0; i < ownedGeometries.length; i++) {
      ownedGeometries[i].dispose();
    }
    ownedGeometries.length = 0;
    for (let i = 0; i < skeletons.length; i++) {
      skeletons[i].dispose();
    }
    skeletons.length = 0;
  };

  return {
    root,
    archetype: opts.archetype,
    bones,
    handMountL,
    handMountR,
    mouthLocalY,
    mouthLocalZ,
    scale,
    skeletons,
    poseBoneCharSpace,
    offsetHips,
    scaleBelly,
    resetPose,
    dispose,
  };
}
