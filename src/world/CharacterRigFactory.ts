import * as THREE from 'three/webgpu';
import {
  cameraPosition,
  dot,
  float,
  max,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  smoothstep,
  texture,
  uv,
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
// Cached Per-Character WebGPU TSL Material Library (Zero Raw GLSL)
// ---------------------------------------------------------------------------

export class CharacterMaterialLibrary {
  private readonly shaders: TSLShaderBundle;
  private readonly textures: CharacterTextureBundle;
  private readonly cache = new Map<string, THREE.MeshStandardNodeMaterial>();
  private readonly owned: THREE.MeshStandardNodeMaterial[] = [];
  private disposed = false;

  // Shared untinted singleton materials (compiled once, reused across all 27 characters)
  public readonly matEyes: THREE.MeshStandardNodeMaterial;
  public readonly matBoots: THREE.MeshStandardNodeMaterial;
  public readonly matFurTrim: THREE.MeshStandardNodeMaterial;
  public readonly matTrousersDark: THREE.MeshStandardNodeMaterial;
  public readonly matGlass: THREE.MeshStandardNodeMaterial;

  constructor(shaders: TSLShaderBundle, textures: CharacterTextureBundle) {
    this.shaders = shaders;
    this.textures = textures;

    // 1. Glossy painterly eyes (`Mat_Eyes`: pure white tint * baked sclera/iris/limbal/pupil COLOR_0!)
    this.matEyes = this.createEyesMaterial();

    // 2. Pebbled Victorian calfskin leather boots & Santa's belt (`Mat_Boots`)
    this.matBoots = this.createFabricMaterial('Skinned_BootsLeather', 0x1b1716, 0.36, 0.08, {
      normalMap: textures.leatherNormal,
      normalScale: 0.24,
      rimStrength: 0.075,
    });

    // 3. Curly snow-white shearling fur trim (`Mat_FurTrim`)
    this.matFurTrim = this.createFabricMaterial('Skinned_ShearlingFur', 0xf4f6fb, 0.92, 0.0, {
      normalMap: textures.furNormal,
      normalScale: 0.44,
      grainMap: textures.furGrain,
      grainRepeat: [2.4, 2.4],
      grainContrast: 0.20,
      rimStrength: 0.11,
      fuzzTint: [0.92, 0.95, 1.0],
    });

    // 4. Shared dark Victorian tailored wool trousers (`Mat_Trousers`)
    this.matTrousersDark = this.createFabricMaterial('Skinned_TrousersDark', 0x242730, 0.84, 0.01, {
      normalMap: textures.woolNormal,
      normalScale: 0.28,
      grainMap: textures.woolGrain,
      grainRepeat: [2.8, 2.8],
      grainContrast: 0.18,
      rimStrength: 0.07,
    });

    // 5. Translucent brass-framed spectacle glass lenses (`Mat_Glass`)
    this.matGlass = this.createGlassMaterial();
  }

  private track(mat: THREE.MeshStandardNodeMaterial): THREE.MeshStandardNodeMaterial {
    this.owned.push(mat);
    return mat;
  }

  private createEyesMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'Skinned_PainterlyEyes';
    mat.color = new THREE.Color(0xffffff);
    mat.vertexColors = true;
    mat.roughness = 0.11;
    mat.metalness = 0.02;
    mat.side = THREE.FrontSide;

    // Subtle crisp warm lantern catchlight strictly on front corneal highlight (never washes out sclera in profile)
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const glintDirA = normalize(viewDir.add(vec3(0.24, 0.36, 0.18)));
    const glintA = smoothstep(0.962, 0.996, dot(normalWorld, glintDirA));
    mat.emissiveNode = vec3(0.86, 0.80, 0.70).mul(glintA);

    return this.track(mat);
  }

  private createGlassMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'Skinned_SpectacleGlass';
    mat.color = new THREE.Color(0xfff6e6);
    mat.roughness = 0.06;
    mat.metalness = 0.12;
    mat.transparent = true;
    mat.opacity = 0.24;
    mat.depthWrite = false;
    mat.side = THREE.DoubleSide;

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const edgeGlint = oneMinus.mul(oneMinus);
    const sparkDir = normalize(viewDir.add(vec3(0.32, 0.44, 0.16)));
    const spark = smoothstep(0.88, 0.98, dot(normalWorld, sparkDir));
    mat.emissiveNode = vec3(1.0, 0.90, 0.72).mul(edgeGlint.mul(0.26).add(spark.mul(0.82)));

    return this.track(mat);
  }

  private createFabricMaterial(
    name: string,
    hexColor: number,
    roughness: number,
    metalness: number,
    opts?: {
      normalMap?: THREE.Texture;
      normalScale?: number;
      grainMap?: THREE.Texture;
      grainRepeat?: [number, number];
      grainContrast?: number;
      snowDust?: number;
      rimStrength?: number;
      velvetTint?: [number, number, number];
      fuzzTint?: [number, number, number];
      woolSheen?: number;
    },
  ): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = name;
    mat.color = new THREE.Color(hexColor);
    mat.vertexColors = false;
    mat.roughness = roughness;
    mat.metalness = metalness;
    mat.side = THREE.FrontSide;

    if (opts?.normalMap) {
      mat.normalMap = opts.normalMap;
      const ns = opts.normalScale ?? 0.30;
      mat.normalScale = new THREE.Vector2(ns, ns);
    }

    const baseCol = new THREE.Color(hexColor);
    const baseVec = vec3(baseCol.r, baseCol.g, baseCol.b);
    if (opts?.grainMap || (opts?.snowDust && opts.snowDust > 0)) {
      const [gx, gy] = opts.grainRepeat ?? [2.8, 2.8];
      const gc = opts.grainContrast ?? 0.22;
      const grained = opts.grainMap
        ? baseVec.mul(texture(opts.grainMap, uv().mul(vec2(gx, gy))).r.mul(gc).add(1.0 - gc * 0.5))
        : baseVec;
      if (opts.snowDust && opts.snowDust > 0) {
        const snowMask = smoothstep(0.72, 0.97, normalWorld.y)
          .mul(this.shaders.uniforms.snowCoverage)
          .mul(opts.snowDust);
        mat.colorNode = mix(grained, vec3(0.92, 0.95, 1.0), snowMask);
      } else {
        mat.colorNode = grained;
      }
    }

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    const rimStrength = opts?.rimStrength ?? 0.08;
    const ambientRim = this.shaders.uniforms.ambientTint.rgb.mul(rim).mul(rimStrength);

    if (opts?.velvetTint) {
      const [vr, vg, vb] = opts.velvetTint;
      const velvetSheen = vec3(vr, vg, vb).mul(sheen.mul(0.82).add(rim.mul(0.32))).mul(0.24);
      mat.emissiveNode = ambientRim.add(velvetSheen);
    } else if (opts?.fuzzTint) {
      const [fr, fg, fb] = opts.fuzzTint;
      const fuzzRim = vec3(fr, fg, fb).mul(sheen).mul(0.13);
      mat.emissiveNode = ambientRim.add(fuzzRim);
    } else if (opts?.woolSheen && opts.woolSheen > 0) {
      const woolRim = baseVec.mul(sheen).mul(opts.woolSheen);
      mat.emissiveNode = ambientRim.add(woolRim);
    } else if (rimStrength > 0) {
      mat.emissiveNode = ambientRim;
    }

    return this.track(mat);
  }

  public getSkinMaterial(skinHex: number): THREE.MeshStandardNodeMaterial {
    const key = `skin:${skinHex.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    // Preserve baked COLOR_0 painterly blush, rosy nose tip, rose lips & warm eye-socket AO!
    // Soft velvety Pixar-matte peach roughness (0.78) + gentle candlelit SSS bounce (zero plastic/orange shine!)
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = `Skinned_Skin_${skinHex.toString(16)}`;
    mat.color = new THREE.Color(skinHex);
    mat.vertexColors = true;
    mat.roughness = 0.78;
    mat.metalness = 0.0;
    mat.side = THREE.FrontSide;

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(normalWorld, viewDir), 0.0);
    const oneMinus = float(1.0).sub(ndotv);
    const sheen = oneMinus.mul(oneMinus);
    const rim = sheen.mul(oneMinus);
    const lanternWrap = max(dot(normalWorld, normalize(vec3(0.18, 0.34, 0.85))), 0.0)
      .mul(0.50)
      .add(0.50);
    const warmSSS = vec3(0.068, 0.032, 0.024)
      .mul(lanternWrap.mul(0.45).add(sheen.mul(0.55)))
      .mul(0.48);
    const ambientRim = this.shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.042);
    mat.emissiveNode = ambientRim.add(warmSSS);

    this.cache.set(key, this.track(mat));
    return mat;
  }

  public getCoatMaterial(coatHex: number, isVelvet: boolean): THREE.MeshStandardNodeMaterial {
    const key = `${isVelvet ? 'velvet' : 'wool'}:${coatHex.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = isVelvet
      ? this.createFabricMaterial(`Skinned_Velvet_${coatHex.toString(16)}`, coatHex, 0.72, 0.02, {
          normalMap: this.textures.velvetNormal,
          normalScale: 0.28,
          grainMap: this.textures.velvetGrain,
          grainRepeat: [2.4, 2.4],
          grainContrast: 0.20,
          snowDust: 0.16,
          rimStrength: 0.10,
          velvetTint: [0.82, 0.15, 0.18],
        })
      : this.createFabricMaterial(`Skinned_Coat_${coatHex.toString(16)}`, coatHex, 0.82, 0.02, {
          normalMap: this.textures.woolNormal,
          normalScale: 0.32,
          grainMap: this.textures.woolGrain,
          grainRepeat: [2.8, 2.8],
          grainContrast: 0.22,
          snowDust: 0.14,
          rimStrength: 0.085,
          woolSheen: 0.09,
        });

    this.cache.set(key, mat);
    return mat;
  }

  public getCoatSecondaryMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `sec:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_CoatSec_${hexColor.toString(16)}`, hexColor, 0.78, 0.02, {
      normalMap: this.textures.woolNormal,
      normalScale: 0.28,
      grainMap: this.textures.woolGrain,
      grainRepeat: [3.0, 3.0],
      grainContrast: 0.18,
      rimStrength: 0.08,
      woolSheen: 0.08,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getKnitMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `knit:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const col = new THREE.Color(hexColor);
    const mat = this.createFabricMaterial(`Skinned_Knit_${hexColor.toString(16)}`, hexColor, 0.88, 0.0, {
      normalMap: this.textures.knitNormal,
      normalScale: 0.38,
      grainMap: this.textures.knitGrain,
      grainRepeat: [2.2, 2.6],
      grainContrast: 0.24,
      snowDust: 0.08,
      rimStrength: 0.085,
      fuzzTint: [col.r * 0.9, col.g * 0.9, col.b * 0.9],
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
      const col = new THREE.Color(hexColor);
      const mat = this.createFabricMaterial(`Skinned_HatFur_${hexColor.toString(16)}`, hexColor, 0.92, 0.0, {
        normalMap: this.textures.furNormal,
        normalScale: 0.44,
        grainMap: this.textures.furGrain,
        grainRepeat: [2.4, 2.4],
        grainContrast: 0.22,
        snowDust: 0.12,
        rimStrength: 0.10,
        fuzzTint: [col.r * 0.85, col.g * 0.85, col.b * 0.85],
      });
      this.cache.set(key, mat);
      return mat;
    }

    const key = `hat:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Hat_${hexColor.toString(16)}`, hexColor, 0.74, 0.03, {
      normalMap: this.textures.woolNormal,
      normalScale: 0.22,
      snowDust: 0.12,
      rimStrength: 0.08,
      woolSheen: 0.08,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getHatBandMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `band:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_HatBand_${hexColor.toString(16)}`, hexColor, 0.52, 0.04, {
      rimStrength: 0.08,
      woolSheen: 0.10,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getHairMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `hair:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Hair_${hexColor.toString(16)}`, hexColor, 0.62, 0.04, {
      rimStrength: 0.075,
      woolSheen: 0.08,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getBeardMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `beard:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const col = new THREE.Color(hexColor);
    const mat = this.createFabricMaterial(`Skinned_Beard_${hexColor.toString(16)}`, hexColor, 0.88, 0.0, {
      normalMap: this.textures.furNormal,
      normalScale: 0.42,
      grainMap: this.textures.furGrain,
      grainRepeat: [2.6, 2.6],
      grainContrast: 0.18,
      rimStrength: 0.11,
      fuzzTint: [col.r * 0.9, col.g * 0.9, col.b * 0.9],
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getWaistcoatMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `waist:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Waistcoat_${hexColor.toString(16)}`, hexColor, 0.70, 0.03, {
      normalMap: this.textures.woolNormal,
      normalScale: 0.24,
      grainMap: this.textures.woolGrain,
      grainRepeat: [3.2, 3.2],
      grainContrast: 0.20,
      rimStrength: 0.075,
      woolSheen: 0.09,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getApronMaterial(hexColor: number): THREE.MeshStandardNodeMaterial {
    const key = `apron:${hexColor.toString(16)}`;
    const cached = this.cache.get(key);
    if (cached) return cached;

    const mat = this.createFabricMaterial(`Skinned_Apron_${hexColor.toString(16)}`, hexColor, 0.86, 0.0, {
      normalMap: this.textures.woolNormal,
      normalScale: 0.18,
      grainMap: this.textures.woolGrain,
      grainRepeat: [3.4, 3.4],
      grainContrast: 0.14,
      rimStrength: 0.07,
    });
    this.cache.set(key, mat);
    return mat;
  }

  public getMittenMaterial(hexColor: number, isLeather: boolean): THREE.MeshStandardNodeMaterial {
    if (isLeather) {
      const key = `mitleath:${hexColor.toString(16)}`;
      const cached = this.cache.get(key);
      if (cached) return cached;
      const mat = this.createFabricMaterial(`Skinned_MittenLeather_${hexColor.toString(16)}`, hexColor, 0.42, 0.06, {
        normalMap: this.textures.leatherNormal,
        normalScale: 0.22,
        rimStrength: 0.075,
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
        return this.getApronMaterial(opts.apronColor ?? 0xeee8d8);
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
  root.add(clonedArch);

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

  // 2. Deduplicate Skeleton instances across multi-primitive SkinnedMeshes (12x less GPU bone upload!)
  //    AND map all 17 GLB material slots onto cached WebGPU TSL NodeMaterials!
  let sharedSkeleton: THREE.Skeleton | null = null;
  const redundantSkeletons: THREE.Skeleton[] = [];
  let assignedCoatShadow = false;

  clonedArch.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return;

    const origMatName = getSourceMaterialName(obj.material);
    const mapped = matLib.resolveMaterialSlot(origMatName, opts);
    if (mapped) {
      obj.material = mapped;
    }

    // Strict shadow budget: ONLY 1 shadow-casting coat SkinnedMesh on Hero Santa (castShadow = true)
    const isEyeOrGlass = origMatName === 'Mat_Eyes' || origMatName === 'Mat_Glass';
    if (opts.castShadow && origMatName === 'Mat_Coat' && !assignedCoatShadow) {
      obj.castShadow = true;
      assignedCoatShadow = true;
    } else {
      obj.castShadow = false;
    }
    obj.receiveShadow = !isEyeOrGlass;

    if (obj instanceof THREE.SkinnedMesh) {
      // Skinned animated meshes must never frustum-cull prematurely based on bind-pose bounds
      obj.frustumCulled = false;

      if (!sharedSkeleton) {
        sharedSkeleton = obj.skeleton;
      } else if (
        obj.skeleton !== sharedSkeleton &&
        obj.skeleton.bones.length === sharedSkeleton.bones.length
      ) {
        let sameBones = true;
        for (let bi = 0; bi < sharedSkeleton.bones.length; bi++) {
          if (obj.skeleton.bones[bi] !== sharedSkeleton.bones[bi]) {
            sameBones = false;
            break;
          }
        }
        if (sameBones) {
          redundantSkeletons.push(obj.skeleton);
          obj.bind(sharedSkeleton, obj.bindMatrix);
        }
      }
    }
  });

  // Dispose redundant cloned skeletons that were consolidated into sharedSkeleton
  for (let i = 0; i < redundantSkeletons.length; i++) {
    redundantSkeletons[i].dispose();
  }

  const skeletons: THREE.Skeleton[] = [];
  const skelSet = new Set<THREE.Skeleton>();
  clonedArch.traverse((obj) => {
    if (obj instanceof THREE.SkinnedMesh && obj.skeleton && !skelSet.has(obj.skeleton)) {
      skelSet.add(obj.skeleton);
      skeletons.push(obj.skeleton);
    }
  });

  // 3. Cache all 28 bone rest local + world orientations cleanly in character space (before adding to scene)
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

  // Initialize into relaxed hanging pose (not A-pose!) immediately on clone
  resetPose();

  let disposed = false;
  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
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
