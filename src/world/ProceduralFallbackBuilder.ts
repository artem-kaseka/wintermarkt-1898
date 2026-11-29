import * as THREE from 'three/webgpu';
import {
  cameraPosition,
  color,
  dot,
  float,
  max,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  pow,
  vec3,
  vertexColor,
} from 'three/tsl';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type {
  GroundSample,
  InteractableKind,
  InteractableTarget,
  LoadedWorld,
  StaticCollider,
  SurfaceType,
  TrackSplineData,
  TrainSockets,
  TSLShaderBundle,
} from '../types/MarketTypes';

// ---------------------------------------------------------------------------
// Shared Static Material Batching & Vertex-Color TSL Helpers
// ---------------------------------------------------------------------------

export interface StaticBatchOptions {
  /** Exact object roots whose entire subtrees must stay untouched (animated pivots, PlazaGround, etc.). */
  excludeRoots?: Iterable<THREE.Object3D>;
  /** Predicate returning true if an object (and its descendants) must be excluded from batching. */
  shouldExcludeSubtree?: (obj: THREE.Object3D) => boolean;
  /** Objects whose transform nodes must not be removed (e.g., interactable/socket anchors). */
  preserveNodes?: Iterable<THREE.Object3D>;
  /** Prefix for created batched mesh names. Default: 'Batched'. */
  namePrefix?: string;
  /** Freeze static transforms (`matrixAutoUpdate = false`) on batched and static singleton meshes. Default: true. */
  freezeStaticTransforms?: boolean;
  /** Minimum group size required to merge. Default: 2. */
  minGroupSize?: number;
}

export interface StaticBatchStats {
  sourceMeshesMerged: number;
  batchedMeshesCreated: number;
  groupsFailed: number;
}

function sanitizeBatchName(name: string): string {
  const cleaned = name.replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '');
  return cleaned.length > 0 ? cleaned : 'Material';
}

function copyNormalizedFloatAttribute(
  attr: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
  targetItemSize: number,
  fillW = 0,
): THREE.BufferAttribute {
  const count = attr.count;
  const out = new Float32Array(count * targetItemSize);
  const srcSize = attr.itemSize;
  for (let i = 0; i < count; i++) {
    const base = i * targetItemSize;
    const x = attr.getX(i);
    out[base] = Number.isFinite(x) ? x : 0;
    if (targetItemSize > 1) {
      const y = srcSize > 1 ? attr.getY(i) : 0;
      out[base + 1] = Number.isFinite(y) ? y : 0;
    }
    if (targetItemSize > 2) {
      const z = srcSize > 2 ? attr.getZ(i) : 0;
      out[base + 2] = Number.isFinite(z) ? z : 0;
    }
    if (targetItemSize > 3) {
      const w = srcSize > 3 ? attr.getW(i) : fillW;
      out[base + 3] = Number.isFinite(w) ? w : fillW;
    }
  }
  return new THREE.BufferAttribute(out, targetItemSize, false);
}

function flipNonIndexedTriangleWinding(geo: THREE.BufferGeometry): void {
  const pos = geo.getAttribute('position');
  if (!pos || pos.count < 3) return;
  const count = pos.count - (pos.count % 3);
  for (const attr of Object.values(geo.attributes)) {
    const arr = attr.array as Float32Array;
    const stride = attr.itemSize;
    for (let i = 0; i < count; i += 3) {
      const b = (i + 1) * stride;
      const c = (i + 2) * stride;
      for (let k = 0; k < stride; k++) {
        const tmp = arr[b + k];
        arr[b + k] = arr[c + k];
        arr[c + k] = tmp;
      }
    }
    attr.needsUpdate = true;
  }
}

function normalizeGeometryForMerge(
  srcGeo: THREE.BufferGeometry,
  relMatrix: THREE.Matrix4,
  keepUv: boolean,
  keepUv1: boolean,
  keepColor: boolean,
): THREE.BufferGeometry | null {
  const srcPos = srcGeo.getAttribute('position');
  if (!srcPos || srcPos.count === 0) return null;

  const nonIndexed = srcGeo.index ? srcGeo.toNonIndexed() : srcGeo.clone();
  try {
    const posAttr = nonIndexed.getAttribute('position');
    if (!posAttr || posAttr.count === 0) {
      nonIndexed.dispose();
      return null;
    }

    const hadNormal = Boolean(nonIndexed.getAttribute('normal'));
    const clean = new THREE.BufferGeometry();
    clean.setAttribute('position', copyNormalizedFloatAttribute(posAttr, 3));

    if (hadNormal) {
      const normAttr = nonIndexed.getAttribute('normal');
      clean.setAttribute('normal', copyNormalizedFloatAttribute(normAttr, 3));
    }
    if (keepUv) {
      const uvAttr = nonIndexed.getAttribute('uv');
      if (uvAttr) {
        clean.setAttribute('uv', copyNormalizedFloatAttribute(uvAttr, 2));
      } else {
        clean.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(posAttr.count * 2), 2));
      }
    }
    if (keepUv1) {
      const uv1Attr = nonIndexed.getAttribute('uv1');
      if (uv1Attr) {
        clean.setAttribute('uv1', copyNormalizedFloatAttribute(uv1Attr, 2));
      } else {
        clean.setAttribute('uv1', new THREE.BufferAttribute(new Float32Array(posAttr.count * 2), 2));
      }
    }
    if (keepColor) {
      const colAttr = nonIndexed.getAttribute('color');
      if (colAttr) {
        clean.setAttribute('color', copyNormalizedFloatAttribute(colAttr, 3));
      } else {
        const fallback = new Float32Array(posAttr.count * 3);
        fallback.fill(1);
        clean.setAttribute('color', new THREE.BufferAttribute(fallback, 3));
      }
    }

    nonIndexed.dispose();

    // Bake transform into vertex positions & normals
    clean.applyMatrix4(relMatrix);

    // Preserve outward triangle winding if mirrored scale has negative determinant
    if (relMatrix.determinant() < 0) {
      flipNonIndexedTriangleWinding(clean);
    }

    if (!hadNormal) {
      clean.computeVertexNormals();
    }

    // Sanitize normals against degenerate zero-length / NaN vectors
    const finalNorm = clean.getAttribute('normal') as THREE.BufferAttribute | undefined;
    if (finalNorm) {
      const arr = finalNorm.array as Float32Array;
      for (let i = 0; i < arr.length; i += 3) {
        const nx = arr[i];
        const ny = arr[i + 1];
        const nz = arr[i + 2];
        const lenSq = nx * nx + ny * ny + nz * nz;
        if (!Number.isFinite(lenSq) || lenSq < 1e-10) {
          arr[i] = 0;
          arr[i + 1] = 1;
          arr[i + 2] = 0;
        }
      }
    }

    return clean;
  } catch {
    nonIndexed.dispose();
    return null;
  }
}

function isIdentityMatrix4(m: THREE.Matrix4): boolean {
  const e = m.elements;
  return (
    Math.abs(e[0] - 1) < 1e-6 &&
    Math.abs(e[5] - 1) < 1e-6 &&
    Math.abs(e[10] - 1) < 1e-6 &&
    Math.abs(e[15] - 1) < 1e-6 &&
    Math.abs(e[1]) < 1e-6 &&
    Math.abs(e[2]) < 1e-6 &&
    Math.abs(e[3]) < 1e-6 &&
    Math.abs(e[4]) < 1e-6 &&
    Math.abs(e[6]) < 1e-6 &&
    Math.abs(e[7]) < 1e-6 &&
    Math.abs(e[8]) < 1e-6 &&
    Math.abs(e[9]) < 1e-6 &&
    Math.abs(e[11]) < 1e-6 &&
    Math.abs(e[12]) < 1e-6 &&
    Math.abs(e[13]) < 1e-6 &&
    Math.abs(e[14]) < 1e-6
  );
}

/**
 * Stamps a uniform linear RGB `color` attribute onto a geometry (cloning if requested)
 * so untextured solid-color meshes can share a single vertex-colored material batch.
 */
export function stampUniformVertexColor(
  geo: THREE.BufferGeometry,
  linearColor: THREE.Color,
  cloneFirst = true,
): THREE.BufferGeometry {
  const target = cloneFirst ? geo.clone() : geo;
  const pos = target.getAttribute('position');
  if (!pos) return target;
  const count = pos.count;
  const colors = new Float32Array(count * 3);
  const r = linearColor.r;
  const g = linearColor.g;
  const b = linearColor.b;
  for (let i = 0; i < count; i++) {
    colors[i * 3] = r;
    colors[i * 3 + 1] = g;
    colors[i * 3 + 2] = b;
  }
  target.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return target;
}

/**
 * Creates a vertex-colored blown-glass bauble TSL NodeMaterial matching
 * TSLShaders.createBaubleMaterial so multi-color static tree baubles draw in 1 call.
 */
export function createVertexColorBaubleMaterial(
  shaders: TSLShaderBundle,
  roughness = 0.1,
): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial();
  mat.name = 'WintermarktTreeBaublesBatched';
  mat.ior = 1.52;
  mat.clearcoat = 1.0;
  mat.clearcoatRoughness = 0.035;
  mat.metalness = 0.38;
  mat.roughness = clamp(roughness, 0.02, 0.65);
  mat.side = THREE.DoubleSide;

  const vCol = vertexColor().rgb;
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const fresnel = pow(float(1.0).sub(max(dot(normalWorld, viewDir), 0.0)), 3.2);

  mat.colorNode = mix(
    vCol,
    vCol.mul(1.38).add(vec3(0.08, 0.06, 0.04)),
    fresnel.mul(0.45),
  );

  const warmCatch = color('#ffd896')
    .rgb.mul(fresnel)
    .mul(0.14)
    .mul(shaders.uniforms.fairyIntensity)
    .mul(0.5);
  const moonCatch = shaders.uniforms.ambientTint.rgb.mul(fresnel).mul(0.08);
  mat.emissiveNode = warmCatch.add(moonCatch);

  return mat;
}

/**
 * Creates a fast, smooth crystalline ice NodeMaterial shared by ALL procedural icicles
 * across stalls, Winterbahn canopy, Hero Christmas Tree, and entrance archway so
 * `batchStaticMeshes` merges every icicle in the market into 1 single draw call.
 */
function createCrystallineIceMaterial(
  shaders: TSLShaderBundle,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktCrystallineIce';
  mat.roughness = 0.06;
  mat.metalness = 0.14;
  mat.side = THREE.FrontSide;

  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const oneMinusNdotV = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
  const fresnel = oneMinusNdotV.mul(oneMinusNdotV).mul(oneMinusNdotV);

  const glacialCore = color('#c4e3fa').rgb;
  const frostRim = color('#f2f9ff').rgb;
  mat.colorNode = mix(glacialCore, frostRim, fresnel.mul(0.78));

  const coolFrostSheen = shaders.uniforms.ambientTint.rgb
    .mul(vec3(0.78, 0.94, 1.18))
    .mul(fresnel.mul(0.36).add(0.07));
  const warmMarketGlint = color('#ffdda0')
    .rgb.mul(fresnel)
    .mul(0.2)
    .mul(shaders.uniforms.fairyIntensity)
    .mul(0.55);
  mat.emissiveNode = coolFrostSheen.add(warmMarketGlint);

  return mat;
}

/**
 * Creates a glossy convex parabolic headlamp lens glass NodeMaterial for the
 * Winterbahn steam locomotive with bright warm-white center focus and golden glass rim.
 */
function createParabolicHeadlampLensMaterial(
  shaders: TSLShaderBundle,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktHeadlampLens';
  mat.roughness = 0.04;
  mat.metalness = 0.16;
  mat.side = THREE.FrontSide;

  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const ndotv = max(dot(normalWorld, viewDir), 0.0);
  const oneMinus = float(1.0).sub(ndotv);
  const rim = oneMinus.mul(oneMinus);
  const coreFocus = ndotv.mul(ndotv);

  mat.colorNode = mix(color('#ffe5b4').rgb, color('#fff9eb').rgb, coreFocus);
  const centerGlow = vec3(2.85, 2.25, 1.32).mul(coreFocus.mul(0.75).add(0.35));
  const glassRim = color('#ffd07a')
    .rgb.mul(rim)
    .mul(0.75)
    .add(shaders.uniforms.ambientTint.rgb.mul(rim).mul(0.18));
  mat.emissiveNode = centerGlow.add(glassRim);

  return mat;
}

/**
 * Safely merges static, visible, non-skinned, non-instanced THREE.Mesh primitives inside `root`
 * sharing `(material.uuid, castShadow, receiveShadow, hasUv, hasUv1, hasColor)` into single
 * local-space `Batched_<MaterialName>` meshes while leaving all excluded/interactive nodes
 * and any failing groups 100% intact.
 */
export function batchStaticMeshes(
  root: THREE.Object3D,
  options: StaticBatchOptions = {},
): StaticBatchStats {
  const excludeRoots = new Set<THREE.Object3D>(options.excludeRoots ?? []);
  const preserveNodes = new Set<THREE.Object3D>(options.preserveNodes ?? []);
  const shouldExcludeSubtree = options.shouldExcludeSubtree;
  const namePrefix = options.namePrefix ?? 'Batched';
  const freezeStaticTransforms = options.freezeStaticTransforms ?? true;
  const minGroupSize = options.minGroupSize ?? 2;

  root.updateMatrixWorld(true);
  const rootIsIdentity = isIdentityMatrix4(root.matrixWorld);
  const invRootMatrix = rootIsIdentity
    ? null
    : root.matrixWorld.clone().invert();

  // Reference-count source geometries across root so shared geometries are never disposed prematurely
  const geoRefCount = new Map<THREE.BufferGeometry, number>();
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry) {
      geoRefCount.set(obj.geometry, (geoRefCount.get(obj.geometry) ?? 0) + 1);
    }
  });

  interface BatchBucket {
    material: THREE.Material;
    castShadow: boolean;
    receiveShadow: boolean;
    hasUv: boolean;
    hasUv1: boolean;
    hasColor: boolean;
    meshes: THREE.Mesh[];
  }

  const buckets = new Map<string, BatchBucket>();
  const staticSingletons: THREE.Mesh[] = [];

  const visit = (obj: THREE.Object3D): void => {
    if (obj !== root) {
      if (!obj.visible) return;
      if (excludeRoots.has(obj)) return;
      if (shouldExcludeSubtree?.(obj)) return;
    }

    if (
      obj instanceof THREE.Mesh &&
      !(obj instanceof THREE.InstancedMesh) &&
      !(obj instanceof THREE.SkinnedMesh) &&
      !Array.isArray(obj.material) &&
      obj.material != null &&
      obj.geometry != null &&
      !preserveNodes.has(obj) &&
      obj.children.length === 0
    ) {
      const geo = obj.geometry;
      const pos = geo.getAttribute('position');
      const hasMorphs =
        geo.morphAttributes != null &&
        Object.keys(geo.morphAttributes).length > 0;

      if (pos && pos.count > 0 && !hasMorphs) {
        const mat = obj.material;
        const cast = obj.castShadow ? 1 : 0;
        const recv = obj.receiveShadow ? 1 : 0;
        const hasUv = geo.getAttribute('uv') ? 1 : 0;
        const hasUv1 = geo.getAttribute('uv1') ? 1 : 0;
        const hasColor = geo.getAttribute('color') ? 1 : 0;
        const key = `${mat.uuid}|${cast}|${recv}|${hasUv}|${hasUv1}|${hasColor}`;

        let bucket = buckets.get(key);
        if (!bucket) {
          bucket = {
            material: mat,
            castShadow: cast === 1,
            receiveShadow: recv === 1,
            hasUv: hasUv === 1,
            hasUv1: hasUv1 === 1,
            hasColor: hasColor === 1,
            meshes: [],
          };
          buckets.set(key, bucket);
        }
        bucket.meshes.push(obj);
      }
      return;
    }

    // Snapshot children array before recursion
    const children = obj.children;
    for (let i = 0; i < children.length; i++) {
      visit(children[i]);
    }
  };

  visit(root);

  let sourceMeshesMerged = 0;
  let batchedMeshesCreated = 0;
  let groupsFailed = 0;
  const relMatrix = new THREE.Matrix4();

  for (const bucket of buckets.values()) {
    if (bucket.meshes.length < minGroupSize) {
      for (const m of bucket.meshes) {
        staticSingletons.push(m);
      }
      continue;
    }

    const preparedGeos: THREE.BufferGeometry[] = [];
    const preparedSources: THREE.Mesh[] = [];

    try {
      for (const mesh of bucket.meshes) {
        if (invRootMatrix) {
          relMatrix.multiplyMatrices(invRootMatrix, mesh.matrixWorld);
        } else {
          relMatrix.copy(mesh.matrixWorld);
        }

        const normGeo = normalizeGeometryForMerge(
          mesh.geometry,
          relMatrix,
          bucket.hasUv,
          bucket.hasUv1,
          bucket.hasColor,
        );
        if (!normGeo) {
          throw new Error(`Normalization failed for mesh "${mesh.name}"`);
        }
        preparedGeos.push(normGeo);
        preparedSources.push(mesh);
      }

      const merged = mergeGeometries(preparedGeos, false);
      if (!merged) {
        groupsFailed++;
        continue;
      }

      merged.computeBoundingBox();
      merged.computeBoundingSphere();

      const baseLabel = sanitizeBatchName(bucket.material.name || 'Mat');
      const shadowTag = bucket.castShadow ? '_Shadow' : '';
      const batchedMesh = new THREE.Mesh(merged, bucket.material);
      batchedMesh.name = `${namePrefix}_${baseLabel}${shadowTag}`;
      batchedMesh.castShadow = bucket.castShadow;
      batchedMesh.receiveShadow = bucket.receiveShadow;
      batchedMesh.frustumCulled = true;
      batchedMesh.updateMatrix();
      if (freezeStaticTransforms) {
        batchedMesh.matrixAutoUpdate = false;
      }

      root.add(batchedMesh);

      for (const srcMesh of preparedSources) {
        const srcGeo = srcMesh.geometry;
        srcMesh.parent?.remove(srcMesh);
        if (srcGeo) {
          const prevCount = geoRefCount.get(srcGeo) ?? 0;
          if (prevCount <= 1) {
            geoRefCount.delete(srcGeo);
            srcGeo.dispose();
          } else {
            geoRefCount.set(srcGeo, prevCount - 1);
          }
        }
      }

      sourceMeshesMerged += preparedSources.length;
      batchedMeshesCreated++;
    } catch {
      // Leave all source meshes untouched on any unexpected failure
      groupsFailed++;
    } finally {
      for (const g of preparedGeos) {
        g.dispose();
      }
    }
  }

  if (freezeStaticTransforms) {
    for (const m of staticSingletons) {
      m.updateMatrix();
      m.matrixAutoUpdate = false;
    }
  }

  root.updateMatrixWorld(true);

  return {
    sourceMeshesMerged,
    batchedMeshesCreated,
    groupsFailed,
  };
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Math Utilities
// ---------------------------------------------------------------------------

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function distToSegment2D(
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
  const t = denom > 1e-6 ? clamp((apx * abx + apz * abz) / denom, 0, 1) : 0;
  const cx = ax + abx * t;
  const cz = az + abz * t;
  return Math.hypot(px - cx, pz - cz);
}

// ---------------------------------------------------------------------------
// Geometry Merging Bucket (Zero-Leak, High-Detail Architectural Batching)
// ---------------------------------------------------------------------------

interface RawGeoChunk {
  pos: Float32Array;
  norm: Float32Array;
  uv: Float32Array;
}

class GeometryBucket {
  private chunks: RawGeoChunk[] = [];
  private totalVertices = 0;

  add(
    geo: THREE.BufferGeometry,
    matrix?: THREE.Matrix4,
    disposeInput = true,
  ): void {
    const src = geo.index ? geo.toNonIndexed() : geo.clone();
    if (disposeInput) {
      geo.dispose();
    }
    if (matrix) {
      src.applyMatrix4(matrix);
    }
    if (!src.getAttribute('normal')) {
      src.computeVertexNormals();
    }
    const posAttr = src.getAttribute('position');
    const normAttr = src.getAttribute('normal');
    const uvAttr = src.getAttribute('uv');
    const count = posAttr.count;

    const pos = new Float32Array(count * 3);
    const norm = new Float32Array(count * 3);
    const uv = new Float32Array(count * 2);

    for (let i = 0; i < count; i++) {
      pos[i * 3] = posAttr.getX(i);
      pos[i * 3 + 1] = posAttr.getY(i);
      pos[i * 3 + 2] = posAttr.getZ(i);

      norm[i * 3] = normAttr.getX(i);
      norm[i * 3 + 1] = normAttr.getY(i);
      norm[i * 3 + 2] = normAttr.getZ(i);

      if (uvAttr) {
        uv[i * 2] = uvAttr.getX(i);
        uv[i * 2 + 1] = uvAttr.getY(i);
      }
    }

    this.chunks.push({ pos, norm, uv });
    this.totalVertices += count;
    src.dispose();
  }

  addBox(
    w: number,
    h: number,
    d: number,
    x: number,
    y: number,
    z: number,
    rx = 0,
    ry = 0,
    rz = 0,
  ): void {
    const g = new THREE.BoxGeometry(w, h, d);
    const m = composeTransform(x, y, z, rx, ry, rz);
    this.add(g, m, true);
  }

  addCylinder(
    rTop: number,
    rBot: number,
    h: number,
    seg: number,
    x: number,
    y: number,
    z: number,
    rx = 0,
    ry = 0,
    rz = 0,
  ): void {
    const g = new THREE.CylinderGeometry(rTop, rBot, h, seg);
    const m = composeTransform(x, y, z, rx, ry, rz);
    this.add(g, m, true);
  }

  addSphere(
    r: number,
    wSeg: number,
    hSeg: number,
    x: number,
    y: number,
    z: number,
    sx = 1,
    sy = 1,
    sz = 1,
  ): void {
    const g = new THREE.SphereGeometry(r, wSeg, hSeg);
    const m = composeTransform(x, y, z, 0, 0, 0, sx, sy, sz);
    this.add(g, m, true);
  }

  addCone(
    r: number,
    h: number,
    seg: number,
    x: number,
    y: number,
    z: number,
    rx = 0,
    ry = 0,
    rz = 0,
  ): void {
    const g = new THREE.ConeGeometry(r, h, seg);
    const m = composeTransform(x, y, z, rx, ry, rz);
    this.add(g, m, true);
  }

  addTorus(
    r: number,
    tube: number,
    radSeg: number,
    tubSeg: number,
    x: number,
    y: number,
    z: number,
    rx = 0,
    ry = 0,
    rz = 0,
  ): void {
    const g = new THREE.TorusGeometry(r, tube, radSeg, tubSeg);
    const m = composeTransform(x, y, z, rx, ry, rz);
    this.add(g, m, true);
  }

  get hasGeometry(): boolean {
    return this.totalVertices > 0;
  }

  buildGeometry(): THREE.BufferGeometry | null {
    if (this.totalVertices === 0) return null;

    const pos = new Float32Array(this.totalVertices * 3);
    const norm = new Float32Array(this.totalVertices * 3);
    const uv = new Float32Array(this.totalVertices * 2);

    let vOffset = 0;
    for (const chunk of this.chunks) {
      const verts = chunk.pos.length / 3;
      pos.set(chunk.pos, vOffset * 3);
      norm.set(chunk.norm, vOffset * 3);
      uv.set(chunk.uv, vOffset * 2);
      vOffset += verts;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return geometry;
  }

  buildMesh(
    material: THREE.Material,
    name: string,
    castShadow = true,
    receiveShadow = true,
  ): THREE.Mesh | null {
    const geometry = this.buildGeometry();
    if (!geometry) return null;

    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = name;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = receiveShadow;
    return mesh;
  }
}

const _tmpPos = new THREE.Vector3();
const _tmpQuat = new THREE.Quaternion();
const _tmpEuler = new THREE.Euler();
const _tmpScale = new THREE.Vector3();

function composeTransform(
  x: number,
  y: number,
  z: number,
  rx = 0,
  ry = 0,
  rz = 0,
  sx = 1,
  sy = 1,
  sz = 1,
): THREE.Matrix4 {
  _tmpPos.set(x, y, z);
  _tmpEuler.set(rx, ry, rz, 'YXZ');
  _tmpQuat.setFromEuler(_tmpEuler);
  _tmpScale.set(sx, sy, sz);
  return new THREE.Matrix4().compose(_tmpPos, _tmpQuat, _tmpScale);
}

// ---------------------------------------------------------------------------
// Organic Snowdrift, Crystalline Icicle, Festive Wreath & Ribbon Bow Helpers
// ---------------------------------------------------------------------------

function addBucketGeo(
  bucket: GeometryBucket,
  geo: THREE.BufferGeometry,
  localM: THREE.Matrix4,
  parentM?: THREE.Matrix4,
): void {
  if (parentM) {
    localM.premultiply(parentM);
  }
  bucket.add(geo, localM, true);
}

/**
 * Adds natural tapered crystalline icicle clusters hanging downward (-Y) along an eave segment.
 */
function addIcicleClusterLine(
  iceB: GeometryBucket,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  clusterCount: number,
  minLen: number,
  maxLen: number,
  rng: () => number,
  parentM?: THREE.Matrix4,
): void {
  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const segLen = Math.hypot(dx, dy, dz);
  if (segLen < 0.05 || clusterCount <= 0) return;

  const invLen = 1 / segLen;
  const tx = dx * invLen;
  const ty = dy * invLen;
  const tz = dz * invLen;

  for (let ci = 0; ci < clusterCount; ci++) {
    const uBase = clamp(
      (ci + 0.5) / clusterCount + (rng() - 0.5) * (0.42 / clusterCount),
      0.04,
      0.96,
    );
    const cx = ax + dx * uBase;
    const cy = ay + dy * uBase;
    const cz = az + dz * uBase;

    const iciclesInCluster = 2 + Math.floor(rng() * 3); // 2..4 icicles per cluster
    const halfSpan = (iciclesInCluster - 1) * 0.5;
    for (let k = 0; k < iciclesInCluster; k++) {
      const rel = k - halfSpan;
      const offsetAlong = rel * (0.045 + rng() * 0.025);
      const px = cx + tx * offsetAlong;
      const py = cy + ty * offsetAlong;
      const pz = cz + tz * offsetAlong;

      // Center icicle in each cluster tends to be longest for authentic meltwater drip profile
      const centerWeight = 1 - Math.abs(rel) / Math.max(1, halfSpan + 0.6);
      const len =
        minLen +
        (maxLen - minLen) * clamp(centerWeight * 0.65 + rng() * 0.45, 0, 1);
      const radius = 0.013 + len * 0.052 + rng() * 0.005;

      const cone = new THREE.ConeGeometry(radius, len, 5);
      const m = composeTransform(
        px,
        py - len * 0.5 + 0.018,
        pz,
        Math.PI,
        rng() * Math.PI * 2,
        0,
      );
      addBucketGeo(iceB, cone, m, parentM);
    }
  }
}

/**
 * Adds soft, rounded, overlapping snowdrift pillow mounds banked along wall bases,
 * planter plinths, and platform edges so zero walls meet the ground as sharp CG seams.
 */
function addOrganicSnowbankLine(
  snowB: GeometryBucket,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  lobeCount: number,
  depth: number,
  height: number,
  rng: () => number,
  parentM?: THREE.Matrix4,
): void {
  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const horizLen = Math.hypot(dx, dz);
  if (horizLen < 0.05 || lobeCount <= 0) return;

  const yaw = Math.atan2(dx, dz);
  const stepLen = horizLen / lobeCount;

  for (let i = 0; i < lobeCount; i++) {
    const t = clamp(
      (i + 0.5) / lobeCount + (rng() - 0.5) * (0.28 / lobeCount),
      0.05,
      0.95,
    );
    // Taper gently at the two ends of a bank line
    const endTaper = 0.72 + 0.28 * Math.sin(t * Math.PI);
    const px = ax + dx * t;
    const py = ay + dy * t;
    const pz = az + dz * t;

    const rx = depth * (0.48 + rng() * 0.18) * endTaper;
    const ry = height * (0.76 + rng() * 0.34) * endTaper;
    const rz = Math.max(depth * 0.55, stepLen * (0.78 + rng() * 0.26));

    const m = composeTransform(
      px,
      py - ry * 0.18,
      pz,
      0,
      yaw,
      0,
      rx,
      ry,
      rz,
    );
    addBucketGeo(snowB, new THREE.SphereGeometry(1, 8, 6), m, parentM);
  }
}

/**
 * Adds a sculpted 3D crimson velvet bow (gathered center knot, twin puffed loops, trailing tails).
 */
function addCrimsonVelvetBow(
  redB: GeometryBucket,
  cx: number,
  cy: number,
  cz: number,
  scale: number,
  facingSign: 1 | -1 = 1,
  parentM?: THREE.Matrix4,
): void {
  const s = scale;
  const zPush = facingSign * 0.015 * s;

  // Center velvet knot
  addBucketGeo(
    redB,
    new THREE.SphereGeometry(0.046 * s, 7, 5),
    composeTransform(cx, cy, cz + zPush, 0, 0, 0, 1.15, 0.9, 0.75),
    parentM,
  );

  // Twin puffed ribbon loops + angled cascading velvet tails
  for (const side of [-1, 1]) {
    addBucketGeo(
      redB,
      new THREE.TorusGeometry(0.068 * s, 0.026 * s, 5, 10),
      composeTransform(
        cx + side * 0.075 * s,
        cy + 0.014 * s,
        cz + zPush,
        0,
        -side * facingSign * 0.22,
        side * 0.25,
      ),
      parentM,
    );
    addBucketGeo(
      redB,
      new THREE.BoxGeometry(0.056 * s, 0.24 * s, 0.018 * s),
      composeTransform(
        cx + side * 0.056 * s,
        cy - 0.135 * s,
        cz + zPush * 0.5,
        0,
        0,
        -side * 0.24,
      ),
      parentM,
    );
  }
}

/**
 * Adds a festive evergreen pine wreath with golden ornament accents and a crimson velvet bow.
 */
function addFestiveWreath(
  needleB: GeometryBucket,
  redB: GeometryBucket,
  goldB: GeometryBucket,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
  facingSign: 1 | -1 = 1,
  parentM?: THREE.Matrix4,
): void {
  const puffs = 14;
  for (let i = 0; i < puffs; i++) {
    const a = (i / puffs) * Math.PI * 2;
    const px = cx + Math.cos(a) * radius;
    const py = cy + Math.sin(a) * radius;
    const rPuff = radius * (i % 2 === 0 ? 0.34 : 0.29);
    addBucketGeo(
      needleB,
      new THREE.SphereGeometry(rPuff, 6, 5),
      composeTransform(px, py, cz, 0, 0, a, 1.0, 1.18, 0.72),
      parentM,
    );
  }

  // 6 tiny gleaming golden berries / bauble accents around the wreath ring
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + 0.28;
    addBucketGeo(
      goldB,
      new THREE.SphereGeometry(radius * 0.125, 6, 5),
      composeTransform(
        cx + Math.cos(a) * (radius * 0.96),
        cy + Math.sin(a) * (radius * 0.96),
        cz + facingSign * radius * 0.22,
      ),
      parentM,
    );
  }

  // Prominent crimson velvet bow crowning the top of the wreath
  addCrimsonVelvetBow(
    redB,
    cx,
    cy + radius * 0.84,
    cz + facingSign * radius * 0.25,
    radius / 0.23,
    facingSign,
    parentM,
  );
}

/**
 * Adds a lush 4-loop satin florist ribbon bow + trailing ends atop a wrapped gift crate.
 */
function addGiftRibbonBow(
  bucket: GeometryBucket,
  cx: number,
  cy: number,
  cz: number,
  yaw: number,
  scale = 1.0,
): void {
  const parentM = composeTransform(cx, cy, cz, 0, yaw, 0);
  const s = scale;

  // Central gathered satin knot
  addBucketGeo(
    bucket,
    new THREE.SphereGeometry(0.032 * s, 7, 5),
    composeTransform(0, 0.02 * s, 0, 0, 0, 0, 1.1, 0.8, 1.1),
    parentM,
  );

  // 4 puffed satin loops radiating diagonally across the crate top
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI * 0.25;
    const lx = Math.cos(a) * 0.056 * s;
    const lz = Math.sin(a) * 0.056 * s;
    addBucketGeo(
      bucket,
      new THREE.TorusGeometry(0.048 * s, 0.018 * s, 5, 9),
      composeTransform(lx, 0.042 * s, lz, 0.42, -a + Math.PI * 0.5, 0, 1.0, 0.85, 1.15),
      parentM,
    );
  }

  // Twin graceful satin ribbon tails resting across lid
  for (const side of [-1, 1]) {
    addBucketGeo(
      bucket,
      new THREE.BoxGeometry(0.038 * s, 0.01 * s, 0.14 * s),
      composeTransform(side * 0.05 * s, 0.008 * s, 0.075 * s, 0.06, side * 0.42, 0),
      parentM,
    );
  }
}

// ---------------------------------------------------------------------------
// Canonical Track Spline (~48m x 38m Closed Oval/Kidney Loop)
// ---------------------------------------------------------------------------

// Canonical ~48m x 38m closed oval/kidney loop aligned with public/models/track_spline.json
const DEFAULT_TRACK_POINTS: [number, number, number][] = [
  [-4.5, 0.16, -18.47],
  [-11.8, 0.16, -18.5],
  [-16.7, 0.16, -18.5],
  [-20.2, 0.16, -17.53],
  [-22.7, 0.16, -14.95],
  [-23.6, 0.16, -11.45],
  [-23.6, 0.16, -4.15],
  [-23.6, 0.16, 3.12],
  [-23.6, 0.16, 10.42],
  [-22.56, 0.16, 13.87],
  [-19.94, 0.16, 16.35],
  [-16.43, 0.16, 17.2],
  [-11.59, 0.16, 16.79],
  [-7.95, 0.16, 16.57],
  [-4.33, 0.16, 16.97],
  [-0.83, 0.16, 18.0],
  [3.99, 0.16, 18.5],
  [8.85, 0.16, 18.5],
  [12.5, 0.16, 18.5],
  [16.15, 0.16, 18.5],
  [19.71, 0.16, 17.92],
  [22.47, 0.16, 15.6],
  [23.6, 0.16, 10.96],
  [23.6, 0.16, 3.66],
  [23.6, 0.16, -3.63],
  [23.6, 0.16, -10.93],
  [22.94, 0.16, -14.48],
  [19.56, 0.16, -17.84],
  [16.01, 0.16, -18.5],
  [11.15, 0.16, -18.5],
  [5.07, 0.16, -18.5],
  [0.27, 0.16, -17.76],
];

function computeStationParamT(
  points: [number, number, number][],
  stationPos: [number, number, number],
  closed: boolean,
): number {
  const curve = new THREE.CatmullRomCurve3(
    points.map(([x, y, z]) => new THREE.Vector3(x, y, z)),
    closed,
    'centripetal',
  );
  const target = new THREE.Vector3(...stationPos);
  let bestT = 0;
  let bestDistSq = Infinity;
  const samples = 1000;
  const p = new THREE.Vector3();
  for (let i = 0; i < samples; i++) {
    const t = i / samples;
    curve.getPointAt(t, p);
    const dSq = p.distanceToSquared(target);
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestT = t;
    }
  }
  return Number(bestT.toFixed(5));
}

export const DEFAULT_TRACK_SPLINE: TrackSplineData = {
  closed: true,
  gauge: 0.75,
  railHeight: 0.16,
  stationT: computeStationParamT(DEFAULT_TRACK_POINTS, [12.5, 0.16, 18.5], true),
  stationPosition: [12.5, 0.16, 18.5],
  points: DEFAULT_TRACK_POINTS,
};

// Pre-sampled track segments for fast deterministic ground clearance lookup
const TRACK_CLEARANCE_POINTS: [number, number][] = (() => {
  const curve = new THREE.CatmullRomCurve3(
    DEFAULT_TRACK_POINTS.map(([x, y, z]) => new THREE.Vector3(x, y, z)),
    true,
    'centripetal',
  );
  const pts: [number, number][] = [];
  const count = 96;
  const p = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    curve.getPointAt(i / count, p);
    pts.push([p.x, p.z]);
  }
  return pts;
})();

function minDistToDefaultTrack(x: number, z: number): number {
  let minD = Infinity;
  const n = TRACK_CLEARANCE_POINTS.length;
  for (let i = 0; i < n; i++) {
    const [ax, az] = TRACK_CLEARANCE_POINTS[i];
    const [bx, bz] = TRACK_CLEARANCE_POINTS[(i + 1) % n];
    const d = distToSegment2D(x, z, ax, az, bx, bz);
    if (d < minD) minD = d;
  }
  return minD;
}

// ---------------------------------------------------------------------------
// Deterministic Plaza Ground Height & Snow/Slush/Cobble Sampler
// ---------------------------------------------------------------------------

const FOOTPATH_SEGMENTS: [number, number, number, number, number][] = [
  // Radial walkways from central tree promenade to all 6 stalls
  [-4.2, -2.0, -9.8, -4.6, 1.85], // Stall 1 Gluhwein
  [-2.6, -4.4, -6.4, -10.5, 1.75], // Stall 2 Glasblaserei
  [2.6, -4.4, 6.4, -10.5, 1.75], // Stall 3 Holzspielzeug
  [4.2, -2.0, 9.8, -4.6, 1.85], // Stall 4 Maroni & Lebkuchen
  [-4.4, 2.8, -9.2, 5.8, 1.8], // Stall 5 Winterlaternen
  [3.4, 3.8, 11.8, 14.4, 2.05], // Promenade -> Stall 6 Winterbahn
  [0.0, 5.2, 0.0, 14.5, 2.1], // South entry promenade
  // Connecting perimeter ring between stalls
  [-9.5, -4.5, -6.5, -10.4, 1.55],
  [-6.4, -10.4, 6.4, -10.4, 1.65],
  [6.4, -10.4, 9.5, -4.5, 1.55],
  [9.5, -4.5, 11.2, 13.8, 1.65],
  [-9.5, -4.5, -9.2, 5.8, 1.55],
  [-9.2, 5.8, 0.0, 11.5, 1.6],
  [0.0, 11.5, 10.5, 14.4, 1.7],
  // Station boarding apron
  [7.0, 14.9, 17.8, 14.9, 1.6],
];

const HEAT_MELT_ZONES: [number, number, number][] = [
  [-6.2, 1.8, 2.1], // Fire basket 1
  [6.2, 1.8, 2.1], // Fire basket 2
  [-4.8, -6.2, 2.1], // Fire basket 3
  [4.8, -6.2, 2.1], // Fire basket 4
  [10.8, -2.5, 2.3], // Stall 4 chestnut brazier
];

const STALL_SNOW_SHADOWS: [number, number, number][] = [
  [-11.5, -5.5, 2.7],
  [-7.5, -12.5, 2.6],
  [7.5, -12.5, 2.6],
  [11.5, -5.5, 2.7],
  [-11.0, 7.0, 2.6],
  [12.5, 13.5, 2.6],
];

const PLATFORM_BOUNDS = {
  minX: 7.5,
  maxX: 17.5,
  minZ: 15.4,
  maxZ: 17.6,
  rampStartZ: 14.55,
  deckHeight: 0.34,
};

function terrainFbm(x: number, z: number): number {
  const n1 = Math.sin(x * 0.17 + z * 0.11) * Math.cos(z * 0.19 - x * 0.09);
  const n2 = Math.sin(x * 0.43 - z * 0.37 + 1.3) * 0.5;
  const n3 = Math.cos(x * 0.89 + z * 0.71 - 0.7) * 0.25;
  return (n1 + n2 + n3) / 1.75;
}

function sampleTerrainBase(x: number, z: number): GroundSample {
  const r = Math.hypot(x, z);

  // Subtle +0.12m central drainage crown
  const crown = 0.12 * Math.exp(-(r * r) / (18.5 * 18.5));

  // Circular promenade ring around the hero Christmas tree (radius ~5.35m)
  const ringDist = Math.abs(r - 5.35);
  let pathMask = 1.0 - smoothstep(0.95, 2.15, ringDist);

  // Radial & connecting footpaths
  for (const [ax, az, bx, bz, halfW] of FOOTPATH_SEGMENTS) {
    const d = distToSegment2D(x, z, ax, az, bx, bz);
    const m = 1.0 - smoothstep(halfW * 0.48, halfW * 1.18, d);
    if (m > pathMask) pathMask = m;
  }

  // Heat-melt slush zones around fire baskets & chestnut brazier
  let heatMelt = 0;
  for (const [hx, hz, hr] of HEAT_MELT_ZONES) {
    const d = Math.hypot(x - hx, z - hz);
    const m = 1.0 - smoothstep(hr * 0.3, hr, d);
    if (m > heatMelt) heatMelt = m;
  }

  // Undisturbed snow drifts around perimeter edges, planter base, and stall backs
  const edgeDist = Math.max(Math.abs(x), Math.abs(z));
  const perimeterDrift = smoothstep(20.5, 28.0, edgeDist);
  const planterBank = 1.0 - smoothstep(3.15, 4.35, Math.abs(r - 3.55));
  const noise = terrainFbm(x, z);

  // Snow drifts around stall eaves
  let stallBank = 0;
  for (const [sx, sz, sr] of STALL_SNOW_SHADOWS) {
    const d = Math.hypot(x - sx, z - sz);
    const ring = 1.0 - smoothstep(sr * 0.55, sr * 1.35, Math.abs(d - sr));
    if (ring > stallBank) stallBank = ring;
  }

  // Track corridor flattening so drifts never bury the narrow-gauge rails
  const trackDist = minDistToDefaultTrack(x, z);
  const trackClear = 1.0 - smoothstep(0.9, 1.85, trackDist);

  // Sculpted height matching PlazaGround vertices exactly
  const driftHeight =
    (perimeterDrift * 0.26 +
      planterBank * 0.08 +
      stallBank * 0.07 +
      (1 - pathMask) * (0.045 + 0.04 * (noise * 0.5 + 0.5))) *
    (1.0 - trackClear * 0.85);

  const pathRecess = -0.042 * pathMask;
  const microUndulation = 0.015 * noise * (1.0 - trackClear * 0.8);

  // Under the boarding platform keep terrain flat near 0.02m so timber deck sits cleanly
  const underPlatform =
    smoothstep(PLATFORM_BOUNDS.minX - 0.8, PLATFORM_BOUNDS.minX, x) *
    (1 - smoothstep(PLATFORM_BOUNDS.maxX, PLATFORM_BOUNDS.maxX + 0.8, x)) *
    smoothstep(PLATFORM_BOUNDS.rampStartZ - 0.6, PLATFORM_BOUNDS.minZ, z) *
    (1 - smoothstep(PLATFORM_BOUNDS.maxZ, PLATFORM_BOUNDS.maxZ + 0.6, z));

  let height = crown + driftHeight + pathRecess + microUndulation;
  height = height * (1 - underPlatform) + 0.01 * underPlatform;
  height = height * (1 - trackClear * 0.72) + 0.015 * (trackClear * 0.72);

  // Splat channel weights: R = snow, G = wet slush puddles, B = exposed cobblestones
  const noise01 = clamp(noise * 0.5 + 0.5, 0, 1);

  let cobble = pathMask * (0.58 + 0.22 * noise01) + heatMelt * 0.35;
  let slush =
    smoothstep(0.15, 0.72, pathMask) * (1 - pathMask * 0.45) * 0.58 +
    heatMelt * 0.55 +
    trackClear * 0.34 +
    pathMask * 0.18 * (1 - noise01);
  let snow =
    (1.0 - pathMask * 0.84) * (0.72 + 0.28 * noise01) +
    perimeterDrift * 0.9 +
    planterBank * 0.5 +
    stallBank * 0.35 -
    heatMelt * 0.75 -
    trackClear * 0.25;

  snow = Math.max(0.02, snow);
  slush = Math.max(0.02, slush);
  cobble = Math.max(0.02, cobble);

  const sum = snow + slush + cobble;
  snow /= sum;
  slush /= sum;
  cobble /= sum;

  let surface: SurfaceType;
  if (cobble >= snow && cobble >= slush) {
    surface = 'cobblestone';
  } else if (slush >= snow) {
    surface = 'slush';
  } else {
    surface = 'snow';
  }

  return { height, snow, slush, cobble, surface };
}

export function samplePlazaGround(x: number, z: number): GroundSample {
  // Raised timber boarding platform at Winterbahn Station
  if (
    x >= PLATFORM_BOUNDS.minX &&
    x <= PLATFORM_BOUNDS.maxX &&
    z >= PLATFORM_BOUNDS.minZ &&
    z <= PLATFORM_BOUNDS.maxZ
  ) {
    return {
      height: PLATFORM_BOUNDS.deckHeight,
      snow: 0.08,
      slush: 0.12,
      cobble: 0.0,
      surface: 'wood',
    };
  }

  const base = sampleTerrainBase(x, z);

  // Smooth boarding ramp/steps on plaza side of platform (clear of ticket booth body)
  const inRampX =
    x >= PLATFORM_BOUNDS.minX &&
    x <= PLATFORM_BOUNDS.maxX &&
    (x <= 10.1 || x >= 14.9);
  if (
    inRampX &&
    z >= PLATFORM_BOUNDS.rampStartZ &&
    z < PLATFORM_BOUNDS.minZ
  ) {
    const t = smoothstep(PLATFORM_BOUNDS.rampStartZ, PLATFORM_BOUNDS.minZ, z);
    return {
      height: base.height * (1 - t) + PLATFORM_BOUNDS.deckHeight * t,
      snow: base.snow * (1 - t) + 0.08 * t,
      slush: base.slush * (1 - t) + 0.12 * t,
      cobble: base.cobble * (1 - t),
      surface: t > 0.45 ? 'wood' : base.surface,
    };
  }

  return base;
}

// ---------------------------------------------------------------------------
// Shared Fairy Light Collector & InstancedMesh Builder (~1,500 bulbs)
// ---------------------------------------------------------------------------

export interface FairyBulbSeed {
  x: number;
  y: number;
  z: number;
  group: 0 | 1 | 2;
  scale: number;
}

class FairyLightCollector {
  readonly bulbs: FairyBulbSeed[] = [];
  private wireBucket = new GeometryBucket();

  addBulb(x: number, y: number, z: number, group: 0 | 1 | 2, scale = 1): void {
    this.bulbs.push({ x, y, z, group, scale });
  }

  addCatenary(
    a: THREE.Vector3,
    b: THREE.Vector3,
    count: number,
    sag: number,
    group: 0 | 1 | 2,
    includeWire = true,
    bulbScale = 1,
  ): void {
    const pts: THREE.Vector3[] = [];
    const steps = Math.max(count + 2, 10);
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const p = new THREE.Vector3().lerpVectors(a, b, t);
      p.y -= 4 * sag * t * (1 - t);
      pts.push(p);
    }

    if (includeWire) {
      const wireCurve = new THREE.CatmullRomCurve3(pts);
      const wireGeo = new THREE.TubeGeometry(wireCurve, Math.min(steps, 14), 0.011, 4, false);
      this.wireBucket.add(wireGeo, undefined, true);
    }

    for (let i = 0; i < count; i++) {
      const t = (i + 0.5) / count;
      const p = new THREE.Vector3().lerpVectors(a, b, t);
      p.y -= 4 * sag * t * (1 - t) + 0.035;
      this.addBulb(p.x, p.y, p.z, group, bulbScale);
    }
  }

  buildWireMesh(shaders: TSLShaderBundle): THREE.Mesh | null {
    return this.wireBucket.buildMesh(
      shaders.materials.castIron,
      'FestoonWires',
      false,
      true,
    );
  }

  buildInstancedMesh(
    shaders: TSLShaderBundle,
    seed = 189801,
  ): THREE.InstancedMesh {
    const rng = createRng(seed);
    const count = Math.max(1, this.bulbs.length);

    const bulbGeo = new THREE.SphereGeometry(0.038, 7, 6);
    bulbGeo.scale(1.0, 1.32, 1.0);

    const phases = new Float32Array(count);
    const groups = new Float32Array(count);
    const baseColors = new Float32Array(count * 3);

    const warmLow = new THREE.Color('#ff9b42');
    const warmMid = new THREE.Color('#ffbe66');
    const warmHigh = new THREE.Color('#ffd996');
    const tmpColor = new THREE.Color();

    for (let i = 0; i < count; i++) {
      const b = this.bulbs[i] ?? { x: 0, y: 2, z: 0, group: 0 as const, scale: 1 };
      phases[i] = rng() * Math.PI * 2;
      groups[i] = b.group;

      const mixT = rng();
      if (mixT < 0.5) {
        tmpColor.lerpColors(warmLow, warmMid, mixT * 2);
      } else {
        tmpColor.lerpColors(warmMid, warmHigh, (mixT - 0.5) * 2);
      }
      baseColors[i * 3] = tmpColor.r;
      baseColors[i * 3 + 1] = tmpColor.g;
      baseColors[i * 3 + 2] = tmpColor.b;
    }

    bulbGeo.setAttribute('aPhase', new THREE.InstancedBufferAttribute(phases, 1));
    bulbGeo.setAttribute('aGroup', new THREE.InstancedBufferAttribute(groups, 1));
    bulbGeo.setAttribute(
      'aBaseColor',
      new THREE.InstancedBufferAttribute(baseColors, 3),
    );

    const mesh = new THREE.InstancedMesh(
      bulbGeo,
      shaders.materials.fairyLight,
      count,
    );
    mesh.name = 'FairyLightBulbs';
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.frustumCulled = false;

    const dummy = new THREE.Object3D();
    for (let i = 0; i < count; i++) {
      const b = this.bulbs[i];
      if (!b) continue;
      dummy.position.set(b.x, b.y, b.z);
      dummy.rotation.set(0, rng() * Math.PI * 2, (rng() - 0.5) * 0.2);
      dummy.scale.setScalar(b.scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.updateMatrix();
    mesh.matrixAutoUpdate = false;

    return mesh;
  }
}

// ---------------------------------------------------------------------------
// Stall Spec & Canonical Layout Metadata (Shared with GLB Overlay)
// ---------------------------------------------------------------------------

interface StallAnchorSpec {
  id: string;
  interactId: string;
  kind: InteractableKind;
  label: string;
  prompt: string;
  x: number;
  z: number;
  yaw: number;
  width: number;
  depth: number;
  eaveY: number;
  peakY: number;
}

const CANONICAL_STALLS: StallAnchorSpec[] = [
  {
    id: 'Stall_1_Gluhwein',
    interactId: 'Interact_Stall1_Gluhwein',
    kind: 'gluhwein',
    label: 'Glühwein & Hot Cocoa Tavern',
    prompt: 'Press E for a steaming cup of Glühwein',
    x: -11.5,
    z: -5.5,
    yaw: Math.atan2(11.5, 5.5),
    width: 4.4,
    depth: 2.8,
    eaveY: 2.85,
    peakY: 4.15,
  },
  {
    id: 'Stall_2_Glasblaserei',
    interactId: 'Interact_Stall2_Ornaments',
    kind: 'ornaments',
    label: 'Glasbläserei Ornaments',
    prompt: 'Press E to cycle hand-blown ornament themes',
    x: -7.5,
    z: -12.5,
    yaw: Math.atan2(7.5, 12.5),
    width: 4.2,
    depth: 2.7,
    eaveY: 2.8,
    peakY: 4.05,
  },
  {
    id: 'Stall_3_Holzspielzeug',
    interactId: 'Interact_Stall3_Toys',
    kind: 'toys',
    label: 'Holzspielzeug & Carousel',
    prompt: 'Press E to spin the carved holiday carousel',
    x: 7.5,
    z: -12.5,
    yaw: Math.atan2(-7.5, 12.5),
    width: 4.2,
    depth: 2.7,
    eaveY: 2.8,
    peakY: 4.05,
  },
  {
    id: 'Stall_4_Bakery',
    interactId: 'Interact_Stall4_Bakery',
    kind: 'bakery',
    label: 'Maroni & Lebkuchen Bakery',
    prompt: 'Press E for roasted chestnuts & Lebkuchen',
    x: 11.5,
    z: -5.5,
    yaw: Math.atan2(-11.5, 5.5),
    width: 4.4,
    depth: 2.8,
    eaveY: 2.85,
    peakY: 4.15,
  },
  {
    id: 'Stall_5_Lanterns',
    interactId: 'Interact_Stall5_Lanterns',
    kind: 'lanterns',
    label: 'Winterlaternen & Beeswax Candles',
    prompt: 'Press E to brighten the pierced-brass lanterns',
    x: -11.0,
    z: 7.0,
    yaw: Math.atan2(11.0, -7.0),
    width: 4.2,
    depth: 2.7,
    eaveY: 2.8,
    peakY: 4.05,
  },
  {
    id: 'Stall_6_Winterbahn',
    interactId: 'Interact_Stall6_Bell',
    kind: 'station-bell',
    label: 'Winterbahn Station Bell',
    prompt: 'Press E to ring the brass station bell',
    x: 12.5,
    z: 13.5,
    yaw: 0,
    width: 4.6,
    depth: 2.6,
    eaveY: 3.15,
    peakY: 4.35,
  },
];

const LAMP_POSITIONS: [number, number][] = [
  [-6.8, 7.6],
  [4.6, 9.2],
  [-2.8, 12.6],
  [6.2, 14.6],
  [18.6, 14.6],
  [-16.2, 1.2],
  [16.4, 1.2],
  [-13.2, -13.2],
  [0.0, -14.2],
  [13.4, -13.2],
];

const FIRE_BASKET_POSITIONS: [number, number][] = [
  [-6.2, 1.8],
  [6.2, 1.8],
  [-4.8, -6.2],
  [4.8, -6.2],
];

function localToWorldPoint(
  ox: number,
  oz: number,
  yaw: number,
  lx: number,
  ly: number,
  lz: number,
): THREE.Vector3 {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return new THREE.Vector3(
    ox + lx * c + lz * s,
    ly,
    oz - lx * s + lz * c,
  );
}

export interface FairyOverlayOptions {
  treeBaseRadius?: number;
  treeTopY?: number;
  includeWires?: boolean;
}

/**
 * Generates the ~1,500 instanced twinkling fairy-light bulbs & dark festoon wires
 * matching the canonical Wintermarkt layout. Reused by both ProceduralFallbackBuilder
 * and MarketLoader (so GLB mode has identical TSL animated fairy lights).
 */
export function buildFairyLightOverlay(
  shaders: TSLShaderBundle,
  treeCenter: THREE.Vector3 = new THREE.Vector3(0, 0, 0),
  options?: FairyOverlayOptions,
): { fairyLightMesh: THREE.InstancedMesh; wireMesh: THREE.Mesh | null } {
  const collector = new FairyLightCollector();
  const rng = createRng(189877);
  const treeBaseR = options?.treeBaseRadius ?? 3.55;
  const treeTopY = options?.treeTopY ?? 13.7;
  const includeWires = options?.includeWires ?? true;

  // 1) ~750 bulbs spiraling up the 14m Hero Christmas Tree (aGroup = 0)
  const strands = 4;
  const bulbsPerStrand = 188; // 4 * 188 = 752 bulbs
  const heightSpan = Math.max(8.0, treeTopY - 1.65);
  for (let s = 0; s < strands; s++) {
    const strandOffset = (s / strands) * Math.PI * 2;
    const turns = 6.2 + s * 0.15;
    for (let i = 0; i < bulbsPerStrand; i++) {
      const t = i / (bulbsPerStrand - 1);
      const y = 1.65 + t * heightSpan;
      // Match tree outer bough envelope cleanly (procedural ~3.55m or GLB ~4.65m)
      const tierWave = Math.sin(t * 17 * Math.PI) * 0.16 * (1 - t * 0.7);
      const baseRadius = treeBaseR * Math.pow(1 - t, 0.88) + 0.18 + tierWave;
      const angle = strandOffset + t * turns * Math.PI * 2;
      const sag = Math.abs(Math.sin(angle * 4.5)) * 0.12 * (1 - t * 0.6);
      const bx = treeCenter.x + Math.cos(angle) * baseRadius;
      const bz = treeCenter.z + Math.sin(angle) * baseRadius;
      const by = treeCenter.y + y - sag + (rng() - 0.5) * 0.06;
      collector.addBulb(bx, by, bz, 0, 0.92 + rng() * 0.28);
    }
  }

  // 2) ~500 bulbs draped along all 6 stall eaves & garlands (aGroup = 1)
  for (let idx = 0; idx < CANONICAL_STALLS.length; idx++) {
    const st = CANONICAL_STALLS[idx];
    const baseY = sampleTerrainBase(st.x, st.z).height;
    const hw = st.width * 0.5 + 0.38;
    const hd = st.depth * 0.5 + 0.42;

    const frontL = localToWorldPoint(st.x, st.z, st.yaw, -hw, baseY + st.eaveY, hd);
    const frontR = localToWorldPoint(st.x, st.z, st.yaw, hw, baseY + st.eaveY, hd);
    const frontPeak = localToWorldPoint(st.x, st.z, st.yaw, 0, baseY + st.peakY - 0.12, hd + 0.05);
    const backL = localToWorldPoint(st.x, st.z, st.yaw, -hw, baseY + st.eaveY, -hd);
    const backR = localToWorldPoint(st.x, st.z, st.yaw, hw, baseY + st.eaveY, -hd);

    // Front gable left & right eaves + horizontal fascia swag + side eaves + interior garland
    collector.addCatenary(frontL, frontPeak, 16, 0.06, 1, false, 1.0);
    collector.addCatenary(frontPeak, frontR, 16, 0.06, 1, false, 1.0);
    collector.addCatenary(frontL, frontR, 22, 0.24, 1, includeWires, 1.05);
    collector.addCatenary(frontL, backL, 14, 0.14, 1, false, 0.95);
    collector.addCatenary(frontR, backR, 14, 0.14, 1, false, 0.95);
    // Counter framing vertical drop swags (6 * ~84 = ~504 bulbs)
    const counterL = localToWorldPoint(st.x, st.z, st.yaw, -st.width * 0.46, baseY + 2.35, st.depth * 0.52);
    const counterR = localToWorldPoint(st.x, st.z, st.yaw, st.width * 0.46, baseY + 2.35, st.depth * 0.52);
    collector.addCatenary(counterL, counterR, 2, 0.08, 1, false, 0.9);
  }

  // 3) ~250 bulbs along overhead plaza festoon wires & Winterbahn station canopy (aGroup = 2)
  const festoonTargets: THREE.Vector3[] = [
    // To stalls 1-5 front peaks
    ...CANONICAL_STALLS.slice(0, 5).map((st) => {
      const baseY = sampleTerrainBase(st.x, st.z).height;
      return localToWorldPoint(st.x, st.z, st.yaw, 0, baseY + st.peakY - 0.15, st.depth * 0.5 + 0.35);
    }),
    // To key Victorian streetlamps
    ...[LAMP_POSITIONS[0], LAMP_POSITIONS[1], LAMP_POSITIONS[2], LAMP_POSITIONS[5], LAMP_POSITIONS[6], LAMP_POSITIONS[8]].map(
      ([lx, lz]) => new THREE.Vector3(lx, sampleTerrainBase(lx, lz).height + 3.65, lz),
    ),
  ];

  // Radial plaza festoon cables from Hero Tree upper crown (y = 7.6m)
  for (const target of festoonTargets) {
    const dir = new THREE.Vector2(target.x - treeCenter.x, target.z - treeCenter.z).normalize();
    const anchor = new THREE.Vector3(
      treeCenter.x + dir.x * (treeBaseR * 0.44),
      treeCenter.y + 7.65,
      treeCenter.z + dir.y * (treeBaseR * 0.44),
    );
    const dist = anchor.distanceTo(target);
    const bulbCount = Math.max(10, Math.min(18, Math.round(dist * 1.1)));
    collector.addCatenary(anchor, target, bulbCount, 0.68, 2, includeWires, 1.08);
  }

  // Winterbahn station canopy perimeter garlands & approach festoons (~90 bulbs)
  const canopyY = 3.38;
  const stFL = new THREE.Vector3(7.4, canopyY, 17.65);
  const stFR = new THREE.Vector3(17.6, canopyY, 17.65);
  const stBL = new THREE.Vector3(7.4, canopyY + 0.12, 14.95);
  const stBR = new THREE.Vector3(17.6, canopyY + 0.12, 14.95);
  collector.addCatenary(stFL, stFR, 30, 0.22, 2, includeWires, 1.05);
  collector.addCatenary(stBL, stBR, 24, 0.18, 2, includeWires, 1.0);
  collector.addCatenary(stFL, stBL, 10, 0.12, 2, false, 0.98);
  collector.addCatenary(stFR, stBR, 10, 0.12, 2, false, 0.98);

  // Connecting festoon from station corners to flanking streetlamps
  const lampWest = new THREE.Vector3(
    LAMP_POSITIONS[3][0],
    sampleTerrainBase(LAMP_POSITIONS[3][0], LAMP_POSITIONS[3][1]).height + 3.65,
    LAMP_POSITIONS[3][1],
  );
  const lampEast = new THREE.Vector3(
    LAMP_POSITIONS[4][0],
    sampleTerrainBase(LAMP_POSITIONS[4][0], LAMP_POSITIONS[4][1]).height + 3.65,
    LAMP_POSITIONS[4][1],
  );
  collector.addCatenary(lampWest, stBL, 7, 0.25, 2, includeWires, 1.0);
  collector.addCatenary(stBR, lampEast, 7, 0.25, 2, includeWires, 1.0);

  return {
    fairyLightMesh: collector.buildInstancedMesh(shaders),
    wireMesh: includeWires ? collector.buildWireMesh(shaders) : null,
  };
}

// ---------------------------------------------------------------------------
// 1. Sculpted 60m x 60m Plaza Ground
// ---------------------------------------------------------------------------

function buildPlazaGround(shaders: TSLShaderBundle): THREE.Mesh {
  const geo = new THREE.PlaneGeometry(60, 60, 128, 128);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.getAttribute('position');
  const count = pos.count;
  const colors = new Float32Array(count * 3);

  for (let i = 0; i < count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const sample = sampleTerrainBase(x, z);
    pos.setY(i, sample.height);
    colors[i * 3] = sample.snow;
    colors[i * 3 + 1] = sample.slush;
    colors[i * 3 + 2] = sample.cobble;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();

  const mesh = new THREE.Mesh(geo, shaders.materials.groundSplat);
  mesh.name = 'PlazaGround';
  mesh.receiveShadow = true;
  mesh.castShadow = false;
  mesh.updateMatrix();
  mesh.matrixAutoUpdate = false;
  return mesh;
}

// ---------------------------------------------------------------------------
// 2. Enclosing Half-Timbered Alpine Town Square Facades (18 Fachwerk Houses)
// ---------------------------------------------------------------------------

interface FachwerkSpec {
  x: number;
  z: number;
  yaw: number;
  width: number;
  depth: number;
  floors: number;
  floorH: number;
  roofH: number;
  jettyOverhang: number;
  hasDormer: boolean;
  hasChimney: boolean;
}

function buildPerimeterFachwerkTown(
  shaders: TSLShaderBundle,
  colliders: StaticCollider[],
): THREE.Group {
  const group = new THREE.Group();
  group.name = 'PerimeterFachwerkTown';
  const rng = createRng(189802);

  const specs: FachwerkSpec[] = [];

  // North facade row (z = -28.6, facing +Z) — 5 varied townhouses spanning x ∈ [-31, 31]
  const northWidths = [12.4, 11.8, 13.0, 11.6, 12.6];
  let cursor = -30.7;
  for (const w of northWidths) {
    specs.push({
      x: cursor + w * 0.5,
      z: -28.6 - rng() * 0.6,
      yaw: 0,
      width: w + 0.35,
      depth: 6.4 + rng() * 1.2,
      floors: rng() > 0.4 ? 3 : 2,
      floorH: 2.95 + rng() * 0.35,
      roofH: 4.3 + rng() * 1.5,
      jettyOverhang: 0.32 + rng() * 0.16,
      hasDormer: rng() > 0.3,
      hasChimney: rng() > 0.25,
    });
    cursor += w;
  }

  // South facade row (z = +28.6, facing -Z) — 5 varied townhouses
  const southWidths = [12.8, 11.4, 12.6, 12.2, 12.4];
  cursor = -30.7;
  for (const w of southWidths) {
    specs.push({
      x: cursor + w * 0.5,
      z: 28.6 + rng() * 0.6,
      yaw: Math.PI,
      width: w + 0.35,
      depth: 6.4 + rng() * 1.2,
      floors: rng() > 0.45 ? 3 : 2,
      floorH: 2.9 + rng() * 0.4,
      roofH: 4.2 + rng() * 1.6,
      jettyOverhang: 0.3 + rng() * 0.16,
      hasDormer: rng() > 0.35,
      hasChimney: rng() > 0.25,
    });
    cursor += w;
  }

  // West facade row (x = -29.2, facing +X) — 4 townhouses closing west side seamlessly
  const westWidths = [13.2, 12.4, 12.8, 13.4];
  cursor = -25.9;
  for (const w of westWidths) {
    specs.push({
      x: -29.2 - rng() * 0.5,
      z: cursor + w * 0.5,
      yaw: Math.PI * 0.5,
      width: w + 0.4,
      depth: 6.4 + rng() * 1.2,
      floors: rng() > 0.4 ? 3 : 2,
      floorH: 2.95 + rng() * 0.35,
      roofH: 4.4 + rng() * 1.4,
      jettyOverhang: 0.32 + rng() * 0.15,
      hasDormer: rng() > 0.3,
      hasChimney: rng() > 0.25,
    });
    cursor += w;
  }

  // East facade row (x = +29.2, facing -X) — 4 townhouses closing east side seamlessly
  const eastWidths = [13.0, 12.6, 12.6, 13.6];
  cursor = -25.9;
  for (const w of eastWidths) {
    specs.push({
      x: 29.2 + rng() * 0.5,
      z: cursor + w * 0.5,
      yaw: -Math.PI * 0.5,
      width: w + 0.4,
      depth: 6.4 + rng() * 1.2,
      floors: rng() > 0.4 ? 3 : 2,
      floorH: 2.95 + rng() * 0.35,
      roofH: 4.3 + rng() * 1.5,
      jettyOverhang: 0.32 + rng() * 0.16,
      hasDormer: rng() > 0.3,
      hasChimney: rng() > 0.25,
    });
    cursor += w;
  }

  // Batch per material across all 18 buildings into clean merged meshes
  const wallB = new GeometryBucket();
  const timberB = new GeometryBucket();
  const roofB = new GeometryBucket();
  const snowB = new GeometryBucket();
  const windowB = new GeometryBucket();
  const plinthB = new GeometryBucket();
  const ironB = new GeometryBucket();

  const addLocal = (
    bucket: GeometryBucket,
    geo: THREE.BufferGeometry,
    buildingM: THREE.Matrix4,
    lx: number,
    ly: number,
    lz: number,
    rx = 0,
    ry = 0,
    rz = 0,
  ) => {
    const localM = composeTransform(lx, ly, lz, rx, ry, rz);
    localM.premultiply(buildingM);
    bucket.add(geo, localM, true);
  };

  for (const b of specs) {
    const bMat = composeTransform(b.x, 0, b.z, 0, b.yaw, 0);
    const hw = b.width * 0.5;
    const hd = b.depth * 0.5;
    const plinthH = 0.92;

    // 1) Rusticated stone plinth base
    addLocal(plinthB, new THREE.BoxGeometry(b.width + 0.14, plinthH, b.depth + 0.14), bMat, 0, plinthH * 0.5 - 0.1, 0);

    // 1b) Sculpted organic snowdrift banks hugging front stone plinth (parted at entry door, clear of track)
    const frontPlinthZ = hd + 0.26;
    const frontWorldX = b.x + Math.sin(b.yaw) * frontPlinthZ;
    const frontWorldZ = b.z + Math.cos(b.yaw) * frontPlinthZ;
    const plinthGroundY = sampleTerrainBase(frontWorldX, frontWorldZ).height;
    addOrganicSnowbankLine(
      snowB,
      -hw + 0.15,
      plinthGroundY + 0.04,
      frontPlinthZ,
      -1.08,
      plinthGroundY + 0.04,
      frontPlinthZ,
      4,
      0.56,
      0.42,
      rng,
      bMat,
    );
    addOrganicSnowbankLine(
      snowB,
      1.08,
      plinthGroundY + 0.04,
      frontPlinthZ,
      hw - 0.15,
      plinthGroundY + 0.04,
      frontPlinthZ,
      4,
      0.56,
      0.42,
      rng,
      bMat,
    );

    // 2) Multi-story Fachwerk walls with overhanging upper jetties
    let curY = plinthH - 0.1;
    let curDepth = b.depth;
    let curWidth = b.width;

    for (let fl = 0; fl < b.floors; fl++) {
      const fH = fl === 0 ? b.floorH + 0.15 : b.floorH;
      const overhang = fl === 0 ? 0 : b.jettyOverhang;
      if (fl > 0) {
        curDepth += overhang;
        curWidth += overhang * 0.35;
      }
      const fZCenter = fl > 0 ? (curDepth - b.depth) * 0.5 : 0;
      const frontZ = fZCenter + curDepth * 0.5;

      // Plaster wall core
      addLocal(wallB, new THREE.BoxGeometry(curWidth, fH, curDepth), bMat, 0, curY + fH * 0.5, fZCenter);

      // Horizontal floor sill & plate timbers proud of front wall
      addLocal(timberB, new THREE.BoxGeometry(curWidth + 0.16, 0.22, 0.22), bMat, 0, curY + 0.11, frontZ + 0.04);
      addLocal(timberB, new THREE.BoxGeometry(curWidth + 0.16, 0.22, 0.22), bMat, 0, curY + fH - 0.11, frontZ + 0.04);

      // Angled timber corbel brackets supporting overhanging jetty
      if (fl > 0) {
        const corbelCount = Math.max(4, Math.floor(curWidth / 2.2));
        for (let ci = 0; ci < corbelCount; ci++) {
          const cx = -curWidth * 0.45 + (ci / (corbelCount - 1)) * curWidth * 0.9;
          addLocal(
            timberB,
            new THREE.BoxGeometry(0.18, 0.42, overhang + 0.18),
            bMat,
            cx,
            curY - 0.16,
            frontZ - overhang * 0.45,
            0.35,
            0,
            0,
          );
        }
      }

      // Vertical half-timbering bays & diagonal Fachwerk braces
      const bays = Math.max(3, Math.round(curWidth / 2.7));
      const bayW = curWidth / bays;
      for (let bi = 0; bi <= bays; bi++) {
        const bx = -curWidth * 0.5 + bi * bayW;
        addLocal(timberB, new THREE.BoxGeometry(0.18, fH, 0.18), bMat, bx, curY + fH * 0.5, frontZ + 0.03);
      }

      // Diagonal corner knee braces & mid-rail
      const midY = curY + fH * 0.36;
      addLocal(timberB, new THREE.BoxGeometry(curWidth + 0.08, 0.14, 0.14), bMat, 0, midY, frontZ + 0.03);

      for (const side of [-1, 1]) {
        const bx = side * (curWidth * 0.5 - bayW * 0.5);
        addLocal(
          timberB,
          new THREE.BoxGeometry(0.14, bayW * 0.85, 0.14),
          bMat,
          bx,
          curY + fH * 0.5,
          frontZ + 0.03,
          0,
          0,
          side * 0.62,
        );
      }

      // Windows (glowing frosted parallax glass + mullions + sills + open shutters)
      for (let bi = 0; bi < bays; bi++) {
        const wx = -curWidth * 0.5 + (bi + 0.5) * bayW;
        const isGroundDoor = fl === 0 && bi === Math.floor(bays / 2);

        if (isGroundDoor) {
          // Arched heavy timber townhouse entry door with brass ironwork
          addLocal(timberB, new THREE.BoxGeometry(1.45, 2.35, 0.22), bMat, wx, curY + 1.18, frontZ + 0.05);
          addLocal(timberB, new THREE.BoxGeometry(1.72, 0.22, 0.32), bMat, wx, curY + 2.38, frontZ + 0.08);
          addLocal(windowB, new THREE.BoxGeometry(1.05, 0.42, 0.08), bMat, wx, curY + 2.02, frontZ + 0.14);
          addLocal(ironB, new THREE.BoxGeometry(1.15, 0.08, 0.06), bMat, wx, curY + 1.32, frontZ + 0.17);
        } else {
          const winW = Math.min(1.22, bayW * 0.52);
          const winH = fl === 0 ? 1.38 : 1.24;
          const winY = curY + fH * 0.56;

          // Warm glowing parallax frosted glass pane
          addLocal(windowB, new THREE.BoxGeometry(winW, winH, 0.08), bMat, wx, winY, frontZ + 0.02);

          // Timber window casing & crossed mullions
          addLocal(timberB, new THREE.BoxGeometry(winW + 0.18, 0.11, 0.16), bMat, wx, winY + winH * 0.5 + 0.04, frontZ + 0.05);
          addLocal(timberB, new THREE.BoxGeometry(winW + 0.28, 0.14, 0.24), bMat, wx, winY - winH * 0.5 - 0.05, frontZ + 0.09);
          addLocal(timberB, new THREE.BoxGeometry(0.09, winH + 0.1, 0.14), bMat, wx - winW * 0.5 - 0.04, winY, frontZ + 0.05);
          addLocal(timberB, new THREE.BoxGeometry(0.09, winH + 0.1, 0.14), bMat, wx + winW * 0.5 + 0.04, winY, frontZ + 0.05);
          addLocal(timberB, new THREE.BoxGeometry(0.06, winH, 0.1), bMat, wx, winY, frontZ + 0.06);
          addLocal(timberB, new THREE.BoxGeometry(winW, 0.06, 0.1), bMat, wx, winY + 0.06, frontZ + 0.06);

          // Snow pillow sitting on protruding window sill
          addLocal(snowB, new THREE.BoxGeometry(winW + 0.22, 0.1, 0.18), bMat, wx, winY - winH * 0.5 + 0.03, frontZ + 0.11);

          // Flanking hinged wooden shutters
          const shutterW = winW * 0.36;
          addLocal(
            timberB,
            new THREE.BoxGeometry(shutterW, winH, 0.07),
            bMat,
            wx - winW * 0.5 - shutterW * 0.56,
            winY,
            frontZ + 0.07,
            0,
            0.14,
            0,
          );
          addLocal(
            timberB,
            new THREE.BoxGeometry(shutterW, winH, 0.07),
            bMat,
            wx + winW * 0.5 + shutterW * 0.56,
            winY,
            frontZ + 0.07,
            0,
            -0.14,
            0,
          );
        }
      }

      curY += fH;
    }

    // 3) Steeply pitched gable roof with overhanging eaves, snow blanket, dormers & chimney
    const roofBaseY = curY;
    const roofFOffset = (curDepth - b.depth) * 0.5;
    const roofSpanZ = curDepth + 1.45;
    const roofSpanX = curWidth + 0.9;
    const halfSpanZ = roofSpanZ * 0.5;
    const slopeLen = Math.hypot(halfSpanZ, b.roofH);
    const slopeAngle = Math.atan2(b.roofH, halfSpanZ);

    // Front & back pitched shingle roof planes
    addLocal(
      roofB,
      new THREE.BoxGeometry(roofSpanX, 0.22, slopeLen),
      bMat,
      0,
      roofBaseY + b.roofH * 0.5,
      roofFOffset + halfSpanZ * 0.5,
      slopeAngle,
      0,
      0,
    );
    addLocal(
      roofB,
      new THREE.BoxGeometry(roofSpanX, 0.22, slopeLen),
      bMat,
      0,
      roofBaseY + b.roofH * 0.5,
      roofFOffset - halfSpanZ * 0.5,
      -slopeAngle,
      0,
      0,
    );

    // Thick sculpted overhanging snow blanket over roof slopes + ridge drift
    addLocal(
      snowB,
      new THREE.BoxGeometry(roofSpanX + 0.12, 0.28, slopeLen + 0.18),
      bMat,
      0,
      roofBaseY + b.roofH * 0.5 + 0.19,
      roofFOffset + halfSpanZ * 0.5 + 0.06,
      slopeAngle,
      0,
      0,
    );
    addLocal(
      snowB,
      new THREE.BoxGeometry(roofSpanX + 0.12, 0.24, slopeLen + 0.12),
      bMat,
      0,
      roofBaseY + b.roofH * 0.5 + 0.17,
      roofFOffset - halfSpanZ * 0.5 - 0.04,
      -slopeAngle,
      0,
      0,
    );
    // Ridge timber beam & snow crest
    addLocal(timberB, new THREE.BoxGeometry(roofSpanX + 0.24, 0.26, 0.26), bMat, 0, roofBaseY + b.roofH + 0.04, roofFOffset);
    addLocal(snowB, new THREE.BoxGeometry(roofSpanX + 0.16, 0.22, 0.36), bMat, 0, roofBaseY + b.roofH + 0.26, roofFOffset);

    // Triangular gable end infill walls on left & right ends
    const gableShape = new THREE.Shape();
    gableShape.moveTo(-curDepth * 0.5, 0);
    gableShape.lineTo(curDepth * 0.5, 0);
    gableShape.lineTo(0, b.roofH);
    gableShape.closePath();
    const gableGeoL = new THREE.ExtrudeGeometry(gableShape, { depth: 0.22, bevelEnabled: false });
    gableGeoL.rotateY(Math.PI * 0.5);
    addLocal(wallB, gableGeoL, bMat, -curWidth * 0.5, roofBaseY, roofFOffset);

    const gableGeoR = new THREE.ExtrudeGeometry(gableShape, { depth: 0.22, bevelEnabled: false });
    gableGeoR.rotateY(Math.PI * 0.5);
    addLocal(wallB, gableGeoR, bMat, curWidth * 0.5 - 0.22, roofBaseY, roofFOffset);

    // Exposed overhanging rafter tails along front eave
    const rafterCount = Math.max(6, Math.floor(roofSpanX / 1.4));
    for (let ri = 0; ri < rafterCount; ri++) {
      const rx = -roofSpanX * 0.46 + (ri / (rafterCount - 1)) * roofSpanX * 0.92;
      addLocal(
        timberB,
        new THREE.BoxGeometry(0.14, 0.18, 0.65),
        bMat,
        rx,
        roofBaseY - 0.06,
        roofFOffset + halfSpanZ - 0.18,
        slopeAngle * 0.5,
        0,
        0,
      );
    }

    // Pitched roof dormer with glowing attic window
    if (b.hasDormer) {
      const dormerZ = roofFOffset + halfSpanZ * 0.48;
      const dormerY = roofBaseY + b.roofH * 0.46;
      addLocal(wallB, new THREE.BoxGeometry(1.75, 1.55, 1.8), bMat, 0, dormerY, dormerZ);
      addLocal(windowB, new THREE.BoxGeometry(0.96, 0.98, 0.08), bMat, 0, dormerY + 0.04, dormerZ + 0.91);
      addLocal(timberB, new THREE.BoxGeometry(1.12, 0.1, 0.15), bMat, 0, dormerY + 0.58, dormerZ + 0.94);
      addLocal(timberB, new THREE.BoxGeometry(1.18, 0.12, 0.2), bMat, 0, dormerY - 0.49, dormerZ + 0.96);
      addLocal(roofB, new THREE.BoxGeometry(1.38, 0.14, 2.2), bMat, -0.52, dormerY + 0.96, dormerZ + 0.12, 0, 0, 0.62);
      addLocal(roofB, new THREE.BoxGeometry(1.38, 0.14, 2.2), bMat, 0.52, dormerY + 0.96, dormerZ + 0.12, 0, 0, -0.62);
      addLocal(snowB, new THREE.BoxGeometry(1.42, 0.18, 2.24), bMat, -0.54, dormerY + 1.09, dormerZ + 0.12, 0, 0, 0.62);
      addLocal(snowB, new THREE.BoxGeometry(1.42, 0.18, 2.24), bMat, 0.54, dormerY + 1.09, dormerZ + 0.12, 0, 0, -0.62);
    }

    // Masonry chimney with snow collar & twin clay pots
    if (b.hasChimney) {
      const chX = (rng() > 0.5 ? 1 : -1) * hw * 0.55;
      const chZ = roofFOffset - hd * 0.2;
      const chY = roofBaseY + b.roofH * 0.88;
      addLocal(plinthB, new THREE.BoxGeometry(0.95, 2.1, 0.95), bMat, chX, chY, chZ);
      addLocal(plinthB, new THREE.BoxGeometry(1.12, 0.18, 1.12), bMat, chX, chY + 1.05, chZ);
      addLocal(snowB, new THREE.BoxGeometry(1.06, 0.16, 1.06), bMat, chX, chY + 1.2, chZ);
      addLocal(ironB, new THREE.CylinderGeometry(0.14, 0.16, 0.42, 8), bMat, chX - 0.2, chY + 1.38, chZ);
      addLocal(ironB, new THREE.CylinderGeometry(0.14, 0.16, 0.42, 8), bMat, chX + 0.2, chY + 1.38, chZ);
    }
  }

  // Outer perimeter facades sit behind |x| > 26.5 || |z| > 26.5 at the shadow frustum edge;
  // disable castShadow to save tens of thousands of shadow-map triangles while preserving receiveShadow.
  const meshes: Array<[THREE.Mesh | null]> = [
    [wallB.buildMesh(shaders.materials.fachwerkWall, 'FachwerkWalls', false, true)],
    [timberB.buildMesh(shaders.materials.spruceTimber, 'FachwerkTimbers', false, true)],
    [roofB.buildMesh(shaders.materials.shingleRoof, 'FachwerkRoofs', false, true)],
    [snowB.buildMesh(shaders.materials.snow, 'FachwerkSnowCaps', false, true)],
    [windowB.buildMesh(shaders.materials.frostedWindow, 'FachwerkWindows', false, false)],
    [plinthB.buildMesh(shaders.materials.gravelBallast, 'FachwerkPlinths', false, true)],
    [ironB.buildMesh(shaders.materials.castIron, 'FachwerkIronwork', false, true)],
  ];
  for (const [m] of meshes) {
    if (m) group.add(m);
  }

  // Tight perimeter boundary colliders keeping player comfortably inside the town square
  colliders.push(
    {
      id: 'UCX_PerimeterNorth',
      kind: 'box',
      min: new THREE.Vector3(-30, -1, -32),
      max: new THREE.Vector3(30, 14, -24.8),
    },
    {
      id: 'UCX_PerimeterSouth',
      kind: 'box',
      min: new THREE.Vector3(-30, -1, 24.8),
      max: new THREE.Vector3(30, 14, 32),
    },
    {
      id: 'UCX_PerimeterWest',
      kind: 'box',
      min: new THREE.Vector3(-32, -1, -30),
      max: new THREE.Vector3(-25.4, 14, 30),
    },
    {
      id: 'UCX_PerimeterEast',
      kind: 'box',
      min: new THREE.Vector3(25.4, -1, -30),
      max: new THREE.Vector3(32, 14, 30),
    },
  );

  return group;
}

// ---------------------------------------------------------------------------
// 3. 14m Hero Christmas Tree, Octagonal Fence, Switchbox & Bethlehem Star
// ---------------------------------------------------------------------------

function createBethlehemStarGeometry(): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  const points = 8;
  for (let i = 0; i < points * 2; i++) {
    const angle = (i / (points * 2)) * Math.PI * 2 + Math.PI * 0.5;
    const isOuter = i % 2 === 0;
    const isCardinal = i % 4 === 0;
    const r = isOuter ? (isCardinal ? 0.78 : 0.54) : 0.21;
    const x = Math.cos(angle) * r;
    const y = Math.sin(angle) * r;
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  }
  shape.closePath();

  const extrudeOpts = {
    depth: 0.14,
    bevelEnabled: true,
    bevelThickness: 0.06,
    bevelSize: 0.04,
    bevelSegments: 2,
  };

  // Cross two perpendicular beveled stars + central orb so it reads 3D from all 360 degrees
  const bucket = new GeometryBucket();
  const starA = new THREE.ExtrudeGeometry(shape, extrudeOpts);
  starA.translate(0, 0, -0.07);
  bucket.add(starA, undefined, true);

  const starB = new THREE.ExtrudeGeometry(shape, extrudeOpts);
  starB.translate(0, 0, -0.07);
  bucket.add(starB, composeTransform(0, 0, 0, 0, Math.PI * 0.5, 0), true);

  bucket.addSphere(0.24, 10, 8, 0, 0, 0);

  return bucket.buildGeometry() ?? new THREE.OctahedronGeometry(0.6, 0);
}

function buildHeroChristmasTree(
  shaders: TSLShaderBundle,
  iceMat: THREE.MeshStandardNodeMaterial,
  colliders: StaticCollider[],
  interactables: InteractableTarget[],
): { group: THREE.Group; treeStarLight: THREE.PointLight } {
  const group = new THREE.Group();
  group.name = 'HeroChristmasTree';
  const rng = createRng(189803);
  const groundY = sampleTerrainBase(0, 0).height;

  const timberB = new GeometryBucket();
  const snowB = new GeometryBucket();
  const barkB = new GeometryBucket();
  const needleB = new GeometryBucket();
  const brassB = new GeometryBucket();
  const woodOrnB = new GeometryBucket();
  const ribbonRedB = new GeometryBucket();
  const ribbonGoldB = new GeometryBucket();
  const iceB = new GeometryBucket();

  // 1) Octagonal Timber Planter Fence (radius = 3.4m) with snow cap, organic base snowbanks & interior mound
  const fenceR = 3.4;
  const fenceH = 0.94;
  const sides = 8;
  for (let i = 0; i < sides; i++) {
    const a0 = (i / sides) * Math.PI * 2 + Math.PI / 8;
    const a1 = ((i + 1) / sides) * Math.PI * 2 + Math.PI / 8;
    const x0 = Math.cos(a0) * fenceR;
    const z0 = Math.sin(a0) * fenceR;
    const x1 = Math.cos(a1) * fenceR;
    const z1 = Math.sin(a1) * fenceR;

    // Chamfered corner post with finial cap
    timberB.addBox(0.22, fenceH + 0.18, 0.22, x0, groundY + (fenceH + 0.18) * 0.5 - 0.06, z0, 0, -a0, 0);
    timberB.addCone(0.15, 0.14, 4, x0, groundY + fenceH + 0.19, z0, 0, -a0 + Math.PI * 0.25, 0);
    snowB.addSphere(0.13, 6, 5, x0, groundY + fenceH + 0.24, z0, 1.0, 0.5, 1.0);

    // Segment center & orientation
    const mx = (x0 + x1) * 0.5;
    const mz = (z0 + z1) * 0.5;
    const segLen = Math.hypot(x1 - x0, z1 - z0);
    const segAngle = Math.atan2(x1 - x0, z1 - z0);

    // Lower curb plank, middle rail, top cap rail
    timberB.addBox(0.16, 0.24, segLen, mx, groundY + 0.12, mz, 0, segAngle, 0);
    timberB.addBox(0.12, 0.1, segLen, mx, groundY + 0.52, mz, 0, segAngle, 0);
    timberB.addBox(0.22, 0.11, segLen + 0.06, mx, groundY + fenceH, mz, 0, segAngle, 0);

    // Vertical slats along fence panel
    const slatCount = 7;
    for (let si = 1; si <= slatCount; si++) {
      const f = si / (slatCount + 1);
      const sx = x0 + (x1 - x0) * f;
      const sz = z0 + (z1 - z0) * f;
      timberB.addBox(0.06, fenceH - 0.14, 0.11, sx, groundY + fenceH * 0.5, sz, 0, segAngle, 0);
    }

    // Thick snow cap strip along top railing
    snowB.addBox(0.24, 0.13, segLen, mx, groundY + fenceH + 0.11, mz, 0, segAngle, 0);

    // Sculpted organic snowdrift bank hugging exterior base of octagonal planter (r ≈ 3.48m)
    const bankScale = 3.5 / fenceR;
    const bx0 = x0 * bankScale;
    const bz0 = z0 * bankScale;
    const bx1 = x1 * bankScale;
    const bz1 = z1 * bankScale;
    const by0 = sampleTerrainBase(bx0, bz0).height;
    const by1 = sampleTerrainBase(bx1, bz1).height;
    if (i === 1) {
      // South face behind Interact_Tree_Switchbox (0, 0, 3.6): part gently around switchbox
      const lx1 = bx0 + (bx1 - bx0) * 0.34;
      const lz1 = bz0 + (bz1 - bz0) * 0.34;
      const rx0 = bx0 + (bx1 - bx0) * 0.66;
      const rz0 = bz0 + (bz1 - bz0) * 0.66;
      addOrganicSnowbankLine(snowB, bx0, by0, bz0, lx1, by0, lz1, 2, 0.38, 0.28, rng);
      addOrganicSnowbankLine(snowB, rx0, by1, rz0, bx1, by1, bz1, 2, 0.38, 0.28, rng);
    } else {
      addOrganicSnowbankLine(snowB, bx0, by0, bz0, bx1, by1, bz1, 3, 0.44, 0.32, rng);
    }
  }

  // Sculpted snow mound filling the inside of the planter
  snowB.addCylinder(2.6, 3.32, 0.72, 16, 0, groundY + 0.34, 0);
  snowB.addSphere(2.4, 14, 8, 0, groundY + 0.56, 0, 1.0, 0.26, 1.0);

  // 2) Grooved Bark Trunk (base radius 0.52m tapering up to y = 13.8m)
  barkB.addCylinder(0.08, 0.52, 13.7, 14, 0, groundY + 6.85, 0);
  // Fluted root buttresses & bark ridges at base
  for (let r = 0; r < 8; r++) {
    const a = (r / 8) * Math.PI * 2;
    barkB.addBox(
      0.16,
      2.6,
      0.24,
      Math.cos(a) * 0.44,
      groundY + 1.25,
      Math.sin(a) * 0.44,
      0,
      -a + Math.PI * 0.5,
      0.14,
    );
  }

  // 3) 17 Whorled Tiers of Drooping Evergreen Boughs with Snow Pillows
  const baubleColors = [0xb8162a, 0xe5b242, 0xdce4ec, 0x244f88, 0x1b6b45];
  const baubleBuckets = baubleColors.map(() => new GeometryBucket());

  const tierCount = 17;
  for (let t = 0; t < tierCount; t++) {
    const f = t / (tierCount - 1);
    const tierY = groundY + 1.55 + f * 11.95;
    const tierRadius = 3.55 * Math.pow(1 - f, 0.88) + 0.28;
    const boughCount = Math.max(5, Math.round(14 - f * 8));
    const phaseShift = t * 0.73;

    // Inner dense needle core disc per tier so no hollow gaps appear through the tree
    const coreR = tierRadius * 0.58;
    needleB.addCone(coreR, 0.88 - f * 0.3, 9, 0, tierY + 0.25, 0, 0, phaseShift, 0);

    for (let b = 0; b < boughCount; b++) {
      const angle = phaseShift + (b / boughCount) * Math.PI * 2 + (rng() - 0.5) * 0.16;
      const boughLen = tierRadius * (0.92 + rng() * 0.16);
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);

      // Drooping main evergreen bough frond (tilted outward & slightly down)
      const midDist = boughLen * 0.52;
      const droopAngle = 0.24 + (1 - f) * 0.16;
      const boughW = 0.48 * (1 - f * 0.58) + 0.14;
      const boughH = 0.26 * (1 - f * 0.52) + 0.1;

      const frondGeo = new THREE.ConeGeometry(boughW, boughLen, 6);
      frondGeo.scale(1.25, 1.0, 0.62);
      // Cone points +Y by default; rotate so tip points radially outward + slightly downward
      const boughM = composeTransform(
        cosA * midDist,
        tierY - midDist * Math.tan(droopAngle) * 0.45,
        sinA * midDist,
        Math.PI * 0.5 + droopAngle,
        Math.atan2(cosA, sinA),
        0,
      );
      needleB.add(frondGeo, boughM, true);

      // Secondary side-subfronds for lush feathered spruce silhouette
      if (f < 0.82) {
        for (const side of [-1, 1]) {
          const subAngle = angle + side * 0.26;
          const subLen = boughLen * 0.55;
          const subDist = boughLen * 0.56;
          const subGeo = new THREE.ConeGeometry(boughW * 0.72, subLen, 5);
          subGeo.scale(1.15, 1.0, 0.55);
          const subM = composeTransform(
            Math.cos(subAngle) * subDist,
            tierY - subDist * Math.tan(droopAngle) * 0.42 + 0.04,
            Math.sin(subAngle) * subDist,
            Math.PI * 0.5 + droopAngle * 0.75,
            Math.atan2(Math.cos(subAngle), Math.sin(subAngle)),
            0,
          );
          needleB.add(subGeo, subM, true);
        }
      }

      // Sparkling snow pillow resting on upper bough surface
      const snowDist = boughLen * 0.68;
      const snowY = tierY - snowDist * Math.tan(droopAngle) * 0.42 + boughH * 0.62;
      snowB.addSphere(
        boughW * 0.64,
        6,
        5,
        cosA * snowDist,
        snowY,
        sinA * snowDist,
        1.05,
        0.34,
        1.05,
      );

      // 4) Glossy Metallic Glass Baubles & Wooden Star Ornaments (130+ total!)
      if (b % 1 === 0 && t < tierCount - 1) {
        const hangDist = boughLen * (0.78 + rng() * 0.16);
        const hangY = tierY - hangDist * Math.tan(droopAngle) * 0.46 - 0.14;
        const bx = cosA * hangDist;
        const bz = sinA * hangDist;
        const ornR = 0.11 + rng() * 0.055;

        if (rng() < 0.15) {
          // Carved wooden star / nutcracker-like finial ornament
          woodOrnB.addCone(ornR * 0.72, ornR * 2.2, 5, bx, hangY, bz, 0, angle, 0);
          brassB.addCylinder(0.02, 0.025, 0.08, 6, bx, hangY + ornR * 1.1, bz);
        } else {
          // Glossy glass bauble in 5 festive colors
          const colorIdx = Math.floor(rng() * baubleBuckets.length);
          baubleBuckets[colorIdx].addSphere(ornR, 9, 7, bx, hangY, bz);
          brassB.addCylinder(0.024, 0.032, 0.05, 6, bx, hangY + ornR + 0.015, bz);
        }

        // Subtle hanging crystal icicle accents along outer drooping bough tips
        if (t >= 1 && t <= tierCount - 3 && (b + t) % 3 === 0) {
          const iceAngle = angle + 0.17;
          const iceDist = boughLen * (0.88 + rng() * 0.12);
          const iceLen = 0.2 + rng() * 0.16;
          const iceR = 0.017 + rng() * 0.011;
          const ix = Math.cos(iceAngle) * iceDist;
          const iz = Math.sin(iceAngle) * iceDist;
          const iy = tierY - iceDist * Math.tan(droopAngle) * 0.44 - 0.04;
          iceB.addCone(iceR, iceLen, 5, ix, iy - iceLen * 0.5, iz, Math.PI, iceAngle, 0);
          brassB.addCylinder(0.014, 0.018, 0.032, 5, ix, iy + 0.01, iz);
        }
      }
    }
  }

  // Festive spiraling golden satin ribbon swags + crimson velvet garland with brass rosette clasps
  const ribbonSteps = 96;
  const p0 = new THREE.Vector3();
  const p1 = new THREE.Vector3();
  const segMid = new THREE.Vector3();
  const dirVec = new THREE.Vector3();
  const radialOut = new THREE.Vector3();
  const widthAxis = new THREE.Vector3();
  const trueOut = new THREE.Vector3();

  for (let strand = 0; strand < 2; strand++) {
    const phaseOffset = strand * Math.PI;
    const isGoldSwag = strand === 0;
    const turns = isGoldSwag ? 5.4 : 4.4;
    const ribbonW = isGoldSwag ? 0.135 : 0.095;
    const ribbonThick = isGoldSwag ? 0.026 : 0.022;

    for (let i = 0; i < ribbonSteps; i++) {
      const f0 = i / ribbonSteps;
      const f1 = (i + 1) / ribbonSteps;
      const sag0 = Math.abs(Math.sin(f0 * turns * 6.0 * Math.PI)) * 0.22 * (1 - f0 * 0.55);
      const sag1 = Math.abs(Math.sin(f1 * turns * 6.0 * Math.PI)) * 0.22 * (1 - f1 * 0.55);
      const y0 = groundY + 1.85 + f0 * 11.15 - sag0;
      const y1 = groundY + 1.85 + f1 * 11.15 - sag1;
      const r0 = (isGoldSwag ? 3.52 : 3.38) * Math.pow(1 - f0, 0.88) + 0.26;
      const r1 = (isGoldSwag ? 3.52 : 3.38) * Math.pow(1 - f1, 0.88) + 0.26;
      const a0 = phaseOffset + f0 * Math.PI * 2 * turns;
      const a1 = phaseOffset + f1 * Math.PI * 2 * turns;

      p0.set(Math.cos(a0) * r0, y0, Math.sin(a0) * r0);
      p1.set(Math.cos(a1) * r1, y1, Math.sin(a1) * r1);
      segMid.copy(p0).add(p1).multiplyScalar(0.5);
      const segLen = p0.distanceTo(p1);
      if (segLen < 1e-4) continue;
      dirVec.copy(p1).sub(p0).divideScalar(segLen);

      // Orthonormal right-handed basis so the wide satin ribbon face always drapes flat facing outward
      radialOut.set(segMid.x, 0, segMid.z);
      if (radialOut.lengthSq() > 1e-6) {
        radialOut.normalize();
      } else {
        radialOut.set(0, 0, 1);
      }
      widthAxis.crossVectors(dirVec, radialOut);
      if (widthAxis.lengthSq() > 1e-6) {
        widthAxis.normalize();
      } else {
        widthAxis.set(1, 0, 0);
      }
      trueOut.crossVectors(widthAxis, dirVec).normalize();

      const m = new THREE.Matrix4().makeBasis(widthAxis, dirVec, trueOut);
      m.setPosition(segMid);

      const targetBucket = isGoldSwag ? ribbonGoldB : ribbonRedB;
      targetBucket.add(
        new THREE.BoxGeometry(ribbonW, segLen + 0.03, ribbonThick),
        m,
        true,
      );

      // Gleaming brushed-brass swag clasps & crimson accent bows along ribbon crests
      if (isGoldSwag && i % 6 === 0 && f0 < 0.88) {
        const claspScale = 1.0 - f0 * 0.45;
        brassB.addSphere(0.068 * claspScale, 7, 5, p0.x, p0.y + 0.03, p0.z, 1.15, 0.85, 1.15);
        if (i % 12 === 0 && f0 < 0.72) {
          const bowM = composeTransform(p0.x, p0.y + 0.04, p0.z, 0, Math.atan2(p0.x, p0.z), 0);
          addCrimsonVelvetBow(ribbonRedB, 0, 0, 0.05, 0.95 * claspScale, 1, bowM);
        }
      }
    }
  }

  // 5) Wooden Tree Switchbox (`Interact_Tree_Switchbox`) at (0, 0, 3.6)
  const switchGroup = new THREE.Group();
  switchGroup.name = 'Interact_Tree_Switchbox';
  const swGroundY = sampleTerrainBase(0, 3.6).height;
  switchGroup.position.set(0, swGroundY, 3.6);

  const swTimber = new GeometryBucket();
  const swBrass = new GeometryBucket();
  const swSnow = new GeometryBucket();
  // Pedestal timber post & bevelled vintage switch housing
  swTimber.addBox(0.16, 1.12, 0.16, 0, 0.56, 0);
  swTimber.addBox(0.42, 0.52, 0.28, 0, 1.18, 0.04);
  // Sloped mini-roof hood + snow cap + soft ground collar snowbank
  swTimber.addBox(0.52, 0.08, 0.38, 0, 1.48, 0.06, 0.22, 0, 0);
  swSnow.addBox(0.5, 0.08, 0.34, 0, 1.54, 0.06, 0.22, 0, 0);
  swSnow.addSphere(0.24, 7, 5, 0, 0.02, -0.04, 1.25, 0.42, 1.1);
  // Brass face plate, hinges, rotary switch lever & toggle guard
  swBrass.addBox(0.32, 0.38, 0.04, 0, 1.18, 0.19);
  swBrass.addCylinder(0.055, 0.055, 0.06, 10, 0, 1.18, 0.22, Math.PI * 0.5, 0, 0);
  swBrass.addBox(0.04, 0.16, 0.04, 0.04, 1.24, 0.25, 0, 0, -0.45);
  swBrass.addBox(0.05, 0.09, 0.05, -0.22, 1.32, 0.14);
  swBrass.addBox(0.05, 0.09, 0.05, -0.22, 1.04, 0.14);

  const swM1 = swTimber.buildMesh(shaders.materials.spruceTimber, 'SwitchboxWood', false, true);
  const swM2 = swBrass.buildMesh(shaders.materials.brushedBrass, 'SwitchboxBrass', false, true);
  const swM3 = swSnow.buildMesh(shaders.materials.snow, 'SwitchboxSnow', false, true);
  if (swM1) switchGroup.add(swM1);
  if (swM2) switchGroup.add(swM2);
  if (swM3) switchGroup.add(swM3);

  // Glowing brass indicator jewel on switchbox
  const indicatorBulb = new THREE.Mesh(
    new THREE.SphereGeometry(0.038, 8, 8),
    shaders.materials.goldStar,
  );
  indicatorBulb.position.set(0.09, 1.32, 0.22);
  indicatorBulb.castShadow = false;
  indicatorBulb.receiveShadow = false;
  switchGroup.add(indicatorBulb);
  group.add(switchGroup);

  // 6) Radiant 3D Multi-Pointed Brass Bethlehem Topper Star (`TreeStar`) at y = 14.3m
  const starGeo = createBethlehemStarGeometry();
  const treeStar = new THREE.Mesh(starGeo, shaders.materials.goldStar);
  treeStar.name = 'TreeStar';
  treeStar.position.set(0, 14.3, 0);
  treeStar.castShadow = false;
  treeStar.receiveShadow = false;
  group.add(treeStar);

  // Decorative brass spire sleeve connecting trunk tip to star
  brassB.addCylinder(0.04, 0.1, 0.55, 8, 0, 13.75, 0);

  const treeStarLight = new THREE.PointLight(0xffda8a, 34, 34, 1.45);
  treeStarLight.name = 'TreeStarLight';
  treeStarLight.position.set(0, 14.3, 0);
  treeStarLight.castShadow = false;
  group.add(treeStarLight);

  // Finalize static merged meshes for Hero Tree (keep hero trunk/boughs/fence casting shadows; cull snow & small trim)
  const treeParts: Array<THREE.Mesh | null> = [
    timberB.buildMesh(shaders.materials.spruceTimber, 'TreePlanterFence', true, true),
    snowB.buildMesh(shaders.materials.snow, 'TreeSnowCaps', false, true),
    barkB.buildMesh(shaders.materials.firBark, 'TreeTrunk', true, true),
    needleB.buildMesh(shaders.materials.firNeedles, 'TreeEvergreenBoughs', true, true),
    brassB.buildMesh(shaders.materials.brushedBrass, 'TreeBrassFittings', false, true),
    woodOrnB.buildMesh(shaders.materials.woodCarved, 'TreeWoodenOrnaments', false, true),
    ribbonRedB.buildMesh(shaders.materials.fabricRed, 'TreeCrimsonRibbons', false, true),
    ribbonGoldB.buildMesh(shaders.materials.fabricGold, 'TreeGoldRibbons', false, true),
    iceB.buildMesh(iceMat, 'TreeCrystalIcicles', false, true),
  ];

  // Merge all 5 static glass bauble color buckets into 1 vertex-colored TSL NodeMaterial draw call
  const coloredBaubleGeos: THREE.BufferGeometry[] = [];
  const tmpBaubleColor = new THREE.Color();
  for (let i = 0; i < baubleBuckets.length; i++) {
    const g = baubleBuckets[i].buildGeometry();
    if (!g) continue;
    tmpBaubleColor.setHex(baubleColors[i]);
    stampUniformVertexColor(g, tmpBaubleColor, false);
    coloredBaubleGeos.push(g);
  }
  if (coloredBaubleGeos.length > 0) {
    const mergedBaubles = mergeGeometries(coloredBaubleGeos, false);
    for (const g of coloredBaubleGeos) g.dispose();
    if (mergedBaubles) {
      mergedBaubles.computeBoundingBox();
      mergedBaubles.computeBoundingSphere();
      const baubleMesh = new THREE.Mesh(
        mergedBaubles,
        createVertexColorBaubleMaterial(shaders, 0.12),
      );
      baubleMesh.name = 'TreeBaubles';
      baubleMesh.castShadow = false;
      baubleMesh.receiveShadow = false;
      treeParts.push(baubleMesh);
    }
  }
  for (const part of treeParts) {
    if (part) group.add(part);
  }

  // Collider & Interactable
  colliders.push({
    id: 'UCX_TreeFence',
    kind: 'cylinder',
    center: new THREE.Vector3(0, groundY + 0.9, 0),
    radius: 3.55,
    halfHeight: 1.15,
  });

  interactables.push({
    id: 'Interact_Tree_Switchbox',
    kind: 'tree-switchbox',
    label: 'Christmas Tree Light Switchbox',
    prompt: 'Press E to cycle Christmas tree lighting choreography',
    position: new THREE.Vector3(0, swGroundY + 1.15, 3.6),
    radius: 2.8,
    object: switchGroup,
  });

  return { group, treeStarLight };
}

// ---------------------------------------------------------------------------
// 4. Reusable Timber Christmas Market Stall Shell + 6 Themed Stalls
// ---------------------------------------------------------------------------

interface StallBuildContext {
  group: THREE.Group;
  timberB: GeometryBucket;
  roofB: GeometryBucket;
  snowB: GeometryBucket;
  needleB: GeometryBucket;
  brassB: GeometryBucket;
  ironB: GeometryBucket;
  redB: GeometryBucket;
  goldB: GeometryBucket;
  woodB: GeometryBucket;
  windowB: GeometryBucket;
  iceB: GeometryBucket;
  glowB: GeometryBucket;
  width: number;
  depth: number;
  eaveY: number;
  peakY: number;
}

function createTimberStallShell(
  spec: StallAnchorSpec,
  shaders: TSLShaderBundle,
  signTitle: string,
  signSubtitle: string,
  stallLights: THREE.PointLight[],
  openFrontWide = true,
): StallBuildContext {
  const group = new THREE.Group();
  group.name = spec.id;
  const groundY = sampleTerrainBase(spec.x, spec.z).height;
  group.position.set(spec.x, groundY, spec.z);
  group.rotation.y = spec.yaw;

  const timberB = new GeometryBucket();
  const roofB = new GeometryBucket();
  const snowB = new GeometryBucket();
  const needleB = new GeometryBucket();
  const brassB = new GeometryBucket();
  const ironB = new GeometryBucket();
  const redB = new GeometryBucket();
  const goldB = new GeometryBucket();
  const woodB = new GeometryBucket();
  const windowB = new GeometryBucket();
  const iceB = new GeometryBucket();
  const glowB = new GeometryBucket();

  const shellRng = createRng(
    189831 + Math.round((spec.x + 30) * 17) + Math.round((spec.z + 30) * 31),
  );

  const w = spec.width;
  const d = spec.depth;
  const hw = w * 0.5;
  const hd = d * 0.5;
  const eaveY = spec.eaveY;
  const peakY = spec.peakY;
  const counterY = 1.02;

  // Heavy foundation plinth sills
  timberB.addBox(w + 0.14, 0.16, d + 0.14, 0, 0.06, 0);

  // Sculpted organic snowdrift banks hugging stall rear, side, and front-corner plinth bases
  addOrganicSnowbankLine(snowB, -hw - 0.16, 0.0, -hd - 0.18, hw + 0.16, 0.0, -hd - 0.18, 5, 0.48, 0.34, shellRng);
  addOrganicSnowbankLine(snowB, -hw - 0.18, 0.0, -hd - 0.1, -hw - 0.18, 0.0, hd - 0.12, 4, 0.42, 0.3, shellRng);
  addOrganicSnowbankLine(snowB, hw + 0.18, 0.0, -hd - 0.1, hw + 0.18, 0.0, hd - 0.12, 4, 0.42, 0.3, shellRng);
  // Subtle rounded snow pillows tucked around the two front corner posts (leaving counter front clear!)
  for (const sx of [-1, 1]) {
    snowB.addSphere(0.28, 7, 5, sx * (hw + 0.06), 0.04, hd - 0.02, 1.35, 0.62, 1.05);
  }

  // 4 Chamfered timber corner posts + top wall plates + full diagonal Alpine timber knee braces
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      timberB.addBox(0.18, eaveY, 0.18, sx * (hw - 0.08), eaveY * 0.5, sz * (hd - 0.08));
      // Longitudinal YZ-plane knee braces under side top beams & projecting roof eaves
      timberB.addBox(
        0.1,
        0.54,
        0.1,
        sx * (hw - 0.08),
        eaveY - 0.32,
        sz * (hd - 0.28),
        -sz * 0.76,
        0,
        0,
      );
      // Outward roof-overhang bracket corbels supporting deep gable & rear eaves
      timberB.addBox(
        0.11,
        0.52,
        0.11,
        sx * (hw - 0.08),
        eaveY - 0.22,
        sz * (hd + 0.18),
        sz * 0.78,
        0,
        0,
      );
    }
    // Side top beams
    timberB.addBox(0.16, 0.18, d + 0.2, sx * (hw - 0.08), eaveY - 0.09, 0);
    // Front & back XY-plane diagonal corner knee braces under header beams
    timberB.addBox(0.11, 0.58, 0.11, sx * (hw - 0.29), eaveY - 0.35, hd - 0.08, 0, 0, sx * 0.78);
    timberB.addBox(0.11, 0.56, 0.11, sx * (hw - 0.29), eaveY - 0.34, -hd + 0.08, 0, 0, sx * 0.78);
  }
  // Front & back header beams
  timberB.addBox(w + 0.24, 0.2, 0.18, 0, eaveY - 0.1, hd - 0.08);
  timberB.addBox(w + 0.24, 0.2, 0.18, 0, eaveY - 0.1, -hd + 0.08);

  // Plank walls: full back wall, side walls, lower front counter apron
  timberB.addBox(w - 0.1, eaveY - 0.1, 0.12, 0, eaveY * 0.5, -hd + 0.08);
  for (const sx of [-1, 1]) {
    timberB.addBox(0.12, eaveY - 0.1, d - 0.14, sx * (hw - 0.08), eaveY * 0.5, 0);
    // Vertical batten ribs on exterior side walls for tactile shadow depth
    for (let bi = -2; bi <= 2; bi++) {
      timberB.addBox(0.05, eaveY - 0.2, 0.08, sx * (hw - 0.01), eaveY * 0.5, bi * (d * 0.19));
    }
  }
  // Lower front wall under counter with board-and-batten ribs
  timberB.addBox(w - 0.14, counterY, 0.12, 0, counterY * 0.5, hd - 0.08);
  const frontRibs = 7;
  for (let i = 0; i < frontRibs; i++) {
    const rx = -hw + 0.32 + (i / (frontRibs - 1)) * (w - 0.64);
    timberB.addBox(0.06, counterY - 0.08, 0.05, rx, counterY * 0.5, hd + 0.01);
  }

  // Overhanging plank serving counter + corbel supports
  timberB.addBox(w + 0.18, 0.1, 0.62, 0, counterY + 0.04, hd + 0.12);
  for (let ci = -1; ci <= 1; ci++) {
    timberB.addBox(0.1, 0.3, 0.32, ci * (hw * 0.62), counterY - 0.14, hd + 0.16, 0.45, 0, 0);
  }

  // Interior rear display shelving (2 tiers)
  timberB.addBox(w - 0.35, 0.06, 0.46, 0, 1.15, -hd + 0.36);
  timberB.addBox(w - 0.35, 0.06, 0.42, 0, 1.85, -hd + 0.34);
  timberB.addBox(w - 0.26, 0.06, d - 0.26, 0, 0.14, 0); // interior wooden floor deck

  // Hinged open side shutters (flanking the serving opening) & raised top awning shutter
  if (openFrontWide) {
    const shutterH = eaveY - counterY - 0.24;
    const shutterW = 0.62;
    const shutterY = counterY + shutterH * 0.5 + 0.08;
    for (const sx of [-1, 1]) {
      timberB.addBox(
        shutterW,
        shutterH,
        0.07,
        sx * (hw + shutterW * 0.34),
        shutterY,
        hd + 0.16,
        0,
        -sx * 0.42,
        0,
      );
      // Forged iron strap hinges
      ironB.addBox(0.28, 0.06, 0.09, sx * (hw + 0.04), shutterY + shutterH * 0.3, hd + 0.08, 0, -sx * 0.42, 0);
      ironB.addBox(0.28, 0.06, 0.09, sx * (hw + 0.04), shutterY - shutterH * 0.3, hd + 0.08, 0, -sx * 0.42, 0);
    }

    // Propped overhead rain-hood awning shutter on diagonal struts + delicate frost icicles
    timberB.addBox(w - 0.16, 0.06, 0.72, 0, eaveY - 0.16, hd + 0.34, 0.32, 0, 0);
    snowB.addBox(w - 0.24, 0.09, 0.66, 0, eaveY - 0.08, hd + 0.34, 0.32, 0, 0);
    addIcicleClusterLine(
      iceB,
      -(hw - 0.25),
      eaveY - 0.27,
      hd + 0.66,
      hw - 0.25,
      eaveY - 0.27,
      hd + 0.66,
      4,
      0.09,
      0.19,
      shellRng,
    );
    for (const sx of [-1, 1]) {
      timberB.addBox(0.06, 0.72, 0.06, sx * (hw - 0.26), eaveY - 0.48, hd + 0.26, -0.68, 0, 0);
    }
  }

  // Steeply pitched snow-laden shingle gable roof (ridge along Z so dramatic gable faces plaza!)
  const roofOverX = 0.46;
  const roofOverZ = 0.52;
  const halfSpanX = hw + roofOverX;
  const roofRise = peakY - eaveY;
  const slopeLen = Math.hypot(halfSpanX, roofRise);
  const slopeAngle = Math.atan2(roofRise, halfSpanX);
  const roofDepth = d + roofOverZ * 2;

  for (const sx of [-1, 1]) {
    roofB.addBox(
      slopeLen,
      0.14,
      roofDepth,
      sx * (halfSpanX * 0.5),
      eaveY + roofRise * 0.5,
      0,
      0,
      0,
      -sx * slopeAngle,
    );
    // Thick snow drift blanket over roof shingles
    snowB.addBox(
      slopeLen + 0.12,
      0.22,
      roofDepth + 0.14,
      sx * (halfSpanX * 0.5 + 0.04),
      eaveY + roofRise * 0.5 + 0.15,
      0,
      0,
      0,
      -sx * slopeAngle,
    );
    // Carved scalloped Alpine chalet bargeboards along front & rear gable eaves
    timberB.addBox(
      slopeLen + 0.1,
      0.18,
      0.08,
      sx * (halfSpanX * 0.5),
      eaveY + roofRise * 0.5 - 0.06,
      hd + roofOverZ - 0.04,
      0,
      0,
      -sx * slopeAngle,
    );
    // Scalloped fascia pendant medallions marching down each front bargeboard
    const scallopCount = 8;
    for (let si = 0; si < scallopCount; si++) {
      const f = (si + 0.5) / scallopCount;
      const scX = sx * (f * halfSpanX);
      const scY = peakY - f * roofRise - 0.17;
      timberB.addCylinder(
        0.062,
        0.062,
        0.055,
        7,
        scX,
        scY,
        hd + roofOverZ - 0.04,
        Math.PI * 0.5,
        0,
        0,
      );
    }
    // Crystalline hanging icicle clusters along front pitched gable snow eaves
    addIcicleClusterLine(
      iceB,
      sx * 0.24,
      peakY - 0.04,
      hd + roofOverZ + 0.02,
      sx * (halfSpanX + 0.04),
      eaveY + 0.04,
      hd + roofOverZ + 0.02,
      4,
      0.14,
      0.34,
      shellRng,
    );
    // Crystalline hanging icicle clusters along left & right side roof snow eaves
    addIcicleClusterLine(
      iceB,
      sx * (halfSpanX + 0.05),
      eaveY + 0.02,
      -hd - roofOverZ + 0.12,
      sx * (halfSpanX + 0.05),
      eaveY + 0.02,
      hd + roofOverZ - 0.12,
      5,
      0.15,
      0.38,
      shellRng,
    );
  }
  // Ridge beam, turned front gable spire finial & snow ridge cap
  timberB.addBox(0.18, 0.2, roofDepth + 0.16, 0, peakY + 0.02, 0);
  timberB.addCylinder(0.032, 0.055, 0.36, 7, 0, peakY + 0.18, hd + roofOverZ - 0.02);
  timberB.addSphere(0.068, 7, 5, 0, peakY + 0.38, hd + roofOverZ - 0.02);
  snowB.addBox(0.32, 0.2, roofDepth + 0.18, 0, peakY + 0.22, 0);

  // Decorative gable king-post & angled half-timbering struts inside front gable overhang
  timberB.addBox(0.12, roofRise * 0.72, 0.09, 0, eaveY + roofRise * 0.54, hd + 0.04);
  for (const sx of [-1, 1]) {
    timberB.addBox(
      0.09,
      roofRise * 0.56,
      0.08,
      sx * (hw * 0.24),
      eaveY + roofRise * 0.58,
      hd + 0.03,
      0,
      0,
      -sx * 0.62,
    );
  }

  // Front & back gable triangular timber walls
  const gableShape = new THREE.Shape();
  gableShape.moveTo(-hw, 0);
  gableShape.lineTo(hw, 0);
  gableShape.lineTo(0, roofRise);
  gableShape.closePath();
  const gableFront = new THREE.ExtrudeGeometry(gableShape, { depth: 0.12, bevelEnabled: false });
  timberB.add(gableFront, composeTransform(0, eaveY, hd - 0.14), true);
  const gableBack = new THREE.ExtrudeGeometry(gableShape, { depth: 0.12, bevelEnabled: false });
  timberB.add(gableBack, composeTransform(0, eaveY, -hd + 0.02), true);

  // Festive evergreen pine wreaths with crimson velvet bows crowning front & rear gables!
  // Positioned forward at gable bargeboard apex (z = hd + roofOverZ - 0.02) strictly above eye-level sightlines to signboard
  addFestiveWreath(
    needleB,
    redB,
    goldB,
    0,
    peakY - 0.22,
    hd + roofOverZ - 0.02,
    0.22,
    1,
  );
  addFestiveWreath(
    needleB,
    redB,
    goldB,
    0,
    peakY - 0.34,
    -hd - roofOverZ + 0.04,
    0.23,
    -1,
  );

  // Painted vintage wooden signboard mounted on front gable
  const signW = Math.min(w * 0.78, 3.1);
  const signH = 0.74;
  const signY = eaveY + 0.44;
  const signZ = hd + 0.12;
  // Signboard frame + brass brackets
  timberB.addBox(signW + 0.16, signH + 0.16, 0.09, 0, signY, signZ - 0.03);
  snowB.addBox(signW + 0.16, 0.08, 0.14, 0, signY + signH * 0.5 + 0.1, signZ);
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      brassB.addBox(0.1, 0.1, 0.12, sx * (signW * 0.5 + 0.04), signY + sy * (signH * 0.5 + 0.04), signZ);
    }
  }
  const signMat = shaders.createSignMaterial(signTitle, signSubtitle);
  const signMesh = new THREE.Mesh(new THREE.PlaneGeometry(signW, signH), signMat);
  signMesh.name = `${spec.id}_Signboard`;
  signMesh.position.set(0, signY, signZ + 0.026);
  signMesh.castShadow = false;
  signMesh.receiveShadow = true;
  group.add(signMesh);

  // Lush evergreen pine garland trim draped across front fascia & gable with sculpted crimson velvet bows
  const garlandPts = 9;
  for (let gi = 0; gi < garlandPts; gi++) {
    const f = gi / (garlandPts - 1);
    const gx = -hw + f * w;
    const sag = Math.sin(f * Math.PI) * 0.22;
    needleB.addSphere(0.16, 6, 5, gx, eaveY - 0.05 - sag, hd + 0.14, 1.35, 0.85, 0.9);
    if (gi === 1 || gi === 4 || gi === 7) {
      addCrimsonVelvetBow(redB, gx, eaveY - 0.06 - sag, hd + 0.25, 0.92, 1);
    }
  }

  // Hanging interior brass tungsten lamp fixture + warm interior PointLight
  brassB.addCylinder(0.02, 0.02, 0.42, 6, 0, eaveY - 0.28, 0.15);
  brassB.addCone(0.24, 0.16, 10, 0, eaveY - 0.5, 0.15);
  glowB.addSphere(0.085, 8, 8, 0, eaveY - 0.58, 0.15);

  const stallLight = new THREE.PointLight(0xffb45c, 16, 13.5, 1.65);
  stallLight.name = `${spec.id}_Light`;
  stallLight.position.set(0, eaveY - 0.65, 0.25);
  stallLight.castShadow = false;
  group.add(stallLight);
  stallLights.push(stallLight);

  return {
    group,
    timberB,
    roofB,
    snowB,
    needleB,
    brassB,
    ironB,
    redB,
    goldB,
    woodB,
    windowB,
    iceB,
    glowB,
    width: w,
    depth: d,
    eaveY,
    peakY,
  };
}

function finalizeStallBuckets(
  ctx: StallBuildContext,
  shaders: TSLShaderBundle,
  iceMat: THREE.MeshStandardNodeMaterial,
): void {
  const prefix = ctx.group.name;
  // Hero shadows on stall timber shells, roofs, and heavy iron structures (Stall 4 brazier, Station iron);
  // small props, snow caps, icicles, garlands, brass, fabrics, and glass skip shadow maps.
  const castIronShadow =
    prefix === 'Stall_4_Bakery' || prefix === 'Stall_6_Winterbahn';
  const entries: Array<[GeometryBucket, THREE.Material, string, boolean, boolean]> = [
    [ctx.timberB, shaders.materials.spruceTimber, `${prefix}_Timber`, true, true],
    [ctx.roofB, shaders.materials.shingleRoof, `${prefix}_Roof`, true, true],
    [ctx.snowB, shaders.materials.snow, `${prefix}_Snow`, false, true],
    [ctx.needleB, shaders.materials.firNeedles, `${prefix}_Garland`, false, true],
    [ctx.brassB, shaders.materials.brushedBrass, `${prefix}_Brass`, false, true],
    [ctx.ironB, shaders.materials.castIron, `${prefix}_Iron`, castIronShadow, true],
    [ctx.redB, shaders.materials.fabricRed, `${prefix}_RedFabric`, false, true],
    [ctx.goldB, shaders.materials.fabricGold, `${prefix}_GoldFabric`, false, true],
    [ctx.woodB, shaders.materials.woodCarved, `${prefix}_CarvedWood`, false, true],
    [ctx.windowB, shaders.materials.frostedWindow, `${prefix}_Glass`, false, false],
    [ctx.iceB, iceMat, `${prefix}_Icicles`, false, true],
    [ctx.glowB, shaders.materials.goldStar, `${prefix}_WarmGlow`, false, false],
  ];
  for (const [bucket, mat, name, cast, recv] of entries) {
    const m = bucket.buildMesh(mat, name, cast, recv);
    if (m) ctx.group.add(m);
  }
}

function addRotatedStallColliders(
  spec: StallAnchorSpec,
  colliders: StaticCollider[],
): void {
  // 3 overlapping cylinders along local X fit a rotated rectangular stall snugly with zero corner snag!
  const groundY = sampleTerrainBase(spec.x, spec.z).height;
  const radius = spec.depth * 0.5 + 0.16;
  const offsets = [-spec.width * 0.3, 0, spec.width * 0.3];
  offsets.forEach((lx, i) => {
    const worldCenter = localToWorldPoint(spec.x, spec.z, spec.yaw, lx, groundY + 1.5, 0);
    colliders.push({
      id: `UCX_${spec.id}_${i + 1}`,
      kind: 'cylinder',
      center: worldCenter,
      radius,
      halfHeight: 1.6,
    });
  });
}

function buildAllSixStalls(
  shaders: TSLShaderBundle,
  iceMat: THREE.MeshStandardNodeMaterial,
  colliders: StaticCollider[],
  interactables: InteractableTarget[],
  stallLights: THREE.PointLight[],
  lanternLights: THREE.PointLight[],
  firePitPositions: THREE.Vector3[],
  cocoaSteamPositions: THREE.Vector3[],
  ornamentMeshes: THREE.Mesh[],
): { group: THREE.Group; toyCarouselPivot: THREE.Object3D } {
  const root = new THREE.Group();
  root.name = 'MarketStalls';
  const rng = createRng(189804);

  // =========================================================================
  // STALL 1 — Glühwein & Hot Cocoa Tavern (-11.5, 0, -5.5)
  // =========================================================================
  {
    const spec = CANONICAL_STALLS[0];
    const ctx = createTimberStallShell(
      spec,
      shaders,
      'GLÜHWEIN & KAKAO',
      'Heißer Gewürzwein · Seit 1898',
      stallLights,
    );
    const counterY = 1.09;
    const hd = spec.depth * 0.5;

    // 2 Steaming hammered copper/brass cauldrons over iron warming rings
    for (const cx of [-0.72, 0.72]) {
      ctx.ironB.addCylinder(0.42, 0.45, 0.18, 12, cx, counterY + 0.08, 0.42);
      ctx.brassB.addSphere(0.38, 12, 9, cx, counterY + 0.34, 0.42, 1.0, 0.85, 1.0);
      ctx.brassB.addTorus(0.32, 0.04, 7, 14, cx, counterY + 0.56, 0.42, Math.PI * 0.5, 0, 0);
      // Dark mulled wine surface inside cauldron & brass ladle handle
      ctx.redB.addCylinder(0.3, 0.3, 0.03, 12, cx, counterY + 0.54, 0.42);
      ctx.brassB.addCylinder(0.016, 0.016, 0.52, 6, cx + 0.16, counterY + 0.68, 0.52, 0.42, 0, -0.35);

      // Steam emitter socket above each cauldron
      const steamSocket = new THREE.Object3D();
      steamSocket.name = cx < 0 ? 'Socket_Steam_Cocoa' : 'Socket_Steam_Cocoa_2';
      steamSocket.position.set(cx, counterY + 0.62, 0.42);
      ctx.group.add(steamSocket);
    }

    // Stacked ceramic Glühwein mugs on counter & shelves
    const mugOffsets: [number, number, number][] = [
      [-1.55, counterY + 0.07, hd + 0.12],
      [-1.38, counterY + 0.07, hd + 0.16],
      [-1.46, counterY + 0.21, hd + 0.14],
      [1.42, counterY + 0.07, hd + 0.12],
      [1.58, counterY + 0.07, hd + 0.14],
      [0.0, counterY + 0.07, hd + 0.2],
      [-1.1, 1.25, -hd + 0.36],
      [-0.88, 1.25, -hd + 0.36],
      [-0.66, 1.25, -hd + 0.36],
      [0.66, 1.25, -hd + 0.36],
      [0.88, 1.25, -hd + 0.36],
      [1.1, 1.25, -hd + 0.36],
    ];
    mugOffsets.forEach(([mx, my, mz], idx) => {
      const mugBucket = idx % 2 === 0 ? ctx.redB : ctx.goldB;
      mugBucket.addCylinder(0.06, 0.055, 0.13, 8, mx, my, mz);
      mugBucket.addTorus(0.035, 0.012, 5, 8, mx + 0.06, my, mz);
    });

    // Wooden bowls of cinnamon sticks & oranges
    ctx.woodB.addCylinder(0.22, 0.14, 0.1, 10, -0.04, counterY + 0.05, hd - 0.06);
    for (let oi = 0; oi < 5; oi++) {
      const oa = (oi / 5) * Math.PI * 2;
      ctx.goldB.addSphere(0.055, 7, 6, -0.04 + Math.cos(oa) * 0.09, counterY + 0.12, hd - 0.06 + Math.sin(oa) * 0.09);
    }
    ctx.woodB.addCylinder(0.18, 0.12, 0.09, 10, -1.05, counterY + 0.05, hd + 0.02);
    for (let ci = 0; ci < 6; ci++) {
      ctx.woodB.addCylinder(0.014, 0.014, 0.18, 5, -1.05 + (ci - 2.5) * 0.024, counterY + 0.12, hd + 0.02, 0.25, ci * 0.5, 0.5);
    }

    // Freestanding A-frame chalkboard menu beside stall
    const menuX = 2.65;
    const menuZ = 1.25;
    ctx.timberB.addBox(0.84, 1.18, 0.08, menuX, 0.62, menuZ, -0.18, -0.35, 0);
    ctx.timberB.addBox(0.84, 1.18, 0.08, menuX - 0.12, 0.62, menuZ - 0.38, 0.18, -0.35, 0);
    const chalkBoard = new THREE.Mesh(
      new THREE.PlaneGeometry(0.7, 0.96),
      shaders.materials.chalkboard,
    );
    chalkBoard.name = 'Stall1_ChalkboardMenu';
    chalkBoard.position.set(menuX + 0.03, 0.66, menuZ + 0.06);
    chalkBoard.rotation.set(-0.18, -0.35, 0, 'YXZ');
    chalkBoard.castShadow = false;
    chalkBoard.receiveShadow = true;
    ctx.group.add(chalkBoard);

    // 3 Hooped oak barrels outside as standing pub tables with glowing brass tabletop storm lanterns
    const barrelLocals: [number, number][] = [
      [-2.85, 1.45],
      [-2.35, 2.75],
      [2.85, 2.45],
    ];
    barrelLocals.forEach(([bx, bz], bi) => {
      ctx.timberB.addCylinder(0.33, 0.33, 0.94, 12, bx, 0.47, bz);
      ctx.timberB.addCylinder(0.38, 0.38, 0.46, 12, bx, 0.47, bz);
      ctx.ironB.addTorus(0.355, 0.018, 5, 14, bx, 0.2, bz, Math.PI * 0.5, 0, 0);
      ctx.ironB.addTorus(0.385, 0.018, 5, 14, bx, 0.47, bz, Math.PI * 0.5, 0, 0);
      ctx.ironB.addTorus(0.355, 0.018, 5, 14, bx, 0.78, bz, Math.PI * 0.5, 0, 0);
      // Soft snow collar hugging oak barrel base + dusting on lid rim
      ctx.snowB.addSphere(0.38, 7, 5, bx, 0.03, bz, 1.16, 0.26, 1.16);
      ctx.redB.addCylinder(0.055, 0.05, 0.12, 8, bx + 0.14, 1.0, bz + 0.05);
      ctx.snowB.addSphere(0.11, 6, 5, bx - 0.15, 0.96, bz + 0.13, 1.15, 0.3, 1.0);

      // Ornate glowing brass tabletop storm lantern resting atop each pub barrel
      const lx = bx - 0.05;
      const lz = bz - 0.07;
      const topY = 0.94;
      // Flared brass oil reservoir base & foot rim
      ctx.brassB.addCylinder(0.078, 0.102, 0.068, 10, lx, topY + 0.034, lz);
      ctx.brassB.addTorus(0.088, 0.012, 5, 10, lx, topY + 0.072, lz, Math.PI * 0.5, 0, 0);
      // Warm frosted glass hurricane chimney + incandescent golden flame core
      ctx.windowB.addCylinder(0.058, 0.066, 0.17, 10, lx, topY + 0.16, lz);
      ctx.glowB.addSphere(0.036, 7, 6, lx, topY + 0.15, lz, 0.85, 1.35, 0.85);
      // 4 slender brass guard struts + domed ventilator crown + carrying bail ring
      for (let gi = 0; gi < 4; gi++) {
        const ga = (gi / 4) * Math.PI * 2 + Math.PI * 0.25;
        ctx.brassB.addCylinder(
          0.008,
          0.008,
          0.185,
          4,
          lx + Math.cos(ga) * 0.074,
          topY + 0.165,
          lz + Math.sin(ga) * 0.074,
        );
      }
      ctx.brassB.addCone(0.095, 0.062, 10, lx, topY + 0.275, lz);
      ctx.brassB.addCylinder(0.034, 0.044, 0.045, 8, lx, topY + 0.315, lz);
      ctx.brassB.addTorus(0.045, 0.008, 4, 10, lx, topY + 0.355, lz);

      const worldPos = localToWorldPoint(spec.x, spec.z, spec.yaw, bx, sampleTerrainBase(spec.x, spec.z).height + 0.5, bz);
      colliders.push({
        id: `UCX_Stall1_Barrel_${bi + 1}`,
        kind: 'cylinder',
        center: worldPos,
        radius: 0.44,
        halfHeight: 0.6,
      });
    });

    // Subtle warm tabletop lantern pool light illuminating Stall 1's outdoor barrel cluster
    const barrelLanternLight = new THREE.PointLight(0xffbe62, 7.5, 8.5, 1.7);
    barrelLanternLight.name = 'Stall1_BarrelLanternLight';
    barrelLanternLight.position.set(-2.55, 1.38, 2.1);
    barrelLanternLight.castShadow = false;
    ctx.group.add(barrelLanternLight);
    lanternLights.push(barrelLanternLight);

    finalizeStallBuckets(ctx, shaders, iceMat);
    root.add(ctx.group);
    addRotatedStallColliders(spec, colliders);

    ctx.group.updateMatrixWorld(true);
    for (const child of ctx.group.children) {
      if (child.name.startsWith('Socket_Steam_Cocoa')) {
        const wp = new THREE.Vector3();
        child.getWorldPosition(wp);
        cocoaSteamPositions.push(wp);
      }
    }

    const interactNode = new THREE.Object3D();
    interactNode.name = spec.interactId;
    interactNode.position.set(0, 1.25, hd + 0.35);
    ctx.group.add(interactNode);
    ctx.group.updateMatrixWorld(true);
    const interactPos = new THREE.Vector3();
    interactNode.getWorldPosition(interactPos);
    interactables.push({
      id: spec.interactId,
      kind: spec.kind,
      label: spec.label,
      prompt: spec.prompt,
      position: interactPos,
      radius: 3.1,
      object: interactNode,
    });
  }

  // =========================================================================
  // STALL 2 — Glasbläserei (Artisan Glass Ornaments) (-7.5, 0, -12.5)
  // =========================================================================
  {
    const spec = CANONICAL_STALLS[1];
    const ctx = createTimberStallShell(
      spec,
      shaders,
      'GLASBLÄSEREI',
      'Mundgeblasener Christbaumschmuck',
      stallLights,
    );
    const counterY = 1.09;
    const hd = spec.depth * 0.5;

    // Tiered crimson velvet display risers on the counter & rear shelves
    ctx.redB.addBox(3.4, 0.12, 0.54, 0, counterY + 0.06, hd - 0.02);
    ctx.redB.addBox(3.2, 0.14, 0.4, 0, counterY + 0.18, hd - 0.32);
    ctx.goldB.addBox(3.44, 0.03, 0.56, 0, counterY + 0.13, hd - 0.02);
    ctx.redB.addBox(3.5, 0.06, 0.44, 0, 1.21, -hd + 0.36);
    ctx.redB.addBox(3.5, 0.06, 0.4, 0, 1.91, -hd + 0.34);

    // Warm backlit frosted glass display vitrine on left interior wall
    ctx.timberB.addBox(1.18, 1.26, 0.48, -1.2, 1.72, -0.35);
    ctx.windowB.addBox(1.02, 1.08, 0.06, -1.2, 1.72, -0.12);
    ctx.brassB.addBox(1.06, 0.04, 0.08, -1.2, 2.26, -0.1);
    ctx.brassB.addBox(1.06, 0.04, 0.08, -1.2, 1.18, -0.1);

    // 36 colorful reflective hand-blown baubles batched into 6 color-grouped OrnamentDisplay_* meshes
    // (preserves all 6 vibrant initial colors & full interactive E-key theme cycling at 6 draw calls!)
    const ornamentPalette = [
      0xc4192e, // Ruby crimson
      0xe8b948, // Burnished gold
      0xdce6f2, // Frosted silver
      0x1f5ca8, // Royal cobalt
      0x1d7a52, // Pine emerald
      0xd96b86, // Vintage rose
    ];
    const sharedBaubleMats = ornamentPalette.map((hex) =>
      shaders.createBaubleMaterial(hex, 0.08),
    );
    const ornamentBuckets = ornamentPalette.map(() => new GeometryBucket());
    const sphereGeo = new THREE.SphereGeometry(0.082, 12, 10);
    const dropGeo = new THREE.SphereGeometry(0.072, 10, 9);
    dropGeo.scale(0.86, 1.38, 0.86);

    const displayGroup = new THREE.Group();
    displayGroup.name = 'OrnamentDisplay_Stall2';
    ctx.group.add(displayGroup);

    // Row 1 (front velvet riser): 12 baubles
    for (let i = 0; i < 12; i++) {
      const bx = -1.48 + (i / 11) * 2.96;
      const bucketIdx = i % ornamentBuckets.length;
      ornamentBuckets[bucketIdx].add(
        i % 3 === 0 ? dropGeo : sphereGeo,
        composeTransform(bx, counterY + 0.22, hd + 0.06),
        false,
      );
      ctx.brassB.addCylinder(0.018, 0.024, 0.036, 6, bx, counterY + 0.31, hd + 0.06);
    }

    // Row 2 (elevated velvet riser): 10 baubles
    for (let i = 0; i < 10; i++) {
      const bx = -1.35 + (i / 9) * 2.7;
      const bucketIdx = (i + 2) % ornamentBuckets.length;
      ornamentBuckets[bucketIdx].add(
        i % 2 === 0 ? sphereGeo : dropGeo,
        composeTransform(bx, counterY + 0.34, hd - 0.32),
        false,
      );
      ctx.brassB.addCylinder(0.018, 0.024, 0.036, 6, bx, counterY + 0.43, hd - 0.32);
    }

    // Row 3 (hanging across upper serving frame beam): 14 hanging baubles!
    for (let i = 0; i < 14; i++) {
      const bx = -1.68 + (i / 13) * 3.36;
      const hangDrop = 0.22 + (i % 3) * 0.14;
      const by = spec.eaveY - 0.22 - hangDrop;
      const bucketIdx = (i + 4) % ornamentBuckets.length;
      ornamentBuckets[bucketIdx].add(
        i % 2 === 0 ? dropGeo : sphereGeo,
        composeTransform(bx, by, hd - 0.02),
        false,
      );
      ctx.brassB.addCylinder(0.008, 0.008, hangDrop, 4, bx, by + hangDrop * 0.5 + 0.08, hd - 0.02);
    }

    sphereGeo.dispose();
    dropGeo.dispose();

    for (let gi = 0; gi < ornamentBuckets.length; gi++) {
      const groupMesh = ornamentBuckets[gi].buildMesh(
        sharedBaubleMats[gi],
        `OrnamentDisplay_Group_${gi}`,
        false,
        false,
      );
      if (groupMesh) {
        groupMesh.updateMatrix();
        groupMesh.matrixAutoUpdate = false;
        displayGroup.add(groupMesh);
        ornamentMeshes.push(groupMesh);
      }
    }

    finalizeStallBuckets(ctx, shaders, iceMat);
    root.add(ctx.group);
    addRotatedStallColliders(spec, colliders);

    const interactNode = new THREE.Object3D();
    interactNode.name = spec.interactId;
    interactNode.position.set(0, 1.25, hd + 0.35);
    ctx.group.add(interactNode);
    ctx.group.updateMatrixWorld(true);
    const interactPos = new THREE.Vector3();
    interactNode.getWorldPosition(interactPos);
    interactables.push({
      id: spec.interactId,
      kind: spec.kind,
      label: spec.label,
      prompt: spec.prompt,
      position: interactPos,
      radius: 3.1,
      object: interactNode,
    });
  }

  // =========================================================================
  // STALL 3 — Holzspielzeug (Carved Wooden Toys & Nutcrackers) (7.5, 0, -12.5)
  // =========================================================================
  let toyCarouselPivot!: THREE.Object3D;
  {
    const spec = CANONICAL_STALLS[2];
    const ctx = createTimberStallShell(
      spec,
      shaders,
      'HOLZSPIELZEUG',
      'Erzgebirge · Nussknacker & Pyramiden',
      stallLights,
    );
    const counterY = 1.09;
    const hd = spec.depth * 0.5;

    // Stationary octagonal Christmas Pyramid / Carousel base housing on counter
    const carouselX = -0.68;
    const carouselZ = hd - 0.08;
    ctx.woodB.addCylinder(0.42, 0.46, 0.12, 8, carouselX, counterY + 0.06, carouselZ);
    // 4 vertical corner frame pillars of the pyramid enclosing the spinning deck
    for (let pi = 0; pi < 4; pi++) {
      const a = (pi / 4) * Math.PI * 2 + Math.PI * 0.25;
      ctx.woodB.addCylinder(0.022, 0.026, 0.92, 6, carouselX + Math.cos(a) * 0.34, counterY + 0.56, carouselZ + Math.sin(a) * 0.34);
    }
    ctx.woodB.addCylinder(0.24, 0.38, 0.1, 8, carouselX, counterY + 1.02, carouselZ);

    // Rotating multi-tier wooden holiday carousel (`toyCarouselPivot`)
    toyCarouselPivot = new THREE.Group();
    toyCarouselPivot.name = 'ToyCarouselPivot';
    toyCarouselPivot.position.set(carouselX, counterY + 0.14, carouselZ);

    const carWood = new GeometryBucket();
    const carRed = new GeometryBucket();
    const carGold = new GeometryBucket();
    // Central spindle & 2 spinning decks
    carWood.addCylinder(0.032, 0.038, 1.05, 8, 0, 0.52, 0);
    carWood.addCylinder(0.32, 0.32, 0.04, 12, 0, 0.06, 0);
    carWood.addCylinder(0.24, 0.24, 0.04, 12, 0, 0.48, 0);
    // Miniature carved wooden horses / holiday figures on tier 1 (6 figures)
    for (let fi = 0; fi < 6; fi++) {
      const a = (fi / 6) * Math.PI * 2;
      const fx = Math.cos(a) * 0.22;
      const fz = Math.sin(a) * 0.22;
      // Horse body + head + tiny rider
      carWood.addBox(0.06, 0.07, 0.14, fx, 0.18, fz, 0, -a, 0);
      carWood.addBox(0.04, 0.09, 0.05, fx + Math.sin(a) * 0.05, 0.24, fz - Math.cos(a) * 0.05, 0.3, -a, 0);
      carGold.addCylinder(0.008, 0.008, 0.38, 5, fx, 0.26, fz);
      carRed.addBox(0.065, 0.04, 0.06, fx, 0.23, fz, 0, -a, 0);
    }
    // Tier 2 miniature nutcracker figures (4 figures)
    for (let fi = 0; fi < 4; fi++) {
      const a = (fi / 4) * Math.PI * 2 + 0.4;
      const fx = Math.cos(a) * 0.15;
      const fz = Math.sin(a) * 0.15;
      carRed.addCylinder(0.032, 0.036, 0.12, 6, fx, 0.58, fz);
      carWood.addSphere(0.03, 6, 5, fx, 0.68, fz);
      carGold.addCylinder(0.028, 0.028, 0.06, 6, fx, 0.74, fz);
    }
    // Iconic top Erzgebirge angled windmill impeller blades (8 wooden paddles)
    carWood.addCylinder(0.065, 0.065, 0.07, 8, 0, 1.02, 0);
    for (let bi = 0; bi < 8; bi++) {
      const a = (bi / 8) * Math.PI * 2;
      carWood.addBox(
        0.09,
        0.015,
        0.34,
        Math.cos(a) * 0.22,
        1.02,
        Math.sin(a) * 0.22,
        0,
        -a + Math.PI * 0.5,
        0.38,
      );
    }

    const cm1 = carWood.buildMesh(shaders.materials.woodCarved, 'CarouselWood', false, true);
    const cm2 = carRed.buildMesh(shaders.materials.fabricRed, 'CarouselRed', false, true);
    const cm3 = carGold.buildMesh(shaders.materials.fabricGold, 'CarouselGold', false, true);
    if (cm1) toyCarouselPivot.add(cm1);
    if (cm2) toyCarouselPivot.add(cm2);
    if (cm3) toyCarouselPivot.add(cm3);
    ctx.group.add(toyCarouselPivot);

    // Row of painted Nutcracker soldiers along right counter & rear shelf
    const nutcrackerPos: [number, number, number, number][] = [
      [0.35, counterY, hd + 0.08, 1.0],
      [0.68, counterY, hd + 0.05, 1.25],
      [1.04, counterY, hd + 0.08, 0.92],
      [1.42, counterY, hd + 0.06, 1.15],
      [-0.8, 1.18, -hd + 0.36, 1.3],
      [0.0, 1.18, -hd + 0.36, 1.45],
      [0.85, 1.18, -hd + 0.36, 1.2],
    ];
    for (const [nx, ny, nz, sc] of nutcrackerPos) {
      // Base & black boots
      ctx.woodB.addBox(0.14 * sc, 0.04 * sc, 0.14 * sc, nx, ny + 0.02 * sc, nz);
      ctx.ironB.addCylinder(0.026 * sc, 0.028 * sc, 0.14 * sc, 6, nx - 0.032 * sc, ny + 0.11 * sc, nz);
      ctx.ironB.addCylinder(0.026 * sc, 0.028 * sc, 0.14 * sc, 6, nx + 0.032 * sc, ny + 0.11 * sc, nz);
      // Crimson soldier coat & gold epaulettes/belt
      ctx.redB.addCylinder(0.062 * sc, 0.072 * sc, 0.2 * sc, 8, nx, ny + 0.28 * sc, nz);
      ctx.goldB.addBox(0.16 * sc, 0.035 * sc, 0.06 * sc, nx, ny + 0.36 * sc, nz);
      ctx.goldB.addCylinder(0.07 * sc, 0.07 * sc, 0.03 * sc, 8, nx, ny + 0.2 * sc, nz);
      // Carved face, snow-white beard & tall black shako hat
      ctx.woodB.addSphere(0.056 * sc, 7, 6, nx, ny + 0.43 * sc, nz);
      ctx.snowB.addBox(0.06 * sc, 0.08 * sc, 0.04 * sc, nx, ny + 0.39 * sc, nz + 0.045 * sc);
      ctx.ironB.addCylinder(0.062 * sc, 0.052 * sc, 0.14 * sc, 8, nx, ny + 0.54 * sc, nz);
    }

    // Spinning tops & wooden carpenter mallet workbench details
    for (let ti = 0; ti < 5; ti++) {
      const tx = -1.52 + ti * 0.16;
      const tz = hd + 0.15 + (ti % 2) * 0.08;
      ctx.woodB.addCone(0.055, 0.08, 8, tx, counterY + 0.04, tz, Math.PI, 0, 0);
      ctx.redB.addCylinder(0.012, 0.012, 0.07, 6, tx, counterY + 0.1, tz);
    }
    ctx.woodB.addBox(0.16, 0.09, 0.09, 1.65, counterY + 0.05, 0.2, 0, 0.4, 0);
    ctx.woodB.addCylinder(0.018, 0.018, 0.3, 6, 1.5, counterY + 0.04, 0.28, Math.PI * 0.5, 0.4, 0);

    finalizeStallBuckets(ctx, shaders, iceMat);
    root.add(ctx.group);
    addRotatedStallColliders(spec, colliders);

    const interactNode = new THREE.Object3D();
    interactNode.name = spec.interactId;
    interactNode.position.set(0, 1.25, hd + 0.35);
    ctx.group.add(interactNode);
    ctx.group.updateMatrixWorld(true);
    const interactPos = new THREE.Vector3();
    interactNode.getWorldPosition(interactPos);
    interactables.push({
      id: spec.interactId,
      kind: spec.kind,
      label: spec.label,
      prompt: spec.prompt,
      position: interactPos,
      radius: 3.1,
      object: interactNode,
    });
  }

  // =========================================================================
  // STALL 4 — Maroni & Lebkuchen Bakery (11.5, 0, -5.5)
  // =========================================================================
  {
    const spec = CANONICAL_STALLS[3];
    const ctx = createTimberStallShell(
      spec,
      shaders,
      'MARONI & LEBKUCHEN',
      'Heiße Kastanien · Nürnberger Gebäck',
      stallLights,
    );
    const counterY = 1.09;
    const hd = spec.depth * 0.5;

    // Hanging heart-shaped Lebkuchen gingerbread cookies across front opening
    const heartShape = new THREE.Shape();
    heartShape.moveTo(0, -0.14);
    heartShape.bezierCurveTo(0.16, -0.02, 0.18, 0.12, 0.08, 0.14);
    heartShape.bezierCurveTo(0.02, 0.15, 0, 0.09, 0, 0.07);
    heartShape.bezierCurveTo(0, 0.09, -0.02, 0.15, -0.08, 0.14);
    heartShape.bezierCurveTo(-0.18, 0.12, -0.16, -0.02, 0, -0.14);

    for (let hi = 0; hi < 10; hi++) {
      const hx = -1.62 + (hi / 9) * 3.24;
      const hy = spec.eaveY - 0.56 - (hi % 2) * 0.16;
      const hz = hd + 0.04;
      const hGeo = new THREE.ExtrudeGeometry(heartShape, {
        depth: 0.032,
        bevelEnabled: true,
        bevelThickness: 0.008,
        bevelSize: 0.008,
        bevelSegments: 1,
      });
      ctx.woodB.add(hGeo, composeTransform(hx, hy, hz, 0, 0, (hi % 3 - 1) * 0.08), true);
      // White/icing rim accent + red hanging ribbon
      ctx.snowB.addTorus(0.06, 0.011, 4, 8, hx, hy + 0.01, hz + 0.035);
      ctx.redB.addBox(0.022, 0.34, 0.01, hx, hy + 0.24, hz + 0.015);
    }

    // Twin brass pretzel racks loaded with golden twisted Brezeln
    for (const rx of [-1.15, 1.15]) {
      ctx.brassB.addCylinder(0.16, 0.18, 0.04, 10, rx, counterY + 0.02, hd + 0.06);
      ctx.brassB.addCylinder(0.022, 0.026, 0.68, 8, rx, counterY + 0.36, hd + 0.06);
      for (let arm = 0; arm < 3; arm++) {
        const ay = counterY + 0.24 + arm * 0.18;
        ctx.brassB.addBox(0.36, 0.018, 0.018, rx, ay, hd + 0.06);
        // Hanging twisted pretzels on each arm
        for (const side of [-0.14, 0.14]) {
          ctx.woodB.addTorus(0.065, 0.018, 5, 10, rx + side, ay - 0.06, hd + 0.08);
          ctx.woodB.addBox(0.08, 0.02, 0.02, rx + side, ay - 0.05, hd + 0.09, 0, 0, 0.65);
          ctx.woodB.addBox(0.08, 0.02, 0.02, rx + side, ay - 0.05, hd + 0.09, 0, 0, -0.65);
        }
      }
    }

    // Bakery trays stacked with Stollen & Lebkuchen on counter
    ctx.timberB.addBox(1.1, 0.04, 0.44, 0, counterY + 0.03, hd + 0.04);
    ctx.snowB.addBox(0.42, 0.14, 0.22, -0.24, counterY + 0.12, hd + 0.04); // powdered sugar Christstollen!
    ctx.woodB.addBox(0.36, 0.12, 0.24, 0.28, counterY + 0.11, hd + 0.04);

    // Glowing outdoor charcoal Maroni roasting brazier (cast-iron drum + embers + stovepipe)
    const brX = 2.65;
    const brZ = 1.55;
    ctx.ironB.addCylinder(0.38, 0.44, 0.88, 12, brX, 0.44, brZ);
    ctx.ironB.addTorus(0.41, 0.03, 6, 12, brX, 0.88, brZ, Math.PI * 0.5, 0, 0);
    // Cast-iron legs & tall roasting chimney pipe
    for (let li = 0; li < 3; li++) {
      const la = (li / 3) * Math.PI * 2;
      ctx.ironB.addBox(0.06, 0.26, 0.08, brX + Math.cos(la) * 0.42, 0.13, brZ + Math.sin(la) * 0.42, 0, -la, 0);
    }
    ctx.ironB.addCylinder(0.075, 0.085, 1.85, 8, brX - 0.28, 1.55, brZ - 0.22);
    ctx.ironB.addCone(0.15, 0.12, 8, brX - 0.28, 2.54, brZ - 0.22);
    // Perforated chestnut roasting pan + roasted chestnuts mound
    ctx.ironB.addCylinder(0.35, 0.31, 0.12, 12, brX, 0.96, brZ);
    ctx.woodB.addSphere(0.28, 8, 6, brX, 1.0, brZ, 1.0, 0.35, 1.0);

    // Glowing charcoal ember bed mesh inside brazier
    const emberBed = new THREE.Mesh(
      new THREE.CylinderGeometry(0.33, 0.32, 0.12, 12),
      shaders.materials.embers,
    );
    emberBed.name = 'Stall4_BrazierEmbers';
    emberBed.position.set(brX, 0.86, brZ);
    emberBed.castShadow = false;
    emberBed.receiveShadow = false;
    ctx.group.add(emberBed);

    const brazierLight = new THREE.PointLight(0xff7728, 10, 9, 1.7);
    brazierLight.position.set(brX, 1.15, brZ);
    brazierLight.castShadow = false;
    ctx.group.add(brazierLight);
    lanternLights.push(brazierLight);

    const brazierSocket = new THREE.Object3D();
    brazierSocket.name = 'Socket_FirePit_Brazier';
    brazierSocket.position.set(brX, 1.04, brZ);
    ctx.group.add(brazierSocket);

    finalizeStallBuckets(ctx, shaders, iceMat);
    root.add(ctx.group);
    addRotatedStallColliders(spec, colliders);

    ctx.group.updateMatrixWorld(true);
    const brazierWorld = new THREE.Vector3();
    brazierSocket.getWorldPosition(brazierWorld);
    firePitPositions.push(brazierWorld.clone());
    cocoaSteamPositions.push(brazierWorld.clone().add(new THREE.Vector3(0, 0.12, 0)));
    colliders.push({
      id: 'UCX_Stall4_Brazier',
      kind: 'cylinder',
      center: new THREE.Vector3(brazierWorld.x, brazierWorld.y - 0.4, brazierWorld.z),
      radius: 0.56,
      halfHeight: 1.0,
    });

    const interactNode = new THREE.Object3D();
    interactNode.name = spec.interactId;
    interactNode.position.set(0, 1.25, hd + 0.35);
    ctx.group.add(interactNode);
    ctx.group.updateMatrixWorld(true);
    const interactPos = new THREE.Vector3();
    interactNode.getWorldPosition(interactPos);
    interactables.push({
      id: spec.interactId,
      kind: spec.kind,
      label: spec.label,
      prompt: spec.prompt,
      position: interactPos,
      radius: 3.1,
      object: interactNode,
    });
  }

  // =========================================================================
  // STALL 5 — Winterlaternen & Bienenwachskerzen (-11.0, 0, 7.0)
  // =========================================================================
  {
    const spec = CANONICAL_STALLS[4];
    const ctx = createTimberStallShell(
      spec,
      shaders,
      'WINTERLATERNEN',
      'Messingsterne & Bienenwachskerzen',
      stallLights,
    );
    const counterY = 1.09;
    const hd = spec.depth * 0.5;

    // Hanging cluster of pierced-brass Moravian star lanterns with glowing warm lights
    const starLanternOffsets: [number, number, number, number][] = [
      [-1.35, spec.eaveY - 0.58, hd + 0.04, 0.22],
      [-0.68, spec.eaveY - 0.46, hd + 0.08, 0.18],
      [0.0, spec.eaveY - 0.68, hd + 0.02, 0.26],
      [0.72, spec.eaveY - 0.48, hd + 0.08, 0.19],
      [1.38, spec.eaveY - 0.62, hd + 0.04, 0.22],
      [-0.95, spec.eaveY - 0.82, -0.25, 0.2],
      [0.95, spec.eaveY - 0.82, -0.25, 0.2],
    ];

    const starGlowB = new GeometryBucket();
    for (const [lx, ly, lz, lr] of starLanternOffsets) {
      // Brass hanging chain + Moravian 3D octahedron-spiked star lantern
      ctx.brassB.addCylinder(0.008, 0.008, spec.eaveY - ly, 4, lx, (spec.eaveY + ly) * 0.5, lz);
      starGlowB.add(new THREE.OctahedronGeometry(lr * 0.82, 0), composeTransform(lx, ly, lz), true);
      // 6 brass star-point cones radiating along ±X, ±Y, ±Z
      const dirs: [number, number, number, number, number, number][] = [
        [0, lr, 0, 0, 0, 0],
        [0, -lr, 0, Math.PI, 0, 0],
        [lr, 0, 0, 0, 0, -Math.PI * 0.5],
        [-lr, 0, 0, 0, 0, Math.PI * 0.5],
        [0, 0, lr, Math.PI * 0.5, 0, 0],
        [0, 0, -lr, -Math.PI * 0.5, 0, 0],
      ];
      for (const [dx, dy, dz, rx, ry, rz] of dirs) {
        ctx.brassB.addCone(lr * 0.32, lr * 0.95, 4, lx + dx * 0.68, ly + dy * 0.68, lz + dz * 0.68, rx, ry, rz);
      }
    }
    const starGlowMesh = starGlowB.buildMesh(shaders.materials.goldStar, 'Stall5_StarLanternCores', false, false);
    if (starGlowMesh) ctx.group.add(starGlowMesh);

    // 3 Warm golden lantern lights for Stall 5 (pushed into lanternLights so E brightens them!)
    for (const lx of [-1.2, 0, 1.2]) {
      const ll = new THREE.PointLight(0xffc766, 9, 10, 1.6);
      ll.name = `Stall5_StarLanternLight_${lx}`;
      ll.position.set(lx, spec.eaveY - 0.62, hd + 0.25);
      ll.castShadow = false;
      ctx.group.add(ll);
      lanternLights.push(ll);
    }

    // Tiered beeswax pillar candles with tiny amber flame droplets
    const flameB = new GeometryBucket();
    for (let ci = 0; ci < 18; ci++) {
      const col = ci % 9;
      const row = Math.floor(ci / 9);
      const cx = -1.52 + col * 0.38 + (rng() - 0.5) * 0.04;
      const cz = hd + 0.14 - row * 0.34;
      const ch = 0.16 + ((ci * 37) % 10) * 0.028 + row * 0.08;
      const cr = 0.045 + (ci % 3) * 0.012;
      ctx.goldB.addCylinder(cr, cr * 1.04, ch, 8, cx, counterY + ch * 0.5 + row * 0.08, cz);
      flameB.addSphere(0.018, 5, 5, cx, counterY + ch + row * 0.08 + 0.025, cz, 0.7, 1.6, 0.7);
    }
    ctx.timberB.addBox(3.4, 0.08, 0.34, 0, counterY + 0.04, hd - 0.2);
    const flamesMesh = flameB.buildMesh(shaders.materials.goldStar, 'Stall5_CandleFlames', false, false);
    if (flamesMesh) ctx.group.add(flamesMesh);

    finalizeStallBuckets(ctx, shaders, iceMat);
    root.add(ctx.group);
    addRotatedStallColliders(spec, colliders);

    const interactNode = new THREE.Object3D();
    interactNode.name = spec.interactId;
    interactNode.position.set(0, 1.25, hd + 0.35);
    ctx.group.add(interactNode);
    ctx.group.updateMatrixWorld(true);
    const interactPos = new THREE.Vector3();
    interactNode.getWorldPosition(interactPos);
    interactables.push({
      id: spec.interactId,
      kind: spec.kind,
      label: spec.label,
      prompt: spec.prompt,
      position: interactPos,
      radius: 3.1,
      object: interactNode,
    });
  }

  // =========================================================================
  // STALL 6 — Winterbahn Ticket Kiosk & Mini Station Platform (12.5, 0, 13.5)
  // =========================================================================
  {
    const spec = CANONICAL_STALLS[5];
    const ctx = createTimberStallShell(
      spec,
      shaders,
      'WINTERBAHN 1898',
      'Fahrkarten · Rundfahrt durch den Markt',
      stallLights,
      false,
    );
    const baseY = sampleTerrainBase(spec.x, spec.z).height;
    const hd = spec.depth * 0.5;
    const platY = PLATFORM_BOUNDS.deckHeight - baseY; // local Y of deck surface (world y = 0.34m)

    // Enclosed upper kiosk front wall panels flanking the brass ticket window grille
    ctx.timberB.addBox(1.28, 2.02, 0.12, -1.62, 2.04, hd - 0.08);
    ctx.timberB.addBox(1.28, 2.02, 0.12, 1.62, 2.04, hd - 0.08);
    ctx.timberB.addBox(2.04, 0.72, 0.12, 0, 2.72, hd - 0.08);

    // Arched brass ticket window grille on kiosk front
    ctx.windowB.addBox(1.9, 1.25, 0.08, 0, 1.72, hd - 0.06);
    for (let bi = -3; bi <= 3; bi++) {
      ctx.brassB.addCylinder(0.016, 0.016, 1.26, 6, bi * 0.26, 1.72, hd + 0.02);
    }
    ctx.brassB.addBox(1.96, 0.06, 0.08, 0, 2.34, hd + 0.02);
    ctx.brassB.addBox(1.96, 0.06, 0.08, 0, 1.12, hd + 0.02);

    // Vintage timetable chalkboard mounted on right kiosk front
    const timetable = new THREE.Mesh(
      new THREE.PlaneGeometry(0.95, 1.1),
      shaders.materials.chalkboard,
    );
    timetable.name = 'Station_Timetable';
    timetable.position.set(1.62, 1.72, hd + 0.04);
    timetable.castShadow = false;
    timetable.receiveShadow = true;
    ctx.group.add(timetable);
    ctx.timberB.addBox(1.06, 1.2, 0.06, 1.62, 1.72, hd);

    // Raised snow-trimmed timber boarding platform covering exact world x ∈ [7.5, 17.5], z ∈ [15.4, 17.6]
    // In Stall 6 local coordinates (origin at 12.5, baseY, 13.5):
    // local x ∈ [-5.0, +5.0], local z ∈ [1.9, 4.1] (center z = 3.0, depth = 2.2, width = 10.0)
    const platCenterZ = 3.0;
    const platW = 10.0;
    const platD = 2.2;
    ctx.timberB.addBox(platW, PLATFORM_BOUNDS.deckHeight + 0.14, platD, 0, platY - (PLATFORM_BOUNDS.deckHeight + 0.14) * 0.5, platCenterZ);
    // Plank deck texture grooves / raised edge coping + yellow-gold safety curb facing track
    ctx.timberB.addBox(platW + 0.08, 0.07, 0.16, 0, platY - 0.01, 4.04);
    ctx.goldB.addBox(platW - 0.2, 0.02, 0.08, 0, platY + 0.01, 3.92);
    // Snow trim patches along platform ends & rear edge
    ctx.snowB.addBox(0.45, 0.09, platD - 0.2, -4.72, platY + 0.04, platCenterZ);
    ctx.snowB.addBox(0.45, 0.09, platD - 0.2, 4.72, platY + 0.04, platCenterZ);

    // Sculpted organic snowdrift banks hugging Winterbahn station platform ends & stair cheeks
    // (leaves both wooden stairways & track-side boarding front 100% clear and walkable!)
    addOrganicSnowbankLine(ctx.snowB, -5.12, -baseY + 0.04, 1.85, -5.12, -baseY + 0.04, 4.02, 4, 0.46, 0.32, rng);
    addOrganicSnowbankLine(ctx.snowB, 5.12, -baseY + 0.04, 1.85, 5.12, -baseY + 0.04, 4.02, 4, 0.46, 0.32, rng);
    for (const side of [-1, 1]) {
      // Soft drifts flanking outer stair edges & inner kiosk cheek transitions
      ctx.snowB.addSphere(0.32, 7, 5, side * 5.14, -baseY + 0.08, 1.38, 1.15, 0.55, 1.55);
      ctx.snowB.addSphere(0.24, 6, 5, side * 2.26, -baseY + 0.08, 1.65, 0.95, 0.55, 1.25);
    }

    // Wide wooden boarding ramps/steps on left & right of kiosk (z ∈ [14.55, 15.4] -> local z ∈ [1.05, 1.9])
    for (const side of [-1, 1]) {
      const rampX = side * 3.65;
      const rampW = 2.65;
      // 3 crisp timber stairs stepping smoothly up to deck
      ctx.timberB.addBox(rampW, 0.12, 0.34, rampX, platY * 0.25, 1.22);
      ctx.timberB.addBox(rampW, 0.22, 0.34, rampX, platY * 0.55, 1.52);
      ctx.timberB.addBox(rampW, 0.32, 0.32, rampX, platY * 0.82, 1.8);
    }

    // Extended timber station canopy spanning x ∈ [-5.1, +5.1], local z ∈ [1.45, 4.18]
    const canopyEaveY = 3.35 - baseY;
    const canopyBackY = 3.68 - baseY;
    const canopyD = 2.86;
    const canopyPitch = Math.atan2(canopyBackY - canopyEaveY, canopyD);
    ctx.roofB.addBox(10.35, 0.14, canopyD, 0, (canopyEaveY + canopyBackY) * 0.5, 2.82, canopyPitch, 0, 0);
    ctx.snowB.addBox(10.45, 0.22, canopyD + 0.12, 0, (canopyEaveY + canopyBackY) * 0.5 + 0.16, 2.82, canopyPitch, 0, 0);
    // Longitudinal canopy purlins & decorative scalloped valence fascia facing track
    ctx.timberB.addBox(10.3, 0.18, 0.16, 0, canopyEaveY - 0.08, 4.02);
    ctx.timberB.addBox(10.3, 0.18, 0.16, 0, canopyBackY - 0.08, 1.65);
    for (let vi = 0; vi < 20; vi++) {
      const vx = -4.85 + (vi / 19) * 9.7;
      ctx.timberB.addCylinder(0.068, 0.068, 0.05, 7, vx, canopyEaveY - 0.19, 4.08, Math.PI * 0.5, 0, 0);
    }
    // Gleaming crystalline icicle clusters hanging from Winterbahn station canopy front & rear snow eaves
    addIcicleClusterLine(ctx.iceB, -5.02, canopyEaveY + 0.02, 4.22, 5.02, canopyEaveY + 0.02, 4.22, 11, 0.16, 0.42, rng);
    addIcicleClusterLine(ctx.iceB, -4.95, canopyBackY + 0.02, 1.44, 4.95, canopyBackY + 0.02, 1.44, 8, 0.13, 0.3, rng);

    // 4 Front canopy support columns along local z = 3.75 (world z = 17.25) + 2 rear columns
    const frontPostXs = [-4.6, -1.6, 1.6, 4.6];
    for (const px of frontPostXs) {
      ctx.timberB.addBox(0.18, canopyEaveY - platY, 0.18, px, (canopyEaveY + platY) * 0.5, 3.75);
      ctx.ironB.addBox(0.24, 0.16, 0.24, px, platY + 0.08, 3.75);
      // Ornate curved timber knee braces
      ctx.timberB.addBox(0.1, 0.55, 0.1, px, canopyEaveY - 0.36, 3.5, 0.72, 0, 0);
      if (px !== 4.6) {
        ctx.timberB.addBox(0.1, 0.52, 0.1, px + 0.25, canopyEaveY - 0.34, 3.75, 0, 0, -0.75);
      }
      if (px !== -4.6) {
        ctx.timberB.addBox(0.1, 0.52, 0.1, px - 0.25, canopyEaveY - 0.34, 3.75, 0, 0, 0.75);
      }

      // Tiny pillar collider so player doesn't walk straight through timber columns
      colliders.push({
        id: `UCX_StationPillar_${px > 0 ? 'E' : 'W'}_${Math.abs(px)}`,
        kind: 'cylinder',
        center: new THREE.Vector3(spec.x + px, 1.5, spec.z + 3.75),
        radius: 0.18,
        halfHeight: 1.5,
      });
    }
    for (const px of [-4.6, 4.6]) {
      ctx.timberB.addBox(0.18, canopyBackY - platY, 0.18, px, (canopyBackY + platY) * 0.5, 2.02);
      ctx.ironB.addBox(0.24, 0.16, 0.24, px, platY + 0.08, 2.02);
    }

    // Vintage double-sided illuminated station clock hanging under canopy at local (0, 2.96, 3.0)
    const clockY = 2.98 - baseY;
    const clockZ = 3.0;
    ctx.ironB.addCylinder(0.03, 0.03, 0.45, 6, 0, clockY + 0.46, clockZ);
    ctx.ironB.addCylinder(0.36, 0.36, 0.16, 16, 0, clockY, clockZ, Math.PI * 0.5, 0, 0);
    ctx.brassB.addTorus(0.35, 0.032, 8, 20, 0, clockY, clockZ + 0.075);
    ctx.brassB.addTorus(0.35, 0.032, 8, 20, 0, clockY, clockZ - 0.075);
    ctx.windowB.addCylinder(0.31, 0.31, 0.17, 16, 0, clockY, clockZ, Math.PI * 0.5, 0, 0);
    // Clock hands on both faces (19:45)
    for (const side of [-1, 1]) {
      ctx.ironB.addBox(0.025, 0.18, 0.015, -0.06, clockY + 0.02, clockZ + side * 0.095, 0, 0, 1.3);
      ctx.ironB.addBox(0.02, 0.24, 0.015, 0.04, clockY - 0.06, clockZ + side * 0.095, 0, 0, -2.5);
    }

    // 2 Victorian waiting benches tucked cleanly at platform ends (leaving both stairways unobstructed)
    for (const side of [-1, 1]) {
      const bx = side * 4.35;
      const bz = 2.95;
      const benchM = composeTransform(bx, platY, bz, 0, -side * Math.PI * 0.5, 0);
      const put = (b: GeometryBucket, geo: THREE.BufferGeometry, lx: number, ly: number, lz: number, rx = 0) => {
        const lm = composeTransform(lx, ly, lz, rx, 0, 0);
        lm.premultiply(benchM);
        b.add(geo, lm, true);
      };
      for (const sx of [-0.56, 0.56]) {
        put(ctx.ironB, new THREE.BoxGeometry(0.06, 0.44, 0.46), sx, 0.22, 0);
        put(ctx.ironB, new THREE.BoxGeometry(0.05, 0.46, 0.06), sx, 0.62, -0.22, -0.18);
      }
      put(ctx.timberB, new THREE.BoxGeometry(1.38, 0.05, 0.44), 0, 0.45, 0.02);
      put(ctx.timberB, new THREE.BoxGeometry(1.38, 0.12, 0.05), 0, 0.66, -0.21, -0.18);
      put(ctx.timberB, new THREE.BoxGeometry(1.38, 0.12, 0.05), 0, 0.82, -0.24, -0.18);
      put(ctx.snowB, new THREE.BoxGeometry(1.28, 0.05, 0.08), 0, 0.9, -0.25);
    }

    // Gleaming Brass Station Bell (`Interact_Stall6_Bell`) mounted on front-west pillar (-1.6, 1.85, 3.75)
    const bellGroup = new THREE.Group();
    bellGroup.name = spec.interactId;
    bellGroup.position.set(-1.6, platY + 1.56, 3.45);
    const bellBrass = new GeometryBucket();
    const bellIron = new GeometryBucket();
    const bellRed = new GeometryBucket();
    bellIron.addBox(0.05, 0.05, 0.36, 0, 0.16, 0.14);
    bellIron.addBox(0.04, 0.24, 0.04, 0, 0.06, 0.26, 0.72, 0, 0);
    // Flared brass bell skirt + crown + clapper + crimson pull rope
    bellBrass.addCylinder(0.06, 0.16, 0.24, 12, 0, -0.02, -0.02);
    bellBrass.addTorus(0.16, 0.022, 6, 14, 0, -0.14, -0.02, Math.PI * 0.5, 0, 0);
    bellBrass.addSphere(0.036, 6, 6, 0, -0.16, -0.02);
    bellRed.addCylinder(0.012, 0.012, 0.48, 5, 0, -0.4, -0.02);
    bellRed.addSphere(0.03, 6, 5, 0, -0.64, -0.02);

    const bm1 = bellBrass.buildMesh(shaders.materials.brushedBrass, 'StationBellBrass', false, true);
    const bm2 = bellIron.buildMesh(shaders.materials.castIron, 'StationBellBracket', false, true);
    const bm3 = bellRed.buildMesh(shaders.materials.fabricRed, 'StationBellCord', false, true);
    if (bm1) bellGroup.add(bm1);
    if (bm2) bellGroup.add(bm2);
    if (bm3) bellGroup.add(bm3);
    ctx.group.add(bellGroup);

    // Warm station canopy overhead lantern light
    const stationLight = new THREE.PointLight(0xffc36d, 15, 16, 1.5);
    stationLight.name = 'StationCanopyLight';
    stationLight.position.set(0, canopyEaveY - 0.45, 3.0);
    stationLight.castShadow = false;
    ctx.group.add(stationLight);
    lanternLights.push(stationLight);

    finalizeStallBuckets(ctx, shaders, iceMat);
    root.add(ctx.group);

    // Axis-aligned tight box collider for Stall 6 ticket kiosk body ONLY (platform remains fully walkable!)
    colliders.push({
      id: 'UCX_Stall6_TicketKiosk',
      kind: 'box',
      min: new THREE.Vector3(spec.x - 2.38, -0.5, spec.z - 1.38),
      max: new THREE.Vector3(spec.x + 2.38, 4.4, spec.z + 1.38),
    });

    ctx.group.updateMatrixWorld(true);
    const bellPos = new THREE.Vector3();
    bellGroup.getWorldPosition(bellPos);
    interactables.push({
      id: spec.interactId,
      kind: spec.kind,
      label: spec.label,
      prompt: spec.prompt,
      position: bellPos,
      radius: 3.0,
      object: bellGroup,
    });
  }

  return { group: root, toyCarouselPivot };
}

// ---------------------------------------------------------------------------
// 5. Perimeter Narrow-Gauge Track (~48m x 38m, Ballast + ~240 Sleepers + Twin Rails)
// ---------------------------------------------------------------------------

function sweepRibbonProfile(
  curve: THREE.CatmullRomCurve3,
  samples: number,
  profile: [number, number][],
  uScale: number,
  closed: boolean,
): THREE.BufferGeometry {
  const ringCount = closed ? samples + 1 : samples;
  const profLen = profile.length;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const up = new THREE.Vector3(0, 1, 0);
  const pt = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const right = new THREE.Vector3();
  const totalLength = curve.getLength();

  for (let i = 0; i < ringCount; i++) {
    const t = closed ? (i % samples) / samples : i / (samples - 1);
    curve.getPointAt(t, pt);
    curve.getTangentAt(t, tan).normalize();
    right.crossVectors(tan, up).normalize();
    const vCoord = (i / samples) * totalLength * uScale;

    for (let j = 0; j < profLen; j++) {
      const [px, py] = profile[j];
      positions.push(
        pt.x + right.x * px,
        py,
        pt.z + right.z * px,
      );
      uvs.push(j / (profLen - 1), vCoord);
    }
  }

  for (let i = 0; i < ringCount - 1; i++) {
    const r0 = i * profLen;
    const r1 = (i + 1) * profLen;
    for (let j = 0; j < profLen - 1; j++) {
      const a = r0 + j;
      const b = r0 + j + 1;
      const c = r1 + j + 1;
      const d = r1 + j;
      indices.push(a, b, c, a, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function buildNarrowGaugeTrack(
  shaders: TSLShaderBundle,
  trackData: TrackSplineData,
): THREE.Group {
  const group = new THREE.Group();
  group.name = 'NarrowGaugeTrack';

  const curve = new THREE.CatmullRomCurve3(
    trackData.points.map(([x, y, z]) => new THREE.Vector3(x, y, z)),
    trackData.closed,
    'centripetal',
  );
  const halfGauge = trackData.gauge * 0.5;
  const railTop = trackData.railHeight;
  const samples = 240;

  // 1) Raised trapezoidal gravel ballast ribbon
  const ballastProfile: [number, number][] = [
    [-0.96, -0.04],
    [-0.62, railTop - 0.075],
    [0.62, railTop - 0.075],
    [0.96, -0.04],
  ];
  const ballastGeo = sweepRibbonProfile(
    curve,
    samples,
    ballastProfile,
    0.55,
    trackData.closed,
  );
  const ballastMesh = new THREE.Mesh(ballastGeo, shaders.materials.gravelBallast);
  ballastMesh.name = 'TrackBallast';
  ballastMesh.receiveShadow = true;
  ballastMesh.castShadow = false;
  group.add(ballastMesh);

  // 2) ~240 Instanced wooden sleepers perpendicular to spline tangent
  const sleeperCount = 240;
  const sleeperGeo = new THREE.BoxGeometry(trackData.gauge + 0.58, 0.06, 0.145);
  const sleeperMesh = new THREE.InstancedMesh(
    sleeperGeo,
    shaders.materials.spruceTimber,
    sleeperCount,
  );
  sleeperMesh.name = 'TrackSleepers';
  sleeperMesh.castShadow = false;
  sleeperMesh.receiveShadow = true;
  sleeperMesh.frustumCulled = false;

  const dummy = new THREE.Object3D();
  const pt = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const sleeperY = railTop - 0.072;

  for (let i = 0; i < sleeperCount; i++) {
    const t = i / sleeperCount;
    curve.getPointAt(t, pt);
    curve.getTangentAt(t, tan).normalize();
    dummy.position.set(pt.x, sleeperY, pt.z);
    dummy.rotation.set(0, Math.atan2(tan.x, tan.z), 0);
    dummy.updateMatrix();
    sleeperMesh.setMatrixAt(i, dummy.matrix);
  }
  sleeperMesh.instanceMatrix.needsUpdate = true;
  sleeperMesh.updateMatrix();
  sleeperMesh.matrixAutoUpdate = false;
  group.add(sleeperMesh);

  // 3) Twin continuous extruded steel rails (Vignoles profile, exact gauge & railHeight)
  const railFootY = railTop - 0.052;
  const railNeckY = railTop - 0.022;
  for (const side of [-1, 1]) {
    const cx = side * halfGauge;
    const railProfile: [number, number][] = [
      [cx - 0.036, railFootY],
      [cx - 0.015, railFootY + 0.012],
      [cx - 0.014, railNeckY],
      [cx - 0.024, railNeckY + 0.006],
      [cx - 0.022, railTop],
      [cx + 0.022, railTop],
      [cx + 0.024, railNeckY + 0.006],
      [cx + 0.014, railNeckY],
      [cx + 0.015, railFootY + 0.012],
      [cx + 0.036, railFootY],
    ];
    const railGeo = sweepRibbonProfile(
      curve,
      samples,
      railProfile,
      0.8,
      trackData.closed,
    );
    const railMesh = new THREE.Mesh(railGeo, shaders.materials.steelRail);
    railMesh.name = side < 0 ? 'TrackRail_Left' : 'TrackRail_Right';
    railMesh.castShadow = false;
    railMesh.receiveShadow = true;
    group.add(railMesh);
  }

  return group;
}

// ---------------------------------------------------------------------------
// 6. Street Furniture: 10 Victorian Streetlamps, 4 Fire Baskets, 3 Snowmen,
//    Firewood Racks & Directional Signposts
// ---------------------------------------------------------------------------

function buildStreetFurniture(
  shaders: TSLShaderBundle,
  colliders: StaticCollider[],
  interactables: InteractableTarget[],
  lanternLights: THREE.PointLight[],
  firePitPositions: THREE.Vector3[],
): THREE.Group {
  const group = new THREE.Group();
  group.name = 'StreetFurniture';

  const ironB = new GeometryBucket();
  const timberB = new GeometryBucket();
  const barkB = new GeometryBucket();
  const snowB = new GeometryBucket();
  const glassB = new GeometryBucket();
  const goldStarB = new GeometryBucket();
  const redB = new GeometryBucket();
  const goldB = new GeometryBucket();
  const coalB = new GeometryBucket();
  const emberB = new GeometryBucket();

  // 1) 10 Ornate Victorian Cast-Iron Streetlamps
  const litLampIndices = new Set([0, 1, 2, 5, 6, 8]);
  LAMP_POSITIONS.forEach(([lx, lz], idx) => {
    const gy = sampleTerrainBase(lx, lz).height;

    // Fluted octagonal cast-iron pedestal plinth + tapered shaft + collar rings
    ironB.addCylinder(0.22, 0.28, 0.65, 8, lx, gy + 0.32, lz);
    ironB.addCylinder(0.11, 0.16, 0.55, 8, lx, gy + 0.92, lz);
    ironB.addCylinder(0.058, 0.095, 2.35, 8, lx, gy + 2.35, lz);
    ironB.addTorus(0.11, 0.025, 6, 10, lx, gy + 1.22, lz, Math.PI * 0.5, 0, 0);
    ironB.addTorus(0.09, 0.022, 6, 10, lx, gy + 3.45, lz, Math.PI * 0.5, 0, 0);
    // Ladder crossbar below lantern
    ironB.addBox(0.58, 0.04, 0.04, lx, gy + 3.28, lz);
    ironB.addSphere(0.045, 6, 5, lx - 0.3, gy + 3.28, lz);
    ironB.addSphere(0.045, 6, 5, lx + 0.3, gy + 3.28, lz);

    // Tapered hexagonal glass lantern cage + glowing core + peaked snow-capped roof
    glassB.addCylinder(0.24, 0.14, 0.5, 6, lx, gy + 3.74, lz);
    goldStarB.addSphere(0.085, 6, 6, lx, gy + 3.74, lz);
    ironB.addCone(0.32, 0.24, 6, lx, gy + 4.11, lz);
    ironB.addCylinder(0.02, 0.04, 0.18, 6, lx, gy + 4.28, lz);
    snowB.addCone(0.29, 0.14, 6, lx, gy + 4.19, lz);

    // Corner mullions around glass lantern
    for (let m = 0; m < 6; m++) {
      const a = (m / 6) * Math.PI * 2;
      ironB.addBox(0.022, 0.52, 0.022, lx + Math.cos(a) * 0.2, gy + 3.74, lz + Math.sin(a) * 0.2);
    }

    if (litLampIndices.has(idx)) {
      const pl = new THREE.PointLight(0xffbd66, 11, 14, 1.65);
      pl.name = `StreetLampLight_${idx + 1}`;
      pl.position.set(lx, gy + 3.65, lz);
      pl.castShadow = false;
      group.add(pl);
      lanternLights.push(pl);
    }

    colliders.push({
      id: `UCX_StreetLamp_${idx + 1}`,
      kind: 'cylinder',
      center: new THREE.Vector3(lx, gy + 1.5, lz),
      radius: 0.24,
      halfHeight: 1.6,
    });
  });

  // 2) 4 Wrought-Iron Fire Baskets (`Interact_FireBasket_1..4`)
  FIRE_BASKET_POSITIONS.forEach(([fx, fz], idx) => {
    const gy = sampleTerrainBase(fx, fz).height;

    // Forged ash pan, tripod legs, flared iron rib cage & top ring
    ironB.addCylinder(0.38, 0.34, 0.08, 10, fx, gy + 0.18, fz);
    for (let li = 0; li < 4; li++) {
      const a = (li / 4) * Math.PI * 2 + Math.PI * 0.25;
      ironB.addBox(0.055, 0.32, 0.055, fx + Math.cos(a) * 0.32, gy + 0.14, fz + Math.sin(a) * 0.32, 0, -a, 0.16);
    }
    for (let ri = 0; ri < 10; ri++) {
      const a = (ri / 10) * Math.PI * 2;
      ironB.addBox(
        0.032,
        0.64,
        0.032,
        fx + Math.cos(a) * 0.36,
        gy + 0.54,
        fz + Math.sin(a) * 0.36,
        0,
        -a + Math.PI * 0.5,
        -0.18,
      );
    }
    ironB.addTorus(0.42, 0.028, 6, 14, fx, gy + 0.84, fz, Math.PI * 0.5, 0, 0);
    ironB.addTorus(0.32, 0.025, 6, 14, fx, gy + 0.42, fz, Math.PI * 0.5, 0, 0);

    // Stacked firewood logs & glowing bed of live embers
    for (let log = 0; log < 5; log++) {
      const la = (log / 5) * Math.PI * 2;
      barkB.addCylinder(
        0.065,
        0.075,
        0.54,
        7,
        fx + Math.cos(la) * 0.11,
        gy + 0.58,
        fz + Math.sin(la) * 0.11,
        0.48,
        la,
        0.25,
      );
    }
    emberB.addSphere(0.3, 9, 7, fx, gy + 0.52, fz, 1.0, 0.62, 1.0);

    // Fire pit light & socket
    const fireLight = new THREE.PointLight(0xff7426, 13, 11.5, 1.65);
    fireLight.name = `FireBasketLight_${idx + 1}`;
    fireLight.position.set(fx, gy + 1.05, fz);
    fireLight.castShadow = false;
    group.add(fireLight);
    lanternLights.push(fireLight);

    const firePos = new THREE.Vector3(fx, gy + 0.72, fz);
    firePitPositions.push(firePos);

    const basketNode = new THREE.Object3D();
    basketNode.name = `Interact_FireBasket_${idx + 1}`;
    basketNode.position.set(fx, gy + 0.75, fz);
    group.add(basketNode);

    interactables.push({
      id: `Interact_FireBasket_${idx + 1}`,
      kind: 'fire-basket',
      label: 'Wrought-Iron Fire Basket',
      prompt: 'Press E to stoke the crackling fire basket',
      position: new THREE.Vector3(fx, gy + 0.85, fz),
      radius: 2.6,
      object: basketNode,
    });

    colliders.push({
      id: `UCX_FireBasket_${idx + 1}`,
      kind: 'cylinder',
      center: new THREE.Vector3(fx, gy + 0.5, fz),
      radius: 0.58,
      halfHeight: 0.8,
    });
  });

  // 3) 3 Charming Snowmen (scarf, coal eyes, carrot nose, twig arms, top hat)
  const snowmenSpecs: [number, number, number][] = [
    [-16.0, 12.5, Math.atan2(16.0, -12.5)],
    [17.6, -10.8, Math.atan2(-17.6, 10.8)],
    [-16.8, -9.8, Math.atan2(16.8, 9.8)],
  ];
  snowmenSpecs.forEach(([sx, sz, yaw], idx) => {
    const gy = sampleTerrainBase(sx, sz).height;
    const m = composeTransform(sx, gy, sz, 0, yaw, 0);
    const place = (b: GeometryBucket, geo: THREE.BufferGeometry, lx: number, ly: number, lz: number, rx = 0, ry = 0, rz = 0) => {
      const lm = composeTransform(lx, ly, lz, rx, ry, rz);
      lm.premultiply(m);
      b.add(geo, lm, true);
    };

    // 3 stacked snow spheres
    place(snowB, new THREE.SphereGeometry(0.54, 12, 9), 0, 0.44, 0);
    place(snowB, new THREE.SphereGeometry(0.39, 11, 8), 0, 1.12, 0);
    place(snowB, new THREE.SphereGeometry(0.26, 10, 8), 0, 1.62, 0);
    // Cozy knitted scarf & trailing end
    const scarfB = idx % 2 === 0 ? redB : goldB;
    place(scarfB, new THREE.TorusGeometry(0.24, 0.065, 6, 12), 0, 1.4, 0, Math.PI * 0.5, 0, 0);
    place(scarfB, new THREE.BoxGeometry(0.11, 0.36, 0.05), 0.16, 1.24, 0.24, 0.18, 0.2, -0.2);
    // Coal eyes, smile pebbles & chest buttons
    place(coalB, new THREE.SphereGeometry(0.032, 6, 5), -0.09, 1.68, 0.23);
    place(coalB, new THREE.SphereGeometry(0.032, 6, 5), 0.09, 1.68, 0.23);
    place(coalB, new THREE.SphereGeometry(0.038, 6, 5), 0, 1.24, 0.37);
    place(coalB, new THREE.SphereGeometry(0.038, 6, 5), 0, 1.08, 0.39);
    place(coalB, new THREE.SphereGeometry(0.038, 6, 5), 0, 0.92, 0.36);
    // Carrot nose
    place(goldB, new THREE.ConeGeometry(0.042, 0.22, 7), 0, 1.61, 0.33, Math.PI * 0.5, 0, 0);
    // Twig arms
    place(barkB, new THREE.CylinderGeometry(0.018, 0.025, 0.64, 5), -0.52, 1.22, 0.02, 0, 0, 1.12);
    place(barkB, new THREE.CylinderGeometry(0.018, 0.025, 0.64, 5), 0.52, 1.22, 0.02, 0, 0, -1.12);
    // Jaunty black top hat + crimson ribbon band + snow dusting
    place(ironB, new THREE.CylinderGeometry(0.32, 0.32, 0.04, 12), 0, 1.84, 0, -0.08, 0, 0.1);
    place(ironB, new THREE.CylinderGeometry(0.22, 0.19, 0.34, 12), -0.02, 2.02, -0.01, -0.08, 0, 0.1);
    place(redB, new THREE.CylinderGeometry(0.205, 0.198, 0.06, 12), -0.01, 1.89, -0.01, -0.08, 0, 0.1);
    place(snowB, new THREE.SphereGeometry(0.14, 6, 5), -0.03, 2.2, -0.02);

    colliders.push({
      id: `UCX_Snowman_${idx + 1}`,
      kind: 'cylinder',
      center: new THREE.Vector3(sx, gy + 1.0, sz),
      radius: 0.65,
      halfHeight: 1.1,
    });
  });

  // 4) Stacked Firewood Racks (3 covered racks near stalls & station)
  const rackSpecs: [number, number, number][] = [
    [-14.6, -1.8, 0.25],
    [15.2, -1.2, -0.3],
    [7.8, 12.2, 0.0],
  ];
  rackSpecs.forEach(([rx, rz, yaw], idx) => {
    const gy = sampleTerrainBase(rx, rz).height;
    const m = composeTransform(rx, gy, rz, 0, yaw, 0);
    const place = (b: GeometryBucket, geo: THREE.BufferGeometry, lx: number, ly: number, lz: number, rxA = 0, ryA = 0, rzA = 0) => {
      const lm = composeTransform(lx, ly, lz, rxA, ryA, rzA);
      lm.premultiply(m);
      b.add(geo, lm, true);
    };

    place(timberB, new THREE.BoxGeometry(0.1, 1.25, 0.1), -0.78, 0.62, -0.26);
    place(timberB, new THREE.BoxGeometry(0.1, 1.25, 0.1), 0.78, 0.62, -0.26);
    place(timberB, new THREE.BoxGeometry(0.1, 1.12, 0.1), -0.78, 0.56, 0.26);
    place(timberB, new THREE.BoxGeometry(0.1, 1.12, 0.1), 0.78, 0.56, 0.26);
    place(timberB, new THREE.BoxGeometry(1.78, 0.08, 0.86), 0, 1.24, 0, 0.2, 0, 0);
    place(snowB, new THREE.BoxGeometry(1.74, 0.12, 0.82), 0, 1.33, 0, 0.2, 0, 0);

    // Stacked rows of split firewood logs
    for (let row = 0; row < 5; row++) {
      for (let col = 0; col < 7; col++) {
        const lx = -0.62 + col * 0.205 + (row % 2) * 0.04;
        const ly = 0.15 + row * 0.175;
        place(barkB, new THREE.CylinderGeometry(0.08, 0.085, 0.58, 6), lx, ly, 0, Math.PI * 0.5, 0, 0);
      }
    }

    colliders.push({
      id: `UCX_FirewoodRack_${idx + 1}`,
      kind: 'cylinder',
      center: new THREE.Vector3(rx, gy + 0.7, rz),
      radius: 0.92,
      halfHeight: 0.8,
    });
  });

  // 5) 2 Vintage Carved Wooden Directional Signposts
  const signpostPositions: [number, number][] = [
    [-3.4, 8.8],
    [3.8, -8.4],
  ];
  signpostPositions.forEach(([px, pz], idx) => {
    const gy = sampleTerrainBase(px, pz).height;
    timberB.addCylinder(0.085, 0.11, 2.75, 8, px, gy + 1.38, pz);
    timberB.addCone(0.13, 0.18, 6, px, gy + 2.82, pz);
    snowB.addSphere(0.1, 6, 5, px, gy + 2.9, pz, 1.0, 0.55, 1.0);

    // 3 pointing directional sign paddles at varied bearings
    const bearings = idx === 0 ? [0.4, 1.9, -1.1] : [-0.6, 1.3, 2.6];
    bearings.forEach((bAngle, bi) => {
      const py = gy + 2.38 - bi * 0.28;
      const sx = px + Math.cos(bAngle) * 0.36;
      const sz = pz + Math.sin(bAngle) * 0.36;
      timberB.addBox(0.76, 0.19, 0.05, sx, py, sz, 0, -bAngle, 0);
      snowB.addBox(0.7, 0.05, 0.06, sx, py + 0.11, sz, 0, -bAngle, 0);
    });

    colliders.push({
      id: `UCX_Signpost_${idx + 1}`,
      kind: 'cylinder',
      center: new THREE.Vector3(px, gy + 1.4, pz),
      radius: 0.22,
      halfHeight: 1.5,
    });
  });

  // Hero cast-iron streetlamp posts & fire-basket cages cast shadows; small firewood/signs/snowmen skip shadow pass
  const parts: Array<THREE.Mesh | null> = [
    ironB.buildMesh(shaders.materials.castIron, 'StreetFurnitureIron', true, true),
    timberB.buildMesh(shaders.materials.spruceTimber, 'StreetFurnitureTimber', false, true),
    barkB.buildMesh(shaders.materials.firBark, 'StreetFurnitureLogs', false, true),
    snowB.buildMesh(shaders.materials.snow, 'StreetFurnitureSnow', false, true),
    glassB.buildMesh(shaders.materials.frostedWindow, 'StreetLampGlass', false, false),
    goldStarB.buildMesh(shaders.materials.goldStar, 'StreetLampBulbs', false, false),
    redB.buildMesh(shaders.materials.fabricRed, 'StreetFurnitureRed', false, true),
    goldB.buildMesh(shaders.materials.fabricGold, 'StreetFurnitureGold', false, true),
    coalB.buildMesh(shaders.materials.coal, 'SnowmenCoal', false, true),
    emberB.buildMesh(shaders.materials.embers, 'FireBasketEmbers', false, false),
  ];
  for (const p of parts) {
    if (p) group.add(p);
  }

  return group;
}

// ---------------------------------------------------------------------------
// 6b. Ornate South Plaza Entrance Archway ("WINTERMARKT 1898")
// ---------------------------------------------------------------------------

function buildEntranceArchway(
  shaders: TSLShaderBundle,
  iceMat: THREE.MeshStandardNodeMaterial,
  colliders: StaticCollider[],
  lanternLights: THREE.PointLight[],
): THREE.Group {
  const group = new THREE.Group();
  group.name = 'SouthEntranceArchway';

  const archZ = 11.2;
  const gy = sampleTerrainBase(0, archZ).height;
  group.position.set(0, gy, archZ);

  const rng = createRng(189899);
  const timberB = new GeometryBucket();
  const roofB = new GeometryBucket();
  const plinthB = new GeometryBucket();
  const snowB = new GeometryBucket();
  const ironB = new GeometryBucket();
  const brassB = new GeometryBucket();
  const needleB = new GeometryBucket();
  const redB = new GeometryBucket();
  const goldB = new GeometryBucket();
  const glassB = new GeometryBucket();
  const glowB = new GeometryBucket();
  const iceB = new GeometryBucket();

  // Wide clear span x ∈ [-3.0, 3.0], vertical clearance >= 4.45m, 3.3m north of spawn (0, 0, 14.5)
  const pierX = 3.48;
  const beamBottomY = 4.82;
  const beamCenterY = 5.0;
  const upperBeamY = 5.82;

  // 1) Twin Stone-Plinth & Paired Timber Pier Towers (x = ±3.48)
  for (const sx of [-1, 1]) {
    const px = sx * pierX;
    const pierGy = sampleTerrainBase(px, archZ).height - gy;

    // Rusticated stepped stone plinth base + beveled cap
    plinthB.addBox(0.76, 0.78, 0.88, px, pierGy + 0.34, 0);
    plinthB.addBox(0.84, 0.12, 0.96, px, pierGy + 0.76, 0);
    // Snow cushion resting on plinth ledge & organic snowdrift collar around stone base
    snowB.addBox(0.82, 0.08, 0.92, px, pierGy + 0.85, 0);
    addOrganicSnowbankLine(snowB, px - 0.36, pierGy, 0.48, px + 0.36, pierGy, 0.48, 2, 0.36, 0.26, rng);
    addOrganicSnowbankLine(snowB, px - 0.36, pierGy, -0.48, px + 0.36, pierGy, -0.48, 2, 0.36, 0.26, rng);
    snowB.addSphere(0.32, 7, 5, px + sx * 0.44, pierGy + 0.06, 0, 1.05, 0.68, 1.55);

    // Paired heavy chamfered spruce timber pier columns (front & rear at z = ±0.24)
    for (const sz of [-0.24, 0.24]) {
      timberB.addBox(0.24, upperBeamY - 0.72, 0.24, px, (upperBeamY + 0.72) * 0.5, sz);
      // Forged wrought-iron strap collars with brass corner bosses
      for (const strapY of [1.28, 2.75, 4.32]) {
        ironB.addBox(0.28, 0.07, 0.28, px, strapY, sz);
        brassB.addSphere(0.024, 5, 4, px, strapY, sz + (sz > 0 ? 0.145 : -0.145));
      }
    }
    // Horizontal cross-ties & decorative diagonal timber lattice between front & rear pier posts
    for (const ty of [1.85, 3.15, 4.45]) {
      timberB.addBox(0.18, 0.16, 0.68, px, ty, 0);
    }
    timberB.addBox(0.11, 1.12, 0.11, px, 2.5, 0, 0.42, 0, 0);
    timberB.addBox(0.11, 1.12, 0.11, px, 2.5, 0, -0.42, 0, 0);
    timberB.addBox(0.11, 1.12, 0.11, px, 3.8, 0, 0.42, 0, 0);
    timberB.addBox(0.11, 1.12, 0.11, px, 3.8, 0, -0.42, 0, 0);

    // Upper corner timber knee-braces + wrought-iron arch scroll spandrels (strictly above y = 4.02m)
    timberB.addBox(0.14, 0.76, 0.18, px - sx * 0.38, beamBottomY - 0.22, 0, 0, 0, sx * 0.86);
    ironB.addTorus(0.19, 0.022, 5, 12, px - sx * 0.26, beamBottomY - 0.18, 0.14);
    ironB.addTorus(0.19, 0.022, 5, 12, px - sx * 0.26, beamBottomY - 0.18, -0.14);

    // Spiraling evergreen garlands wrapping upper pier shafts
    for (let gi = 0; gi < 8; gi++) {
      const f = gi / 7;
      const a = f * Math.PI * 3.0 + (sx > 0 ? 0 : Math.PI);
      const gyWrap = 1.45 + f * 2.85;
      needleB.addSphere(0.12, 6, 5, px + Math.cos(a) * 0.24, gyWrap, Math.sin(a) * 0.36, 1.0, 0.8, 1.0);
    }

    // Twin Flanking Gable Wreaths with Crimson Velvet Bows mounted beside the main header sign
    addFestiveWreath(needleB, redB, goldB, px, 5.4, 0.42, 0.24, 1);
    addFestiveWreath(needleB, redB, goldB, px, 5.4, -0.42, 0.24, -1);

    // Twin Wrought-Iron Side Lantern Globes mounted on scrolled brackets facing approaching visitors
    const lanX = px - sx * 0.22; // x = ±3.26 (completely outside x ∈ [-3.0, 3.0] clear opening!)
    const lanY = 3.38;
    const lanZ = 0.58;
    // Forged wrought-iron scrolled wall bracket
    ironB.addBox(0.055, 0.62, 0.06, lanX, lanY + 0.12, 0.34);
    ironB.addBox(0.05, 0.05, 0.42, lanX, lanY + 0.38, 0.48);
    ironB.addBox(0.045, 0.46, 0.045, lanX, lanY + 0.16, 0.48, -0.68, 0, 0);
    ironB.addTorus(0.1, 0.018, 5, 10, lanX, lanY + 0.26, 0.45, 0, Math.PI * 0.5, 0);
    // Hexagonal iron-and-brass lantern globe + glowing warm core + snow-capped peaked roof
    ironB.addCylinder(0.02, 0.02, 0.14, 6, lanX, lanY + 0.32, lanZ);
    ironB.addCone(0.24, 0.18, 6, lanX, lanY + 0.2, lanZ);
    snowB.addCone(0.21, 0.1, 6, lanX, lanY + 0.27, lanZ);
    glassB.addCylinder(0.18, 0.12, 0.36, 6, lanX, lanY - 0.05, lanZ);
    glowB.addSphere(0.082, 7, 6, lanX, lanY - 0.05, lanZ);
    brassB.addTorus(0.19, 0.018, 5, 12, lanX, lanY + 0.12, lanZ, Math.PI * 0.5, 0, 0);
    brassB.addTorus(0.13, 0.016, 5, 12, lanX, lanY - 0.23, lanZ, Math.PI * 0.5, 0, 0);
    for (let m = 0; m < 6; m++) {
      const ma = (m / 6) * Math.PI * 2;
      ironB.addBox(0.018, 0.38, 0.018, lanX + Math.cos(ma) * 0.16, lanY - 0.05, lanZ + Math.sin(ma) * 0.16);
    }

    // Warm entrance lantern PointLight (harvested into virtual light pool by App.ts)
    const archLight = new THREE.PointLight(0xffbd64, 13.5, 14.5, 1.6);
    archLight.name = sx < 0 ? 'EntranceArchLantern_W' : 'EntranceArchLantern_E';
    archLight.position.set(lanX, lanY - 0.06, lanZ + 0.08);
    archLight.castShadow = false;
    group.add(archLight);
    lanternLights.push(archLight);

    // Side post collider (inner face at |x| = 3.48 - 0.46 = 3.02m -> clear span x ∈ [-3.0, 3.0]!)
    colliders.push({
      id: sx < 0 ? 'UCX_EntranceArch_West' : 'UCX_EntranceArch_East',
      kind: 'cylinder',
      center: new THREE.Vector3(px, gy + 2.2, archZ),
      radius: 0.46,
      halfHeight: 2.4,
    });
  }

  // 2) Grand Spanning Cross-Beams & Wrought-Iron Scrollwork Header Truss
  timberB.addBox(8.05, 0.34, 0.72, 0, beamCenterY, 0);
  timberB.addBox(8.2, 0.22, 0.68, 0, upperBeamY, 0);
  // Decorative vertical header mullions & wrought-iron filigree flanking the wooden sign
  for (const mx of [-2.55, 2.55]) {
    timberB.addBox(0.16, upperBeamY - beamCenterY, 0.22, mx, (beamCenterY + upperBeamY) * 0.5, 0);
    ironB.addTorus(0.16, 0.022, 5, 10, mx + (mx < 0 ? -0.35 : 0.35), (beamCenterY + upperBeamY) * 0.5, 0);
  }
  // Forged iron tie-rod accent across the beam face
  ironB.addBox(7.8, 0.05, 0.05, 0, beamCenterY, 0.38);
  ironB.addBox(7.8, 0.05, 0.05, 0, beamCenterY, -0.38);

  // 3) Steeply Pitched Snow-Draped Alpine Beam Roof with Scalloped Eaves & Crystalline Icicles
  const roofW = 8.65;
  const halfRoofD = 0.98;
  const roofEaveY = upperBeamY + 0.04;
  const roofRise = 0.88;
  const slopeLen = Math.hypot(halfRoofD, roofRise);
  const slopeAngle = Math.atan2(roofRise, halfRoofD);

  for (const sz of [-1, 1]) {
    roofB.addBox(
      roofW,
      0.14,
      slopeLen,
      0,
      roofEaveY + roofRise * 0.5,
      sz * (halfRoofD * 0.5),
      sz * slopeAngle,
      0,
      0,
    );
    snowB.addBox(
      roofW + 0.14,
      0.22,
      slopeLen + 0.14,
      0,
      roofEaveY + roofRise * 0.5 + 0.15,
      sz * (halfRoofD * 0.5 + 0.03),
      sz * slopeAngle,
      0,
      0,
    );
    // Scalloped horizontal eave fascia & pendant trim
    timberB.addBox(roofW + 0.06, 0.15, 0.08, 0, roofEaveY - 0.04, sz * (halfRoofD - 0.04));
    for (let si = 0; si < 18; si++) {
      const scX = -roofW * 0.46 + (si / 17) * (roofW * 0.92);
      timberB.addCylinder(0.06, 0.06, 0.05, 7, scX, roofEaveY - 0.14, sz * (halfRoofD - 0.02), Math.PI * 0.5, 0, 0);
    }
    // Overhanging exposed timber rafter tails
    for (let ri = 0; ri < 9; ri++) {
      const rx = -roofW * 0.44 + (ri / 8) * (roofW * 0.88);
      timberB.addBox(0.11, 0.14, 0.48, rx, roofEaveY - 0.02, sz * (halfRoofD - 0.18), sz * slopeAngle * 0.55, 0, 0);
    }
    // Crystalline hanging icicle clusters shimmering along both archway roof eaves
    addIcicleClusterLine(
      iceB,
      -roofW * 0.47,
      roofEaveY + 0.03,
      sz * (halfRoofD + 0.04),
      roofW * 0.47,
      roofEaveY + 0.03,
      sz * (halfRoofD + 0.04),
      9,
      0.15,
      0.38,
      rng,
    );
  }
  // Ridge timber beam, snow crest & ornate wrought-iron finial spires
  timberB.addBox(roofW + 0.18, 0.2, 0.2, 0, roofEaveY + roofRise + 0.03, 0);
  snowB.addBox(roofW + 0.14, 0.2, 0.34, 0, roofEaveY + roofRise + 0.22, 0);
  for (const fx of [-roofW * 0.48, 0, roofW * 0.48]) {
    ironB.addCylinder(0.022, 0.042, 0.48, 7, fx, roofEaveY + roofRise + 0.46, 0);
    brassB.addSphere(0.068, 7, 5, fx, roofEaveY + roofRise + 0.72, 0);
  }
  // Gable end triangular infills at x = ±(roofW/2 - 0.25)
  const archGableShape = new THREE.Shape();
  archGableShape.moveTo(-halfRoofD * 0.88, 0);
  archGableShape.lineTo(halfRoofD * 0.88, 0);
  archGableShape.lineTo(0, roofRise);
  archGableShape.closePath();
  for (const sx of [-1, 1]) {
    const gGeo = new THREE.ExtrudeGeometry(archGableShape, { depth: 0.12, bevelEnabled: false });
    gGeo.rotateY(Math.PI * 0.5);
    timberB.add(gGeo, composeTransform(sx * (pierX + 0.34) - 0.06, roofEaveY, 0), true);
  }

  // 4) Vintage Painted "WINTERMARKT 1898" Wooden Header Sign (double-sided, 1 shared signMat!)
  const signW = 4.6;
  const signH = 0.88;
  const signY = 5.4;
  const signZ = 0.34;
  timberB.addBox(signW + 0.2, signH + 0.18, 0.62, 0, signY, 0);
  snowB.addBox(signW + 0.18, 0.08, 0.18, 0, signY + signH * 0.5 + 0.1, signZ);
  snowB.addBox(signW + 0.18, 0.08, 0.18, 0, signY + signH * 0.5 + 0.1, -signZ);
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      brassB.addBox(0.12, 0.12, 0.72, sx * (signW * 0.5 + 0.05), signY + sy * (signH * 0.5 + 0.04), 0);
    }
  }
  const archSignMat = shaders.createSignMaterial(
    'WINTERMARKT 1898',
    'Historischer Weihnachtsmarkt · Willkommen',
  );
  const frontSign = new THREE.Mesh(new THREE.PlaneGeometry(signW, signH), archSignMat);
  frontSign.name = 'EntranceArch_Sign_Front';
  frontSign.position.set(0, signY, signZ + 0.015);
  frontSign.castShadow = false;
  frontSign.receiveShadow = true;
  group.add(frontSign);

  const backSign = new THREE.Mesh(new THREE.PlaneGeometry(signW, signH), archSignMat);
  backSign.name = 'EntranceArch_Sign_Back';
  backSign.position.set(0, signY, -(signZ + 0.015));
  backSign.rotation.y = Math.PI;
  backSign.castShadow = false;
  backSign.receiveShadow = true;
  group.add(backSign);

  // 5) Hanging Evergreen Swags & Crimson Velvet Bows along Archway Header (clears >= 4.44m!)
  for (const sz of [-1, 1] as const) {
    const swagPts = 17;
    for (let gi = 0; gi < swagPts; gi++) {
      const f = gi / (swagPts - 1);
      const gx = -3.28 + f * 6.56;
      // Triple festive scalloped catenary swag staying >= 4.44m above ground
      const sag = Math.abs(Math.sin(f * Math.PI * 3.0)) * 0.15;
      const gySwag = beamCenterY - 0.12 - sag;
      needleB.addSphere(0.16, 6, 5, gx, gySwag, sz * 0.39, 1.32, 0.85, 0.88);
      if (gi % 2 === 1) {
        goldB.addSphere(0.055, 6, 5, gx, gySwag - 0.06, sz * 0.49);
      }
      if (gi === 0 || gi === 5 || gi === 11 || gi === 16) {
        addCrimsonVelvetBow(redB, gx, gySwag + 0.02, sz * 0.5, 1.05, sz);
      }
    }
  }

  // Finalize archway meshes (all merge cleanly into existing global material batches!)
  const archParts: Array<THREE.Mesh | null> = [
    timberB.buildMesh(shaders.materials.spruceTimber, 'EntranceArch_Timber', true, true),
    roofB.buildMesh(shaders.materials.shingleRoof, 'EntranceArch_Roof', true, true),
    plinthB.buildMesh(shaders.materials.gravelBallast, 'EntranceArch_Plinths', false, true),
    snowB.buildMesh(shaders.materials.snow, 'EntranceArch_Snow', false, true),
    ironB.buildMesh(shaders.materials.castIron, 'EntranceArch_Iron', false, true),
    brassB.buildMesh(shaders.materials.brushedBrass, 'EntranceArch_Brass', false, true),
    needleB.buildMesh(shaders.materials.firNeedles, 'EntranceArch_Garlands', false, true),
    redB.buildMesh(shaders.materials.fabricRed, 'EntranceArch_Bows', false, true),
    goldB.buildMesh(shaders.materials.fabricGold, 'EntranceArch_GoldTrim', false, true),
    glassB.buildMesh(shaders.materials.frostedWindow, 'EntranceArch_LanternGlass', false, false),
    glowB.buildMesh(shaders.materials.goldStar, 'EntranceArch_LanternGlow', false, false),
    iceB.buildMesh(iceMat, 'EntranceArch_Icicles', false, true),
  ];
  for (const p of archParts) {
    if (p) group.add(p);
  }

  return group;
}

// ---------------------------------------------------------------------------
// 7. Procedural Vintage Steam Train (0-4-0T Locomotive + Tender + Carriage)
// ---------------------------------------------------------------------------

function buildSpokedWheelGroup(
  name: string,
  radius: number,
  x: number,
  y: number,
  z: number,
  isLeft: boolean,
  hasCrankPin: boolean,
  crankRadius: number,
  shaders: TSLShaderBundle,
  crimsonMat: THREE.Material,
): THREE.Group {
  const wheel = new THREE.Group();
  wheel.name = name;
  // Exact axle pivot at (x, y, z) so rotation.x rolls the wheel smoothly on the rail!
  wheel.position.set(x, y, z);

  const rimB = new GeometryBucket();
  const steelB = new GeometryBucket();
  const brassB = new GeometryBucket();

  const flangeOffset = isLeft ? -0.028 : 0.028;
  const spokeCount = 10;

  // Polished steel wheel tire & inner rail flange
  steelB.addCylinder(radius, radius, 0.068, 22, 0, 0, 0, 0, 0, Math.PI * 0.5);
  steelB.addCylinder(radius + 0.026, radius + 0.026, 0.016, 22, flangeOffset, 0, 0, 0, 0, Math.PI * 0.5);

  // Crimson wheel center rim, central axle boss & crescent counterweight
  rimB.addTorus(radius - 0.048, 0.036, 7, 20, 0, 0, 0, 0, Math.PI * 0.5, 0);
  rimB.addCylinder(0.095, 0.095, 0.088, 12, 0, 0, 0, 0, 0, Math.PI * 0.5);
  rimB.addBox(0.056, radius * 0.34, radius * 0.72, 0, -radius * 0.62, 0);

  // 10 crisp radial spokes
  for (let i = 0; i < spokeCount; i++) {
    const a = (i / spokeCount) * Math.PI * 2;
    rimB.addBox(0.032, radius * 0.84, 0.026, 0, Math.cos(a) * radius * 0.44, Math.sin(a) * radius * 0.44, a, 0, 0);
  }

  // Brass axle cap & crank pin (at +Y = crankRadius on wheel outer face)
  const outSign = isLeft ? 1 : -1;
  brassB.addCylinder(0.052, 0.056, 0.035, 10, outSign * 0.052, 0, 0, 0, 0, Math.PI * 0.5);
  if (hasCrankPin) {
    brassB.addCylinder(
      0.032,
      0.032,
      0.11,
      8,
      outSign * 0.072,
      crankRadius,
      0,
      0,
      0,
      Math.PI * 0.5,
    );
  }

  const mSteel = steelB.buildMesh(shaders.materials.steelRail, `${name}_Tire`, false, true);
  const mRim = rimB.buildMesh(crimsonMat, `${name}_Spokes`, false, true);
  const mBrass = brassB.buildMesh(shaders.materials.brushedBrass, `${name}_Hub`, false, true);
  if (mSteel) wheel.add(mSteel);
  if (mRim) wheel.add(mRim);
  if (mBrass) wheel.add(mBrass);

  return wheel;
}

export function buildProceduralTrain(shaders: TSLShaderBundle): TrainSockets {
  const root = new THREE.Group();
  root.name = 'SteamTrainRoot';

  const wheelRadius = 0.42;
  const crankRadius = 0.2;
  const halfGauge = 0.375;

  // Vintage heritage locomotive enamel NodeMaterials (forest green & deep crimson)
  const locoGreenMat = shaders.createBaubleMaterial(0x143d2c, 0.28);
  const locoCrimsonMat = shaders.createBaubleMaterial(0x7c141d, 0.3);

  // =========================================================================
  // 1) LOCOMOTIVE — 0-4-0T Vintage Holiday Steam Tank Engine (~4.6m, +Z fwd)
  // =========================================================================
  const locomotive = new THREE.Group();
  locomotive.name = 'Locomotive';
  root.add(locomotive);

  const ironB = new GeometryBucket();
  const steelB = new GeometryBucket();
  const greenB = new GeometryBucket();
  const crimsonB = new GeometryBucket();
  const brassB = new GeometryBucket();
  const timberB = new GeometryBucket();
  const needleB = new GeometryBucket();
  const redB = new GeometryBucket();
  const snowB = new GeometryBucket();
  const windowB = new GeometryBucket();
  const glowB = new GeometryBucket();

  // Main iron chassis sideframes & running boards (y = 0.86m)
  ironB.addBox(0.84, 0.28, 4.05, 0, 0.62, 0.02);
  ironB.addBox(1.44, 0.08, 4.18, 0, 0.88, 0.02);

  // Crimson front & rear buffer beams with twin spring-loaded polished steel buffers & front coupler hook
  crimsonB.addBox(1.52, 0.28, 0.16, 0, 0.68, 2.04);
  crimsonB.addBox(1.52, 0.28, 0.16, 0, 0.68, -2.02);
  for (const sx of [-0.52, 0.52]) {
    // Front twin steel buffers: bolted cast-iron housing sleeve + steel plunger + spring collar + domed steel head plate
    ironB.addCylinder(0.068, 0.088, 0.11, 10, sx, 0.68, 2.16, Math.PI * 0.5, 0, 0);
    steelB.addCylinder(0.044, 0.048, 0.16, 10, sx, 0.68, 2.26, Math.PI * 0.5, 0, 0);
    steelB.addTorus(0.056, 0.012, 5, 10, sx, 0.68, 2.22);
    steelB.addCylinder(0.118, 0.112, 0.036, 14, sx, 0.68, 2.345, Math.PI * 0.5, 0, 0);
    steelB.addSphere(0.112, 10, 6, sx, 0.68, 2.355, 1.0, 1.0, 0.24);
    // Rear twin steel buffers
    ironB.addCylinder(0.062, 0.082, 0.1, 10, sx, 0.68, -2.14, Math.PI * 0.5, 0, 0);
    steelB.addCylinder(0.042, 0.045, 0.14, 10, sx, 0.68, -2.23, Math.PI * 0.5, 0, 0);
    steelB.addCylinder(0.11, 0.106, 0.032, 12, sx, 0.68, -2.3, Math.PI * 0.5, 0, 0);
  }
  // Center front polished steel draw-hook & hanging coupling chain links
  steelB.addBox(0.06, 0.12, 0.16, 0, 0.68, 2.18);
  steelB.addTorus(0.052, 0.014, 5, 10, 0, 0.6, 2.24, 0, Math.PI * 0.5, 0);
  steelB.addTorus(0.045, 0.012, 5, 10, 0, 0.53, 2.24);
  // Coupling link bar at rear
  ironB.addBox(0.1, 0.08, 0.42, 0, 0.62, -2.22);

  // Front ribbed cast-iron cowcatcher (z = +2.05 to +2.48)
  ironB.addBox(1.36, 0.07, 0.14, 0, 0.14, 2.18);
  for (let ri = -4; ri <= 4; ri++) {
    const rx = ri * 0.15;
    const tipZ = 2.46 - Math.abs(ri) * 0.055;
    ironB.addBox(0.045, 0.56, 0.045, rx, 0.36, (2.08 + tipZ) * 0.5, -0.58, 0, 0);
  }

  // Dark forest-green riveted boiler barrel (z = -0.62 to +1.25, radius = 0.52m, center y = 1.44m)
  greenB.addCylinder(0.52, 0.52, 1.92, 18, 0, 1.44, 0.31, Math.PI * 0.5, 0, 0);

  // 4 Brushed brass boiler bands
  for (const bz of [-0.45, 0.12, 0.68, 1.24]) {
    brassB.addTorus(0.526, 0.024, 7, 22, 0, 1.44, bz);
  }

  // Side pannier/wing water tanks (classic 0-4-0T profile) with brass handrails
  for (const sx of [-1, 1]) {
    greenB.addBox(0.28, 0.72, 1.66, sx * 0.56, 1.26, 0.25);
    crimsonB.addBox(0.3, 0.1, 1.68, sx * 0.56, 1.56, 0.25);
    brassB.addCylinder(0.018, 0.018, 2.28, 6, sx * 0.64, 1.68, 0.64, Math.PI * 0.5, 0, 0);
    // Tank water filler hatches
    brassB.addCylinder(0.1, 0.11, 0.09, 10, sx * 0.56, 1.66, 0.85);
  }

  // Cast-iron Smokebox (z = +1.25 to +1.96, radius = 0.55m)
  ironB.addCylinder(0.55, 0.55, 0.72, 18, 0, 1.44, 1.61, Math.PI * 0.5, 0, 0);
  // Domed smokebox front door + brass locking dart handles
  ironB.addSphere(0.46, 12, 8, 0, 1.44, 1.95, 1.0, 1.0, 0.24);
  brassB.addCylinder(0.04, 0.04, 0.08, 8, 0, 1.44, 2.06, Math.PI * 0.5, 0, 0);
  brassB.addBox(0.28, 0.032, 0.032, 0, 1.44, 2.09, 0, 0, 0.35);

  // Festive Holiday Pine Wreath + Red Velvet Bow on smokebox front!
  for (let wi = 0; wi < 12; wi++) {
    const a = (wi / 12) * Math.PI * 2;
    needleB.addSphere(0.085, 6, 5, Math.cos(a) * 0.35, 1.44 + Math.sin(a) * 0.35, 2.02);
  }
  redB.addBox(0.22, 0.12, 0.07, 0, 1.76, 2.07);
  redB.addBox(0.07, 0.2, 0.05, -0.05, 1.66, 2.07, 0, 0, 0.22);
  redB.addBox(0.07, 0.2, 0.05, 0.05, 1.66, 2.07, 0, 0, -0.22);

  // Flared Cast-Iron Smokestack + brass crown rim + Socket_Chimney
  ironB.addCylinder(0.14, 0.16, 0.72, 14, 0, 2.24, 1.62);
  ironB.addCylinder(0.24, 0.14, 0.28, 14, 0, 2.72, 1.62);
  brassB.addTorus(0.24, 0.03, 7, 16, 0, 2.86, 1.62, Math.PI * 0.5, 0, 0);
  const chimney = new THREE.Object3D();
  chimney.name = 'Socket_Chimney';
  chimney.position.set(0, 2.9, 1.62);
  locomotive.add(chimney);

  // Brushed brass Steam Dome + painted Sand Dome + ornate Ramsbottom brass boiler safety valves & whistle
  brassB.addCylinder(0.22, 0.24, 0.38, 14, 0, 2.04, 0.62);
  brassB.addSphere(0.22, 12, 8, 0, 2.23, 0.62);
  greenB.addCylinder(0.21, 0.24, 0.3, 14, 0, 2.01, -0.08);
  brassB.addSphere(0.2, 10, 6, 0, 2.16, -0.08, 1.0, 0.45, 1.0);
  // Flanged brass safety valve pedestal + twin Ramsbottom relief columns + coiled spring collars + balance lever
  brassB.addCylinder(0.13, 0.16, 0.09, 12, 0, 1.98, -0.44);
  brassB.addTorus(0.145, 0.016, 6, 14, 0, 1.95, -0.44, Math.PI * 0.5, 0, 0);
  for (const sx of [-0.072, 0.072]) {
    brassB.addCylinder(0.036, 0.044, 0.32, 10, sx, 2.16, -0.44);
    brassB.addTorus(0.045, 0.011, 5, 10, sx, 2.11, -0.44, Math.PI * 0.5, 0, 0);
    brassB.addTorus(0.042, 0.011, 5, 10, sx, 2.21, -0.44, Math.PI * 0.5, 0, 0);
    brassB.addSphere(0.04, 8, 6, sx, 2.33, -0.44);
  }
  // Central brass balance lever bar & vertical tension spring column linking both safety valves
  brassB.addBox(0.24, 0.024, 0.028, 0, 2.35, -0.44);
  steelB.addCylinder(0.018, 0.018, 0.28, 8, 0, 2.18, -0.44);
  // Flared brass heritage steam whistle mounted just ahead of cab spectacle plate
  brassB.addCylinder(0.024, 0.028, 0.24, 8, -0.18, 2.12, -0.56);
  brassB.addSphere(0.028, 7, 5, -0.18, 2.25, -0.56);

  // Large Warm Brass Parabolic Headlamp (`Socket_Headlamp`) with convex glowing lens glass atop front smokebox
  brassB.addBox(0.24, 0.14, 0.26, 0, 1.98, 1.98);
  brassB.addCylinder(0.19, 0.165, 0.28, 16, 0, 2.14, 2.0, Math.PI * 0.5, 0, 0);
  // Vented brass lamp chimney crown atop headlamp barrel
  brassB.addCylinder(0.055, 0.065, 0.09, 10, 0, 2.35, 2.0);
  brassB.addCone(0.082, 0.055, 10, 0, 2.41, 2.0);
  // Heavy brushed-brass front bezel ring & recessed parabolic reflector lip
  brassB.addTorus(0.184, 0.026, 7, 18, 0, 2.14, 2.135);
  brassB.addTorus(0.165, 0.014, 5, 16, 0, 2.14, 2.155);
  // Glowing convex parabolic headlamp lens glass dome (scale local Y dome depth 0.48, then tilt +Y -> +Z!)
  const lensDomeGeo = new THREE.SphereGeometry(0.164, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.46);
  glowB.add(lensDomeGeo, composeTransform(0, 2.14, 2.115, Math.PI * 0.5, 0, 0, 1.0, 0.48, 1.0), true);
  const headlamp = new THREE.Object3D();
  headlamp.name = 'Socket_Headlamp';
  headlamp.position.set(0, 2.14, 2.2);
  locomotive.add(headlamp);

  // Open Engineer's Cab (z = -0.64 to -1.94) with spectacle windows & arched roof
  greenB.addBox(1.42, 1.66, 0.14, 0, 1.72, -0.66); // front cab spectacle plate
  for (const sx of [-1, 1]) {
    // Side lower cab sheets + rear cab corner stanchions
    greenB.addBox(0.1, 0.72, 1.26, sx * 0.66, 1.24, -1.3);
    crimsonB.addBox(0.12, 0.09, 1.28, sx * 0.66, 1.62, -1.3);
    ironB.addCylinder(0.035, 0.035, 1.02, 8, sx * 0.66, 2.1, -1.86);
    // Brass-rimmed round spectacle windows
    brassB.addTorus(0.18, 0.028, 6, 14, sx * 0.38, 2.12, -0.59);
    windowB.addCylinder(0.16, 0.16, 0.16, 12, sx * 0.38, 2.12, -0.66, Math.PI * 0.5, 0, 0);
  }
  // Arched overhanging cab roof (hollow underside so open cab & firebox stay fully visible!)
  timberB.addBox(1.66, 0.08, 1.56, 0, 2.6, -1.32);
  ironB.addBox(0.92, 0.08, 1.62, -0.42, 2.71, -1.32, 0, 0, 0.22);
  ironB.addBox(0.92, 0.08, 1.62, 0.42, 2.71, -1.32, 0, 0, -0.22);
  ironB.addBox(0.46, 0.09, 1.62, 0, 2.8, -1.32);
  snowB.addBox(1.48, 0.07, 1.44, 0, 2.86, -1.32);
  // Cab floor & brass throttle lever
  timberB.addBox(1.36, 0.08, 1.26, 0, 0.92, -1.3);
  brassB.addCylinder(0.02, 0.02, 0.55, 6, 0.24, 1.56, -0.82, 0.45, 0, 0);

  // Glowing Firebox Grate inside cab front (`Socket_Firebox` + live embers)
  ironB.addBox(0.68, 0.62, 0.22, 0, 1.26, -0.76);
  const fireboxEmbers = new THREE.Mesh(
    new THREE.BoxGeometry(0.42, 0.34, 0.12),
    shaders.materials.embers,
  );
  fireboxEmbers.name = 'FireboxEmberGrate';
  fireboxEmbers.position.set(0, 1.24, -0.86);
  fireboxEmbers.castShadow = false;
  fireboxEmbers.receiveShadow = false;
  locomotive.add(fireboxEmbers);
  const firebox = new THREE.Object3D();
  firebox.name = 'Socket_Firebox';
  firebox.position.set(0, 1.24, -0.9);
  locomotive.add(firebox);

  // Twin Front Steam Cylinders (`Socket_Cylinder_L`, `Socket_Cylinder_R`) + slidebars
  for (const sx of [-1, 1]) {
    ironB.addCylinder(0.21, 0.21, 0.64, 12, sx * 0.54, 0.44, 1.54, Math.PI * 0.5, 0, 0);
    brassB.addCylinder(0.22, 0.22, 0.05, 12, sx * 0.54, 0.44, 1.87, Math.PI * 0.5, 0, 0);
    brassB.addCylinder(0.22, 0.22, 0.05, 12, sx * 0.54, 0.44, 1.21, Math.PI * 0.5, 0, 0);
    // Fixed piston slidebar leading toward front wheel
    ironB.addBox(0.05, 0.05, 0.54, sx * 0.5, 0.44, 1.02);
  }
  const cylinderL = new THREE.Object3D();
  cylinderL.name = 'Socket_Cylinder_L';
  cylinderL.position.set(0.66, 0.34, 1.54);
  locomotive.add(cylinderL);

  const cylinderR = new THREE.Object3D();
  cylinderR.name = 'Socket_Cylinder_R';
  cylinderR.position.set(-0.66, 0.34, 1.54);
  locomotive.add(cylinderR);

  // Finalize static locomotive body meshes (main boiler/chassis/cab cast shadows; small trim/wreath/brass skip)
  const headlampLensMat = createParabolicHeadlampLensMaterial(shaders);
  const locoParts: Array<THREE.Mesh | null> = [
    ironB.buildMesh(shaders.materials.castIron, 'LocoIronBody', true, true),
    steelB.buildMesh(shaders.materials.steelRail, 'LocoSteelBuffers', false, true),
    greenB.buildMesh(locoGreenMat, 'LocoGreenBoiler', true, true),
    crimsonB.buildMesh(locoCrimsonMat, 'LocoCrimsonTrim', false, true),
    brassB.buildMesh(shaders.materials.brushedBrass, 'LocoBrassFittings', false, true),
    timberB.buildMesh(shaders.materials.spruceTimber, 'LocoCabTimber', true, true),
    needleB.buildMesh(shaders.materials.firNeedles, 'LocoHolidayWreath', false, true),
    redB.buildMesh(shaders.materials.fabricRed, 'LocoWreathBow', false, true),
    snowB.buildMesh(shaders.materials.snow, 'LocoRoofSnow', false, true),
    windowB.buildMesh(shaders.materials.frostedWindow, 'LocoCabWindows', false, false),
    glowB.buildMesh(headlampLensMat, 'LocoHeadlampLens', false, false),
  ];
  for (const p of locoParts) {
    if (p) {
      p.updateMatrix();
      p.matrixAutoUpdate = false;
      locomotive.add(p);
    }
  }

  // 4 Spoked Driving Wheels (radius = 0.42m, exact axle pivot at y = 0.42m, x = ±0.375m)
  // Convention: +X is left when facing +Z (Three.js right-handed Y-up: fwd=+Z, up=+Y => left=+X, right=-X)
  const wheelFL = buildSpokedWheelGroup('Wheel_FL', wheelRadius, halfGauge, wheelRadius, 0.82, true, true, crankRadius, shaders, locoCrimsonMat);
  const wheelFR = buildSpokedWheelGroup('Wheel_FR', wheelRadius, -halfGauge, wheelRadius, 0.82, false, true, crankRadius, shaders, locoCrimsonMat);
  const wheelRL = buildSpokedWheelGroup('Wheel_RL', wheelRadius, halfGauge, wheelRadius, -0.82, true, true, crankRadius, shaders, locoCrimsonMat);
  const wheelRR = buildSpokedWheelGroup('Wheel_RR', wheelRadius, -halfGauge, wheelRadius, -0.82, false, true, crankRadius, shaders, locoCrimsonMat);
  locomotive.add(wheelFL, wheelFR, wheelRL, wheelRR);

  // Articulated Polished Steel Coupling/Connecting Rods (`Rod_L`, `Rod_R`)
  const buildCouplingRod = (name: string, xPos: number): THREE.Group => {
    const rod = new THREE.Group();
    rod.name = name;
    rod.position.set(xPos, wheelRadius, 0);
    const rb = new GeometryBucket();
    const bb = new GeometryBucket();
    // Main fluted steel coupling bar linking front (z=+0.82) & rear (z=-0.82) crank pins
    rb.addBox(0.034, 0.072, 1.76, 0, 0, 0);
    // Bearing end bosses + brass lubrication cups at both crank pin ends
    for (const rz of [-0.82, 0.82]) {
      rb.addCylinder(0.058, 0.058, 0.044, 10, 0, 0, rz, 0, 0, Math.PI * 0.5);
      bb.addCylinder(0.022, 0.022, 0.05, 6, 0, 0.07, rz);
    }
    const rm = rb.buildMesh(shaders.materials.steelRail, `${name}_Bar`, false, true);
    const bm = bb.buildMesh(shaders.materials.brushedBrass, `${name}_Cups`, false, true);
    if (rm) rod.add(rm);
    if (bm) rod.add(bm);
    return rod;
  };
  const rodL = buildCouplingRod('Rod_L', halfGauge + 0.095);
  const rodR = buildCouplingRod('Rod_R', -(halfGauge + 0.095));
  locomotive.add(rodL, rodR);

  // =========================================================================
  // 2) COAL TENDER — Coupled Open Iron Tender (~2.4m) with Coal Mound & 4 Wheels
  // =========================================================================
  const tender = new THREE.Group();
  tender.name = 'CoalTender';
  tender.position.set(0, 0, -3.55);
  root.add(tender);

  const tIronB = new GeometryBucket();
  const tGreenB = new GeometryBucket();
  const tCrimsonB = new GeometryBucket();
  const tBrassB = new GeometryBucket();
  const tCoalB = new GeometryBucket();

  // Chassis, buffer beams & couplers
  tIronB.addBox(1.36, 0.24, 2.26, 0, 0.62, 0);
  tCrimsonB.addBox(1.44, 0.24, 0.14, 0, 0.64, 1.16);
  tCrimsonB.addBox(1.44, 0.24, 0.14, 0, 0.64, -1.16);
  tIronB.addBox(0.1, 0.08, 0.34, 0, 0.62, 1.32);
  tIronB.addBox(0.1, 0.08, 0.34, 0, 0.62, -1.32);

  // Open riveted tender bunker walls with flared top rim
  tGreenB.addBox(1.34, 0.92, 2.08, 0, 1.2, 0);
  tIronB.addBox(1.44, 0.1, 2.18, 0, 1.68, 0);
  tCrimsonB.addBox(1.38, 0.09, 2.12, 0, 1.18, 0);
  for (const sx of [-0.7, 0.7]) {
    tBrassB.addCylinder(0.016, 0.016, 0.72, 6, sx, 1.24, 0.98);
    tBrassB.addCylinder(0.016, 0.016, 0.72, 6, sx, 1.24, -0.98);
  }

  // Sculpted glistening coal mound + faceted coal lumps
  tCoalB.addSphere(0.76, 12, 8, 0, 1.66, 0, 0.82, 0.56, 1.22);
  const coalRng = createRng(189811);
  for (let c = 0; c < 18; c++) {
    const cx = (coalRng() - 0.5) * 0.9;
    const cz = (coalRng() - 0.5) * 1.45;
    const cy = 1.78 + (1 - Math.hypot(cx, cz * 0.6) * 0.65) * 0.24;
    tCoalB.add(new THREE.DodecahedronGeometry(0.1 + coalRng() * 0.07, 0), composeTransform(cx, cy, cz, coalRng() * 3, coalRng() * 3, 0), true);
  }

  const tenderParts: Array<THREE.Mesh | null> = [
    tIronB.buildMesh(shaders.materials.castIron, 'TenderIron', true, true),
    tGreenB.buildMesh(locoGreenMat, 'TenderBody', true, true),
    tCrimsonB.buildMesh(locoCrimsonMat, 'TenderTrim', false, true),
    tBrassB.buildMesh(shaders.materials.brushedBrass, 'TenderBrass', false, true),
    tCoalB.buildMesh(shaders.materials.coal, 'TenderCoalMound', true, true),
  ];
  for (const p of tenderParts) {
    if (p) tender.add(p);
  }

  // 4 Spoked Tender Wheels (radius 0.30m) — static relative to tender; batch cleanly in tender local space
  const tenderWR = 0.3;
  tender.add(
    buildSpokedWheelGroup('TenderWheel_FL', tenderWR, halfGauge, tenderWR, 0.64, true, false, 0, shaders, locoCrimsonMat),
    buildSpokedWheelGroup('TenderWheel_FR', tenderWR, -halfGauge, tenderWR, 0.64, false, false, 0, shaders, locoCrimsonMat),
    buildSpokedWheelGroup('TenderWheel_RL', tenderWR, halfGauge, tenderWR, -0.64, true, false, 0, shaders, locoCrimsonMat),
    buildSpokedWheelGroup('TenderWheel_RR', tenderWR, -halfGauge, tenderWR, -0.64, false, false, 0, shaders, locoCrimsonMat),
  );
  batchStaticMeshes(tender, {
    namePrefix: 'TenderBatched',
    freezeStaticTransforms: true,
  });

  // =========================================================================
  // 3) PASSENGER CARRIAGE — Festive Open Holiday Passenger Wagon (~4.2m)
  // =========================================================================
  const carriage = new THREE.Group();
  carriage.name = 'PassengerCarriage';
  carriage.position.set(0, 0, -7.15);
  root.add(carriage);

  const cIronB = new GeometryBucket();
  const cTimberB = new GeometryBucket();
  const cBrassB = new GeometryBucket();
  const cNeedleB = new GeometryBucket();
  const cRedB = new GeometryBucket();
  const cGoldB = new GeometryBucket();
  const cGlowB = new GeometryBucket();
  const cSnowB = new GeometryBucket();

  // Undercarriage frame, leaf springs, buffer beams & boarding side stepboards
  cIronB.addBox(1.24, 0.22, 3.96, 0, 0.56, 0);
  cIronB.addBox(1.48, 0.22, 0.14, 0, 0.6, 2.02);
  cIronB.addBox(1.48, 0.22, 0.14, 0, 0.6, -2.02);
  cIronB.addBox(0.1, 0.08, 0.36, 0, 0.6, 2.18);
  // Platform-level side boarding steps
  for (const sx of [-0.79, 0.79]) {
    cTimberB.addBox(0.2, 0.06, 3.2, sx, 0.38, 0);
    cIronB.addBox(0.05, 0.24, 0.08, sx, 0.48, 1.2);
    cIronB.addBox(0.05, 0.24, 0.08, sx, 0.48, -1.2);
  }

  // Dark timber passenger deck (top at y = 0.70m)
  cTimberB.addBox(1.5, 0.1, 3.94, 0, 0.66, 0);

  // Paneled timber front/back bulkheads & waist-high side walls (leaving central boarding gap)
  cTimberB.addBox(1.48, 0.72, 0.1, 0, 1.06, 1.92);
  cTimberB.addBox(1.48, 0.72, 0.1, 0, 1.06, -1.92);
  for (const sx of [-0.71, 0.71]) {
    cTimberB.addBox(0.09, 0.56, 1.45, sx, 0.98, 1.18);
    cTimberB.addBox(0.09, 0.56, 1.45, sx, 0.98, -1.18);
    // Longitudinal padded wooden benches inside along left & right walls
    cTimberB.addBox(0.32, 0.06, 2.9, sx * 0.76, 1.02, 0);
    cRedB.addBox(0.28, 0.07, 2.8, sx * 0.76, 1.08, 0);
  }

  // Ornate brushed brass safety railings & corner balusters
  for (const sx of [-0.71, 0.71]) {
    cBrassB.addCylinder(0.022, 0.022, 1.48, 6, sx, 1.4, 1.18, Math.PI * 0.5, 0, 0);
    cBrassB.addCylinder(0.022, 0.022, 1.48, 6, sx, 1.4, -1.18, Math.PI * 0.5, 0, 0);
    for (const bz of [-1.85, -1.15, -0.5, 0.5, 1.15, 1.85]) {
      cBrassB.addCylinder(0.02, 0.022, 0.76, 6, sx, 1.06, bz);
    }
  }
  cBrassB.addCylinder(0.022, 0.022, 1.46, 6, 0, 1.46, 1.92, 0, 0, Math.PI * 0.5);
  cBrassB.addCylinder(0.022, 0.022, 1.46, 6, 0, 1.46, -1.92, 0, 0, Math.PI * 0.5);

  // Evergreen garland swags draped along both carriage sides with gold bows
  for (const sx of [-0.79, 0.79]) {
    for (let gi = 0; gi < 15; gi++) {
      const f = gi / 14;
      const gz = -1.78 + f * 3.56;
      const sag = Math.abs(Math.sin(f * Math.PI * 2)) * 0.16;
      cNeedleB.addSphere(0.11, 6, 5, sx, 1.12 - sag, gz, 0.75, 0.85, 1.25);
      if (gi === 0 || gi === 7 || gi === 14) {
        cGoldB.addBox(0.08, 0.12, 0.16, sx + (sx > 0 ? 0.04 : -0.04), 1.14, gz);
      }
    }
  }

  // Twin Warm Brass Lantern Posts (`Socket_CarriageLantern_F`, `Socket_CarriageLantern_R`)
  const carriageLanterns: THREE.Object3D[] = [];
  for (const [lname, lz] of [
    ['Socket_CarriageLantern_F', 1.88],
    ['Socket_CarriageLantern_R', -1.88],
  ] as const) {
    cBrassB.addCylinder(0.026, 0.032, 0.78, 8, 0, 1.76, lz);
    cBrassB.addCone(0.16, 0.12, 6, 0, 2.34, lz);
    cSnowB.addCone(0.14, 0.07, 6, 0, 2.4, lz);
    cGlowB.addCylinder(0.11, 0.08, 0.24, 6, 0, 2.16, lz);

    const lanternSocket = new THREE.Object3D();
    lanternSocket.name = lname;
    lanternSocket.position.set(0, 2.16, lz);
    const lanternLight = new THREE.PointLight(0xffc368, 7, 9, 1.6);
    lanternLight.castShadow = false;
    lanternSocket.add(lanternLight);
    carriage.add(lanternSocket);
    carriageLanterns.push(lanternSocket);
  }

  // Brightly wrapped holiday gift crates stacked at rear & front corners using giftWrapPalette
  const giftSpecs: [number, number, number, number, number, number][] = [
    [-0.38, 0.9, -1.52, 0.42, 0.36, 0.42],
    [0.24, 0.88, -1.54, 0.36, 0.32, 0.34],
    [-0.26, 1.22, -1.54, 0.3, 0.28, 0.3],
    [0.36, 0.86, 1.56, 0.34, 0.28, 0.34],
    [-0.36, 0.86, 1.54, 0.38, 0.3, 0.36],
  ];
  const palette = shaders.materials.giftWrapPalette;
  giftSpecs.forEach(([gx, gy, gz, gw, gh, gd], gi) => {
    const giftMat = palette[gi % Math.max(1, palette.length)] ?? shaders.materials.fabricRed;
    const giftYaw = (gi - 2) * 0.18;
    const giftMesh = new THREE.Mesh(new THREE.BoxGeometry(gw, gh, gd), giftMat);
    giftMesh.name = `CarriageGiftCrate_${gi + 1}`;
    giftMesh.position.set(gx, gy, gz);
    giftMesh.rotation.y = giftYaw;
    giftMesh.castShadow = false;
    giftMesh.receiveShadow = true;
    carriage.add(giftMesh);
    // Satin ribbon cross-bands + lush 4-loop volumetric gift bow crowning every crate
    const ribbonBucket = gi === 3 ? cRedB : cGoldB;
    ribbonBucket.addBox(gw + 0.02, gh + 0.02, 0.05, gx, gy, gz, 0, giftYaw, 0);
    ribbonBucket.addBox(0.05, gh + 0.02, gd + 0.02, gx, gy, gz, 0, giftYaw, 0);
    addGiftRibbonBow(
      ribbonBucket,
      gx,
      gy + gh * 0.5 + 0.012,
      gz,
      giftYaw,
      clamp(Math.min(gw, gd) / 0.34, 0.85, 1.2),
    );
  });

  // Rideable Player Seat Attachment (`Socket_PassengerSeat`) at exact y = 0.72m
  const passengerSeat = new THREE.Object3D();
  passengerSeat.name = 'Socket_PassengerSeat';
  passengerSeat.position.set(0, 0.72, 0.05);
  carriage.add(passengerSeat);

  const carriageParts: Array<THREE.Mesh | null> = [
    cIronB.buildMesh(shaders.materials.castIron, 'CarriageChassis', true, true),
    cTimberB.buildMesh(shaders.materials.spruceTimber, 'CarriageDeckTimber', true, true),
    cBrassB.buildMesh(shaders.materials.brushedBrass, 'CarriageBrassRailings', false, true),
    cNeedleB.buildMesh(shaders.materials.firNeedles, 'CarriageGarlands', false, true),
    cRedB.buildMesh(shaders.materials.fabricRed, 'CarriageCushions', false, true),
    cGoldB.buildMesh(shaders.materials.fabricGold, 'CarriageRibbons', false, true),
    cGlowB.buildMesh(shaders.materials.goldStar, 'CarriageLanternGlow', false, false),
    cSnowB.buildMesh(shaders.materials.snow, 'CarriageSnowTrim', false, true),
  ];
  for (const p of carriageParts) {
    if (p) carriage.add(p);
  }

  // 4 Spoked Carriage Wheels (radius 0.32m) — static relative to carriage; batch in carriage local space
  const carWR = 0.32;
  carriage.add(
    buildSpokedWheelGroup('CarriageWheel_FL', carWR, halfGauge, carWR, 1.24, true, false, 0, shaders, locoCrimsonMat),
    buildSpokedWheelGroup('CarriageWheel_FR', carWR, -halfGauge, carWR, 1.24, false, false, 0, shaders, locoCrimsonMat),
    buildSpokedWheelGroup('CarriageWheel_RL', carWR, halfGauge, carWR, -1.24, true, false, 0, shaders, locoCrimsonMat),
    buildSpokedWheelGroup('CarriageWheel_RR', carWR, -halfGauge, carWR, -1.24, false, false, 0, shaders, locoCrimsonMat),
  );
  batchStaticMeshes(carriage, {
    shouldExcludeSubtree: (obj) => (obj.name ?? '').toLowerCase().startsWith('socket_'),
    namePrefix: 'CarriageBatched',
    freezeStaticTransforms: true,
  });

  return {
    root,
    locomotive,
    tender,
    carriage,
    chimney,
    firebox,
    headlamp,
    cylinderL,
    cylinderR,
    wheels: {
      fl: wheelFL,
      fr: wheelFR,
      rl: wheelRL,
      rr: wheelRR,
    },
    rods: {
      left: rodL,
      right: rodR,
    },
    passengerSeat,
    carriageLanterns,
    wheelRadius,
    crankRadius,
  };
}

// ---------------------------------------------------------------------------
// 8. Complete Procedural Market Builder
// ---------------------------------------------------------------------------

export interface ProceduralMarketResult {
  marketGroup: THREE.Group;
  trackData: TrackSplineData;
  colliders: StaticCollider[];
  interactables: InteractableTarget[];
  fairyLightMesh: THREE.InstancedMesh;
  firePitPositions: THREE.Vector3[];
  cocoaSteamPositions: THREE.Vector3[];
  treePosition: THREE.Vector3;
  treeStarLight: THREE.PointLight;
  stallLights: THREE.PointLight[];
  ornamentMeshes: THREE.Mesh[];
  toyCarouselPivot: THREE.Object3D;
  lanternLights: THREE.PointLight[];
  groundSampler: (x: number, z: number) => GroundSample;
}

export function buildProceduralMarket(
  shaders: TSLShaderBundle,
  trackData: TrackSplineData = DEFAULT_TRACK_SPLINE,
): ProceduralMarketResult {
  const marketGroup = new THREE.Group();
  marketGroup.name = 'WintermarktProceduralWorld';

  const colliders: StaticCollider[] = [];
  const interactables: InteractableTarget[] = [];
  const firePitPositions: THREE.Vector3[] = [];
  const cocoaSteamPositions: THREE.Vector3[] = [];
  const stallLights: THREE.PointLight[] = [];
  const lanternLights: THREE.PointLight[] = [];
  const ornamentMeshes: THREE.Mesh[] = [];

  // Shared glossy crystalline ice NodeMaterial merged across all stalls, canopy, tree & archway (1 draw call!)
  const iceMat = createCrystallineIceMaterial(shaders);

  // 1) Sculpted 60m x 60m Plaza Ground
  const plazaGround = buildPlazaGround(shaders);
  marketGroup.add(plazaGround);

  // 2) Enclosing 18 Half-Timbered Alpine Town Square Facades (with sculpted plinth snowbanks)
  const townSquare = buildPerimeterFachwerkTown(shaders, colliders);
  marketGroup.add(townSquare);

  // 3) 14m Hero Christmas Tree + Octagonal Planter Snowbanks + Golden Ribbon Swags + Crystal Icicles
  const { group: treeGroup, treeStarLight } = buildHeroChristmasTree(
    shaders,
    iceMat,
    colliders,
    interactables,
  );
  marketGroup.add(treeGroup);

  // 4) 6 Distinct Wooden Christmas Market Stalls + Station Platform (with snowbanks, icicles & wreaths)
  const { group: stallsGroup, toyCarouselPivot } = buildAllSixStalls(
    shaders,
    iceMat,
    colliders,
    interactables,
    stallLights,
    lanternLights,
    firePitPositions,
    cocoaSteamPositions,
    ornamentMeshes,
  );
  marketGroup.add(stallsGroup);

  // 5) Perimeter Narrow-Gauge Track (~48m x 38m)
  const trackGroup = buildNarrowGaugeTrack(shaders, trackData);
  marketGroup.add(trackGroup);

  // 6) Street Furniture (10 Streetlamps, 4 Fire Baskets, 3 Snowmen, Firewood Racks, Signposts)
  const furnitureGroup = buildStreetFurniture(
    shaders,
    colliders,
    interactables,
    lanternLights,
    firePitPositions,
  );
  marketGroup.add(furnitureGroup);

  // 6b) Ornate South Plaza Entrance Archway ("WINTERMARKT 1898") framing the Hero Tree from spawn
  const archwayGroup = buildEntranceArchway(
    shaders,
    iceMat,
    colliders,
    lanternLights,
  );
  marketGroup.add(archwayGroup);

  // 7) ~1,500 Instanced Twinkling Fairy-Light Bulbs + Dark Festoon Cables
  const treePosition = new THREE.Vector3(0, sampleTerrainBase(0, 0).height, 0);
  const { fairyLightMesh, wireMesh } = buildFairyLightOverlay(shaders, treePosition);
  if (wireMesh) marketGroup.add(wireMesh);
  marketGroup.add(fairyLightMesh);

  marketGroup.updateMatrixWorld(true);

  // 8) Static material batching across all stalls, tree, perimeter, track & street furniture
  //    (drops procedural mode from ~157 draw calls to <= 45 while preserving animated/interactive nodes!)
  batchStaticMeshes(marketGroup, {
    excludeRoots: [plazaGround, fairyLightMesh, toyCarouselPivot, ...ornamentMeshes],
    shouldExcludeSubtree: (obj) => {
      const lower = (obj.name ?? '').toLowerCase();
      return (
        lower === 'treestar' ||
        lower === 'herotreestar' ||
        lower === 'toycarouselpivot' ||
        lower.startsWith('ornamentdisplay') ||
        lower === 'plazaground' ||
        lower === 'fairylightbulbs' ||
        lower.startsWith('ucx_')
      );
    },
    preserveNodes: interactables.map((it) => it.object),
    namePrefix: 'Batched',
    freezeStaticTransforms: true,
  });

  plazaGround.updateMatrix();
  plazaGround.matrixAutoUpdate = false;
  fairyLightMesh.updateMatrix();
  fairyLightMesh.matrixAutoUpdate = false;
  marketGroup.updateMatrixWorld(true);

  return {
    marketGroup,
    trackData,
    colliders,
    interactables,
    fairyLightMesh,
    firePitPositions,
    cocoaSteamPositions,
    treePosition,
    treeStarLight,
    stallLights,
    ornamentMeshes,
    toyCarouselPivot,
    lanternLights,
    groundSampler: samplePlazaGround,
  };
}

/**
 * Helper used by MarketLoader when building canonical fallback interactables/colliders
 * for a GLB scene that omits any minor optional nodes.
 */
export function getCanonicalStallAnchors(): readonly StallAnchorSpec[] {
  return CANONICAL_STALLS;
}

export function getCanonicalFireBasketPositions(): readonly [number, number][] {
  return FIRE_BASKET_POSITIONS;
}

// Re-export type guard convenience if needed by loader
export type ProceduralWorldSeed = Pick<
  LoadedWorld,
  | 'marketGroup'
  | 'trackData'
  | 'colliders'
  | 'interactables'
  | 'fairyLightMesh'
  | 'firePitPositions'
  | 'cocoaSteamPositions'
  | 'treePosition'
  | 'treeStarLight'
  | 'stallLights'
  | 'ornamentMeshes'
  | 'toyCarouselPivot'
  | 'lanternLights'
  | 'groundSampler'
>;
