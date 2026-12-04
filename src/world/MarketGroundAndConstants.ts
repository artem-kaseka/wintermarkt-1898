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
  SurfaceType,
  TrackSplineData,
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

export function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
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

export class GeometryBucket {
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

export function composeTransform(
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

export const PLATFORM_BOUNDS = {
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

export function sampleTerrainBase(x: number, z: number): GroundSample {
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

export interface StallAnchorSpec {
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

export const CANONICAL_STALLS: StallAnchorSpec[] = [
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

export const LAMP_POSITIONS: [number, number][] = [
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

export const FIRE_BASKET_POSITIONS: [number, number][] = [
  [-6.2, 1.8],
  [6.2, 1.8],
  [-4.8, -6.2],
  [4.8, -6.2],
];

export function localToWorldPoint(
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
