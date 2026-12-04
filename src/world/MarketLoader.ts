import * as THREE from 'three/webgpu';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { GLTFLoader, type GLTF } from 'three/addons/loaders/GLTFLoader.js';
import type {
  GroundSample,
  InteractableKind,
  InteractableTarget,
  LoadedWorld,
  StaticCollider,
  TrackSplineData,
  TrainSockets,
  TSLShaderBundle,
} from '../types/MarketTypes';
import {
  batchStaticMeshes,
  buildFairyLightOverlay,
  createVertexColorBaubleMaterial,
  DEFAULT_TRACK_SPLINE,
  getCanonicalFireBasketPositions,
  getCanonicalStallAnchors,
  samplePlazaGround,
  stampUniformVertexColor,
} from './MarketGroundAndConstants';

function resolveAssetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  const cleanRel = relativePath.replace(/^\/+/, '');
  if (typeof window !== 'undefined' && window.location?.href) {
    return new URL(`${normalizedBase}${cleanRel}`, window.location.origin).href;
  }
  return `${normalizedBase}${cleanRel}`;
}

const MODEL_PATHS = {
  trackSpline: resolveAssetUrl('models/track_spline.json'),
  marketGlb: resolveAssetUrl('models/christmas_market.glb'),
  trainGlb: resolveAssetUrl('models/steam_train.glb'),
  modelsDir: resolveAssetUrl('models/'),
  dracoDecoder: resolveAssetUrl('draco/'),
} as const;

// Little-endian 'glTF' magic header (0x46546c67)
const GLB_MAGIC = 0x46546c67;

// ---------------------------------------------------------------------------
// Safe Fetch & Parse Helpers (Guards Against Vite SPA 404 HTML Responses)
// ---------------------------------------------------------------------------

function isValidTrackSplineData(value: unknown): value is TrackSplineData {
  if (!value || typeof value !== 'object') return false;
  const v = value as Record<string, unknown>;
  if (typeof v.closed !== 'boolean') return false;
  if (typeof v.gauge !== 'number' || !Number.isFinite(v.gauge)) return false;
  if (typeof v.railHeight !== 'number' || !Number.isFinite(v.railHeight)) return false;
  if (typeof v.stationT !== 'number' || !Number.isFinite(v.stationT)) return false;
  if (!Array.isArray(v.stationPosition) || v.stationPosition.length !== 3) return false;
  if (!Array.isArray(v.points) || v.points.length < 4) return false;
  return v.points.every(
    (pt) =>
      Array.isArray(pt) &&
      pt.length === 3 &&
      typeof pt[0] === 'number' &&
      typeof pt[1] === 'number' &&
      typeof pt[2] === 'number',
  );
}

async function loadTrackSplineSafe(): Promise<TrackSplineData> {
  try {
    const res = await fetch(MODEL_PATHS.trackSpline, { cache: 'no-cache' });
    if (!res.ok) return DEFAULT_TRACK_SPLINE;

    const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
    if (contentType.includes('text/html')) {
      return DEFAULT_TRACK_SPLINE;
    }

    const text = await res.text();
    const trimmed = text.trimStart();
    if (!trimmed.startsWith('{')) {
      return DEFAULT_TRACK_SPLINE;
    }

    const parsed: unknown = JSON.parse(trimmed);
    if (isValidTrackSplineData(parsed)) {
      return parsed;
    }
  } catch {
    // Fall through cleanly to canonical spline
  }
  return DEFAULT_TRACK_SPLINE;
}

async function loadGlbSafe(
  loader: GLTFLoader,
  url: string,
): Promise<GLTF | null> {
  try {
    const res = await fetch(url, { cache: 'no-cache' });
    if (!res.ok) return null;

    const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
    if (contentType.includes('text/html')) {
      return null;
    }

    const buffer = await res.arrayBuffer();
    if (buffer.byteLength < 12) return null;

    const headerView = new DataView(buffer, 0, 12);
    if (headerView.getUint32(0, true) !== GLB_MAGIC) {
      return null;
    }

    return await new Promise<GLTF>((resolve, reject) => {
      loader.parse(
        buffer,
        MODEL_PATHS.modelsDir,
        (gltf) => resolve(gltf),
        (err) => reject(err),
      );
    });
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// GLB-to-TSL Material Upgrade Mapping
// ---------------------------------------------------------------------------

interface TSLUpgradeContext {
  shaders: TSLShaderBundle;
  baubleCache: Map<string, THREE.MeshStandardNodeMaterial>;
  signCache: Map<string, THREE.MeshStandardNodeMaterial>;
  giftCounter: number;
}

function getCachedBaubleMaterial(
  ctx: TSLUpgradeContext,
  hexColor: number,
  roughness: number,
): THREE.MeshStandardNodeMaterial {
  const key = `${hexColor.toString(16)}_${roughness.toFixed(2)}`;
  const existing = ctx.baubleCache.get(key);
  if (existing) return existing;
  const mat = ctx.shaders.createBaubleMaterial(hexColor, roughness);
  ctx.baubleCache.set(key, mat);
  return mat;
}

const STALL_SIGN_DEFAULTS: Record<string, [string, string]> = {
  stall1: ['GLÜHWEIN & KAKAO', 'Heißer Gewürzwein · Seit 1898'],
  gluhwein: ['GLÜHWEIN & KAKAO', 'Heißer Gewürzwein · Seit 1898'],
  stall2: ['GLASBLÄSEREI', 'Mundgeblasener Christbaumschmuck'],
  ornament: ['GLASBLÄSEREI', 'Mundgeblasener Christbaumschmuck'],
  stall3: ['HOLZSPIELZEUG', 'Erzgebirge · Nussknacker & Pyramiden'],
  toy: ['HOLZSPIELZEUG', 'Erzgebirge · Nussknacker & Pyramiden'],
  stall4: ['MARONI & LEBKUCHEN', 'Heiße Kastanien · Nürnberger Gebäck'],
  bakery: ['MARONI & LEBKUCHEN', 'Heiße Kastanien · Nürnberger Gebäck'],
  stall5: ['WINTERLATERNEN', 'Messingsterne & Bienenwachskerzen'],
  lantern: ['WINTERLATERNEN', 'Messingsterne & Bienenwachskerzen'],
  stall6: ['WINTERBAHN 1898', 'Fahrkarten · Rundfahrt durch den Markt'],
  winterbahn: ['WINTERBAHN 1898', 'Fahrkarten · Rundfahrt durch den Markt'],
  station: ['WINTERBAHN 1898', 'Fahrkarten · Rundfahrt durch den Markt'],
};

function resolveTSLMaterial(
  mesh: THREE.Mesh,
  origMat: THREE.Material | null,
  ctx: TSLUpgradeContext,
): THREE.Material | null {
  const matName = (origMat?.name ?? '').toLowerCase();
  const meshName = (mesh.name ?? '').toLowerCase();
  const combined = `${matName} ${meshName}`;
  const m = ctx.shaders.materials;

  const stdOrig =
    origMat && 'color' in origMat
      ? (origMat as THREE.MeshStandardMaterial)
      : null;

  // 1) Plaza ground splat (exact match)
  if (
    matName === 'mat_plazaground' ||
    combined.includes('plazaground') ||
    combined.includes('groundsplat')
  ) {
    return m.groundSplat;
  }

  // 2) Preserve bespoke multi-hue / custom-textured GLB materials untouched
  if (
    matName === 'mat_locoboiler' ||
    matName === 'mat_copper' ||
    matName === 'mat_oakbarrel' ||
    matName === 'mat_darkwindow' ||
    matName === 'mat_clockdial' ||
    matName === 'mat_shuttergreen' ||
    matName === 'mat_chimneybrick' ||
    matName === 'mat_ice' ||
    matName === 'mat_icing' ||
    matName === 'mat_orange' ||
    matName === 'mat_ceramicmug' ||
    matName === 'mat_toyred' ||
    matName === 'mat_toyblue' ||
    (matName.startsWith('mat_fachwerk_') && stdOrig?.map)
  ) {
    return origMat;
  }

  // 3) Signboards
  if (combined.includes('signboard') || matName.startsWith('mat_sign')) {
    if (stdOrig?.map) {
      return origMat;
    }
    for (const [token, [title, subtitle]] of Object.entries(STALL_SIGN_DEFAULTS)) {
      if (combined.includes(token)) {
        const cached = ctx.signCache.get(title);
        if (cached) return cached;
        const created = ctx.shaders.createSignMaterial(title, subtitle);
        ctx.signCache.set(title, created);
        return created;
      }
    }
  }

  // 4) Exact / canonical TSL material upgrades
  if (
    matName === 'mat_embers' ||
    combined.includes('ember') ||
    combined.includes('fireboxgrate') ||
    combined.includes('hotcoal')
  ) {
    return m.embers;
  }

  if (
    matName === 'mat_starglow' ||
    matName === 'mat_warmbulb' ||
    matName === 'mat_goldstar' ||
    combined.includes('goldstar') ||
    combined.includes('lanternglow') ||
    combined.includes('headlamplens') ||
    combined.includes('candleflame')
  ) {
    return m.goldStar;
  }

  if (
    matName === 'mat_frostedwindow' ||
    combined.includes('frostedwindow') ||
    combined.includes('windowglass')
  ) {
    return m.frostedWindow;
  }

  if (matName === 'mat_chalkboard' || combined.includes('chalkboard')) {
    return m.chalkboard;
  }

  if (
    matName === 'mat_snow' ||
    (combined.includes('snow') &&
      !combined.includes('snowman_coal') &&
      !combined.includes('snowmen_coal'))
  ) {
    return m.snow;
  }

  if (matName === 'mat_shingleroof' || combined.includes('shingle')) {
    return m.shingleRoof;
  }

  if (matName === 'mat_fachwerk') {
    return m.fachwerkWall;
  }

  if (
    matName === 'mat_steelrail' ||
    combined.includes('steelrail') ||
    combined.includes('couplingrod') ||
    combined.includes('wheeltire')
  ) {
    return m.steelRail;
  }

  if (
    matName === 'mat_ballast' ||
    matName === 'mat_gravelballast' ||
    matName === 'mat_stoneplinth' ||
    combined.includes('ballast')
  ) {
    return m.gravelBallast;
  }

  if (matName === 'mat_coal' || matName.includes('coal')) {
    return m.coal;
  }

  if (matName === 'mat_brushedbrass' || matName.includes('brass')) {
    return m.brushedBrass;
  }

  if (
    matName === 'mat_castiron' ||
    matName.includes('castiron') ||
    matName.includes('wroughtiron')
  ) {
    return m.castIron;
  }

  if (
    matName === 'mat_firneedles' ||
    matName.includes('firneedles') ||
    matName.includes('needle')
  ) {
    return m.firNeedles;
  }

  if (matName === 'mat_firbark' || matName.includes('firbark') || matName.includes('bark')) {
    return m.firBark;
  }

  if (
    matName === 'mat_woodcarved' ||
    matName === 'mat_gingerbread' ||
    matName.includes('woodcarved')
  ) {
    return m.woodCarved;
  }

  if (
    matName === 'mat_sprucetimber' ||
    matName === 'mat_darktimber' ||
    matName.includes('timber')
  ) {
    return m.spruceTimber;
  }

  if (matName.startsWith('mat_giftwrap') || combined.includes('giftwrap')) {
    const palette = m.giftWrapPalette;
    if (palette.length > 0) {
      let idx = ctx.giftCounter++;
      if (matName.includes('red')) idx = 0;
      else if (matName.includes('green')) idx = 1;
      else if (matName.includes('blue')) idx = 2;
      else if (matName.includes('gold')) idx = 3;
      return palette[idx % palette.length];
    }
  }

  if (matName === 'mat_velvetred' || matName === 'mat_fabricred') {
    return m.fabricRed;
  }

  if (matName === 'mat_beeswax' || matName === 'mat_fabricgold') {
    return m.fabricGold;
  }

  if (
    matName.startsWith('mat_glassbauble') ||
    matName === 'mat_lococrimson' ||
    combined.includes('bauble') ||
    combined.includes('ornamentdisplay')
  ) {
    if (stdOrig?.color) {
      const rough =
        matName === 'mat_lococrimson'
          ? 0.28
          : Math.min(0.18, stdOrig.roughness ?? 0.1);
      return getCachedBaubleMaterial(ctx, stdOrig.color.getHex(), rough);
    }
    return m.glassBauble;
  }

  // Fallback: preserve original PBR material (retains embedded GLB textures/colors)
  return origMat;
}

function ensurePlazaGroundVertexColors(mesh: THREE.Mesh): void {
  const geo = mesh.geometry;
  if (geo.getAttribute('color')) return;

  mesh.updateMatrixWorld(true);
  const pos = geo.getAttribute('position');
  if (!pos) return;

  const colors = new Float32Array(pos.count * 3);
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.set(pos.getX(i), pos.getY(i), pos.getZ(i)).applyMatrix4(mesh.matrixWorld);
    const sample = samplePlazaGround(v.x, v.z);
    colors[i * 3] = sample.snow;
    colors[i * 3 + 1] = sample.slush;
    colors[i * 3 + 2] = sample.cobble;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}

const SHADOW_PERIMETER_CUTOFF = 26.5;

function getAncestorTag(obj: THREE.Object3D, stopAt?: THREE.Object3D): string {
  const parts: string[] = [];
  let cur: THREE.Object3D | null = obj;
  while (cur && cur !== stopAt) {
    if (cur.name) parts.push(cur.name);
    cur = cur.parent;
  }
  return parts.join(' ');
}

function configureMarketMeshShadows(
  mesh: THREE.Mesh,
  origMatName: string,
  ancestorTag: string,
  worldCenter: THREE.Vector3,
): void {
  const matLower = origMatName.toLowerCase();
  const tag = `${ancestorTag} ${mesh.name} ${origMatName}`.toLowerCase();

  // 1) Ground, track bed/sleepers/rails, dark festoon/tree wires, stone plinths, snow drifts/caps -> receive shadows only
  const isDarkWireOnFairyOrFestoon =
    (matLower === 'mat_darktimber' || matLower === 'mat_castiron') &&
    (tag.includes('herotreefairylight') || tag.includes('overheadfestoon'));
  if (
    isDarkWireOnFairyOrFestoon ||
    matLower === 'mat_plazaground' ||
    matLower === 'mat_snow' ||
    matLower === 'mat_ballast' ||
    matLower === 'mat_gravelballast' ||
    matLower === 'mat_stoneplinth' ||
    matLower === 'mat_steelrail' ||
    tag.includes('plazaground') ||
    tag.includes('groundsplat') ||
    tag.includes('trackballast') ||
    tag.includes('tracksleeper') ||
    tag.includes('trackrail') ||
    tag.includes('overheadfestoon') ||
    tag.includes('herotreefairylight')
  ) {
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    return;
  }

  // 2) Emissive lights, glass, ice, windows, star, fairy bulbs, and baubles: never cast or receive shadows
  const isBrassCapOnOrnament =
    matLower === 'mat_brushedbrass' && tag.includes('ornamentdisplay');
  if (
    !isBrassCapOnOrnament &&
    (matLower === 'mat_embers' ||
      matLower === 'mat_warmbulb' ||
      matLower === 'mat_starglow' ||
      matLower === 'mat_goldstar' ||
      matLower === 'mat_frostedwindow' ||
      matLower === 'mat_darkwindow' ||
      matLower === 'mat_ice' ||
      matLower === 'mat_clockdial' ||
      matLower.startsWith('mat_glassbauble') ||
      tag.includes('ember') ||
      tag.includes('window') ||
      tag.includes('treestar') ||
      tag.includes('fairy') ||
      tag.includes('glow') ||
      tag.includes('flame') ||
      tag.includes('bauble'))
  ) {
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    return;
  }

  // 3) Outer perimeter buildings behind |x| > 26.5 || |z| > 26.5 waste shadow-map triangles at frustum edge
  if (
    Math.abs(worldCenter.x) > SHADOW_PERIMETER_CUTOFF ||
    Math.abs(worldCenter.z) > SHADOW_PERIMETER_CUTOFF ||
    tag.includes('perimeter') ||
    tag.includes('towngate')
  ) {
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    return;
  }

  // 4) Small props, brass fittings, fabrics, garlands, snowmen, signs, firewood & non-silhouette materials
  if (
    matLower === 'mat_brushedbrass' ||
    matLower === 'mat_velvetred' ||
    matLower === 'mat_beeswax' ||
    matLower === 'mat_copper' ||
    matLower === 'mat_ceramicmug' ||
    matLower === 'mat_orange' ||
    matLower === 'mat_icing' ||
    matLower === 'mat_gingerbread' ||
    matLower === 'mat_toyred' ||
    matLower === 'mat_toyblue' ||
    matLower === 'mat_chalkboard' ||
    matLower === 'mat_oakbarrel' ||
    matLower === 'mat_shuttergreen' ||
    matLower === 'mat_chimneybrick' ||
    tag.includes('herotreeornament') ||
    tag.includes('ornamentdisplay') ||
    tag.includes('toycarousel') ||
    tag.includes('snowman') ||
    tag.includes('signpost') ||
    tag.includes('firewood') ||
    tag.includes('_props') ||
    tag.includes('velvetshelves') ||
    tag.includes('interact_stall') ||
    tag.includes('switchbox')
  ) {
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    return;
  }

  // 5) Hero shadow silhouettes ONLY:
  //    - Hero Christmas Tree trunk (Mat_FirBark) & main boughs (Mat_FirNeedles)
  //    - 6 Market stall shells/roofs + station canopy/platform + tree planter fence
  //    - Streetlamp posts + fire-basket frames + chestnut brazier
  const isHeroTreeFoliage = tag.includes('herotreefoliage');
  if (matLower === 'mat_firneedles' || matLower.includes('needle')) {
    mesh.castShadow = isHeroTreeFoliage;
    mesh.receiveShadow = true;
    return;
  }
  if (matLower === 'mat_firbark' || matLower.includes('bark')) {
    mesh.castShadow = isHeroTreeFoliage;
    mesh.receiveShadow = true;
    return;
  }

  const isHeroSilhouette =
    isHeroTreeFoliage ||
    tag.includes('_shell') ||
    tag.includes('tickethouse') ||
    tag.includes('winterbahn_platform') ||
    tag.includes('treeplanterfence') ||
    tag.includes('streetlamp') ||
    tag.includes('firebasket') ||
    tag.includes('brazier');

  mesh.castShadow = isHeroSilhouette;
  mesh.receiveShadow = true;
}

function configureTrainMeshShadows(
  mesh: THREE.Mesh,
  origMatName: string,
  ancestorTag: string,
): void {
  const matLower = origMatName.toLowerCase();
  const tag = `${ancestorTag} ${mesh.name} ${origMatName}`.toLowerCase();

  // Emissive bulbs, embers, glass baubles, and windows never cast or receive shadows
  if (
    matLower === 'mat_warmbulb' ||
    matLower === 'mat_embers' ||
    matLower === 'mat_starglow' ||
    matLower === 'mat_frostedwindow' ||
    matLower.startsWith('mat_glassbauble') ||
    tag.includes('ember') ||
    tag.includes('glow') ||
    tag.includes('headlamplens') ||
    tag.includes('window')
  ) {
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    return;
  }

  // Wheels, coupling rods, brass trim, steel rail trim, wreaths, snow, cushions, crimson stripes & gifts skip shadow maps
  if (
    tag.includes('wheel') ||
    tag.includes('rod_') ||
    tag.includes('couplingrod') ||
    tag.includes('connectingrod') ||
    matLower === 'mat_brushedbrass' ||
    matLower === 'mat_steelrail' ||
    matLower === 'mat_firneedles' ||
    matLower === 'mat_snow' ||
    matLower === 'mat_velvetred' ||
    matLower === 'mat_lococrimson' ||
    matLower.startsWith('mat_giftwrap')
  ) {
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    return;
  }

  // Main locomotive/tender/carriage bodies (boiler, iron chassis, timber carriage, coal mound) cast crisp shadows
  mesh.castShadow = true;
  mesh.receiveShadow = true;
}

interface OrigMeshMaterialMeta {
  origMatName: string;
  origMat: THREE.Material | null;
}

function isFlatUntexturedStandardMaterial(
  mat: THREE.Material | null,
): mat is THREE.MeshStandardMaterial {
  if (!mat || !('color' in mat)) return false;
  const std = mat as THREE.MeshStandardMaterial;
  if (
    std.map ||
    std.normalMap ||
    std.roughnessMap ||
    std.metalnessMap ||
    std.aoMap ||
    std.emissiveMap ||
    std.alphaMap ||
    std.transparent
  ) {
    return false;
  }
  if (
    std.emissive &&
    (std.emissive.r > 1e-4 || std.emissive.g > 1e-4 || std.emissive.b > 1e-4)
  ) {
    return false;
  }
  return true;
}

type FlatMaterialBucketKind =
  | 'matte'
  | 'glossy'
  | 'clearcoatGlass'
  | 'staticTreeBauble';

function classifyFlatMarketMaterial(
  origMatName: string,
  origMat: THREE.Material | null,
  ancestorTag: string,
): FlatMaterialBucketKind | null {
  if (!isFlatUntexturedStandardMaterial(origMat)) return null;
  const mn = origMatName.toLowerCase();
  const tagLower = ancestorTag.toLowerCase();

  if (
    mn === 'mat_shuttergreen' ||
    mn === 'mat_chimneybrick' ||
    mn === 'mat_orange' ||
    mn === 'mat_icing'
  ) {
    return 'matte';
  }
  if (mn === 'mat_toyred' || mn === 'mat_toyblue' || mn === 'mat_ceramicmug') {
    return 'glossy';
  }
  if (mn === 'mat_ice' || mn === 'mat_darkwindow') {
    return 'clearcoatGlass';
  }
  if (
    mn.startsWith('mat_glassbauble') &&
    !tagLower.includes('ornamentdisplay')
  ) {
    return 'staticTreeBauble';
  }
  return null;
}

/**
 * Consolidates pure untextured solid-color GLB materials (shutters, chimney bricks,
 * oranges, icing, painted toys, ice/dark glass, static hero-tree baubles) into shared
 * vertex-colored materials before static geometry merging, preserving exact linear colors
 * and PBR appearance while eliminating ~9 extra draw calls.
 */
function consolidateFlatMarketMaterials(
  root: THREE.Object3D,
  shaders: TSLShaderBundle,
  origMatMap: Map<THREE.Mesh, OrigMeshMaterialMeta>,
  excludedRoots: Set<THREE.Object3D>,
): void {
  const sharedMaterials: Partial<Record<FlatMaterialBucketKind, THREE.Material>> = {};
  const getSharedMaterial = (kind: FlatMaterialBucketKind): THREE.Material => {
    const existing = sharedMaterials[kind];
    if (existing) return existing;
    let created: THREE.Material;
    switch (kind) {
      case 'matte':
        created = new THREE.MeshStandardMaterial({
          name: 'BatchedPaintedMatte',
          color: 0xffffff,
          vertexColors: true,
          roughness: 0.68,
          metalness: 0.0,
          side: THREE.DoubleSide,
        });
        break;
      case 'glossy':
        created = new THREE.MeshPhysicalMaterial({
          name: 'BatchedPaintedGlossy',
          color: 0xffffff,
          vertexColors: true,
          roughness: 0.32,
          metalness: 0.0,
          clearcoat: 0.45,
          clearcoatRoughness: 0.06,
          side: THREE.DoubleSide,
        });
        break;
      case 'clearcoatGlass':
        created = new THREE.MeshPhysicalMaterial({
          name: 'BatchedClearcoatGlass',
          color: 0xffffff,
          vertexColors: true,
          roughness: 0.11,
          metalness: 0.08,
          clearcoat: 0.88,
          clearcoatRoughness: 0.06,
          side: THREE.DoubleSide,
        });
        break;
      case 'staticTreeBauble':
        created = createVertexColorBaubleMaterial(shaders, 0.1);
        break;
    }
    sharedMaterials[kind] = created;
    return created;
  };

  const candidates = new Map<
    FlatMaterialBucketKind,
    Array<{ mesh: THREE.Mesh; color: THREE.Color }>
  >();

  const visit = (obj: THREE.Object3D): void => {
    if (obj !== root) {
      if (!obj.visible) return;
      if (excludedRoots.has(obj)) return;
      const lower = (obj.name ?? '').toLowerCase();
      if (lower.startsWith('ucx_') || lower === 'plazaground' || lower === 'treestar') {
        return;
      }
    }

    if (
      obj instanceof THREE.Mesh &&
      !(obj instanceof THREE.InstancedMesh) &&
      !(obj instanceof THREE.SkinnedMesh) &&
      !Array.isArray(obj.material) &&
      obj.geometry &&
      obj.children.length === 0
    ) {
      const meta = origMatMap.get(obj);
      if (meta) {
        const ancestorTag = getAncestorTag(obj, root);
        const kind = classifyFlatMarketMaterial(
          meta.origMatName,
          meta.origMat,
          ancestorTag,
        );
        if (kind && meta.origMat && 'color' in meta.origMat) {
          const stdOrig = meta.origMat as THREE.MeshStandardMaterial;
          let list = candidates.get(kind);
          if (!list) {
            list = [];
            candidates.set(kind, list);
          }
          list.push({ mesh: obj, color: stdOrig.color.clone() });
        }
      }
      return;
    }

    for (const child of obj.children) {
      visit(child);
    }
  };

  visit(root);

  const geoRefCount = new Map<THREE.BufferGeometry, number>();
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry) {
      geoRefCount.set(obj.geometry, (geoRefCount.get(obj.geometry) ?? 0) + 1);
    }
  });

  for (const [kind, entries] of candidates.entries()) {
    if (entries.length < 2) continue;
    const sharedMat = getSharedMaterial(kind);
    for (const { mesh, color } of entries) {
      const oldGeo = mesh.geometry;
      mesh.geometry = stampUniformVertexColor(oldGeo, color, true);
      mesh.material = sharedMat;
      const prev = geoRefCount.get(oldGeo) ?? 0;
      if (prev <= 1) {
        geoRefCount.delete(oldGeo);
        oldGeo.dispose();
      } else {
        geoRefCount.set(oldGeo, prev - 1);
      }
    }
  }
}

/**
 * Merges Stall 2's OrnamentDisplay_* glass bauble meshes by their upgraded material
 * into clean `OrnamentDisplay_Group_*` meshes inside Stall 2 while preserving the
 * `OrnamentDisplay_01..12` parent transform nodes and full interactive E-key recoloring.
 */
function batchOrnamentDisplayMeshes(
  ornamentMeshes: THREE.Mesh[],
  marketGroup: THREE.Group,
): THREE.Mesh[] {
  if (ornamentMeshes.length < 2) return ornamentMeshes;

  marketGroup.updateMatrixWorld(true);

  // Use common Stall 2 parent if all baubles share one, else marketGroup
  const candidateParent = ornamentMeshes[0]?.parent?.parent ?? marketGroup;
  const sharedParent = ornamentMeshes.every(
    (m) => m.parent?.parent === candidateParent,
  )
    ? candidateParent
    : marketGroup;

  // Temporarily isolate ornamentMeshes in a helper container or merge per material cleanly
  const byMat = new Map<string, THREE.Mesh[]>();
  const passthrough: THREE.Mesh[] = [];

  for (const m of ornamentMeshes) {
    if (
      !m.visible ||
      Array.isArray(m.material) ||
      !m.material ||
      !m.geometry ||
      m.children.length > 0
    ) {
      passthrough.push(m);
      continue;
    }
    const key = m.material.uuid;
    let list = byMat.get(key);
    if (!list) {
      list = [];
      byMat.set(key, list);
    }
    list.push(m);
  }

  const result: THREE.Mesh[] = [...passthrough];
  const ornamentSet = new Set<THREE.Object3D>(ornamentMeshes);

  // Batch only the selected ornament meshes inside sharedParent by excluding everything else
  const nonOrnamentRoots = new Set<THREE.Object3D>();
  sharedParent.traverse((obj) => {
    if (obj === sharedParent) return;
    if (ornamentSet.has(obj)) return;
    // Keep ancestors of ornamentMeshes traversable
    let isAncestor = false;
    for (const om of ornamentMeshes) {
      let p: THREE.Object3D | null = om.parent;
      while (p) {
        if (p === obj) {
          isAncestor = true;
          break;
        }
        p = p.parent;
      }
      if (isAncestor) break;
    }
    if (!isAncestor) {
      nonOrnamentRoots.add(obj);
    }
  });

  const beforeChildren = new Set<THREE.Object3D>(sharedParent.children);
  batchStaticMeshes(sharedParent, {
    excludeRoots: nonOrnamentRoots,
    namePrefix: 'OrnamentDisplay_Group',
    freezeStaticTransforms: true,
    minGroupSize: 2,
  });

  // Collect newly created OrnamentDisplay_Group_* meshes + any unmerged originals still attached
  for (const child of sharedParent.children) {
    if (!beforeChildren.has(child) && child instanceof THREE.Mesh) {
      result.push(child);
    }
  }
  for (const list of byMat.values()) {
    for (const m of list) {
      if (m.parent) {
        m.updateMatrix();
        m.matrixAutoUpdate = false;
        result.push(m);
      }
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// Fast Bilinear Height Grid Sampler for Loaded GLB PlazaGround Meshes
// ---------------------------------------------------------------------------

function createGroundSamplerFromGlbPlaza(
  plazaMesh: THREE.Mesh | null,
): (x: number, z: number) => GroundSample {
  if (!plazaMesh) return samplePlazaGround;

  plazaMesh.updateMatrixWorld(true);
  const pos = plazaMesh.geometry.getAttribute('position');
  if (!pos || pos.count < 16) return samplePlazaGround;

  // Rasterize GLB PlazaGround vertex heights onto a 64x64 world lookup grid covering [-30, 30]
  const res = 64;
  const minCoord = -30;
  const span = 60;
  const sumH = new Float32Array(res * res);
  const counts = new Uint16Array(res * res);
  const v = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.set(pos.getX(i), pos.getY(i), pos.getZ(i)).applyMatrix4(
      plazaMesh.matrixWorld,
    );
    const gx = Math.round(((v.x - minCoord) / span) * (res - 1));
    const gz = Math.round(((v.z - minCoord) / span) * (res - 1));
    if (gx >= 0 && gx < res && gz >= 0 && gz < res) {
      const idx = gz * res + gx;
      sumH[idx] += v.y;
      counts[idx] += 1;
    }
  }

  const grid = new Float32Array(res * res);
  for (let gz = 0; gz < res; gz++) {
    for (let gx = 0; gx < res; gx++) {
      const idx = gz * res + gx;
      if (counts[idx] > 0) {
        grid[idx] = sumH[idx] / counts[idx];
      } else {
        const wx = minCoord + (gx / (res - 1)) * span;
        const wz = minCoord + (gz / (res - 1)) * span;
        grid[idx] = samplePlazaGround(wx, wz).height;
      }
    }
  }

  return (x: number, z: number): GroundSample => {
    const base = samplePlazaGround(x, z);
    // Preserve exact timber platform height & wood surface on Winterbahn boarding deck
    if (base.surface === 'wood') {
      return base;
    }

    const fx = ((x - minCoord) / span) * (res - 1);
    const fz = ((z - minCoord) / span) * (res - 1);
    if (fx < 0 || fx > res - 1 || fz < 0 || fz > res - 1) {
      return base;
    }

    const x0 = Math.floor(fx);
    const z0 = Math.floor(fz);
    const x1 = Math.min(res - 1, x0 + 1);
    const z1 = Math.min(res - 1, z0 + 1);
    const tx = fx - x0;
    const tz = fz - z0;

    const h00 = grid[z0 * res + x0];
    const h10 = grid[z0 * res + x1];
    const h01 = grid[z1 * res + x0];
    const h11 = grid[z1 * res + x1];
    const h0 = h00 + (h10 - h00) * tx;
    const h1 = h01 + (h11 - h01) * tx;
    const height = h0 + (h1 - h0) * tz;

    return { ...base, height };
  };
}

// ---------------------------------------------------------------------------
// GLB Market Scene Extraction (UCX Colliders, Sockets, Interactables, Lights)
// ---------------------------------------------------------------------------

function isCylinderColliderName(name: string): boolean {
  const n = name.toLowerCase();
  return (
    n.includes('treefence') ||
    n.includes('tree_fence') ||
    n.includes('barrel') ||
    n.includes('basket') ||
    n.includes('brazier') ||
    n.includes('lamp') ||
    n.includes('snowman') ||
    n.includes('pillar') ||
    n.includes('column') ||
    n.includes('post') ||
    n.includes('signpost') ||
    n.includes('cyl')
  );
}

interface InteractableSpecMapping {
  kind: InteractableKind;
  label: string;
  prompt: string;
  radius: number;
}

function classifyInteractNode(name: string): InteractableSpecMapping {
  const n = name.toLowerCase();
  if (n.includes('gluhwein') || n.includes('stall1') || n.includes('cocoa')) {
    return {
      kind: 'gluhwein',
      label: 'Glühwein & Hot Cocoa Tavern',
      prompt: 'Press E for a steaming cup of Glühwein',
      radius: 3.1,
    };
  }
  if (n.includes('ornament') || n.includes('stall2') || n.includes('glas')) {
    return {
      kind: 'ornaments',
      label: 'Glasbläserei Ornaments',
      prompt: 'Press E to cycle hand-blown ornament themes',
      radius: 3.1,
    };
  }
  if (n.includes('toy') || n.includes('stall3') || n.includes('carousel')) {
    return {
      kind: 'toys',
      label: 'Holzspielzeug & Carousel',
      prompt: 'Press E to spin the carved holiday carousel',
      radius: 3.1,
    };
  }
  if (n.includes('bakery') || n.includes('stall4') || n.includes('maroni')) {
    return {
      kind: 'bakery',
      label: 'Maroni & Lebkuchen Bakery',
      prompt: 'Press E for roasted chestnuts & Lebkuchen',
      radius: 3.1,
    };
  }
  if (n.includes('lantern') || n.includes('stall5') || n.includes('candle')) {
    return {
      kind: 'lanterns',
      label: 'Winterlaternen & Beeswax Candles',
      prompt: 'Press E to brighten the pierced-brass lanterns',
      radius: 3.1,
    };
  }
  if (n.includes('bell') || n.includes('stall6') || n.includes('station')) {
    return {
      kind: 'station-bell',
      label: 'Winterbahn Station Bell',
      prompt: 'Press E to ring the brass station bell',
      radius: 3.0,
    };
  }
  if (n.includes('switchbox') || n.includes('tree')) {
    return {
      kind: 'tree-switchbox',
      label: 'Christmas Tree Light Switchbox',
      prompt: 'Press E to cycle Christmas tree lighting choreography',
      radius: 2.8,
    };
  }
  if (n.includes('fire') || n.includes('basket') || n.includes('brazier')) {
    return {
      kind: 'fire-basket',
      label: 'Wrought-Iron Fire Basket',
      prompt: 'Press E to stoke the crackling fire basket',
      radius: 2.6,
    };
  }
  return {
    kind: 'train-board',
    label: 'Winterbahn Carriage',
    prompt: 'Press E to board the Winterbahn',
    radius: 3.2,
  };
}

export function processLoadedMarketGlb(
  gltf: GLTF,
  shaders: TSLShaderBundle,
  trackData: TrackSplineData,
): Omit<LoadedWorld, 'trainSockets' | 'source'> {
  const marketGroup = new THREE.Group();
  marketGroup.name = 'WintermarktGlbWorld';
  marketGroup.add(gltf.scene);
  marketGroup.updateMatrixWorld(true);

  const colliders: StaticCollider[] = [];
  const interactables: InteractableTarget[] = [];
  const firePitPositions: THREE.Vector3[] = [];
  const cocoaSteamPositions: THREE.Vector3[] = [];
  const stallLights: THREE.PointLight[] = [];
  const lanternLights: THREE.PointLight[] = [];
  let ornamentMeshes: THREE.Mesh[] = [];

  let toyCarouselPivot: THREE.Object3D | undefined;
  let treeStarNode: THREE.Object3D | undefined;
  let plazaGroundMesh: THREE.Mesh | null = null;
  let treePosition = new THREE.Vector3(0, samplePlazaGround(0, 0).height, 0);
  let treeStarPos = new THREE.Vector3(0, 14.3, 0);
  let foundTreeStar = false;
  let glbTreeBaseRadius = 3.55;
  let glbHasFestoonWires = false;

  const upgradeCtx: TSLUpgradeContext = {
    shaders,
    baubleCache: new Map(),
    signCache: new Map(),
    giftCounter: 0,
  };

  const ornamentSet = new Set<THREE.Mesh>();
  const ornamentRootNodes = new Set<THREE.Object3D>();
  const origMatMap = new Map<THREE.Mesh, OrigMeshMaterialMeta>();
  const seenInteractIds = new Set<string>();
  const box = new THREE.Box3();
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  const worldPos = new THREE.Vector3();

  gltf.scene.traverse((obj) => {
    const name = obj.name ?? '';
    const lower = name.toLowerCase();

    // Ensure no GLB-authored lights ever cast shadow maps (only moonlight & headlamp cast shadows in App.ts)
    if (obj instanceof THREE.Light) {
      obj.castShadow = false;
    }

    // 1) UCX_* Collision Hull Extraction
    if (lower.startsWith('ucx_')) {
      obj.visible = false;
      if (obj instanceof THREE.Mesh) {
        obj.castShadow = false;
        obj.receiveShadow = false;
      }
      box.setFromObject(obj);
      // Skip overhead roof/canopy colliders strictly above player head height (e.g. UCX_Station_Canopy at y=2.9..4.0)
      if (!box.isEmpty() && box.min.y <= 2.15) {
        box.getSize(size);
        box.getCenter(center);
        if (isCylinderColliderName(name)) {
          colliders.push({
            id: name,
            kind: 'cylinder',
            center: center.clone(),
            radius: Math.max(0.16, 0.5 * Math.max(size.x, size.z)),
            halfHeight: Math.max(0.5, 0.5 * size.y),
          });
        } else {
          colliders.push({
            id: name,
            kind: 'box',
            min: box.min.clone(),
            max: box.max.clone(),
          });
        }
      }
      return;
    }

    // 2) Named Sockets, Pivots, Landmarks & Interactables
    if (lower.startsWith('socket_steam_cocoa') || lower.includes('steam_cocoa')) {
      obj.getWorldPosition(worldPos);
      cocoaSteamPositions.push(worldPos.clone());
    }

    if (
      lower.startsWith('socket_firepit') ||
      lower.startsWith('socket_firebasket') ||
      lower.startsWith('socket_fire_pit') ||
      lower.startsWith('socket_fire_basket')
    ) {
      obj.getWorldPosition(worldPos);
      firePitPositions.push(worldPos.clone());
    }

    if (
      lower === 'toycarouselpivot' ||
      (!toyCarouselPivot && lower.includes('toycarouselpivot'))
    ) {
      toyCarouselPivot = obj;
    }

    if (lower.includes('treestar') && !(obj instanceof THREE.Light)) {
      if (!treeStarNode || lower === 'treestar') treeStarNode = obj;
      if (!foundTreeStar || lower === 'treestar') {
        obj.getWorldPosition(worldPos);
        treeStarPos.copy(worldPos);
        foundTreeStar = true;
      }
    } else if (lower === 'herochristmastree' || lower === 'herotree') {
      obj.getWorldPosition(worldPos);
      treePosition.copy(worldPos);
    } else if (lower.includes('herotreefoliage') || lower.includes('herotreefairylights')) {
      box.setFromObject(obj);
      if (!box.isEmpty()) {
        box.getSize(size);
        glbTreeBaseRadius = Math.max(glbTreeBaseRadius, 0.5 * Math.max(size.x, size.z) * 0.96);
      }
    }

    if (lower.includes('overheadfestoonlights')) {
      glbHasFestoonWires = true;
    }

    const parentNameLower = (obj.parent?.name ?? '').toLowerCase();

    if (
      lower.startsWith('ornamentdisplay') &&
      !parentNameLower.startsWith('ornamentdisplay')
    ) {
      ornamentRootNodes.add(obj);
      obj.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          const childMat = !Array.isArray(child.material)
            ? (child.material as THREE.Material | null)
            : null;
          const childMatLower = (childMat?.name ?? '').toLowerCase();
          // Keep brass ornament hanger caps static & brass; glass baubles recolor on E!
          if (!childMatLower.includes('brass')) {
            ornamentSet.add(child);
          }
        }
      });
    }

    if (
      lower.startsWith('interact_') &&
      !parentNameLower.startsWith('interact_') &&
      !seenInteractIds.has(name)
    ) {
      seenInteractIds.add(name);
      const spec = classifyInteractNode(name);
      obj.getWorldPosition(worldPos);
      interactables.push({
        id: name,
        kind: spec.kind,
        label: spec.label,
        prompt: spec.prompt,
        position: worldPos.clone(),
        radius: spec.radius,
        object: obj,
      });
    }

    // 3) Mesh Material Upgrade to TSL Shaders & Smart Shadow Culling
    if (obj instanceof THREE.Mesh) {
      const parentLower = (obj.parent?.name ?? '').toLowerCase();
      const origMatSingle = !Array.isArray(obj.material)
        ? (obj.material as THREE.Material | null)
        : null;
      const singleMatLower = (origMatSingle?.name ?? '').toLowerCase();

      // Hide static GLB duplicate fairy-bulb primitives on tree/festoons so our ~1,500
      // TSL animated twinkling InstancedMesh bulbs drive choreography cleanly without clashes
      if (
        singleMatLower === 'mat_warmbulb' &&
        (lower.includes('herotreefairylights') ||
          parentLower.includes('herotreefairylights') ||
          lower.includes('overheadfestoonlights') ||
          parentLower.includes('overheadfestoonlights'))
      ) {
        obj.visible = false;
        obj.castShadow = false;
        obj.receiveShadow = false;
        return;
      }

      if (lower === 'plazaground' || lower.includes('plazaground')) {
        plazaGroundMesh = obj;
        ensurePlazaGroundVertexColors(obj);
      }

      const ancestorTag = getAncestorTag(obj, gltf.scene);
      box.setFromObject(obj);
      if (!box.isEmpty()) {
        box.getCenter(center);
      } else {
        obj.getWorldPosition(center);
      }

      if (Array.isArray(obj.material)) {
        let firstMatName = '';
        obj.material = obj.material.map((orig) => {
          if (!firstMatName && orig?.name) firstMatName = orig.name;
          return resolveTSLMaterial(obj, orig, upgradeCtx) ?? orig;
        });
        configureMarketMeshShadows(obj, firstMatName, ancestorTag, center);
      } else {
        origMatMap.set(obj, {
          origMatName: origMatSingle?.name ?? '',
          origMat: origMatSingle,
        });
        const upgraded = resolveTSLMaterial(obj, origMatSingle, upgradeCtx);
        if (upgraded) {
          obj.material = upgraded;
        }
        configureMarketMeshShadows(obj, origMatSingle?.name ?? '', ancestorTag, center);
      }
    }
  });

  for (const m of ornamentSet) {
    ornamentMeshes.push(m);
  }

  // Ensure TreeStar light exists at top of Hero Tree
  if (!foundTreeStar) {
    treeStarPos.set(treePosition.x, treePosition.y + 14.3, treePosition.z);
  }
  const treeStarLight = new THREE.PointLight(0xffda8a, 34, 34, 1.45);
  treeStarLight.name = 'TreeStarLight';
  treeStarLight.position.copy(treeStarPos);
  treeStarLight.castShadow = false;
  marketGroup.add(treeStarLight);

  // Pooled warm stall lights (6 stalls) + Stall 5 star lantern lights + station canopy light
  const canonicalStalls = getCanonicalStallAnchors();
  for (const st of canonicalStalls) {
    const gy = samplePlazaGround(st.x, st.z).height;
    const sl = new THREE.PointLight(0xffb45c, 16, 13.5, 1.65);
    sl.name = `${st.id}_Light`;
    sl.position.set(st.x, gy + st.eaveY - 0.65, st.z);
    sl.castShadow = false;
    marketGroup.add(sl);
    stallLights.push(sl);

    // Ensure every stall has an interactable even if a GLB omitted an empty node
    if (!interactables.some((it) => it.kind === st.kind)) {
      const anchor = new THREE.Object3D();
      anchor.name = st.interactId;
      const fwdX = Math.sin(st.yaw) * (st.depth * 0.5 + 0.45);
      const fwdZ = Math.cos(st.yaw) * (st.depth * 0.5 + 0.45);
      anchor.position.set(st.x + fwdX, gy + 1.25, st.z + fwdZ);
      marketGroup.add(anchor);
      interactables.push({
        id: st.interactId,
        kind: st.kind,
        label: st.label,
        prompt: st.prompt,
        position: anchor.position.clone(),
        radius: 3.1,
        object: anchor,
      });
    }
  }

  // Ensure Tree Switchbox interactable exists
  if (!interactables.some((it) => it.kind === 'tree-switchbox')) {
    const sw = new THREE.Object3D();
    sw.name = 'Interact_Tree_Switchbox';
    sw.position.set(treePosition.x, treePosition.y + 1.15, treePosition.z + 3.6);
    marketGroup.add(sw);
    interactables.push({
      id: 'Interact_Tree_Switchbox',
      kind: 'tree-switchbox',
      label: 'Christmas Tree Light Switchbox',
      prompt: 'Press E to cycle Christmas tree lighting choreography',
      position: sw.position.clone(),
      radius: 2.8,
      object: sw,
    });
  }

  // Ensure fire pits & fire basket lights + interactables exist
  if (firePitPositions.length === 0) {
    for (const [fx, fz] of getCanonicalFireBasketPositions()) {
      const gy = samplePlazaGround(fx, fz).height;
      firePitPositions.push(new THREE.Vector3(fx, gy + 0.72, fz));
    }
  }

  firePitPositions.forEach((fp, idx) => {
    const fireLight = new THREE.PointLight(0xff7426, 12, 11, 1.65);
    fireLight.name = `FirePitLight_${idx + 1}`;
    fireLight.position.set(fp.x, fp.y + 0.35, fp.z);
    fireLight.castShadow = false;
    marketGroup.add(fireLight);
    lanternLights.push(fireLight);
  });

  if (!interactables.some((it) => it.kind === 'fire-basket')) {
    getCanonicalFireBasketPositions().forEach(([fx, fz], idx) => {
      const gy = samplePlazaGround(fx, fz).height;
      const node = new THREE.Object3D();
      node.name = `Interact_FireBasket_${idx + 1}`;
      node.position.set(fx, gy + 0.85, fz);
      marketGroup.add(node);
      interactables.push({
        id: node.name,
        kind: 'fire-basket',
        label: 'Wrought-Iron Fire Basket',
        prompt: 'Press E to stoke the crackling fire basket',
        position: node.position.clone(),
        radius: 2.6,
        object: node,
      });
    });
  }

  // Ensure Stall 5 lantern lights & Station canopy light exist for lantern brightening
  const stall5 = canonicalStalls[4];
  if (stall5) {
    const gy = samplePlazaGround(stall5.x, stall5.z).height;
    for (const offset of [-1.0, 0, 1.0]) {
      const ll = new THREE.PointLight(0xffc766, 9, 10, 1.6);
      ll.name = `Stall5_LanternLight_${offset}`;
      ll.position.set(
        stall5.x + Math.cos(stall5.yaw) * offset + Math.sin(stall5.yaw) * 1.45,
        gy + 2.2,
        stall5.z - Math.sin(stall5.yaw) * offset + Math.cos(stall5.yaw) * 1.45,
      );
      ll.castShadow = false;
      marketGroup.add(ll);
      lanternLights.push(ll);
    }
  }
  const stationCanopyLight = new THREE.PointLight(0xffc36d, 15, 16, 1.5);
  stationCanopyLight.name = 'StationCanopyLight';
  stationCanopyLight.position.set(12.5, 2.9, 16.5);
  stationCanopyLight.castShadow = false;
  marketGroup.add(stationCanopyLight);
  lanternLights.push(stationCanopyLight);

  // Ensure cocoa steam positions fallback if GLB lacked sockets
  if (cocoaSteamPositions.length === 0) {
    cocoaSteamPositions.push(new THREE.Vector3(-10.8, 1.65, -5.1));
  }

  // Safety fallback colliders if GLB contained zero UCX_* collision hulls
  if (colliders.length === 0) {
    colliders.push(
      {
        id: 'UCX_TreeFence_Fallback',
        kind: 'cylinder',
        center: new THREE.Vector3(treePosition.x, treePosition.y + 0.9, treePosition.z),
        radius: 3.55,
        halfHeight: 1.15,
      },
      {
        id: 'UCX_PerimeterNorth_Fallback',
        kind: 'box',
        min: new THREE.Vector3(-30, -1, -32),
        max: new THREE.Vector3(30, 14, -24.8),
      },
      {
        id: 'UCX_PerimeterSouth_Fallback',
        kind: 'box',
        min: new THREE.Vector3(-30, -1, 24.8),
        max: new THREE.Vector3(30, 14, 32),
      },
      {
        id: 'UCX_PerimeterWest_Fallback',
        kind: 'box',
        min: new THREE.Vector3(-32, -1, -30),
        max: new THREE.Vector3(-25.4, 14, 30),
      },
      {
        id: 'UCX_PerimeterEast_Fallback',
        kind: 'box',
        min: new THREE.Vector3(25.4, -1, -30),
        max: new THREE.Vector3(32, 14, 30),
      },
    );
    for (const st of canonicalStalls) {
      colliders.push({
        id: `UCX_${st.id}_Fallback`,
        kind: 'cylinder',
        center: new THREE.Vector3(st.x, 1.5, st.z),
        radius: Math.max(st.width, st.depth) * 0.48,
        halfHeight: 1.6,
      });
    }
  }

  // Attach ~1,500 instanced twinkling fairy-light bulbs fitted to the GLB Hero Tree envelope!
  const { fairyLightMesh, wireMesh } = buildFairyLightOverlay(
    shaders,
    treePosition,
    {
      treeBaseRadius: glbTreeBaseRadius,
      treeTopY: Math.max(12.2, treeStarPos.y - 0.55),
      includeWires: !glbHasFestoonWires,
    },
  );
  if (wireMesh) marketGroup.add(wireMesh);
  marketGroup.add(fairyLightMesh);

  marketGroup.updateMatrixWorld(true);

  // Build bilinear ground height sampler from PlazaGround before static transform freezing
  const resolvedPlazaMesh = plazaGroundMesh as THREE.Mesh | null;
  const resolvedTreeStar = treeStarNode as THREE.Object3D | undefined;
  const resolvedCarousel = toyCarouselPivot as THREE.Object3D | undefined;
  const groundSampler = createGroundSamplerFromGlbPlaza(resolvedPlazaMesh);

  // 4) Batch Stall 2 glass ornaments by color into OrnamentDisplay_Group_* meshes
  //    (leaves OrnamentDisplay_01..12 nodes intact & lets brass hanger caps batch statically!)
  ornamentMeshes = batchOrnamentDisplayMeshes(ornamentMeshes, marketGroup);

  // 5) Consolidate flat untextured solid-color GLB materials & batch ToyCarouselPivot internals
  const marketExcludeRoots = new Set<THREE.Object3D>([
    fairyLightMesh,
    ...ornamentMeshes,
  ]);
  if (resolvedPlazaMesh) marketExcludeRoots.add(resolvedPlazaMesh);
  if (resolvedCarousel) marketExcludeRoots.add(resolvedCarousel);
  if (resolvedTreeStar) marketExcludeRoots.add(resolvedTreeStar);

  if (resolvedCarousel) {
    consolidateFlatMarketMaterials(
      resolvedCarousel,
      shaders,
      origMatMap,
      new Set<THREE.Object3D>(),
    );
    batchStaticMeshes(resolvedCarousel, {
      namePrefix: 'CarouselBatched',
      freezeStaticTransforms: true,
    });
    resolvedCarousel.matrixAutoUpdate = true;
  }

  consolidateFlatMarketMaterials(
    marketGroup,
    shaders,
    origMatMap,
    marketExcludeRoots,
  );

  // 6) Static material batching across the entire market world (582 primitives -> ~33 static batches!)
  const preserveNodes: THREE.Object3D[] = [
    ...interactables.map((it) => it.object),
    ...ornamentRootNodes,
  ];
  batchStaticMeshes(marketGroup, {
    excludeRoots: marketExcludeRoots,
    shouldExcludeSubtree: (obj) => {
      const lower = (obj.name ?? '').toLowerCase();
      return (
        lower === 'toycarouselpivot' ||
        lower === 'treestar' ||
        lower === 'herotreestar' ||
        lower === 'plazaground' ||
        lower === 'fairylightbulbs' ||
        lower.startsWith('ucx_')
      );
    },
    preserveNodes,
    namePrefix: 'Batched',
    freezeStaticTransforms: true,
  });

  // Freeze static root leaf meshes (`PlazaGround`, `FairyLightBulbs`) while keeping animated nodes live
  if (resolvedPlazaMesh) {
    resolvedPlazaMesh.updateMatrix();
    resolvedPlazaMesh.matrixAutoUpdate = false;
  }
  fairyLightMesh.updateMatrix();
  fairyLightMesh.matrixAutoUpdate = false;
  if (resolvedTreeStar) {
    resolvedTreeStar.matrixAutoUpdate = true;
  }
  if (resolvedCarousel) {
    resolvedCarousel.matrixAutoUpdate = true;
  }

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
    groundSampler,
  };
}

// ---------------------------------------------------------------------------
// GLB Steam Train Extraction & Socket Safeguards
// ---------------------------------------------------------------------------

function findNodeCaseInsensitive(
  root: THREE.Object3D,
  candidates: string[],
): THREE.Object3D | null {
  for (const exact of candidates) {
    const direct = root.getObjectByName(exact);
    if (direct) return direct;
  }
  const lowerTargets = candidates.map((c) => c.toLowerCase());
  let found: THREE.Object3D | null = null;
  root.traverse((obj) => {
    if (found) return;
    const n = (obj.name ?? '').toLowerCase();
    for (const target of lowerTargets) {
      if (n === target || n.startsWith(`${target}.`) || n.includes(target)) {
        found = obj;
        return;
      }
    }
  });
  return found;
}

function ensureSocket(
  searchRoot: THREE.Object3D,
  fallbackParent: THREE.Object3D,
  name: string,
  aliases: string[],
  fallbackPos: [number, number, number],
): THREE.Object3D {
  const existing = findNodeCaseInsensitive(searchRoot, [name, ...aliases]);
  if (existing) return existing;

  const fallback = new THREE.Object3D();
  fallback.name = name;
  fallback.position.set(fallbackPos[0], fallbackPos[1], fallbackPos[2]);
  fallbackParent.add(fallback);
  return fallback;
}

export function processLoadedTrainGlb(
  gltf: GLTF,
  shaders: TSLShaderBundle,
): TrainSockets | null {
  const root = new THREE.Group();
  root.name = 'SteamTrainRoot';

  const upgradeCtx: TSLUpgradeContext = {
    shaders,
    baubleCache: new Map(),
    signCache: new Map(),
    giftCounter: 0,
  };

  gltf.scene.updateMatrixWorld(true);

  // Upgrade all train mesh materials to TSL metal/ember/enamel shaders & cull small shadow casters
  gltf.scene.traverse((obj) => {
    if (obj instanceof THREE.Light) {
      obj.castShadow = false;
      return;
    }
    if (!(obj instanceof THREE.Mesh)) return;
    const ancestorTag = getAncestorTag(obj, gltf.scene);
    if (Array.isArray(obj.material)) {
      let firstMatName = '';
      obj.material = obj.material.map((orig) => {
        if (!firstMatName && orig?.name) firstMatName = orig.name;
        return resolveTSLMaterial(obj, orig, upgradeCtx) ?? orig;
      });
      configureTrainMeshShadows(obj, firstMatName, ancestorTag);
    } else {
      const origMat = obj.material as THREE.Material | null;
      const upgraded = resolveTSLMaterial(obj, origMat, upgradeCtx);
      if (upgraded) {
        obj.material = upgraded;
      }
      configureTrainMeshShadows(obj, origMat?.name ?? '', ancestorTag);
    }
  });

  const locomotive = findNodeCaseInsensitive(gltf.scene, [
    'Locomotive',
    'SteamLocomotive',
    'Loco',
  ]);
  const tender = findNodeCaseInsensitive(gltf.scene, ['CoalTender', 'Tender']);
  const carriage = findNodeCaseInsensitive(gltf.scene, [
    'PassengerCarriage',
    'Carriage',
    'PassengerWagon',
  ]);

  // Require at least the locomotive & carriage to be present; otherwise fall back to procedural train
  if (!locomotive || !carriage) {
    return null;
  }

  // Reparent the 3 train cars cleanly as direct children of SteamTrainRoot
  const resolvedTender = tender ?? new THREE.Group();
  if (!tender) {
    resolvedTender.name = 'CoalTender';
    resolvedTender.position.set(0, 0, -3.55);
  }

  root.attach(locomotive);
  if (tender) {
    root.attach(resolvedTender);
  } else {
    root.add(resolvedTender);
  }
  root.attach(carriage);
  root.updateMatrixWorld(true);

  const chimney = ensureSocket(locomotive, locomotive, 'Socket_Chimney', ['Chimney'], [0, 2.9, 1.62]);
  const firebox = ensureSocket(locomotive, locomotive, 'Socket_Firebox', ['Firebox'], [0, 1.24, -0.9]);
  const headlamp = ensureSocket(locomotive, locomotive, 'Socket_Headlamp', ['Headlamp'], [0, 2.14, 2.16]);
  const cylinderL = ensureSocket(locomotive, locomotive, 'Socket_Cylinder_L', ['Cylinder_L'], [0.66, 0.34, 1.54]);
  const cylinderR = ensureSocket(locomotive, locomotive, 'Socket_Cylinder_R', ['Cylinder_R'], [-0.66, 0.34, 1.54]);

  const wheelFL = ensureSocket(locomotive, locomotive, 'Wheel_FL', ['DriveWheel_FL'], [0.375, 0.42, 0.82]);
  const wheelFR = ensureSocket(locomotive, locomotive, 'Wheel_FR', ['DriveWheel_FR'], [-0.375, 0.42, 0.82]);
  const wheelRL = ensureSocket(locomotive, locomotive, 'Wheel_RL', ['DriveWheel_RL'], [0.375, 0.42, -0.82]);
  const wheelRR = ensureSocket(locomotive, locomotive, 'Wheel_RR', ['DriveWheel_RR'], [-0.375, 0.42, -0.82]);

  const rodL = ensureSocket(locomotive, locomotive, 'Rod_L', ['CouplingRod_L', 'ConnectingRod_L'], [0.47, 0.42, 0]);
  const rodR = ensureSocket(locomotive, locomotive, 'Rod_R', ['CouplingRod_R', 'ConnectingRod_R'], [-0.47, 0.42, 0]);

  const passengerSeat = ensureSocket(
    carriage,
    carriage,
    'Socket_PassengerSeat',
    ['PassengerSeat'],
    [0, 0.72, 0.05],
  );
  const lanternF = ensureSocket(
    carriage,
    carriage,
    'Socket_CarriageLantern_F',
    ['CarriageLantern_F'],
    [0, 2.16, 1.88],
  );
  const lanternR = ensureSocket(
    carriage,
    carriage,
    'Socket_CarriageLantern_R',
    ['CarriageLantern_R'],
    [0, 2.16, -1.88],
  );

  // Add subtle warm carriage lantern point lights if the GLB sockets don't already carry lights
  for (const lantern of [lanternF, lanternR]) {
    const hasLight = lantern.children.some((c) => c instanceof THREE.PointLight);
    if (!hasLight) {
      const pl = new THREE.PointLight(0xffc368, 7, 9, 1.6);
      pl.castShadow = false;
      lantern.add(pl);
    }
  }

  // Prefer exact axle height above rail top (avoids flange oversize), falling back to bbox measurement
  let wheelRadius = 0.42;
  if (wheelFL.position.y >= 0.25 && wheelFL.position.y <= 0.65) {
    wheelRadius = Number(wheelFL.position.y.toFixed(3));
  } else {
    const wheelBox = new THREE.Box3().setFromObject(wheelFL);
    if (!wheelBox.isEmpty()) {
      const wheelSize = new THREE.Vector3();
      wheelBox.getSize(wheelSize);
      const measured = 0.5 * Math.max(wheelSize.y, wheelSize.z);
      if (measured >= 0.25 && measured <= 0.65) {
        wheelRadius = Number(measured.toFixed(3));
      }
    }
  }
  const crankRadius = Number(Math.min(0.22, Math.max(0.14, wheelRadius * 0.476)).toFixed(3));

  // Batch static sub-meshes in each train car's local space while preserving every animated wheel, rod, & socket!
  batchStaticMeshes(locomotive, {
    excludeRoots: [
      wheelFL,
      wheelFR,
      wheelRL,
      wheelRR,
      rodL,
      rodR,
      chimney,
      firebox,
      headlamp,
      cylinderL,
      cylinderR,
    ],
    shouldExcludeSubtree: (obj) => {
      const l = (obj.name ?? '').toLowerCase();
      return (
        l.startsWith('wheel_') ||
        l.startsWith('drivewheel_') ||
        l.startsWith('rod_') ||
        l.startsWith('couplingrod') ||
        l.startsWith('connectingrod') ||
        l.startsWith('socket_')
      );
    },
    namePrefix: 'LocoBatched',
    freezeStaticTransforms: true,
  });

  batchStaticMeshes(resolvedTender, {
    shouldExcludeSubtree: (obj) => (obj.name ?? '').toLowerCase().startsWith('socket_'),
    namePrefix: 'TenderBatched',
    freezeStaticTransforms: true,
  });

  batchStaticMeshes(carriage, {
    excludeRoots: [passengerSeat, lanternF, lanternR],
    shouldExcludeSubtree: (obj) => (obj.name ?? '').toLowerCase().startsWith('socket_'),
    namePrefix: 'CarriageBatched',
    freezeStaticTransforms: true,
  });

  // Ensure articulated cars, driving wheels & coupling rods keep dynamic matrix updates enabled
  root.matrixAutoUpdate = true;
  locomotive.matrixAutoUpdate = true;
  resolvedTender.matrixAutoUpdate = true;
  carriage.matrixAutoUpdate = true;
  for (const dyn of [wheelFL, wheelFR, wheelRL, wheelRR, rodL, rodR]) {
    dyn.matrixAutoUpdate = true;
  }
  root.updateMatrixWorld(true);

  return {
    root,
    locomotive,
    tender: resolvedTender,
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
    carriageLanterns: [lanternF, lanternR],
    wheelRadius,
    crankRadius,
  };
}

// ---------------------------------------------------------------------------
// Public World Loader Entrypoint
// ---------------------------------------------------------------------------

export async function loadWintermarktWorld(
  shaders: TSLShaderBundle,
  options?: {
    forceProcedural?: boolean;
    onProgress?: (stage: string) => void;
  },
): Promise<LoadedWorld> {
  const report = (stage: string) => {
    options?.onProgress?.(stage);
  };

  const urlForcesProcedural =
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('procedural') === '1';
  const forceProcedural = Boolean(options?.forceProcedural) || urlForcesProcedural;

  let trackData: TrackSplineData = DEFAULT_TRACK_SPLINE;
  let marketResult: Omit<LoadedWorld, 'trainSockets' | 'source'> | null = null;
  let trainSockets: TrainSockets | null = null;
  let marketSource: 'glb' | 'procedural' = 'procedural';
  let trainSource: 'glb' | 'procedural' = 'procedural';

  if (!forceProcedural) {
    report('Loading Winterbahn track layout...');
    trackData = await loadTrackSplineSafe();

    const dracoLoader = new DRACOLoader();
    dracoLoader.setDecoderPath(MODEL_PATHS.dracoDecoder);
    const gltfLoader = new GLTFLoader();
    gltfLoader.setDRACOLoader(dracoLoader);

    try {
      report('Loading Wintermarkt architectural assets...');
      const [marketGltf, trainGltf] = await Promise.all([
        loadGlbSafe(gltfLoader, MODEL_PATHS.marketGlb),
        loadGlbSafe(gltfLoader, MODEL_PATHS.trainGlb),
      ]);

      if (marketGltf) {
        report('Upgrading Wintermarkt materials to TSL...');
        marketResult = processLoadedMarketGlb(marketGltf, shaders, trackData);
        marketSource = 'glb';
      }

      if (trainGltf) {
        report('Rigging 1898 steam locomotive sockets...');
        const extracted = processLoadedTrainGlb(trainGltf, shaders);
        if (extracted) {
          trainSockets = extracted;
          trainSource = 'glb';
        }
      }
    } finally {
      dracoLoader.dispose();
    }
  }

  if (!marketResult || !trainSockets) {
    const fallbackBuilder = await import('./ProceduralFallbackBuilder');

    if (!marketResult) {
      report('Building procedural Wintermarkt 1898 plaza...');
      marketResult = fallbackBuilder.buildProceduralMarket(shaders, trackData);
      marketSource = 'procedural';
    }

    if (!trainSockets) {
      report('Assembling procedural 0-4-0T steam locomotive...');
      trainSockets = fallbackBuilder.buildProceduralTrain(shaders);
      trainSource = 'procedural';
    }
  }

  report('Wintermarkt 1898 ready');

  return {
    ...marketResult,
    trainSockets,
    source: {
      market: marketSource,
      train: trainSource,
    },
  };
}
