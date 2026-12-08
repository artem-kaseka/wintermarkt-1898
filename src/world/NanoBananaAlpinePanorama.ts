import * as THREE from 'three/webgpu';
import {
  clamp,
  color,
  dot,
  float,
  mix,
  normalize,
  positionLocal,
  sin,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';

/**
 * Supported mood identifiers for the Nano Banana 3 Alpine Panorama.
 * Accepts both the canonical brief mood names (`twilight`, `night`, `snowstorm`)
 * and WintermarktApp's `TimeMood` identifiers (`blue-hour`, `deep-night`, `blizzard`).
 */
export type AlpinePanoramaMood =
  | 'twilight'
  | 'night'
  | 'snowstorm'
  | 'blue-hour'
  | 'deep-night'
  | 'blizzard';

type CanonicalMood = 'twilight' | 'night' | 'snowstorm';

export interface AlpinePanoramaHandle {
  group: THREE.Group;
  ready: Promise<void>;
  setMood: (mood: AlpinePanoramaMood) => void;
  update: (elapsed: number) => void;
  dispose: () => void;
}

/** Exact names of the legacy procedural horizon meshes in `src/App.ts` (`buildAlpineMountainRing`). */
export const REPLACED_ALPINE_MESH_NAMES = [
  'AlpineFoothillRing',
  'AlpineSummitRing',
] as const;

const LEGACY_ALPINE_NAME_SET = new Set<string>(REPLACED_ALPINE_MESH_NAMES);

const PEAKS_REL_PATH = 'textures/sky/alpine_peaks_panorama.webp';
const TREELINE_REL_PATH = 'textures/sky/alpine_treeline_panorama.webp';

// Canonical moon direction matching `src/App.ts` (`CANONICAL_MOON_DIR`)
const MOON_DIR = new THREE.Vector3(-0.35, 0.78, -0.52).normalize();

// Outer Karwendel Alps cylinder: sits cleanly outside the village (45m corner radius)
// and inside StarfieldDome (216m), AlpineSkyDome (240m), and camera far plane (340m).
const PEAKS_RADIUS = 156;
const PEAKS_HEIGHT = 120; // Spans y = -18m .. +102m; ridge crests sit ~y = 50m..81m
const PEAKS_CENTER_Y = 42;
const PEAKS_SEGMENTS = 96;

// Inner snow-laden Bavarian Norway spruce treeline cylinder: tucked cleanly outside
// PerimeterFachwerkTown diagonal corners (~45.3m) so zero branches clip inside the plaza.
const TREELINE_RADIUS = 64;
const TREELINE_HEIGHT = 44; // Spans y = -6m .. +38m; spruce crowns peek ~y = 22m..31m
const TREELINE_CENTER_Y = 16;
const TREELINE_SEGMENTS = 72;
const TREELINE_REPEAT_X = 2; // 2x seamless 2048x512 wrap -> ~1:1 natural pine proportions

interface PanoramaMoodConfig {
  peaksTint: THREE.Color;
  treelineTint: THREE.Color;
  mistColor: THREE.Color;
  peaksMistStrength: number;
  treelineMistStrength: number;
  horizonWarmth: number;
  auroraRim: number;
  moonRim: number;
}

const MOOD_CONFIGS: Record<CanonicalMood, PanoramaMoodConfig> = {
  twilight: {
    // Cool luminous Alpine blue-hour violet-slate matching App.ts blue-hour sky (#192e54..#2e4568)
    peaksTint: new THREE.Color('#a9c2eb'),
    treelineTint: new THREE.Color('#8ba5cc'),
    mistColor: new THREE.Color('#1f3458'),
    peaksMistStrength: 0.28,
    treelineMistStrength: 0.16,
    horizonWarmth: 0.17,
    auroraRim: 0.1,
    moonRim: 0.2,
  },
  night: {
    // Deep moonlit silver-indigo with faint northern emerald Aurora Borealis ridge catchlight
    peaksTint: new THREE.Color('#6887bc'),
    treelineTint: new THREE.Color('#4c668f'),
    mistColor: new THREE.Color('#0a1529'),
    peaksMistStrength: 0.24,
    treelineMistStrength: 0.15,
    horizonWarmth: 0.13,
    auroraRim: 0.3,
    moonRim: 0.24,
  },
  snowstorm: {
    // Soft misty slate-white blizzard veil dissolving far peaks deeper than closer spruce trees
    peaksTint: new THREE.Color('#8da2bd'),
    treelineTint: new THREE.Color('#7f94b0'),
    mistColor: new THREE.Color('#25364c'),
    peaksMistStrength: 0.74,
    treelineMistStrength: 0.54,
    horizonWarmth: 0.06,
    auroraRim: 0.02,
    moonRim: 0.05,
  },
};

function normalizeMood(mood: AlpinePanoramaMood): CanonicalMood {
  switch (mood) {
    case 'night':
    case 'deep-night':
      return 'night';
    case 'snowstorm':
    case 'blizzard':
      return 'snowstorm';
    case 'twilight':
    case 'blue-hour':
    default:
      return 'twilight';
  }
}

function resolvePublicUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  const cleanRel = relativePath.replace(/^\/+/, '');
  if (typeof window !== 'undefined' && window.location?.href) {
    return new URL(`${normalizedBase}${cleanRel}`, window.location.origin).href;
  }
  return `${normalizedBase}${cleanRel}`;
}

/**
 * Safely fetches an image texture while rejecting Vite SPA HTML 404 fallbacks
 * without emitting uncaught console errors when assets are not yet present.
 */
async function loadPanoramaTextureSafe(
  relativePath: string,
  repeatX: number,
): Promise<THREE.Texture | null> {
  const url = resolvePublicUrl(relativePath);
  try {
    const res = await fetch(url, { cache: 'default' });
    if (!res.ok) return null;

    const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
    if (!contentType.startsWith('image/')) {
      return null;
    }

    const blob = await res.blob();
    if (blob.size < 64) return null;

    const objUrl = URL.createObjectURL(blob);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.decoding = 'async';
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error(`Failed to decode ${relativePath}`));
        el.src = objUrl;
      });

      if (img.naturalWidth === 0 || img.naturalHeight === 0) {
        return null;
      }

      const tex = new THREE.Texture(img);
      tex.name = relativePath;
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.repeat.set(repeatX, 1);
      tex.flipY = true;
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.anisotropy = 4;
      tex.needsUpdate = true;
      return tex;
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  } catch {
    return null;
  }
}

interface PanoramaUniforms {
  time: THREE.UniformNode<'float'>;
  peaksTint: THREE.UniformNode<'color'>;
  treelineTint: THREE.UniformNode<'color'>;
  mistColor: THREE.UniformNode<'color'>;
  peaksMist: THREE.UniformNode<'float'>;
  treelineMist: THREE.UniformNode<'float'>;
  horizonWarmth: THREE.UniformNode<'float'>;
  auroraRim: THREE.UniformNode<'float'>;
  moonRim: THREE.UniformNode<'float'>;
}

/**
 * Builds a WebGPU-native TSL `MeshBasicNodeMaterial` for an inside-facing open cylinder
 * with transparent upper sky, aerial perspective valley mist, warm village horizon bounce,
 * moonlit snow crest sheen, and subtle northern emerald Aurora Borealis ridge catchlight.
 */
function createPanoramaMaterial(
  name: string,
  tex: THREE.Texture,
  u: PanoramaUniforms,
  options: {
    isOuterPeaks: boolean;
    repeatX: number;
  },
): THREE.MeshBasicNodeMaterial {
  const mat = new THREE.MeshBasicNodeMaterial();
  mat.name = name;
  mat.side = THREE.BackSide;
  mat.transparent = true;
  mat.depthWrite = false;
  mat.depthTest = true;
  mat.fog = false; // Handled analytically below so distant peaks blend naturally without dull grey fog

  // Flip horizontal U so the stitched panorama reads naturally left-to-right from inside
  // the cylinder while keeping u = 0.5 centered directly North (-Z) behind the Clock Tower.
  const baseUV = uv();
  const sampleUV = vec2(
    float(1.0).sub(baseUV.x).mul(options.repeatX),
    baseUV.y,
  );

  const texSample = texture(tex, sampleUV);
  const baseRgb = texSample.rgb;
  const rawAlpha = texSample.a;

  // Luminance mask isolates bright moonlit snow slopes & cornices from shadowed granite/pine
  const luma = dot(baseRgb, vec3(0.2126, 0.7152, 0.0722));
  const snowMask = smoothstep(0.24, 0.72, luma);

  // World direction along the cylinder (center at origin) for moon & northern aurora alignment
  const dir = normalize(positionLocal);
  const northWeight = smoothstep(0.05, 0.85, clamp(dir.z.negate(), 0.0, 1.0));
  const moonAlign = smoothstep(
    -0.15,
    0.88,
    dot(dir, vec3(MOON_DIR.x, MOON_DIR.y, MOON_DIR.z)),
  );

  const layerTint = options.isOuterPeaks ? u.peaksTint.rgb : u.treelineTint.rgb;
  const layerMistStrength = options.isOuterPeaks ? u.peaksMist : u.treelineMist;

  // Mood-calibrated base coloration (restrained below HDR bloom threshold ~0.92)
  let col = baseRgb.mul(layerTint);

  // Subtle cool moonlit silver crest sheen on high snow cornices / frosted spruce crowns
  const crestHeight = smoothstep(
    options.isOuterPeaks ? 0.34 : 0.42,
    options.isOuterPeaks ? 0.78 : 0.8,
    baseUV.y,
  );
  const moonSheen = color('#c4defc')
    .rgb.mul(snowMask)
    .mul(crestHeight)
    .mul(moonAlign.mul(0.65).add(0.35))
    .mul(u.moonRim)
    .mul(options.isOuterPeaks ? 0.42 : 0.24);
  col = col.add(moonSheen);

  // Subtle shimmering emerald-teal Aurora Borealis reflection on northern Alpine snow ridges
  if (options.isOuterPeaks) {
    const auroraRipple = sin(
      baseUV.x.mul(18.0).sub(u.time.mul(0.28)),
    )
      .mul(0.24)
      .add(sin(baseUV.x.mul(37.0).add(u.time.mul(0.41))).mul(0.14))
      .add(0.76);
    const auroraTint = mix(
      color('#42cf98').rgb,
      color('#52afd4').rgb,
      smoothstep(0.45, 0.82, baseUV.y),
    );
    const auroraBounce = auroraTint
      .mul(snowMask)
      .mul(crestHeight)
      .mul(northWeight)
      .mul(auroraRipple)
      .mul(u.auroraRim)
      .mul(0.34);
    col = col.add(auroraBounce);
  }

  // Height-aware blue-hour / blizzard aerial perspective mist (heavier in lower valleys, clearer at high peaks)
  const valleyMistBand = float(1.0).sub(
    smoothstep(
      options.isOuterPeaks ? 0.14 : 0.08,
      options.isOuterPeaks ? 0.72 : 0.64,
      baseUV.y,
    ),
  );
  const mistWave = sin(
    baseUV.x.mul(12.566).add(u.time.mul(options.isOuterPeaks ? 0.045 : 0.075)),
  )
    .mul(0.06)
    .add(0.94);
  const mistFactor = clamp(
    layerMistStrength.mul(float(0.42).add(valleyMistBand.mul(0.72))).mul(mistWave),
    0.0,
    0.92,
  );
  col = mix(col, u.mistColor.rgb, mistFactor);

  // Subtle warm Bavarian village lantern valley bounce hugging the lowest foothills & treeline base
  const lowerGlowBand = float(1.0).sub(
    smoothstep(0.06, options.isOuterPeaks ? 0.36 : 0.44, baseUV.y),
  );
  const villageWarmBounce = color('#784526')
    .rgb.mul(lowerGlowBand)
    .mul(u.horizonWarmth)
    .mul(options.isOuterPeaks ? 0.38 : 0.58);
  col = col.add(villageWarmBounce);

  // Softly guard HDR ceiling so snow ridges stay filmic and never trigger false bloom halos
  mat.colorNode = clamp(col, vec3(0.0, 0.0, 0.0), vec3(0.84, 0.86, 0.9));
  mat.opacityNode = clamp(rawAlpha, 0.0, 1.0);

  return mat;
}

/**
 * Mounts the photorealistic Nano Banana 3 360-degree Bavarian Karwendel Alps & winter
 * spruce treeline panorama into `scene`.
 *
 * Keeps the legacy procedural `AlpineFoothillRing` & `AlpineSummitRing` meshes visible
 * until `public/textures/sky/alpine_peaks_panorama.webp` has loaded cleanly, then hides
 * them automatically so there is zero flash and rock-solid fallback if assets are absent.
 */
export function mountNanoBananaAlpinePanorama(
  scene: THREE.Scene,
): AlpinePanoramaHandle {
  const group = new THREE.Group();
  group.name = 'NanoBananaAlpinePanorama';
  scene.add(group);

  let targetMood: CanonicalMood = 'twilight';
  let lastElapsed = -1;
  let disposed = false;
  let peaksLoaded = false;
  let legacyHidden = false;

  const initial = MOOD_CONFIGS[targetMood];
  const u: PanoramaUniforms = {
    time: uniform(0),
    peaksTint: uniform(initial.peaksTint.clone()),
    treelineTint: uniform(initial.treelineTint.clone()),
    mistColor: uniform(initial.mistColor.clone()),
    peaksMist: uniform(initial.peaksMistStrength),
    treelineMist: uniform(initial.treelineMistStrength),
    horizonWarmth: uniform(initial.horizonWarmth),
    auroraRim: uniform(initial.auroraRim),
    moonRim: uniform(initial.moonRim),
  };

  const ownedGeometries: THREE.BufferGeometry[] = [];
  const ownedMaterials: THREE.Material[] = [];
  const ownedTextures: THREE.Texture[] = [];
  const hiddenLegacyMeshes: THREE.Object3D[] = [];

  const hideLegacyMountainRings = (): void => {
    if (legacyHidden || disposed) return;
    let foundAny = false;
    scene.traverse((obj) => {
      if (LEGACY_ALPINE_NAME_SET.has(obj.name)) {
        if (obj.visible) {
          obj.visible = false;
          hiddenLegacyMeshes.push(obj);
        }
        foundAny = true;
      }
    });
    if (foundAny) {
      legacyHidden = true;
    }
  };

  // Load outer Karwendel Alps panorama (replaces AlpineFoothillRing & AlpineSummitRing on success)
  const peaksReady = loadPanoramaTextureSafe(PEAKS_REL_PATH, 1).then((tex) => {
    if (!tex) return;
    if (disposed) {
      tex.dispose();
      return;
    }

    const geo = new THREE.CylinderGeometry(
      PEAKS_RADIUS,
      PEAKS_RADIUS,
      PEAKS_HEIGHT,
      PEAKS_SEGMENTS,
      1,
      true,
    );
    const mat = createPanoramaMaterial(
      'NanoBananaAlpinePeaksTSL',
      tex,
      u,
      { isOuterPeaks: true, repeatX: 1 },
    );
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = 'NanoBananaAlpinePeaks';
    mesh.position.y = PEAKS_CENTER_Y;
    // Renders after AlpineSkyDome (-10), Starfield (-9), and Aurora (-8) so transparent sky
    // leaves stars/moon/aurora 100% live while opaque snow peaks cleanly occlude aurora behind ridges,
    // and depthTest=true guarantees all opaque village buildings & Clock Tower draw in front!
    mesh.renderOrder = -7;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.frustumCulled = false;
    mesh.updateMatrix();
    mesh.matrixAutoUpdate = false;

    group.add(mesh);
    ownedGeometries.push(geo);
    ownedMaterials.push(mat);
    ownedTextures.push(tex);

    peaksLoaded = true;
    hideLegacyMountainRings();
  });

  // Load inner snow-laden Bavarian Norway spruce treeline panorama
  const treelineReady = loadPanoramaTextureSafe(
    TREELINE_REL_PATH,
    TREELINE_REPEAT_X,
  ).then(
    (tex) => {
      if (!tex) return;
      if (disposed) {
        tex.dispose();
        return;
      }

      const geo = new THREE.CylinderGeometry(
        TREELINE_RADIUS,
        TREELINE_RADIUS,
        TREELINE_HEIGHT,
        TREELINE_SEGMENTS,
        1,
        true,
      );
      const mat = createPanoramaMaterial(
        'NanoBananaAlpineTreelineTSL',
        tex,
        u,
        { isOuterPeaks: false, repeatX: TREELINE_REPEAT_X },
      );
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = 'NanoBananaAlpineTreeline';
      mesh.position.y = TREELINE_CENTER_Y;
      // Renders cleanly in front of the outer Karwendel Alps (-7) and behind all opaque village roofs
      mesh.renderOrder = -6;
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      mesh.frustumCulled = false;
      mesh.updateMatrix();
      mesh.matrixAutoUpdate = false;

      group.add(mesh);
      ownedGeometries.push(geo);
      ownedMaterials.push(mat);
      ownedTextures.push(tex);
    },
  );

  function setMood(mood: AlpinePanoramaMood): void {
    targetMood = normalizeMood(mood);
  }

  function update(elapsed: number): void {
    if (disposed) return;

    const dt =
      lastElapsed < 0
        ? 0.016
        : Math.min(Math.max(elapsed - lastElapsed, 0.001), 0.1);
    lastElapsed = elapsed;

    u.time.value = elapsed;

    // Catch late-mounted legacy mountain rings if mounted before App.buildAlpineMountainRing()
    if (peaksLoaded && !legacyHidden) {
      hideLegacyMountainRings();
    }

    const cfg = MOOD_CONFIGS[targetMood];
    const alpha = 1.0 - Math.exp(-2.4 * dt);

    u.peaksTint.value.lerp(cfg.peaksTint, alpha);
    u.treelineTint.value.lerp(cfg.treelineTint, alpha);
    u.mistColor.value.lerp(cfg.mistColor, alpha);
    u.peaksMist.value += (cfg.peaksMistStrength - u.peaksMist.value) * alpha;
    u.treelineMist.value +=
      (cfg.treelineMistStrength - u.treelineMist.value) * alpha;
    u.horizonWarmth.value += (cfg.horizonWarmth - u.horizonWarmth.value) * alpha;
    u.auroraRim.value += (cfg.auroraRim - u.auroraRim.value) * alpha;
    u.moonRim.value += (cfg.moonRim - u.moonRim.value) * alpha;
  }

  function dispose(): void {
    if (disposed) return;
    disposed = true;

    for (const geo of ownedGeometries) {
      geo.dispose();
    }
    ownedGeometries.length = 0;

    for (const mat of ownedMaterials) {
      mat.dispose();
    }
    ownedMaterials.length = 0;

    for (const tex of ownedTextures) {
      tex.dispose();
    }
    ownedTextures.length = 0;

    group.clear();
    group.parent?.remove(group);

    for (const legacy of hiddenLegacyMeshes) {
      legacy.visible = true;
    }
    hiddenLegacyMeshes.length = 0;
  }

  const ready = Promise.allSettled([peaksReady, treelineReady]).then(() => {});

  return {
    group,
    ready,
    setMood,
    update,
    dispose,
  };
}
