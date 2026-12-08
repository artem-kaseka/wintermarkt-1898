import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  color,
  context,
  dot,
  float,
  floor,
  Fn,
  fract,
  length,
  max,
  mix,
  mrt,
  normalView,
  normalWorld,
  normalize,
  output,
  pass,
  passTexture,
  positionLocal,
  positionView,
  positionWorld,
  pow,
  screenUV,
  sin,
  smoothstep,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
  vertexColor,
} from 'three/tsl';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { dof } from 'three/addons/tsl/display/DepthOfFieldNode.js';
import type {
  ApertureFStop,
  FocalLengthMm,
  HUDState,
  InteractableTarget,
  LoadedWorld,
  PhotoModeState,
  QualityPreset,
  RendererBackend,
  TimeMood,
  TrainFrameEvent,
  TrainState,
  TreeLightMode,
  TSLShaderBundle,
  WeatherIntensity,
} from './types/MarketTypes';
import { createTSLShaderBundle } from './materials/TSLShaders';
import { awaitPendingVintageSignHydrations } from './materials/ProceduralTextures';
import { upgradeProceduralTexturesWithNanoBanana } from './materials/NanoBananaPBR';
import { upgradeChalkboardAndClockWithNanoBanana } from './materials/NanoBananaSignage';
import {
  mountNanoBananaAlpinePanorama,
  type AlpinePanoramaHandle,
} from './world/NanoBananaAlpinePanorama';
import { loadWintermarktWorld } from './world/MarketLoader';
import {
  loadCharacterPackSafe,
  type CharacterPack,
} from './world/CharacterRigFactory';
import { LivingMarketSystem } from './world/LivingMarketSystem';
import { WinterFaunaSystem } from './world/WinterFaunaSystem';
import { SteamTrainController } from './world/SteamTrainController';
import { FirstPersonController } from './player/FirstPersonController';
import {
  HandheldPropsAndSnowballs,
  type SnowballHitEvent,
} from './player/HandheldPropsAndSnowballs';
import { WinterSoundscape } from './audio/WinterSoundscape';
import { WinterParticles } from './effects/WinterParticles';
import { WinterWonderEffects } from './effects/WinterWonderEffects';
import { HUD } from './ui/HUD';

// ---------------------------------------------------------------------------
// Mood, Weather, Lantern & Photo Mode Presets
// ---------------------------------------------------------------------------

interface MoodPreset {
  label: string;
  moodMix: [number, number, number];
  fogColor: THREE.Color;
  fogDensity: number;
  moonColor: THREE.Color;
  moonIntensity: number;
  hemiSky: THREE.Color;
  hemiGround: THREE.Color;
  hemiIntensity: number;
  envIntensity: number;
  ambientTint: THREE.Color;
  fairyIntensity: number;
  windowWarmth: number;
  snowSparkle: number;
  snowCoverage: number;
  starVisibility: number;
  bloomStrength: number;
  exposure: number;
}

const MOOD_PRESETS: Record<TimeMood, MoodPreset> = {
  'blue-hour': {
    label: 'Blue Hour Twilight',
    moodMix: [1, 0, 0],
    fogColor: new THREE.Color('#0f1b30'),
    fogDensity: 0.0074,
    moonColor: new THREE.Color('#8cb5ee'),
    moonIntensity: 1.38,
    hemiSky: new THREE.Color('#192f54'),
    hemiGround: new THREE.Color('#28160c'),
    hemiIntensity: 0.68,
    envIntensity: 0.78,
    ambientTint: new THREE.Color('#749cd8'),
    fairyIntensity: 1.85,
    windowWarmth: 1.24,
    snowSparkle: 1.05,
    snowCoverage: 0.78,
    starVisibility: 0.84,
    bloomStrength: 0.62,
    exposure: 1.03,
  },
  'deep-night': {
    label: 'Deep Alpine Night',
    moodMix: [0, 1, 0],
    fogColor: new THREE.Color('#060d1b'),
    fogDensity: 0.0088,
    moonColor: new THREE.Color('#7ca7e6'),
    moonIntensity: 1.02,
    hemiSky: new THREE.Color('#0d182f'),
    hemiGround: new THREE.Color('#221208'),
    hemiIntensity: 0.44,
    envIntensity: 0.58,
    ambientTint: new THREE.Color('#567cbb'),
    fairyIntensity: 2.08,
    windowWarmth: 1.44,
    snowSparkle: 1.15,
    snowCoverage: 0.82,
    starVisibility: 1.0,
    bloomStrength: 0.68,
    exposure: 1.0,
  },
  blizzard: {
    label: 'Heavy Alpine Blizzard',
    moodMix: [0, 0, 1],
    fogColor: new THREE.Color('#1a273b'),
    fogDensity: 0.0182,
    moonColor: new THREE.Color('#89a4c6'),
    moonIntensity: 0.76,
    hemiSky: new THREE.Color('#223248'),
    hemiGround: new THREE.Color('#251810'),
    hemiIntensity: 0.78,
    envIntensity: 0.64,
    ambientTint: new THREE.Color('#7e97b4'),
    fairyIntensity: 1.94,
    windowWarmth: 1.38,
    snowSparkle: 0.72,
    snowCoverage: 0.98,
    starVisibility: 0.05,
    bloomStrength: 0.6,
    exposure: 0.98,
  },
};

interface WeatherPreset {
  label: string;
  windStrength: number;
  fogDelta: number;
  snowCoverageBoost: number;
  headlampConeOpacity: number;
  volumetricConeScale: number;
}

const WEATHER_PRESETS: Record<WeatherIntensity, WeatherPreset> = {
  calm: {
    label: 'Calm Crisp Air',
    windStrength: 0.16,
    fogDelta: -0.0014,
    snowCoverageBoost: -0.04,
    headlampConeOpacity: 0.055,
    volumetricConeScale: 0.58,
  },
  snowfall: {
    label: 'Gentle Snowfall',
    windStrength: 0.42,
    fogDelta: 0.0012,
    snowCoverageBoost: 0.02,
    headlampConeOpacity: 0.092,
    volumetricConeScale: 0.92,
  },
  blizzard: {
    label: 'Driving Blizzard',
    windStrength: 1.42,
    fogDelta: 0.0108,
    snowCoverageBoost: 0.14,
    headlampConeOpacity: 0.145,
    volumetricConeScale: 1.35,
  },
};

const WEATHER_CYCLE: readonly WeatherIntensity[] = [
  'calm',
  'snowfall',
  'blizzard',
];

const TREE_MODES: readonly { id: TreeLightMode; index: number; label: string }[] = [
  { id: 'classic-warm', index: 0, label: 'Classic Warm Glow' },
  { id: 'twinkling-cascade', index: 1, label: 'Twinkling Cascade' },
  { id: 'nordic-ice-gold', index: 2, label: 'Nordic Ice & Gold' },
];

const LANTERN_MODES = [
  { name: 'Cozy Candle', intensityScale: 1.08, colorHex: 0xffae4a },
  { name: 'Radiant Starlight', intensityScale: 1.9, colorHex: 0xffe2a2 },
  { name: 'Festive Pulse', intensityScale: 1.5, colorHex: 0xffc264 },
] as const;

const ORNAMENT_PALETTES: readonly {
  name: string;
  colors: readonly number[];
}[] = [
  {
    name: 'Royal Alpine Crimson & Gold',
    colors: [0xb8182a, 0xe2b64c, 0x1e6b43, 0xdce6f5],
  },
  {
    name: 'Nordic Frost & Sapphire',
    colors: [0x24589c, 0x8bc8f5, 0xe8f2fc, 0xdcb96c],
  },
  {
    name: 'Candied Sugarplum & Copper',
    colors: [0x7e2258, 0xd86e34, 0xf2c87a, 0xa21f38],
  },
];

const FOCAL_LENGTHS: readonly FocalLengthMm[] = [24, 35, 50, 85];
const APERTURES: readonly ApertureFStop[] = [1.4, 2.8, 5.6, 11];

const APERTURE_DOF_SETTINGS: Record<
  ApertureFStop,
  { focalLength: number; bokehScale: number }
> = {
  1.4: { focalLength: 4.4, bokehScale: 4.2 },
  2.8: { focalLength: 8.2, bokehScale: 2.55 },
  5.6: { focalLength: 16.5, bokehScale: 1.15 },
  11: { focalLength: 36.0, bokehScale: 0.25 },
};

function computeDofParamsForAperture(fStop: number): {
  focalLength: number;
  bokehScale: number;
  snappedStop: ApertureFStop;
} {
  const clamped = THREE.MathUtils.clamp(fStop, 1.4, 11);
  let snappedStop: ApertureFStop = APERTURES[0];
  let minStopDiff = Math.abs(Math.log2(clamped) - Math.log2(APERTURES[0]));
  for (let i = 1; i < APERTURES.length; i++) {
    const diff = Math.abs(Math.log2(clamped) - Math.log2(APERTURES[i]));
    if (diff < minStopDiff) {
      minStopDiff = diff;
      snappedStop = APERTURES[i];
    }
  }

  for (let i = 0; i < APERTURES.length - 1; i++) {
    const lo = APERTURES[i];
    const hi = APERTURES[i + 1];
    if (clamped >= lo && clamped <= hi) {
      const t =
        (Math.log2(clamped) - Math.log2(lo)) / (Math.log2(hi) - Math.log2(lo));
      const loCfg = APERTURE_DOF_SETTINGS[lo];
      const hiCfg = APERTURE_DOF_SETTINGS[hi];
      return {
        focalLength: THREE.MathUtils.lerp(loCfg.focalLength, hiCfg.focalLength, t),
        bokehScale: THREE.MathUtils.lerp(loCfg.bokehScale, hiCfg.bokehScale, t),
        snappedStop,
      };
    }
  }

  const fallback = APERTURE_DOF_SETTINGS[snappedStop];
  return {
    focalLength: fallback.focalLength,
    bokehScale: fallback.bokehScale,
    snappedStop,
  };
}

interface QualityPresetConfig {
  id: QualityPreset;
  label: string;
  toastDetail: string;
  maxDpr: number;
  drsEnabled: boolean;
  drsMinScale: number;
  drsMaxScale: number;
  sceneSamples: 1 | 4;
  useMrtGtao: boolean;
  gtaoScale: number;
  gtaoSamples: number;
  bloomResolutionScale: number;
  bloomThreshold: number;
  bloomRadius: number;
  bloomMipCount: 3 | 4;
  enableFilmGrain: boolean;
  moonShadowSize: number;
  moonShadowUpdateInterval: number;
  headlampCastShadow: boolean;
  headlampShadowSize: number;
  headlampShadowUpdateInterval: number;
  pointLightBudget: number;
  particleQualityScale: number;
}

const QUALITY_PRESETS: Record<QualityPreset, QualityPresetConfig> = {
  performance: {
    id: 'performance',
    label: 'Performance (60 FPS)',
    toastDetail: '1.0x DPR + DRS · 4 pooled lights · 3-mip Kawase bloom',
    maxDpr: 1.0,
    drsEnabled: true,
    drsMinScale: 0.76,
    drsMaxScale: 1.0,
    sceneSamples: 1,
    useMrtGtao: false,
    gtaoScale: 0.4,
    gtaoSamples: 6,
    bloomResolutionScale: 0.22,
    bloomThreshold: 1.0,
    bloomRadius: 0.62,
    bloomMipCount: 3,
    enableFilmGrain: false,
    moonShadowSize: 1024,
    moonShadowUpdateInterval: 36,
    headlampCastShadow: false,
    headlampShadowSize: 512,
    headlampShadowUpdateInterval: 3,
    pointLightBudget: 4,
    particleQualityScale: 0.48,
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced (60 FPS)',
    toastDetail: '1.25x DPR + DRS · 6 pooled lights · warm Kawase bloom',
    maxDpr: 1.25,
    drsEnabled: true,
    drsMinScale: 0.84,
    drsMaxScale: 1.0,
    sceneSamples: 1,
    useMrtGtao: false,
    gtaoScale: 0.4,
    gtaoSamples: 6,
    bloomResolutionScale: 0.25,
    bloomThreshold: 0.96,
    bloomRadius: 0.66,
    bloomMipCount: 3,
    enableFilmGrain: true,
    moonShadowSize: 1024,
    moonShadowUpdateInterval: 24,
    headlampCastShadow: false,
    headlampShadowSize: 512,
    headlampShadowUpdateInterval: 2,
    pointLightBudget: 6,
    particleQualityScale: 0.58,
  },
  ultra: {
    id: 'ultra',
    label: 'Ultra Fidelity',
    toastDetail: '1.65x DPR · 4x MSAA · MRT GTAO · 2K shadows · 8 lights',
    maxDpr: 1.65,
    drsEnabled: false,
    drsMinScale: 1.0,
    drsMaxScale: 1.0,
    sceneSamples: 4,
    useMrtGtao: true,
    gtaoScale: 0.4,
    gtaoSamples: 6,
    bloomResolutionScale: 0.48,
    bloomThreshold: 0.92,
    bloomRadius: 0.7,
    bloomMipCount: 4,
    enableFilmGrain: true,
    moonShadowSize: 2048,
    moonShadowUpdateInterval: 1,
    headlampCastShadow: true,
    headlampShadowSize: 1024,
    headlampShadowUpdateInterval: 1,
    pointLightBudget: 8,
    particleQualityScale: 1.0,
  },
};

const QUALITY_CYCLE: readonly QualityPreset[] = [
  'balanced',
  'performance',
  'ultra',
];

const CANONICAL_MOON_DIR = new THREE.Vector3(-0.35, 0.78, -0.52).normalize();
const MAX_POOLED_POINT_LIGHTS = 8;
const DRS_SAMPLE_INTERVAL_S = 1.6;
const DRS_FPS_LOW = 50;
const DRS_FPS_HIGH = 58.5;
const DRS_STEP_DOWN_FACTOR = 0.9;
const DRS_STEP_UP_FACTOR = 1.04;
const DRS_CHANGE_COOLDOWN_S = 3.2;
const HUD_TELEMETRY_INTERVAL_S = 0.1;
const STAR_COUNT = 1_400;

interface LiveTourActSpec {
  readonly startSec: number;
  readonly endSec: number;
  readonly fromPos: readonly [number, number, number];
  readonly toPos: readonly [number, number, number];
  readonly fromLook: readonly [number, number, number];
  readonly toLook: readonly [number, number, number];
  readonly fromFov: number;
  readonly toFov: number;
}

const LIVE_TOUR_DURATION_S = 36.0;
const LIVE_TOUR_ACTS: readonly LiveTourActSpec[] = [
  // Act 1: South Archway Grand Crane Reveal
  {
    startSec: 0.0,
    endSec: 5.0,
    fromPos: [0.0, 4.6, 20.8],
    toPos: [0.8, 2.35, 13.8],
    fromLook: [0.0, 5.4, 0.0],
    toLook: [-0.4, 3.6, 0.0],
    fromFov: 56,
    toFov: 54,
  },
  // Act 2: Hero Santa Claus & Reindeer Rudolph / Dasher
  {
    startSec: 5.0,
    endSec: 10.5,
    fromPos: [-1.4, 2.08, 12.1],
    toPos: [-2.45, 1.82, 11.35],
    fromLook: [-4.85, 1.38, 9.25],
    toLook: [-5.35, 1.34, 9.95],
    fromFov: 50,
    toFov: 48,
  },
  // Act 3: Plaza Fire Baskets & Strolling Visitors
  {
    startSec: 10.5,
    endSec: 15.0,
    fromPos: [-2.4, 2.15, 4.8],
    toPos: [-3.4, 1.85, -0.6],
    fromLook: [-6.2, 1.15, 1.8],
    toLook: [-5.6, 1.45, -1.2],
    fromFov: 52,
    toFov: 50,
  },
  // Act 4: Victorian Carolers Quartet
  {
    startSec: 15.0,
    endSec: 20.0,
    fromPos: [1.25, 1.85, 8.95],
    toPos: [3.05, 1.72, 8.45],
    fromLook: [3.95, 1.42, 5.55],
    toLook: [3.95, 1.38, 5.55],
    fromFov: 48,
    toFov: 46,
  },
  // Act 5: Snowman Family (Papa, Mama & Baby)
  {
    startSec: 20.0,
    endSec: 24.5,
    fromPos: [2.35, 1.72, 12.1],
    toPos: [4.65, 1.58, 12.4],
    fromLook: [5.0, 1.14, 9.35],
    toLook: [5.0, 1.12, 9.35],
    fromFov: 48,
    toFov: 46,
  },
  // Act 6: 14m Hero Christmas Tree & Shimmering Aurora Borealis
  {
    startSec: 24.5,
    endSec: 30.0,
    fromPos: [2.4, 2.35, 11.6],
    toPos: [-2.2, 5.2, 13.8],
    fromLook: [0.0, 6.4, 0.0],
    toLook: [0.0, 15.8, -14.0],
    fromFov: 58,
    toFov: 62,
  },
  // Act 7: Winterbahn Steam Train & Aerial Fireworks Finale
  {
    startSec: 30.0,
    endSec: 36.0,
    fromPos: [8.8, 6.4, 18.8],
    toPos: [-6.8, 8.6, 19.2],
    fromLook: [3.5, 4.6, 4.5],
    toLook: [0.0, 14.2, -11.5],
    fromFov: 60,
    toFov: 64,
  },
];

type VirtualLightRole =
  | 'tree-star'
  | 'stall'
  | 'stall5'
  | 'station'
  | 'fire'
  | 'firebox'
  | 'street'
  | 'carriage';

interface VirtualPointLight {
  position: THREE.Vector3;
  baseColor: THREE.Color;
  baseIntensity: number;
  distance: number;
  decay: number;
  role: VirtualLightRole;
  phase: number;
  priority: number;
  firePitIndex: number;
  followObject: THREE.Object3D | null;
}

interface FirePitRecord {
  position: THREE.Vector3;
  phase: number;
  boost: number;
}

type PipelineFallbackTier = 'standard' | 'lean' | 'direct';

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    target.isContentEditable
  );
}

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function hash21TrigFree(p: THREE.Node<'vec2'>): THREE.Node<'float'> {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031));
  const d = dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33));
  const p3s = p3.add(d);
  return fract(p3s.x.add(p3s.y).mul(p3s.z));
}

function sampleTrigFreeNoise2D(p: THREE.Node<'vec2'>): THREE.Node<'float'> {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(vec2(3.0, 3.0).sub(f.mul(2.0)));
  const a = hash21TrigFree(i);
  const b = hash21TrigFree(i.add(vec2(1.0, 0.0)));
  const c = hash21TrigFree(i.add(vec2(0.0, 1.0)));
  const d = hash21TrigFree(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// ---------------------------------------------------------------------------
// Lean Pure-TSL Dual-Kawase Warm Filmic Bloom (5 RTs & 5 passes vs 11 RTs & 12 passes!)
// ---------------------------------------------------------------------------

const _bloomSize = new THREE.Vector2();
const _bloomQuadMesh = new THREE.QuadMesh(new THREE.NodeMaterial());
let _bloomRendererState: THREE.RendererUtils.RendererState | undefined;

class DualKawaseWarmBloomNode extends THREE.Node<'vec4'> {
  private readonly inputNode: THREE.Node<'vec4'>;
  private readonly strength: THREE.UniformNode<'float'>;
  private readonly radius: THREE.UniformNode<'float'>;
  private readonly threshold: THREE.UniformNode<'float'>;
  private readonly knee: THREE.UniformNode<'float'>;
  private readonly resolutionScale: number;
  private readonly mipCount: 3 | 4;

  private readonly downRTs: THREE.RenderTarget[] = [];
  private readonly upRTs: THREE.RenderTarget[] = [];
  private readonly downInvSizes: THREE.UniformNode<'vec2'>[] = [];
  private readonly upInvSizes: THREE.UniformNode<'vec2'>[] = [];

  private prefilterMat: THREE.NodeMaterial | null = null;
  private readonly downMats: THREE.NodeMaterial[] = [];
  private readonly upMats: THREE.NodeMaterial[] = [];
  private readonly outputNode: THREE.Node<'vec4'>;

  private lastWidth = -1;
  private lastHeight = -1;

  constructor(
    inputNode: THREE.Node<'vec4'>,
    strengthNode: THREE.UniformNode<'float'>,
    radiusValue: number,
    thresholdValue: number,
    kneeValue: number,
    resolutionScale: number,
    mipCount: 3 | 4 = 3,
  ) {
    super('vec4');
    this.inputNode = inputNode;
    this.strength = strengthNode;
    this.radius = uniform(radiusValue);
    this.threshold = uniform(thresholdValue);
    this.knee = uniform(kneeValue);
    this.resolutionScale = resolutionScale;
    this.mipCount = mipCount;

    const rtOpts = {
      depthBuffer: false,
      stencilBuffer: false,
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
    };

    for (let i = 0; i < this.mipCount; i++) {
      const rt = new THREE.RenderTarget(2, 2, rtOpts);
      rt.texture.name = `KawaseBloom.down${i}`;
      rt.texture.generateMipmaps = false;
      this.downRTs.push(rt);
      if (i > 0) {
        this.downInvSizes.push(uniform(new THREE.Vector2(0.5, 0.5)));
      }
    }

    for (let i = 0; i < this.mipCount - 1; i++) {
      const rt = new THREE.RenderTarget(2, 2, rtOpts);
      rt.texture.name = `KawaseBloom.up${i}`;
      rt.texture.generateMipmaps = false;
      this.upRTs.push(rt);
      this.upInvSizes.push(uniform(new THREE.Vector2(0.5, 0.5)));
    }

    this.outputNode = passTexture(
      this as unknown as THREE.PassNode,
      this.upRTs[0].texture,
    ) as unknown as THREE.Node<'vec4'>;
    this.updateBeforeType = THREE.NodeUpdateType.FRAME;
  }

  private resizeIfNeeded(width: number, height: number): void {
    if (width === this.lastWidth && height === this.lastHeight) return;
    this.lastWidth = width;
    this.lastHeight = height;

    const widths: number[] = [];
    const heights: number[] = [];
    let w = Math.max(2, Math.floor(width * this.resolutionScale));
    let h = Math.max(2, Math.floor(height * this.resolutionScale));

    for (let i = 0; i < this.mipCount; i++) {
      widths.push(w);
      heights.push(h);
      this.downRTs[i].setSize(w, h);
      if (i > 0) {
        this.downInvSizes[i - 1].value.set(1 / widths[i - 1], 1 / heights[i - 1]);
      }
      w = Math.max(2, Math.floor(w * 0.5));
      h = Math.max(2, Math.floor(h * 0.5));
    }

    for (let level = 0; level < this.mipCount - 1; level++) {
      this.upRTs[level].setSize(widths[level], heights[level]);
      this.upInvSizes[level].value.set(
        1 / widths[level + 1],
        1 / heights[level + 1],
      );
    }
  }

  public override updateBefore(frame: THREE.NodeFrame): boolean | undefined {
    const renderer = frame.renderer;
    if (!renderer || !this.prefilterMat) return undefined;

    _bloomRendererState = THREE.RendererUtils.resetRendererState(
      renderer,
      _bloomRendererState as THREE.RendererUtils.RendererState,
    );

    const size = renderer.getDrawingBufferSize(_bloomSize);
    this.resizeIfNeeded(size.width, size.height);

    // 1. Soft-knee bright prefilter with firefly suppression -> downRTs[0]
    renderer.setRenderTarget(this.downRTs[0]);
    _bloomQuadMesh.material = this.prefilterMat;
    _bloomQuadMesh.render(renderer);

    // 2. Dual-Kawase downsample chain (Karis-weighted on level 0 -> 1)
    for (let i = 0; i < this.downMats.length; i++) {
      renderer.setRenderTarget(this.downRTs[i + 1]);
      _bloomQuadMesh.material = this.downMats[i];
      _bloomQuadMesh.render(renderer);
    }

    // 3. 8-tap circular tent upsample + warm tungsten halation tint chain
    for (let level = this.mipCount - 2; level >= 0; level--) {
      renderer.setRenderTarget(this.upRTs[level]);
      _bloomQuadMesh.material = this.upMats[level];
      _bloomQuadMesh.render(renderer);
    }

    THREE.RendererUtils.restoreRendererState(renderer, _bloomRendererState);
    return undefined;
  }

  public override setup(builder: THREE.NodeBuilder): THREE.Node<'vec4'> {
    const sharedCtxRaw = (
      builder as unknown as { getSharedContext: () => unknown }
    ).getSharedContext();
    const sharedContext = context(sharedCtxRaw);

    // 1. Prefilter material (soft-knee filmic luminance extraction)
    const prefilterFn = Fn(() => {
      const src = max(this.inputNode.rgb, vec3(0.0));
      const lum = dot(src, vec3(0.2126, 0.7152, 0.0722));
      const knee2 = this.knee.mul(2.0);
      const soft = clamp(lum.sub(this.threshold).add(this.knee), float(0.0), knee2);
      const softContrib = soft.mul(soft).div(max(this.knee.mul(4.0), float(0.0001)));
      const contrib = max(softContrib, lum.sub(this.threshold)).div(
        max(lum, float(0.0001)),
      );
      const fireflyShoulder = float(1.0).div(float(1.0).add(lum.mul(0.065)));
      return vec4(src.mul(contrib).mul(fireflyShoulder), float(1.0));
    });

    this.prefilterMat = new THREE.NodeMaterial();
    this.prefilterMat.name = 'KawaseBloom_Prefilter';
    this.prefilterMat.contextNode = sharedContext as unknown as THREE.ContextNode<unknown>;
    this.prefilterMat.fragmentNode = prefilterFn();
    this.prefilterMat.needsUpdate = true;

    // 2. Downsample materials (5-tap Dual-Kawase; Karis-weighted on first step)
    this.downMats.length = 0;
    for (let i = 1; i < this.mipCount; i++) {
      const srcTex = texture(this.downRTs[i - 1].texture);
      const invSz = this.downInvSizes[i - 1];
      const useKaris = i === 1;

      const downFn = Fn(() => {
        const uvC = uv();
        const d = invSz;
        const c0 = srcTex.sample(uvC).rgb;
        const c1 = srcTex.sample(uvC.add(vec2(d.x.negate(), d.y.negate()))).rgb;
        const c2 = srcTex.sample(uvC.add(vec2(d.x, d.y.negate()))).rgb;
        const c3 = srcTex.sample(uvC.add(vec2(d.x.negate(), d.y))).rgb;
        const c4 = srcTex.sample(uvC.add(vec2(d.x, d.y))).rgb;

        if (useKaris) {
          const lumaW = vec3(0.2126, 0.7152, 0.0722);
          const w0 = float(4.0).div(float(1.0).add(dot(c0, lumaW)));
          const w1 = float(1.0).div(float(1.0).add(dot(c1, lumaW)));
          const w2 = float(1.0).div(float(1.0).add(dot(c2, lumaW)));
          const w3 = float(1.0).div(float(1.0).add(dot(c3, lumaW)));
          const w4 = float(1.0).div(float(1.0).add(dot(c4, lumaW)));
          const wSum = max(w0.add(w1).add(w2).add(w3).add(w4), float(0.0001));
          const acc = c0
            .mul(w0)
            .add(c1.mul(w1))
            .add(c2.mul(w2))
            .add(c3.mul(w3))
            .add(c4.mul(w4));
          return vec4(acc.div(wSum), float(1.0));
        }

        const avg = c0.mul(4.0).add(c1).add(c2).add(c3).add(c4).mul(0.125);
        return vec4(avg, float(1.0));
      });

      const mat = new THREE.NodeMaterial();
      mat.name = `KawaseBloom_Down${i}`;
      mat.contextNode = sharedContext as unknown as THREE.ContextNode<unknown>;
      mat.fragmentNode = downFn();
      mat.needsUpdate = true;
      this.downMats.push(mat);
    }

    // 3. Upsample materials (8-tap circular Kawase tent + warm tungsten halation tints)
    const upTintTable: ReadonlyArray<[number, number, number]> = [
      [1.0, 0.94, 0.84], // inner warm creamy halo
      [1.0, 0.84, 0.62], // mid honey-gold halation
      [0.98, 0.72, 0.44], // wide warm amber veil
    ];
    const currTintTable: ReadonlyArray<[number, number, number]> = [
      [1.0, 0.97, 0.91],
      [1.0, 0.91, 0.76],
      [0.99, 0.82, 0.56],
    ];

    this.upMats.length = 0;
    for (let level = 0; level < this.mipCount - 1; level++) {
      const lowTex = texture(
        level === this.mipCount - 2
          ? this.downRTs[this.mipCount - 1].texture
          : this.upRTs[level + 1].texture,
      );
      const currTex = texture(this.downRTs[level].texture);
      const invLow = this.upInvSizes[level];
      const upT = upTintTable[Math.min(level, upTintTable.length - 1)];
      const curT = currTintTable[Math.min(level, currTintTable.length - 1)];
      const isFinal = level === 0;

      const upFn = Fn(() => {
        const uvC = uv();
        const d = invLow.mul(1.15);
        const sN = lowTex.sample(uvC.add(vec2(float(0.0), d.y))).rgb;
        const sS = lowTex.sample(uvC.add(vec2(float(0.0), d.y.negate()))).rgb;
        const sE = lowTex.sample(uvC.add(vec2(d.x, float(0.0)))).rgb;
        const sW = lowTex.sample(uvC.add(vec2(d.x.negate(), float(0.0)))).rgb;
        const sNE = lowTex.sample(uvC.add(vec2(d.x, d.y))).rgb;
        const sNW = lowTex.sample(uvC.add(vec2(d.x.negate(), d.y))).rgb;
        const sSE = lowTex.sample(uvC.add(vec2(d.x, d.y.negate()))).rgb;
        const sSW = lowTex.sample(uvC.add(vec2(d.x.negate(), d.y.negate()))).rgb;

        const filtered = sN
          .add(sS)
          .add(sE)
          .add(sW)
          .mul(2.0)
          .add(sNE)
          .add(sNW)
          .add(sSE)
          .add(sSW)
          .mul(1.0 / 12.0);

        const curr = currTex.sample(uvC).rgb;
        const blended = curr
          .mul(vec3(curT[0], curT[1], curT[2]))
          .mul(isFinal ? 0.56 : 0.52)
          .add(
            filtered
              .mul(vec3(upT[0], upT[1], upT[2]))
              .mul(this.radius)
              .mul(isFinal ? 1.32 : 1.18),
          );

        const outRgb = isFinal ? blended.mul(this.strength) : blended;
        return vec4(outRgb, float(1.0));
      });

      const mat = new THREE.NodeMaterial();
      mat.name = `KawaseBloom_Up${level}`;
      mat.contextNode = sharedContext as unknown as THREE.ContextNode<unknown>;
      mat.fragmentNode = upFn();
      mat.needsUpdate = true;
      this.upMats.push(mat);
    }

    return this.outputNode;
  }

  public override dispose(): void {
    super.dispose();
    for (let i = 0; i < this.downRTs.length; i++) {
      this.downRTs[i].dispose();
    }
    for (let i = 0; i < this.upRTs.length; i++) {
      this.upRTs[i].dispose();
    }
    this.prefilterMat?.dispose();
    this.prefilterMat = null;
    for (let i = 0; i < this.downMats.length; i++) {
      this.downMats[i].dispose();
    }
    this.downMats.length = 0;
    for (let i = 0; i < this.upMats.length; i++) {
      this.upMats[i].dispose();
    }
    this.upMats.length = 0;
  }
}

// ---------------------------------------------------------------------------
// Wintermarkt 1898 Main Application
// ---------------------------------------------------------------------------

export class WintermarktApp {
  private readonly canvas: HTMLCanvasElement;
  private readonly hudRoot: HTMLElement;

  private renderer!: THREE.WebGPURenderer;
  private backend: RendererBackend = 'WebGPU';
  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private fog!: THREE.FogExp2;

  private shaders!: TSLShaderBundle;
  private world!: LoadedWorld;
  private characterPack: CharacterPack | null = null;
  private livingMarket!: LivingMarketSystem;
  private fauna!: WinterFaunaSystem;
  private train!: SteamTrainController;
  private controller!: FirstPersonController;
  private handheldProps!: HandheldPropsAndSnowballs;
  private soundscape!: WinterSoundscape;
  private particles!: WinterParticles;
  private wonderFx!: WinterWonderEffects;
  private hud!: HUD;

  // Quality preset, Adaptive DRS & shadow cadence state
  private qualityPreset: QualityPreset = 'balanced';
  private drsScale = 1.0;
  private drsSampleTime = 0;
  private drsSampleFrames = 0;
  private drsCooldownRemaining = 2.0;
  private appliedPixelRatio = 1.0;
  private moonShadowFrameCounter = 0;
  private headlampShadowFrameCounter = 0;
  private headlampShadowStaticClean = false;

  // Deterministic 60 FPS Cinema Capture API state
  private cinemaCaptureMode = false;
  private savedDrsScale = 1.0;
  private cinemaDofEnabled = false;
  private cinemaDofAperture = 2.8;
  private cinemaDofFocalLength = APERTURE_DOF_SETTINGS[2.8].focalLength;
  private cinemaDofBokehScale = APERTURE_DOF_SETTINGS[2.8].bokehScale;
  private cinemaCameraCutPending = false;

  // Live 7-Act Cinematic Tour Mode state (36s looping showcase)
  private liveTourActive = false;
  private liveTourElapsed = 0;
  private liveTourTriggeredMask = 0;
  private liveTourLastAct = -1;
  private readonly savedTourPlayerPos = new THREE.Vector3();
  private readonly tmpTourPos: [number, number, number] = [0, 0, 0];
  private readonly tmpTourLook: [number, number, number] = [0, 0, 0];
  private readonly tmpTourRefPos = new THREE.Vector3();

  // Snow footprint alternation & handheld camera-delta speed state
  private footprintSide = false;
  private readonly tmpFootDir = new THREE.Vector3();
  private readonly prevCamPos = new THREE.Vector3();
  private hasPrevCamPos = false;

  // Post-processing state & TSL uniforms
  private renderPipeline: THREE.RenderPipeline | null = null;
  private pipelineFallbackTier: PipelineFallbackTier = 'standard';
  private pipelineWithDof = false;
  private dofSupported = true;
  private readonly pipelineDisposables: Array<{ dispose: () => void }> = [];
  private readonly uBloomStrength = uniform(0.62);
  private readonly uDofFocusDistance = uniform(12.5);
  private readonly uDofFocalLength = uniform(8.2);
  private readonly uDofBokehScale = uniform(0.0);
  private readonly uDofBlend = uniform(0.0);
  private readonly uVignetteStrength = uniform(0.22);
  private readonly uPhotoModeAmount = uniform(0.0);
  private readonly uGrainTime = uniform(0.0);
  private readonly uScreenInvSize = uniform(new THREE.Vector2(1 / 1280, 1 / 720));

  // Environment, sky, stars & mountains
  private envRenderTarget: THREE.RenderTarget | null = null;
  private alpinePanorama: AlpinePanoramaHandle | null = null;
  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly ownedMaterials: THREE.Material[] = [];
  private readonly uStarCamRight = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uStarCamUp = uniform(new THREE.Vector3(0, 1, 0));
  private readonly uStarVisibility = uniform(0.84);

  // Key, locomotive & unified virtual local light pool + batched volumetric mist cones
  private moonLight!: THREE.DirectionalLight;
  private hemiLight!: THREE.HemisphereLight;
  private headlampSpot!: THREE.SpotLight;
  private headlampTarget!: THREE.Object3D;
  private headlampConeMesh!: THREE.Mesh;
  private readonly uHeadlampConeOpacity = uniform(0.092);
  private readonly uVolumetricMistIntensity = uniform(0.92);
  private fireboxVirtualLightIndex = -1;

  private readonly pooledPointLights: THREE.PointLight[] = [];
  private readonly virtualLights: VirtualPointLight[] = [];
  private readonly movingVirtualLightIndices: number[] = [];
  private readonly firePits: FirePitRecord[] = [];
  private readonly poolSlotOwners = new Int32Array(MAX_POOLED_POINT_LIGHTS).fill(-1);
  private readonly poolSlotFade = new Float32Array(MAX_POOLED_POINT_LIGHTS);
  private vplScores = new Float64Array(0);
  private vplSelected = new Uint8Array(0);
  private vplAssignedSlot = new Int32Array(0);
  private readonly vplTopIndices = new Int32Array(MAX_POOLED_POINT_LIGHTS);
  private lightPoolFrameCounter = 0;
  private lightPoolSortDirty = true;
  private treeStarMesh: THREE.Object3D | null = null;
  private treeStarBaseY = 14.3;

  // Interactive stall state
  private mood: TimeMood = 'blue-hour';
  private weather: WeatherIntensity = 'snowfall';
  private treeModeIndex = 0;
  private lanternModeIndex = 0;
  private ornamentPaletteIndex = 0;
  private ornamentMaterials: THREE.MeshStandardNodeMaterial[][] = [];
  private holdingGluhwein = false;
  private carouselSpeedBoost = 0;
  private emberGlowBoost = 0;
  private assetSourceLabel = 'Procedural';

  // Smoothly interpolated atmosphere state
  private readonly curMoodMix = new THREE.Vector3(1, 0, 0);
  private readonly targetMoodMix = new THREE.Vector3(1, 0, 0);
  private curTreeLightMode = 0;
  private curFocusDistance = 12.5;
  private curDofFocalLength = 8.2;
  private curDofBokehScale = 0;
  private curDofBlend = 0;
  private curVignetteStrength = 0.22;
  private curPhotoModeAmount = 0;
  private curBloomStrength = 0.62;
  private curHeadlampConeOpacity = 0.092;
  private curVolumetricMistIntensity = 0.92;

  // Autofocus & frame telemetry
  private readonly raycaster = new THREE.Raycaster();
  private readonly centerNdc = new THREE.Vector2(0, 0);
  private autofocusRoots: THREE.Object3D[] = [];
  private autofocusFrameCounter = 0;
  private targetFocusDistance = 12.5;

  private rafId: number | null = null;
  private lastTimeMs = 0;
  private elapsedSeconds = 0;
  private fpsAccumTime = 0;
  private fpsAccumFrames = 0;
  private smoothedFps = 60;
  private hudTelemetryTimer = 0;
  private hudDirty = false;
  private welcomeDismissed = false;
  private prevTrainState: TrainState = 'cruising';
  private audioGestureUnlocked = false;
  private disposed = false;

  // Reusable scratch math objects (zero per-frame allocations)
  private readonly tmpHeadlampPos = new THREE.Vector3();
  private readonly tmpHeadlampDir = new THREE.Vector3();
  private readonly tmpHeadlampLook = new THREE.Vector3();
  private readonly tmpFireboxPos = new THREE.Vector3();
  private readonly tmpChimneyPos = new THREE.Vector3();
  private readonly tmpCylLeftPos = new THREE.Vector3();
  private readonly tmpCylRightPos = new THREE.Vector3();
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpPlayerPos = new THREE.Vector3();
  private readonly tmpCamForward = new THREE.Vector3();
  private readonly tmpCamRight = new THREE.Vector3();
  private readonly tmpCamUp = new THREE.Vector3();
  private readonly tmpCamBack = new THREE.Vector3();
  private readonly tmpColorA = new THREE.Color();
  private readonly tmpColorB = new THREE.Color();

  private readonly hudState: HUDState = {
    fps: 60,
    backend: 'WebGPU',
    assetSource: 'Procedural',
    mood: 'blue-hour',
    weather: 'snowfall',
    treeMode: 'classic-warm',
    holdingGluhwein: false,
    ridingTrain: false,
    trainState: 'cruising',
    stationStopRemaining: 0,
    photoMode: {
      enabled: false,
      focalLength: 35,
      aperture: 2.8,
    },
    focusedInteractable: null,
    headBobEnabled: true,
    muted: false,
    musicMuted: false,
    tourActive: false,
    isLocked: false,
    quality: 'balanced',
    renderScale: 1.0,
  };

  constructor(canvas: HTMLCanvasElement, hudRoot: HTMLElement) {
    this.canvas = canvas;
    this.hudRoot = hudRoot;
  }

  public async init(): Promise<void> {
    // 1. Mount HUD early so progressive loading stages show immediately on welcome card
    this.hud = new HUD(this.hudRoot, {
      onEnterMarket: () => this.handleEnterMarket(),
      onSelectMood: (mood) => this.selectMood(mood),
      onCycleWeather: () => this.cycleWeather(),
      onTogglePhotoMode: () => {
        if (this.liveTourActive) {
          this.stopLiveTour(false);
        }
        this.controller?.togglePhotoMode();
      },
      onSelectFocalLength: (mm) => {
        this.controller?.setFocalLength(mm);
      },
      onSelectAperture: (fStop) => {
        this.controller?.setAperture(fStop);
      },
      onToggleMute: () => this.toggleMute(),
      onNextCarol: () => this.cycleChristmasCarol(),
      onCycleQuality: () => this.cycleQualityPreset(),
      onToggleMusic: () => this.toggleMusicMute(),
      onLaunchFireworks: () => this.launchFireworks(),
      onToggleTour: () => this.toggleLiveTour(),
      onCapturePhoto: () => this.capturePhotoPostcard(),
    });
    this.hud.showWelcome(true);
    this.hud.setLoading('Initializing Three.js WebGPU renderer...');

    // 2. Initialize WebGPURenderer (with automatic WebGL2 fallback)
    //    Disable redundant swapchain 4x MSAA since RenderPipeline composites via a fullscreen quad;
    //    MSAA is managed directly on PassNode (`sceneSamples`: 1x + edge AA on balanced, 4x on ultra/cinema!)
    this.renderer = new THREE.WebGPURenderer({
      canvas: this.canvas,
      antialias: false,
      powerPreference: 'high-performance',
    });
    this.applyEffectivePixelRatio(true);
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.toneMappingExposure = MOOD_PRESETS[this.mood].exposure;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;

    await this.renderer.init();

    const backendObj = this.renderer.backend as
      | { isWebGPUBackend?: boolean; isWebGLBackend?: boolean }
      | undefined;
    this.backend = backendObj?.isWebGPUBackend ? 'WebGPU' : 'WebGL2';

    // 3. Create scene, fog, and perspective camera
    this.scene = new THREE.Scene();
    const initialMood = MOOD_PRESETS[this.mood];
    const initialWeather = WEATHER_PRESETS[this.weather];
    this.fog = new THREE.FogExp2(
      initialMood.fogColor.getHex(),
      Math.max(0.002, initialMood.fogDensity + initialWeather.fogDelta),
    );
    this.scene.fog = this.fog;

    const aspect = Math.max(window.innerWidth, 1) / Math.max(window.innerHeight, 1);
    this.camera = new THREE.PerspectiveCamera(62, aspect, 0.12, 340);
    // Add camera to scene so camera-attached children (e.g., 3D Glühwein mug) render cleanly
    this.scene.add(this.camera);

    // 4. Generate procedural twilight HDRI cubemap via PMREMGenerator
    this.hud.setLoading('Synthesizing alpine twilight reflections...');
    this.buildProceduralEnvironmentHDRI();

    // 5. Compile TSL procedural PBR & atmospheric shader bundle
    this.hud.setLoading('Compiling TSL winter shaders...');
    this.shaders = createTSLShaderBundle();
    this.buildOrnamentPaletteMaterials();

    // 6. Build sky dome, twinkling 1,400-star field, and distant Alpine mountain ridges
    this.buildSkyDome();
    this.buildAlpineMountainRing();
    this.alpinePanorama = mountNanoBananaAlpinePanorama(this.scene);
    this.alpinePanorama.setMood(this.mood);
    this.buildStarfieldDome();

    // 7. Load Blender GLB world & sculpted rigged character library in parallel (zero added latency!)
    const [loadedWorld, loadedCharacters] = await Promise.all([
      loadWintermarktWorld(this.shaders, {
        onProgress: (stage) => this.hud.setLoading(stage),
      }),
      loadCharacterPackSafe(),
    ]);
    this.world = loadedWorld;
    this.characterPack = loadedCharacters;
    this.scene.add(this.world.marketGroup);
    this.scene.add(this.world.trainSockets.root);

    // 7a. Hydrate all Nano Banana 3 PBR textures, hand-painted signage/clocks, and Alpine sky panoramas
    //     BEFORE frame 1 and BEFORE enabling "Click to Enter Market" (zero texture pop-in!)
    this.hud.setLoading('Hydrating hand-painted 1898 artwork & Alpine textures...');
    let hydrationTimeoutId: number | undefined;
    await Promise.race([
      Promise.allSettled([
        upgradeProceduralTexturesWithNanoBanana(this.shaders.textures),
        upgradeChalkboardAndClockWithNanoBanana(this.shaders.textures, this.scene),
        awaitPendingVintageSignHydrations(),
        this.alpinePanorama?.ready ?? Promise.resolve(),
      ]),
      new Promise<void>((resolve) => {
        hydrationTimeoutId = window.setTimeout(resolve, 8000);
      }),
    ]);
    if (hydrationTimeoutId !== undefined) {
      window.clearTimeout(hydrationTimeoutId);
    }

    // 7b. Populate living townsfolk, shopkeepers, carolers, Santa Claus, gift sleigh & 7 snowmen
    this.hud.setLoading('Welcoming townsfolk, Santa Claus & snowmen...');
    this.livingMarket = new LivingMarketSystem({
      world: this.world,
      shaders: this.shaders,
      characterPack: this.characterPack,
    });
    this.scene.add(this.livingMarket.group);
    this.world.colliders.push(...this.livingMarket.colliders);
    this.world.interactables.push(...this.livingMarket.interactables);

    // 7c. Populate articulated holiday reindeer (Rudolph & Dasher) & alpine winter robins
    this.hud.setLoading('Harnessing Rudolph, Dasher & alpine robins...');
    this.fauna = new WinterFaunaSystem(this.world, this.shaders);
    this.scene.add(this.fauna.group);
    this.world.colliders.push(...this.fauna.colliders);
    this.world.interactables.push(...this.fauna.interactables);

    this.autofocusRoots = [
      this.world.marketGroup,
      this.world.trainSockets.root,
      this.livingMarket.group,
      this.fauna.group,
    ];

    this.assetSourceLabel = this.formatAssetSourceLabel(this.world.source);
    this.locateTreeStarMesh();

    // 8. Setup shadowed key, locomotive, pooled plaza lighting rig & batched volumetric mist cones
    this.setupLightingRig();
    this.buildVolumetricLightCones();

    // 9. Initialize Winterbahn 1898 steam locomotive controller
    this.train = new SteamTrainController(
      this.world.trainSockets,
      this.world.trackData,
    );
    this.prevTrainState = this.train.getState();

    // 10. Initialize GPU snowfall, locomotive steam plumes, cocoa & rooftop chimney smoke & embers
    this.hud.setLoading('Igniting fire baskets & winter snowfall...');
    const rooftopChimneyPositions = [
      new THREE.Vector3(-12.8, 13.6, -28.4),
      new THREE.Vector3(5.2, 13.8, -28.4),
      new THREE.Vector3(-28.4, 13.4, -3.2),
      new THREE.Vector3(28.4, 13.5, -3.0),
    ];
    this.particles = new WinterParticles({
      uniforms: this.shaders.uniforms,
      firePitPositions: this.world.firePitPositions,
      cocoaSteamPositions: this.world.cocoaSteamPositions,
      chimneySmokePositions: rooftopChimneyPositions,
      treePosition: this.world.treePosition,
    });
    if (typeof this.particles.setQualityScale === 'function') {
      this.particles.setQualityScale(
        QUALITY_PRESETS[this.qualityPreset].particleQualityScale,
      );
    }
    this.scene.add(this.particles.group);

    // 10b. Initialize fire-basket flames, snow boot footprints, Aurora Borealis & aerial fireworks
    this.wonderFx = new WinterWonderEffects(
      this.world,
      this.shaders.uniforms,
      (ev) => this.soundscape.playFireworkBurst(ev.position, ev.intensity),
    );
    this.scene.add(this.wonderFx.group);

    // 10c. Initialize first-person steaming Glühwein mug viewmodel & playful snowball toss
    this.handheldProps = new HandheldPropsAndSnowballs(
      this.world,
      this.shaders,
      (ev) => this.handleSnowballHit(ev),
    );
    this.camera.add(this.handheldProps.cameraGroup);
    this.scene.add(this.handheldProps.worldGroup);

    // 11. Initialize spatial 3D Web Audio soundscape
    this.soundscape = new WinterSoundscape();
    this.soundscape.setOnCarolChange((title) => {
      this.hudState.currentCarol = title;
      this.hudDirty = true;
    });
    this.soundscape.configureSceneSources(
      this.world.treePosition,
      this.world.firePitPositions,
    );
    const carolerInteractable = this.world.interactables.find(
      (it) => it.kind === 'carolers',
    );
    if (carolerInteractable) {
      this.soundscape.setCarolerPosition(carolerInteractable.position);
    }
    this.soundscape.setWeather(this.weather);

    // 12. Initialize first-person / rideable-train / photo-drone controller
    this.controller = new FirstPersonController(
      this.camera,
      this.canvas,
      this.world,
      this.train,
      {
        onFootstep: (event) => {
          this.soundscape.playFootstep(event);
          this.footprintSide = !this.footprintSide;
          this.camera.getWorldDirection(this.tmpFootDir);
          const footYaw = Math.atan2(-this.tmpFootDir.x, -this.tmpFootDir.z);
          this.wonderFx?.stampFootprint(
            event.position,
            footYaw,
            this.footprintSide,
            event.surface,
          );
        },
        onInteract: (target) => this.handleInteract(target),
        onFocusChange: (target) => {
          this.hudState.focusedInteractable = target;
          this.hudDirty = true;
        },
        onLockChange: (locked) => {
          this.hudState.isLocked = locked;
          this.hudDirty = true;
        },
        onRideChange: (riding) => this.handleRideChange(riding),
        onPhotoModeChange: (photoState) => this.handlePhotoModeChange(photoState),
        onHeadBobChange: (enabled) => {
          this.hudState.headBobEnabled = enabled;
          this.hudDirty = true;
          this.hud.showToast(
            enabled ? 'Walking head-bob enabled' : 'Walking head-bob disabled',
            2000,
          );
        },
      },
    );

    // 13. Build resilient node-based RenderPipeline (DoF omitted outside Photo Mode!)
    this.hud.setLoading('Configuring TSL post-processing pipeline...');
    this.buildPostProcessingPipeline('standard');

    // Sync initial transforms, pooled plaza lights & uniforms before first visible frame
    this.camera.updateMatrixWorld();
    this.syncInitialHUDState();
    this.syncLocomotiveLightsAndUniforms(0, 0);
    this.updateLocalLights(0.016, 0, true);
    this.bindGlobalListeners();

    // Mark loading finished so "Click to Enter Market" activates smoothly
    this.hud.setLoading(null);

    // Expose initialized app handle for deterministic 60 FPS cinema capture & diagnostics
    (window as unknown as { __wintermarkt?: WintermarktApp }).__wintermarkt =
      this;

    // Start live animation loop immediately behind the frosted welcome card
    this.lastTimeMs = performance.now();
    this.rafId = window.requestAnimationFrame(this.animate);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    const win = window as unknown as { __wintermarkt?: WintermarktApp };
    if (win.__wintermarkt === this) {
      delete win.__wintermarkt;
    }

    if (this.rafId !== null && this.rafId !== 0) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    this.unbindGlobalListeners();

    this.controller?.dispose();
    if (this.handheldProps) {
      this.camera?.remove(this.handheldProps.cameraGroup);
      this.handheldProps.dispose();
    }
    this.fauna?.dispose();
    this.livingMarket?.dispose();
    this.characterPack?.dispose();
    this.characterPack = null;
    this.train?.dispose();
    this.particles?.dispose();
    this.wonderFx?.dispose();
    this.alpinePanorama?.dispose();
    this.alpinePanorama = null;
    this.soundscape?.dispose();
    this.hud?.dispose();

    this.disposeRenderPipeline();

    if (this.envRenderTarget) {
      this.envRenderTarget.dispose();
      this.envRenderTarget = null;
    }

    for (const geo of this.ownedGeometries) {
      geo.dispose();
    }
    this.ownedGeometries.length = 0;

    for (const mat of this.ownedMaterials) {
      mat.dispose();
    }
    this.ownedMaterials.length = 0;

    this.shaders?.dispose();
    this.renderer?.dispose();
  }

  // ---------------------------------------------------------------------------
  // Procedural HDRI Environment, Sky Dome, Alpine Mountains & Starfield
  // ---------------------------------------------------------------------------

  private buildProceduralEnvironmentHDRI(): void {
    const envScene = new THREE.Scene();

    // Paint a high-resolution 1024x512 equirectangular Alpine winter night environment
    // (one-time startup synthesis ~15-20ms, zero per-frame GPU cost)
    const w = 1024;
    const h = 512;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');

    if (ctx) {
      const rng = createSeededRng(18981224);

      const drawWrapped = (cx: number, margin: number, drawAt: (x: number) => void): void => {
        drawAt(cx);
        if (cx - margin < 0) drawAt(cx + w);
        if (cx + margin > w) drawAt(cx - w);
      };

      // 1. Deep velvet indigo zenith -> sapphire twilight -> frosty blue mist -> damp cobble nadir
      const skyGrad = ctx.createLinearGradient(0, 0, 0, h);
      skyGrad.addColorStop(0.0, '#040916');
      skyGrad.addColorStop(0.18, '#0a1630');
      skyGrad.addColorStop(0.34, '#142646');
      skyGrad.addColorStop(0.44, '#243a5b');
      skyGrad.addColorStop(0.49, '#334862');
      skyGrad.addColorStop(0.54, '#5a3a22');
      skyGrad.addColorStop(0.61, '#342014');
      skyGrad.addColorStop(0.68, '#131622');
      skyGrad.addColorStop(0.84, '#0c0f18');
      skyGrad.addColorStop(1.0, '#070910');
      ctx.fillStyle = skyGrad;
      ctx.fillRect(0, 0, w, h);

      // 2. Delicate moonlit winter cirrus wisps & pinpoint zenith stars in upper sky
      ctx.save();
      for (let i = 0; i < 28; i++) {
        const cx = rng() * w;
        const cy = h * (0.08 + rng() * 0.28);
        const rx = 42 + rng() * 95;
        const ry = 5 + rng() * 14;
        const alpha = 0.035 + rng() * 0.055;
        drawWrapped(cx, rx, (x) => {
          const g = ctx.createRadialGradient(x, cy, 2, x, cy, rx);
          g.addColorStop(0, `rgba(176, 206, 245, ${alpha.toFixed(3)})`);
          g.addColorStop(0.6, `rgba(116, 152, 205, ${(alpha * 0.4).toFixed(3)})`);
          g.addColorStop(1, 'rgba(116, 152, 205, 0)');
          ctx.save();
          ctx.translate(x, cy);
          ctx.scale(1, ry / rx);
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(0, 0, rx, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        });
      }

      for (let i = 0; i < 120; i++) {
        const sx = rng() * w;
        const sy = h * (0.03 + Math.pow(rng(), 0.8) * 0.36);
        const sr = 0.7 + rng() * 1.3;
        const sa = 0.32 + rng() * 0.58;
        ctx.fillStyle =
          i % 5 === 0
            ? `rgba(255, 238, 204, ${sa.toFixed(2)})`
            : `rgba(218, 234, 255, ${sa.toFixed(2)})`;
        ctx.fillRect(sx, sy, sr, sr);
      }
      ctx.restore();

      // 3. Crisp bright moonlit specular highlight & subtle surrounding halo aligned with moonDirection
      const moonTheta = Math.acos(THREE.MathUtils.clamp(CANONICAL_MOON_DIR.y, -1, 1));
      let moonPhi = Math.atan2(CANONICAL_MOON_DIR.z, -CANONICAL_MOON_DIR.x);
      if (moonPhi < 0) moonPhi += Math.PI * 2;
      const moonX = (moonPhi / (Math.PI * 2)) * w;
      const moonY = (moonTheta / Math.PI) * h;

      drawWrapped(moonX, 115, (mx) => {
        const outerHalo = ctx.createRadialGradient(mx, moonY, 4, mx, moonY, 110);
        outerHalo.addColorStop(0, 'rgba(235, 246, 255, 0.96)');
        outerHalo.addColorStop(0.14, 'rgba(196, 224, 255, 0.62)');
        outerHalo.addColorStop(0.42, 'rgba(130, 174, 235, 0.22)');
        outerHalo.addColorStop(0.75, 'rgba(92, 134, 198, 0.06)');
        outerHalo.addColorStop(1, 'rgba(92, 134, 198, 0)');
        ctx.fillStyle = outerHalo;
        ctx.fillRect(mx - 110, moonY - 110, 220, 220);

        // Crisp lunar disc core for razor-sharp specular reflections on wet cobbles & baubles
        ctx.fillStyle = '#f4f9ff';
        ctx.beginPath();
        ctx.arc(mx, moonY, 7.5, 0, Math.PI * 2);
        ctx.fill();
      });

      // 4. Crisp 360-degree silhouetted Alpine mountain horizon ring (2 layered glacial ranges)
      const horizonY = h * 0.495;
      const paintMountainBand = (
        baseY: number,
        amp: number,
        seed: number,
        fillHex: string,
        ridgeHighlightHex: string | null,
      ): void => {
        ctx.beginPath();
        ctx.moveTo(0, baseY + 26);
        const ridgePts: Array<[number, number]> = [];
        for (let x = 0; x <= w; x += 2) {
          const theta = (x / w) * Math.PI * 2;
          const h1 = 1 - Math.abs(Math.sin(theta * 3.0 + 0.4 + seed));
          const h2 = 1 - Math.abs(Math.sin(theta * 7.0 - 1.1 + seed * 1.7));
          const h3 = 1 - Math.abs(Math.cos(theta * 13.0 + 2.3 + seed * 0.6));
          const h4 = 1 - Math.abs(Math.sin(theta * 23.0 + seed * 2.1));
          const peak =
            Math.pow(h1, 1.75) * 0.52 +
            Math.pow(h2, 1.95) * 0.28 +
            Math.pow(h3, 2.2) * 0.14 +
            Math.pow(h4, 2.0) * 0.06;
          const py = baseY - peak * amp;
          ctx.lineTo(x, py);
          ridgePts.push([x, py]);
        }
        ctx.lineTo(w, baseY + 26);
        ctx.closePath();
        ctx.fillStyle = fillHex;
        ctx.fill();

        if (ridgeHighlightHex) {
          ctx.strokeStyle = ridgeHighlightHex;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          for (let i = 0; i < ridgePts.length; i++) {
            const [rx, ry] = ridgePts[i];
            if (i === 0) ctx.moveTo(rx, ry + 0.8);
            else ctx.lineTo(rx, ry + 0.8);
          }
          ctx.stroke();
        }
      };

      // Far moonlit snow-ridge summit ring
      paintMountainBand(horizonY - 2, 58, 2.15, '#1c2f4d', 'rgba(164, 198, 238, 0.52)');
      // Nearer dark Alpine foothill silhouette
      paintMountainBand(horizonY + 8, 34, 0.5, '#111c30', 'rgba(116, 152, 198, 0.28)');

      // 5. Blazing warm market glow pools along the lower horizon band (y in [0.48, 0.64])
      const stallDirAngles = [
        Math.atan2(-5.5, 11.5),
        Math.atan2(-12.5, 7.5),
        Math.atan2(-12.5, -7.5),
        Math.atan2(-5.5, -11.5),
        Math.atan2(7.0, 11.0),
        Math.atan2(13.5, -12.5),
      ];
      for (let i = 0; i < 14; i++) {
        const angle =
          i < stallDirAngles.length
            ? stallDirAngles[i]
            : ((i - stallDirAngles.length + 0.5) / 8) * Math.PI * 2;
        const wrappedAngle = angle < 0 ? angle + Math.PI * 2 : angle;
        const cx = (wrappedAngle / (Math.PI * 2)) * w;
        const cy = h * (0.545 + Math.sin(i * 1.7) * 0.025);
        const rx = i < stallDirAngles.length ? 82 : 58;
        const ry = i < stallDirAngles.length ? 46 : 34;

        drawWrapped(cx, rx, (px) => {
          const glow = ctx.createRadialGradient(px, cy, 4, px, cy, rx);
          glow.addColorStop(0, 'rgba(255, 206, 126, 0.72)');
          glow.addColorStop(0.38, 'rgba(255, 152, 58, 0.42)');
          glow.addColorStop(0.72, 'rgba(182, 84, 28, 0.16)');
          glow.addColorStop(1, 'rgba(182, 84, 28, 0)');
          ctx.save();
          ctx.translate(px, cy);
          ctx.scale(1, ry / rx);
          ctx.fillStyle = glow;
          ctx.beginPath();
          ctx.arc(0, 0, rx, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        });
      }

      // 6. Ring of Bavarian chalet gable silhouettes, snow-dusted eaves & crisp golden 2300K-2600K windows
      const chaletCount = 26;
      const chaletSpan = w / chaletCount;
      const gableTopAnchors: Array<{ x: number; y: number }> = [];

      for (let i = 0; i < chaletCount; i++) {
        const x0 = i * chaletSpan;
        const cw = chaletSpan * (0.76 + rng() * 0.28);
        const baseY = h * 0.635;
        const wallH = 26 + rng() * 26;
        const gableH = 14 + rng() * 18;
        const eaveY = baseY - wallH;
        const peakX = x0 + cw * 0.5;
        const peakY = eaveY - gableH;
        gableTopAnchors.push({ x: peakX, y: eaveY + 4 });

        drawWrapped(x0, cw + 12, (bx) => {
          const px = bx + cw * 0.5;
          // Timbered dark Bavarian facade silhouette
          ctx.fillStyle = i % 2 === 0 ? '#151824' : '#1b1822';
          ctx.beginPath();
          ctx.moveTo(bx, baseY);
          ctx.lineTo(bx, eaveY);
          ctx.lineTo(px, peakY);
          ctx.lineTo(bx + cw, eaveY);
          ctx.lineTo(bx + cw, baseY);
          ctx.closePath();
          ctx.fill();

          // Moonlit snow cap along pitched chalet roof ridge
          ctx.strokeStyle = 'rgba(148, 178, 214, 0.48)';
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.moveTo(bx - 1, eaveY + 1);
          ctx.lineTo(px, peakY);
          ctx.lineTo(bx + cw + 1, eaveY + 1);
          ctx.stroke();

          // Warm amber glowing storefront awning glow at street level
          const stallGlow = ctx.createRadialGradient(
            px,
            baseY - 6,
            2,
            px,
            baseY - 6,
            cw * 0.62,
          );
          stallGlow.addColorStop(0, 'rgba(255, 192, 98, 0.55)');
          stallGlow.addColorStop(0.55, 'rgba(255, 134, 42, 0.22)');
          stallGlow.addColorStop(1, 'rgba(255, 134, 42, 0)');
          ctx.fillStyle = stallGlow;
          ctx.fillRect(bx - cw * 0.3, baseY - cw * 0.65, cw * 1.6, cw * 0.9);
        });

        // 2-4 crisp golden frosted window rectangles (2300K-2600K) per chalet facade
        const cols = rng() > 0.35 ? 3 : 2;
        const rows = wallH > 38 ? 2 : 1;
        for (let row = 0; row < rows; row++) {
          for (let col = 0; col < cols; col++) {
            if (rng() < 0.14) continue;
            const winW = 5.5 + rng() * 3.5;
            const winH = 7.5 + rng() * 4.5;
            const wx = x0 + ((col + 0.5) / cols) * cw - winW * 0.5;
            const wy = eaveY + 6 + row * 15 + rng() * 2;
            const warmPalette = ['#ffe4a4', '#ffc768', '#ffa844', '#ffd686'];
            const winColor = warmPalette[Math.floor(rng() * warmPalette.length)];

            drawWrapped(wx, 18, (rx) => {
              // Soft exterior window bloom halo
              const wh = ctx.createRadialGradient(
                rx + winW * 0.5,
                wy + winH * 0.5,
                1,
                rx + winW * 0.5,
                wy + winH * 0.5,
                14,
              );
              wh.addColorStop(0, 'rgba(255, 210, 128, 0.55)');
              wh.addColorStop(0.55, 'rgba(255, 152, 54, 0.18)');
              wh.addColorStop(1, 'rgba(255, 152, 54, 0)');
              ctx.fillStyle = wh;
              ctx.fillRect(rx - 12, wy - 10, winW + 24, winH + 22);

              // Crisp bright tungsten frosted window pane + subtle mullion cross
              ctx.fillStyle = winColor;
              ctx.fillRect(rx, wy, winW, winH);
              ctx.fillStyle = 'rgba(42, 24, 14, 0.42)';
              ctx.fillRect(rx + winW * 0.46, wy, 1, winH);
              ctx.fillRect(rx, wy + winH * 0.48, winW, 1);
            });
          }
        }
      }

      // 7. Draped fairy-light bokeh arcs strung along the market roofline band
      for (let i = 0; i < gableTopAnchors.length; i++) {
        const a = gableTopAnchors[i];
        const b = gableTopAnchors[(i + 1) % gableTopAnchors.length];
        const bX = b.x < a.x ? b.x + w : b.x;
        const bulbsPerArc = 7;
        for (let k = 1; k < bulbsPerArc; k++) {
          const t = k / bulbsPerArc;
          const sag = Math.sin(t * Math.PI) * 14;
          const bx = (a.x + (bX - a.x) * t) % w;
          const by = a.y + (b.y - a.y) * t + sag;
          drawWrapped(bx, 10, (px) => {
            const bg = ctx.createRadialGradient(px, by, 0.5, px, by, 6.5);
            bg.addColorStop(0, 'rgba(255, 246, 214, 0.96)');
            bg.addColorStop(0.35, 'rgba(255, 196, 98, 0.55)');
            bg.addColorStop(1, 'rgba(255, 154, 52, 0)');
            ctx.fillStyle = bg;
            ctx.beginPath();
            ctx.arc(px, by, 6.5, 0, Math.PI * 2);
            ctx.fill();
          });
        }
      }

      // 8. Dark damp cobblestone ground bounce with warm puddle reflection streaks below horizon
      for (let i = 0; i < 36; i++) {
        const px = rng() * w;
        const py = h * (0.645 + rng() * 0.16);
        const rx = 18 + rng() * 44;
        const ry = 5 + rng() * 11;
        const alpha = 0.08 + rng() * 0.12;
        drawWrapped(px, rx, (gx) => {
          const pg = ctx.createRadialGradient(gx, py, 2, gx, py, rx);
          pg.addColorStop(0, `rgba(218, 128, 56, ${alpha.toFixed(3)})`);
          pg.addColorStop(0.55, `rgba(116, 68, 36, ${(alpha * 0.42).toFixed(3)})`);
          pg.addColorStop(1, 'rgba(20, 24, 38, 0)');
          ctx.save();
          ctx.translate(gx, py);
          ctx.scale(1, ry / rx);
          ctx.fillStyle = pg;
          ctx.beginPath();
          ctx.arc(0, 0, rx, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        });
      }
    }

    const envTex = new THREE.CanvasTexture(canvas);
    envTex.colorSpace = THREE.SRGBColorSpace;
    envTex.wrapS = THREE.RepeatWrapping;
    envTex.wrapT = THREE.ClampToEdgeWrapping;
    envTex.minFilter = THREE.LinearFilter;
    envTex.magFilter = THREE.LinearFilter;
    envTex.needsUpdate = true;

    const domeGeo = new THREE.SphereGeometry(32, 48, 24);
    const domeMat = new THREE.MeshBasicMaterial({
      map: envTex,
      side: THREE.BackSide,
    });
    const domeMesh = new THREE.Mesh(domeGeo, domeMat);
    envScene.add(domeMesh);

    // Subtle HDR emissive orbs aligned with plaza stalls, fire baskets, hero tree crown & moon
    // so wet cobblestones, puddles, steel rails, brushed brass & glass ornaments catch true HDR speculars
    const stallOrbGeo = new THREE.SphereGeometry(1.55, 10, 8);
    const smallOrbGeo = new THREE.SphereGeometry(0.9, 8, 6);
    const starOrbGeo = new THREE.SphereGeometry(1.2, 10, 8);
    const moonOrbGeo = new THREE.SphereGeometry(1.75, 12, 10);

    const stallTungstenMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.05, 1.32, 0.62),
    });
    const warmGoldMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.45, 1.82, 0.88),
    });
    const emberBounceMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.05, 0.92, 0.34),
    });
    const moonOrbMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.35, 2.9, 3.7),
    });

    const stallEnvAnchors: ReadonlyArray<[number, number, number]> = [
      [-11.5, -1.2, -5.5],
      [-7.5, -1.0, -12.5],
      [7.5, -1.0, -12.5],
      [11.5, -1.2, -5.5],
      [-11.0, -0.8, 7.0],
      [12.5, -0.6, 13.5],
    ];
    for (const [sx, sy, sz] of stallEnvAnchors) {
      const horizLen = Math.hypot(sx, sz) || 1;
      const orb = new THREE.Mesh(stallOrbGeo, stallTungstenMat);
      orb.position.set((sx / horizLen) * 19.5, sy, (sz / horizLen) * 19.5);
      envScene.add(orb);
    }

    // 4 low fire-basket ember bounce orbs around inner plaza
    const fireEnvAnchors: ReadonlyArray<[number, number]> = [
      [-6.2, 1.8],
      [6.2, 1.8],
      [-4.8, -6.2],
      [4.8, -6.2],
    ];
    for (const [fx, fz] of fireEnvAnchors) {
      const horizLen = Math.hypot(fx, fz) || 1;
      const orb = new THREE.Mesh(smallOrbGeo, emberBounceMat);
      orb.position.set((fx / horizLen) * 16.5, -3.2, (fz / horizLen) * 16.5);
      envScene.add(orb);
    }

    // Hero Christmas Tree golden crown & Bethlehem star HDR specular accents
    const treeCrownOffsets: ReadonlyArray<[number, number, number]> = [
      [2.2, 16.5, -2.0],
      [-6.5, 9.5, 4.5],
      [6.5, 9.2, -4.8],
    ];
    for (const [tx, ty, tz] of treeCrownOffsets) {
      const orb = new THREE.Mesh(starOrbGeo, warmGoldMat);
      orb.position.set(tx, ty, tz);
      envScene.add(orb);
    }

    // Crisp silver-blue HDR moon specular orb aligned exactly with CANONICAL_MOON_DIR
    const moonOrb = new THREE.Mesh(moonOrbGeo, moonOrbMat);
    moonOrb.position.copy(CANONICAL_MOON_DIR).multiplyScalar(26);
    envScene.add(moonOrb);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    try {
      this.envRenderTarget = pmrem.fromScene(envScene, 0.035);
      this.scene.environment = this.envRenderTarget.texture;
      this.scene.environmentIntensity = MOOD_PRESETS[this.mood].envIntensity;
    } catch (err) {
      console.warn('[Wintermarkt] PMREM environment skipped:', err);
    } finally {
      pmrem.dispose();
      domeGeo.dispose();
      domeMat.dispose();
      stallOrbGeo.dispose();
      smallOrbGeo.dispose();
      starOrbGeo.dispose();
      moonOrbGeo.dispose();
      stallTungstenMat.dispose();
      warmGoldMat.dispose();
      emberBounceMat.dispose();
      moonOrbMat.dispose();
      envTex.dispose();
    }
  }

  private buildSkyDome(): void {
    const geo = new THREE.SphereGeometry(240, 48, 28);
    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WintermarktSkyDomeTSL';
    mat.side = THREE.BackSide;
    mat.depthWrite = false;
    mat.fog = false;

    const dir = normalize(positionLocal);
    const elev = clamp(dir.y, -0.25, 1.0);
    const lowHorizonT = smoothstep(-0.06, 0.22, elev);
    const midSkyT = smoothstep(0.12, 0.56, elev);
    const zenithT = smoothstep(0.38, 0.94, elev);

    // Rich 4-stop Blue-Hour Twilight palette (frosty Alpine mist -> slate cobalt -> velvet twilight -> deep indigo)
    const bhHorizon = color('#2e4568').rgb;
    const bhLower = color('#192e54').rgb;
    const bhUpper = color('#0c1936').rgb;
    const bhZenith = color('#040917').rgb;
    const bhSky = mix(
      mix(mix(bhHorizon, bhLower, lowHorizonT), bhUpper, midSkyT),
      bhZenith,
      zenithT,
    );

    // Deep Alpine Night palette (velvet obsidian-indigo zenith, zero muddy grey)
    const dnHorizon = color('#122038').rgb;
    const dnLower = color('#091328').rgb;
    const dnUpper = color('#040a18').rgb;
    const dnZenith = color('#02040b').rgb;
    const dnSky = mix(
      mix(mix(dnHorizon, dnLower, lowHorizonT), dnUpper, midSkyT),
      dnZenith,
      zenithT,
    );

    // Project view direction onto upper cloud ceiling for perspective-foreshortened clouds (fast trig-free noise!)
    const cloudProj = vec2(dir.x, dir.z).div(max(elev.add(0.22), float(0.18)));
    const windDrift = this.shaders.uniforms.windDirection.mul(
      this.shaders.uniforms.time.mul(0.016),
    );

    // Heavy Blizzard overcast sky with fast trig-free 2-octave swirling storm deck
    const stormUV1 = cloudProj.mul(vec2(1.45, 1.45)).sub(windDrift.mul(4.5));
    const stormUV2 = cloudProj.mul(vec2(3.1, 2.7)).sub(windDrift.mul(7.2)).add(vec2(5.7, 2.3));
    const stormCloud = sampleTrigFreeNoise2D(stormUV1)
      .mul(0.65)
      .add(sampleTrigFreeNoise2D(stormUV2).mul(0.35));

    const bzHorizon = color('#2a3b52').rgb;
    const bzMid = color('#19273c').rgb;
    const bzZenith = color('#0e1727').rgb;
    const bzSky = mix(mix(bzHorizon, bzMid, midSkyT), bzZenith, zenithT).mul(
      float(0.82).add(stormCloud.mul(0.34)),
    );

    const moodWeights = this.shaders.uniforms.moodMix;
    const baseSky = bhSky
      .mul(moodWeights.x)
      .add(dnSky.mul(moodWeights.y))
      .add(bzSky.mul(moodWeights.z));

    // Moon alignment & clear-sky visibility factor
    const moonDir = normalize(this.shaders.uniforms.moonDirection);
    const moonDot = max(dot(dir, moonDir), 0.0001);
    const clearSkyFactor = float(1.0).sub(moodWeights.z.mul(0.88));

    // Subtle high-altitude moonlit winter cirrus wisps (stretched 2-octave trig-free value noise)
    const cirrusUV1 = cloudProj
      .mul(vec2(1.9, 0.62))
      .sub(windDrift.mul(1.25));
    const cirrusUV2 = cloudProj
      .mul(vec2(4.4, 1.45))
      .sub(windDrift.mul(2.1))
      .add(vec2(11.3, 4.7));
    const cirrusRaw = sampleTrigFreeNoise2D(cirrusUV1)
      .mul(0.62)
      .add(sampleTrigFreeNoise2D(cirrusUV2).mul(0.38));
    const cirrusStreak = smoothstep(0.56, 0.86, cirrusRaw);
    const cirrusAltMask = smoothstep(0.06, 0.24, elev).mul(
      float(1.0).sub(smoothstep(0.68, 0.96, elev).mul(0.52)),
    );
    const cirrusMoonLit = float(0.34).add(pow(moonDot, 4.0).mul(0.82));
    const cirrusColor = mix(color('#6b8ab8').rgb, color('#cfe3ff').rgb, pow(moonDot, 3.0));
    const cirrusRadiance = cirrusColor
      .mul(cirrusStreak)
      .mul(cirrusAltMask)
      .mul(cirrusMoonLit)
      .mul(clearSkyFactor)
      .mul(mix(float(0.24), float(0.14), moodWeights.y));

    // Subtle two-tier warm alpine village valley bounce along the lowest horizon edge
    const lowValleyBand = pow(
      clamp(float(1.0).sub(smoothstep(-0.04, 0.13, elev)), 0.0001, 1.0),
      1.85,
    );
    const wideValleyBand = float(1.0).sub(smoothstep(-0.02, 0.24, elev));
    const emberValleyCol = mix(
      color('#7a4524').rgb,
      color('#583018').rgb,
      moodWeights.y,
    );
    const softValleyCol = mix(
      color('#442c24').rgb,
      color('#2c1d18').rgb,
      moodWeights.y,
    );
    const villageGlow = emberValleyCol
      .mul(lowValleyBand)
      .mul(0.42)
      .add(softValleyCol.mul(wideValleyBand).mul(0.24));

    // Crisp silver-blue lunar disc, inner corona & subtle -4C ice-crystal 22-degree moon halo
    const moonCorona = pow(moonDot, 16.0).mul(0.25).add(pow(moonDot, 115.0).mul(0.52));
    const iceHaloRing = smoothstep(0.88, 0.928, moonDot)
      .mul(float(1.0).sub(smoothstep(0.928, 0.962, moonDot)))
      .mul(0.055);
    const moonDisc = smoothstep(0.9986, 0.9994, moonDot).mul(1.9);
    const moonRadiance = mix(color('#b7d5fa').rgb, color('#f0f7ff').rgb, smoothstep(0.985, 0.9992, moonDot))
      .mul(moonCorona.add(iceHaloRing).add(moonDisc))
      .mul(clearSkyFactor);

    mat.colorNode = baseSky.add(cirrusRadiance).add(villageGlow).add(moonRadiance);

    const skyMesh = new THREE.Mesh(geo, mat);
    skyMesh.name = 'AlpineSkyDome';
    skyMesh.frustumCulled = false;
    skyMesh.renderOrder = -10;
    this.scene.add(skyMesh);

    this.ownedGeometries.push(geo);
    this.ownedMaterials.push(mat);
  }

  private buildAlpineMountainRing(): void {
    // Two concentric craggy glacial Alpine ridge rings sharing 1 compiled TSL shader pipeline!
    // Vertex color encodes (r = rocky gully darkness, g = snow-field elevation mask, b = aerial haze depth [0..1])
    const sharedAlpineMat = new THREE.MeshStandardNodeMaterial();
    sharedAlpineMat.name = 'AlpineHorizonSharedTSL';
    sharedAlpineMat.metalness = 0.02;
    sharedAlpineMat.fog = false; // Handled analytically via height-aware blue-hour aerial perspective

    const vAttr = vertexColor().rgb;
    const nW = normalize(normalWorld);
    const wPos = positionWorld;

    // Multi-scale trig-free procedural glacial rock strata, vertical couloir chutes & wind-scoured snow streaks
    const rockUV1 = vec2(wPos.x.mul(0.055).add(wPos.z.mul(0.045)), wPos.y.mul(0.11));
    const rockUV2 = vec2(wPos.x.mul(0.16).sub(wPos.z.mul(0.13)), wPos.y.mul(0.28));
    const chuteUV = vec2(wPos.x.mul(0.12).add(wPos.z.mul(0.12)), wPos.y.mul(0.032));
    const strataNoise = sampleTrigFreeNoise2D(rockUV1)
      .mul(0.62)
      .add(sampleTrigFreeNoise2D(rockUV2).mul(0.38));
    const chuteNoise = sampleTrigFreeNoise2D(chuteUV);
    const cragStriation = sin(
      wPos.y.mul(0.75).add(wPos.x.mul(0.08)).sub(wPos.z.mul(0.06)).add(strataNoise.mul(3.2)),
    )
      .mul(0.5)
      .add(0.5);

    // Steep exposed alpine gneiss/granite cliff faces with micro-crag fracture relief vs snow couloirs
    const darkCliff = color('#080e1a').rgb;
    const slateRock = color('#152238').rgb;
    const frostyCliff = color('#273b5a').rgb;
    const cragFacet = smoothstep(0.32, 0.76, strataNoise.mul(0.65).add(cragStriation.mul(0.35)));
    const rockAlbedo = mix(
      mix(darkCliff, slateRock, clamp(cragFacet.mul(0.82).add(vAttr.r.mul(0.38)), 0.0, 1.0)),
      frostyCliff,
      cragStriation.mul(0.42),
    ).mul(float(0.76).add(chuteNoise.mul(0.42)));

    // Natural Alpine snow distribution: collects on flatter benches, couloir chutes, and moonlit upper cornices
    // Steep pyramid flanks stay dark exposed slate-gneiss streaked with snow-filled gullies
    const slopeCatch = smoothstep(0.44, 0.85, nW.y.add(strataNoise.sub(0.5).mul(0.32)));
    const couloirSnow = smoothstep(0.56, 0.84, chuteNoise).mul(smoothstep(0.14, 0.56, nW.y));
    const elevSnow = vAttr.g.mul(smoothstep(0.2, 0.72, nW.y.add(cragStriation.mul(0.24))));
    const snowMask = clamp(
      slopeCatch
        .mul(0.58)
        .add(couloirSnow.mul(0.48))
        .add(elevSnow.mul(0.38))
        .mul(this.shaders.uniforms.snowCoverage),
      0.0,
      0.92,
    );

    const moonDir = normalize(this.shaders.uniforms.moonDirection);
    const moonCatch = max(
      dot(nW, moonDir).add(cragFacet.sub(0.5).mul(0.28)).add(chuteNoise.sub(0.5).mul(0.18)),
      0.0,
    );
    const snowShadowCol = color('#47648f').rgb;
    const snowLitCol = color('#c8dff8').rgb;
    const alpineSnow = mix(snowShadowCol, snowLitCol, clamp(moonCatch.mul(1.15).add(0.16), 0.0, 1.0));
    const surfaceCol = mix(rockAlbedo, alpineSnow, snowMask.mul(0.88));

    // Blue-hour atmospheric aerial perspective blending distant peaks organically into the winter night sky
    const moodW = this.shaders.uniforms.moodMix;
    const clearSkyFactor = float(1.0).sub(moodW.z.mul(0.82));
    const hazeColor = color('#1b2e4d')
      .rgb.mul(moodW.x)
      .add(color('#0a1426').rgb.mul(moodW.y))
      .add(color('#213147').rgb.mul(moodW.z));

    const altClear = smoothstep(10.0, 68.0, wPos.y);
    const valleyHaze = float(1.0).sub(smoothstep(0.0, 36.0, wPos.y));
    const aerialBlend = clamp(
      vAttr.b
        .mul(mix(float(0.56), float(0.28), altClear))
        .add(valleyHaze.mul(0.32))
        .add(moodW.z.mul(0.36)),
      0.0,
      0.86,
    );

    sharedAlpineMat.colorNode = mix(surfaceCol, hazeColor, aerialBlend.mul(0.75));
    sharedAlpineMat.roughnessNode = mix(float(0.92), float(0.68), snowMask);

    // Subtle crisp silver moonlit arête rim catchlight + natural blue-hour aerial veil
    const viewDir = normalize(cameraPosition.sub(wPos));
    const fresnelRim = pow(
      clamp(float(1.0).sub(max(dot(nW, viewDir), 0.0)), 0.0001, 1.0),
      3.0,
    );
    const ridgeRim = color('#b8d6fc')
      .rgb.mul(fresnelRim)
      .mul(smoothstep(0.18, 0.85, moonCatch))
      .mul(smoothstep(22.0, 56.0, wPos.y))
      .mul(clearSkyFactor)
      .mul(0.22);
    const snowMoonBounce = this.shaders.uniforms.ambientTint.rgb
      .mul(snowMask)
      .mul(float(0.035).add(moonCatch.mul(0.11)))
      .mul(float(1.0).sub(aerialBlend.mul(0.55)));
    const aerialEmission = hazeColor.mul(aerialBlend).mul(0.34);

    sharedAlpineMat.emissiveNode = snowMoonBounce.add(ridgeRim).add(aerialEmission);
    this.ownedMaterials.push(sharedAlpineMat);

    const buildRidgeMesh = (
      name: string,
      innerRadius: number,
      peakRadius: number,
      outerRadius: number,
      baseHeight: number,
      peakScale: number,
      seedOffset: number,
      radialSegments: number,
      aerialDepth: number,
    ): THREE.Mesh => {
      // 11 cross-section rings capture craggy rocky shoulders, stepped glacial benches & sharp arête crests
      const ringFractions = [0.0, 0.12, 0.24, 0.36, 0.46, 0.54, 0.62, 0.72, 0.82, 0.92, 1.0];
      const rings = ringFractions.length;
      const positions: number[] = [];
      const colors: number[] = [];
      const indices: number[] = [];

      const ridgeHeight = (theta: number, frac: number): { y: number; gully: number; crest: number } => {
        // Domain-warped continuous serrated Bavarian Alps massif (folded Karwendel / Wetterstein chains,
        // avoiding isolated smooth triangle cones!)
        const warp =
          Math.sin(theta * 5.0 + seedOffset * 1.1) * 0.11 +
          Math.cos(theta * 11.0 - seedOffset * 0.7) * 0.045;
        const tw = theta + warp;

        // Asymmetric folded primary massif (steep cliff face on one side, gentler glacial flank on the other)
        const f1Phase = tw * 5.0 + 0.8 + seedOffset;
        const a1 = 0.5 + 0.5 * Math.sin(f1Phase + 0.44 * Math.sin(f1Phase));
        // Soft-cusp serrated secondary & tertiary horns (never sharp geometric pyramid spikes)
        const s2 = Math.sin(tw * 9.0 - 1.15 + seedOffset * 1.5);
        const a2 = Math.max(0, 1 - Math.sqrt(s2 * s2 + 0.032) / Math.sqrt(1.032));
        const s3 = Math.cos(tw * 16.0 + 2.05 + seedOffset * 0.7);
        const a3 = Math.max(0, 1 - Math.sqrt(s3 * s3 + 0.025) / Math.sqrt(1.025));
        // Fine rocky arête teeth & jagged sub-crags
        const a4 = 1 - Math.abs(Math.sin(tw * 29.0 - 0.65 + seedOffset * 2.1));
        const a5 = 1 - Math.abs(Math.cos(tw * 47.0 + 1.35 + seedOffset * 1.7));
        const a6 = 1 - Math.abs(Math.sin(tw * 73.0 + seedOffset * 2.9));

        // Gentle Karwendel framing uplift behind the northern (-Z) & northeastern horizon
        const northMassifLift = 0.84 + 0.28 * Math.max(0, -Math.sin(theta + 0.15));
        const primaryMass = Math.pow(a1, 1.35) * 0.34 + Math.pow(a2, 1.75) * 0.28;
        const cragDetail =
          Math.pow(a3, 1.85) * 0.2 +
          Math.pow(a4, 1.8) * 0.105 +
          Math.pow(a5, 1.8) * 0.052 +
          Math.pow(a6, 1.7) * 0.028;
        const rawPeak = (primaryMass + cragDetail * (0.58 + 0.52 * a1)) * northMassifLift;

        // Stepped Alpine saddle cross-section with broad faceted shoulders & rugged arête crest
        const distFromApex =
          frac <= 0.54 ? (0.54 - frac) / 0.54 : (frac - 0.54) / 0.46;
        const steepProfile = Math.pow(Math.max(0, 1.0 - distFromApex), 1.08);

        // Diagonal couloir gullies & fractured granite buttresses descending the flanks
        const spur =
          Math.sin(tw * 21.0 + frac * 5.2 + seedOffset * 1.3) * 0.16 +
          Math.cos(tw * 35.0 - frac * 7.4 + seedOffset * 2.1) * 0.105 +
          Math.sin(tw * 57.0 + frac * 10.5 - seedOffset) * 0.06;
        const bench = Math.sin(frac * Math.PI * 6.0 + tw * 7.0) * 0.058;
        const flankFactor = frac > 0 && frac < 1 && frac !== 0.54 ? 1.0 + spur + bench : 1.0;

        const y = -3.0 + (baseHeight + rawPeak * peakScale) * steepProfile * flankFactor;
        const gully = THREE.MathUtils.clamp(0.5 - spur * 2.8, 0, 1);
        const crest = THREE.MathUtils.clamp((rawPeak - 0.22) * 1.3 * steepProfile, 0, 1);
        return { y, gully, crest };
      };

      for (let r = 0; r < rings; r++) {
        const frac = ringFractions[r];
        const baseRad =
          frac <= 0.54
            ? THREE.MathUtils.lerp(innerRadius, peakRadius, frac / 0.54)
            : THREE.MathUtils.lerp(peakRadius, outerRadius, (frac - 0.54) / 0.46);

        for (let s = 0; s <= radialSegments; s++) {
          const u = s / radialSegments;
          const theta = u * Math.PI * 2;
          // Push radial spurs forward/back along ridges to sculpt 3D faceted crag faces
          const radSpur =
            Math.sin(theta * 8.0 + seedOffset) * 5.8 +
            Math.cos(theta * 17.0 - seedOffset * 1.4) * 4.1 +
            Math.sin(theta * 31.0 + seedOffset * 0.9) * 2.3 +
            Math.cos(theta * 53.0 - frac * 6.2) * 1.35;
          const rad = baseRad + radSpur * (frac > 0 && frac < 1 ? 1.0 : 0.35);
          const sample = ridgeHeight(theta, frac);

          positions.push(Math.cos(theta) * rad, sample.y, Math.sin(theta) * rad);

          const snowElevMask = smoothstepJS(
            baseHeight * 0.35,
            baseHeight + peakScale * 0.62,
            sample.y,
          );
          const combinedSnowG = THREE.MathUtils.clamp(
            snowElevMask * 0.72 + sample.crest * 0.38,
            0,
            1,
          );
          colors.push(sample.gully, combinedSnowG, aerialDepth);
        }
      }

      const stride = radialSegments + 1;
      for (let r = 0; r < rings - 1; r++) {
        for (let s = 0; s < radialSegments; s++) {
          const a = r * stride + s;
          const b = a + 1;
          const c = (r + 1) * stride + s;
          const d = c + 1;
          indices.push(a, b, c);
          indices.push(b, d, c);
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
      geo.setIndex(indices);
      geo.computeVertexNormals();

      const mesh = new THREE.Mesh(geo, sharedAlpineMat);
      mesh.name = name;
      mesh.castShadow = false;
      mesh.receiveShadow = false;

      this.ownedGeometries.push(geo);
      return mesh;
    };

    const innerRidge = buildRidgeMesh(
      'AlpineFoothillRing',
      98,
      116,
      136,
      19,
      27,
      0.78,
      200,
      0.52,
    );
    const outerRidge = buildRidgeMesh(
      'AlpineSummitRing',
      132,
      156,
      184,
      33,
      45,
      2.15,
      260,
      0.84,
    );

    this.scene.add(innerRidge, outerRidge);
  }

  private buildStarfieldDome(): void {
    const geo = new THREE.PlaneGeometry(1, 1);
    const rng = createSeededRng(18980106);

    const posArr = new Float32Array(STAR_COUNT * 3);
    const colorArr = new Float32Array(STAR_COUNT * 3);
    const seedArr = new Float32Array(STAR_COUNT * 3); // x = size, y = phase, z = twinkle speed

    const starPalette = [
      new THREE.Color('#dce9ff'), // blue-white
      new THREE.Color('#f4f7ff'), // pure white
      new THREE.Color('#fff0cf'), // warm gold
      new THREE.Color('#b8d4ff'), // crisp winter sapphire-white
    ];

    for (let i = 0; i < STAR_COUNT; i++) {
      // Uniform upper celestial hemisphere above mountain skyline (y >= 0.13)
      const u = rng();
      const v = rng();
      const theta = u * Math.PI * 2;
      const sinPhi = 0.13 + Math.pow(v, 0.72) * 0.87;
      const cosPhi = Math.sqrt(Math.max(0, 1 - sinPhi * sinPhi));
      const r = 216;

      posArr[i * 3] = Math.cos(theta) * cosPhi * r;
      posArr[i * 3 + 1] = sinPhi * r;
      posArr[i * 3 + 2] = Math.sin(theta) * cosPhi * r;

      const c = starPalette[Math.floor(rng() * starPalette.length)];
      const mag = 0.55 + Math.pow(rng(), 2.2) * 0.85;
      colorArr[i * 3] = c.r * mag;
      colorArr[i * 3 + 1] = c.g * mag;
      colorArr[i * 3 + 2] = c.b * mag;

      seedArr[i * 3] = 0.45 + Math.pow(rng(), 2.6) * 1.45; // world quad diameter at r=216m
      seedArr[i * 3 + 1] = rng() * Math.PI * 2;
      seedArr[i * 3 + 2] = 1.2 + rng() * 3.8;
    }

    geo.setAttribute('aStarPos', new THREE.InstancedBufferAttribute(posArr, 3));
    geo.setAttribute('aStarColor', new THREE.InstancedBufferAttribute(colorArr, 3));
    geo.setAttribute('aStarSeed', new THREE.InstancedBufferAttribute(seedArr, 3));

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WintermarktStarfieldTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.AdditiveBlending;
    mat.fog = false;
    mat.side = THREE.DoubleSide;

    const aStarPos = attribute('aStarPos', 'vec3');
    const aStarColor = attribute('aStarColor', 'vec3');
    const aStarSeed = attribute('aStarSeed', 'vec3');

    const billboard = this.uStarCamRight
      .mul(positionLocal.x)
      .add(this.uStarCamUp.mul(positionLocal.y))
      .mul(aStarSeed.x);
    mat.positionNode = aStarPos.add(billboard);

    const vStarCol = varying(aStarColor, 'vStarCol');
    const vStarPhase = varying(aStarSeed.y, 'vStarPhase');
    const vStarFreq = varying(aStarSeed.z, 'vStarFreq');

    const d = length(uv().sub(0.5).mul(2.0));
    const starGlow = pow(clamp(float(1.0).sub(d), 0.0001, 1.0), 2.8);
    const twinkle = sin(this.shaders.uniforms.time.mul(vStarFreq).add(vStarPhase))
      .mul(0.28)
      .add(0.76);

    const radiance = vStarCol
      .mul(starGlow)
      .mul(twinkle)
      .mul(this.uStarVisibility)
      .mul(1.35);
    mat.colorNode = radiance;
    mat.opacityNode = clamp(starGlow.mul(this.uStarVisibility), 0.0, 1.0);

    const starsMesh = new THREE.InstancedMesh(geo, mat, STAR_COUNT);
    starsMesh.name = 'WinterStarfieldDome';
    starsMesh.frustumCulled = false;
    starsMesh.renderOrder = -9;

    const identity = new THREE.Matrix4();
    for (let i = 0; i < STAR_COUNT; i++) {
      starsMesh.setMatrixAt(i, identity);
    }
    starsMesh.instanceMatrix.needsUpdate = true;

    this.scene.add(starsMesh);
    this.ownedGeometries.push(geo);
    this.ownedMaterials.push(mat);
  }

  // ---------------------------------------------------------------------------
  // Shadowed Key, Locomotive & Unified Virtual Local Light Pool
  // ---------------------------------------------------------------------------

  private setupLightingRig(): void {
    const initialMood = MOOD_PRESETS[this.mood];
    const initialQuality = QUALITY_PRESETS[this.qualityPreset];

    // 1. Moonlight DirectionalLight (resolution & update cadence controlled by QualityPreset)
    this.moonLight = new THREE.DirectionalLight(
      initialMood.moonColor.getHex(),
      initialMood.moonIntensity,
    );
    this.moonLight.name = 'AlpineMoonLight';
    const moonDir = this.shaders.uniforms.moonDirection.value;
    this.moonLight.position.set(
      moonDir.x * 48,
      moonDir.y * 48,
      moonDir.z * 48,
    );
    this.moonLight.castShadow = true;
    this.moonLight.shadow.mapSize.set(
      initialQuality.moonShadowSize,
      initialQuality.moonShadowSize,
    );
    this.moonLight.shadow.camera.left = -28;
    this.moonLight.shadow.camera.right = 28;
    this.moonLight.shadow.camera.top = 28;
    this.moonLight.shadow.camera.bottom = -28;
    this.moonLight.shadow.camera.near = 12;
    this.moonLight.shadow.camera.far = 92;
    this.moonLight.shadow.bias = -0.00025;
    this.moonLight.shadow.normalBias = 0.028;
    this.scene.add(this.moonLight);

    // 2. HemisphereLight (cold twilight sky vs warm hearth cobblestone bounce)
    this.hemiLight = new THREE.HemisphereLight(
      initialMood.hemiSky.getHex(),
      initialMood.hemiGround.getHex(),
      initialMood.hemiIntensity,
    );
    this.hemiLight.name = 'WinterHemisphereLight';
    this.scene.add(this.hemiLight);

    // 3. Moving Locomotive Headlamp SpotLight (warm 2600K incandescent) + delicate cold-mist beam cone
    this.headlampSpot = new THREE.SpotLight(
      0xffd292,
      48,
      38,
      Math.PI / 5.2,
      0.64,
      1.72,
    );
    this.headlampSpot.name = 'LocomotiveHeadlampSpot';
    this.headlampSpot.castShadow = initialQuality.headlampCastShadow;
    this.headlampSpot.shadow.mapSize.set(
      initialQuality.headlampShadowSize,
      initialQuality.headlampShadowSize,
    );
    this.headlampSpot.shadow.camera.near = 0.6;
    this.headlampSpot.shadow.camera.far = 38;
    this.headlampSpot.shadow.bias = -0.00045;
    this.headlampSpot.shadow.normalBias = 0.024;

    this.headlampTarget = new THREE.Object3D();
    this.headlampTarget.name = 'LocomotiveHeadlampTarget';
    this.scene.add(this.headlampSpot, this.headlampTarget);
    this.headlampSpot.target = this.headlampTarget;

    // Delicate cold-mist volumetric headlamp light shaft with high-power grazing Fresnel dissolve
    const coneLen = 13.6;
    const coneGeo = new THREE.CylinderGeometry(0.15, 2.75, coneLen, 28, 6, true);
    // Orient cylinder along +Z with narrow origin at z = 0 extending to +coneLen
    coneGeo.rotateX(Math.PI * 0.5);
    coneGeo.translate(0, 0, coneLen * 0.5);

    const coneMat = new THREE.MeshBasicNodeMaterial();
    coneMat.name = 'HeadlampVolumetricConeTSL';
    coneMat.transparent = true;
    coneMat.depthWrite = false;
    coneMat.blending = THREE.AdditiveBlending;
    coneMat.side = THREE.DoubleSide;
    coneMat.fog = false;

    // uv.y = 1 near headlamp origin, 0 at far cone end after rotation
    const along = clamp(float(1.0).sub(uv().y), 0.0, 1.0);
    const startSoft = smoothstep(0.0, 0.16, along);
    const endFade = pow(clamp(float(1.0).sub(along), 0.0001, 1.0), 2.35);
    // High-power perspective Fresnel dissolves cone boundaries into invisible air at every angle
    const viewDir = normalize(positionView.negate());
    const nDotV = abs(dot(normalize(normalView), viewDir));
    const edgeSoft = pow(clamp(nDotV, 0.0001, 1.0), 2.75);
    const nearCamFade = smoothstep(0.85, 2.6, length(cameraPosition.sub(positionWorld)));

    // Drifting cold-air mist currents illuminated inside the locomotive headlight beam
    const beamDrift = this.shaders.uniforms.windDirection.mul(
      this.shaders.uniforms.time.mul(0.85),
    );
    const mistUV1 = vec2(
      positionWorld.x.mul(0.55).sub(beamDrift.x),
      positionWorld.y.mul(0.65).add(positionWorld.z.mul(0.55).sub(beamDrift.y)),
    );
    const mistUV2 = vec2(
      positionWorld.z.mul(1.1).sub(beamDrift.y.mul(1.3)),
      positionWorld.y.mul(1.15).sub(this.shaders.uniforms.time.mul(0.28)),
    );
    const beamWisp = sampleTrigFreeNoise2D(mistUV1)
      .mul(0.6)
      .add(sampleTrigFreeNoise2D(mistUV2).mul(0.4));
    const mistMod = mix(float(0.62), float(1.34), beamWisp);

    const beamAlpha = startSoft
      .mul(endFade)
      .mul(edgeSoft)
      .mul(nearCamFade)
      .mul(mistMod)
      .mul(this.uHeadlampConeOpacity);

    // Warm creamy incandescent brass core transitioning to delicate 2600K golden mist
    const beamTint = mix(color('#fff1d2').rgb, color('#ffc87c').rgb, smoothstep(0.08, 0.78, along));
    coneMat.colorNode = beamTint.mul(float(1.15));
    coneMat.opacityNode = clamp(beamAlpha, 0.0, 0.24);

    this.headlampConeMesh = new THREE.Mesh(coneGeo, coneMat);
    this.headlampConeMesh.name = 'LocomotiveHeadlampBeamCone';
    this.headlampConeMesh.frustumCulled = false;
    this.headlampConeMesh.renderOrder = 2;
    this.scene.add(this.headlampConeMesh);
    this.ownedGeometries.push(coneGeo);
    this.ownedMaterials.push(coneMat);

    // 4. Detach ALL individual PointLights from world.marketGroup & carriage lanterns
    //    and virtualize them (plus moving locomotive firebox!) into a unified hardware pool
    //    mounted strictly to `activeBudget` (4 / 6 / 8) slots with ZERO per-frame shader churn!
    this.world.marketGroup.updateMatrixWorld(true);
    this.world.trainSockets.root.updateMatrixWorld(true);

    const harvestedLights = new Set<THREE.PointLight>();
    const addVirtualLight = (record: VirtualPointLight): number => {
      const idx = this.virtualLights.length;
      this.virtualLights.push(record);
      if (record.followObject) {
        this.movingVirtualLightIndices.push(idx);
      }
      return idx;
    };

    // 4a. Virtualized Moving Locomotive Firebox Light (only claims a hardware slot when nearby!)
    this.fireboxVirtualLightIndex = addVirtualLight({
      position: new THREE.Vector3(0, 1.2, 18),
      baseColor: new THREE.Color(0xff6b24),
      baseIntensity: 9.5,
      distance: 11.5,
      decay: 1.95,
      role: 'firebox',
      phase: 0.9,
      priority: 1.15,
      firePitIndex: -1,
      followObject: null,
    });

    // 5a. Fire pits & chestnut braziers from world.firePitPositions (deep 2150K blazing ember pools)
    this.world.firePitPositions.forEach((pos, idx) => {
      const phase = idx * 1.93 + 0.5;
      this.firePits.push({
        position: pos.clone(),
        phase,
        boost: 0,
      });
      addVirtualLight({
        position: new THREE.Vector3(pos.x, pos.y + 0.48, pos.z),
        baseColor: new THREE.Color(0xff7228),
        baseIntensity: 11.8,
        distance: 14.5,
        decay: 1.9,
        role: 'fire',
        phase,
        priority: 1.32,
        firePitIndex: idx,
        followObject: null,
      });
    });

    const isNearFirePit = (pos: THREE.Vector3): boolean => {
      for (let i = 0; i < this.firePits.length; i++) {
        const fp = this.firePits[i].position;
        const dx = pos.x - fp.x;
        const dz = pos.z - fp.z;
        if (dx * dx + dz * dz < 1.44 && Math.abs(pos.y - fp.y) < 1.5) {
          return true;
        }
      }
      return false;
    };

    // 5b. Hero Christmas Tree Bethlehem Star PointLight (warm golden starlight crown)
    if (this.world.treeStarLight) {
      const light = this.world.treeStarLight;
      harvestedLights.add(light);
      addVirtualLight({
        position: light.getWorldPosition(new THREE.Vector3()),
        baseColor: new THREE.Color(0xffd27e),
        baseIntensity: 26.5,
        distance: light.distance > 0 ? Math.max(light.distance, 38) : 38,
        decay: 1.75,
        role: 'tree-star',
        phase: 0.4,
        priority: 1.58,
        firePitIndex: -1,
        followObject: null,
      });
      light.parent?.remove(light);
    }

    // 5c. Market stall interior warm 2500K tungsten PointLights — repositioned forward & higher
    //     under front eaves with soft physical inverse-square decay (2.0) so faces & aprons
    //     get flattering Rembrandt warmth and NEVER clip into white blowout!
    const stallInteractKinds = new Set([
      'gluhwein',
      'ornaments',
      'toys',
      'bakery',
      'lanterns',
      'station-bell',
    ]);
    const stallFrontInteractables = this.world.interactables.filter((it) =>
      stallInteractKinds.has(it.kind),
    );

    this.world.stallLights.forEach((light, idx) => {
      if (harvestedLights.has(light)) return;
      harvestedLights.add(light);
      const rawPos = light.getWorldPosition(new THREE.Vector3());

      // Shift booth light forward toward front counter/eave and higher above shopkeeper's head
      let bestIt: InteractableTarget | null = null;
      let bestDistSq = 30.25; // 5.5m max radius
      for (const it of stallFrontInteractables) {
        const dx = it.position.x - rawPos.x;
        const dz = it.position.z - rawPos.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIt = it;
        }
      }
      if (bestIt) {
        const fx = bestIt.position.x - rawPos.x;
        const fz = bestIt.position.z - rawPos.z;
        const fLen = Math.hypot(fx, fz);
        if (fLen > 0.15) {
          const shiftForward = Math.min(0.82, fLen * 0.48);
          rawPos.x += (fx / fLen) * shiftForward;
          rawPos.z += (fz / fLen) * shiftForward;
        }
      }
      const gy = this.world.groundSampler(rawPos.x, rawPos.z).height;
      rawPos.y = Math.max(rawPos.y + 0.52, gy + 2.38);

      addVirtualLight({
        position: rawPos,
        baseColor: new THREE.Color(0xffad5c),
        baseIntensity: 7.6,
        distance: 16.5,
        decay: 2.0,
        role: 'stall',
        phase: idx * 1.41 + 0.7,
        priority: 1.18,
        firePitIndex: -1,
        followObject: null,
      });
      light.parent?.remove(light);
    });

    // 5d. Stall 5 brass star lanterns, station canopy light, streetlamps & duplicate fire lights
    let streetIdx = 0;
    let stall5Idx = 0;
    for (const light of this.world.lanternLights) {
      if (harvestedLights.has(light)) continue;
      harvestedLights.add(light);

      const lower = (light.name ?? '').toLowerCase();
      const worldPos = light.getWorldPosition(new THREE.Vector3());
      light.parent?.remove(light);

      if (
        lower.includes('fire') ||
        lower.includes('brazier') ||
        lower.includes('pit') ||
        isNearFirePit(worldPos)
      ) {
        // Already represented cleanly by firePitPositions records
        continue;
      }

      if (lower.includes('stall5') || lower.includes('lanternlight')) {
        // Prioritize the center Stall 5 star lantern higher so flanking bulbs don't crowd the pool
        const isCenter = stall5Idx === 1;
        worldPos.y += 0.22;
        addVirtualLight({
          position: worldPos,
          baseColor: new THREE.Color(0xffc270),
          baseIntensity: 6.4,
          distance: 13.5,
          decay: 2.0,
          role: 'stall5',
          phase: stall5Idx * 1.15,
          priority: isCenter ? 1.16 : 0.92,
          firePitIndex: -1,
          followObject: null,
        });
        stall5Idx++;
        continue;
      }

      if (lower.includes('station')) {
        worldPos.y += 0.18;
        addVirtualLight({
          position: worldPos,
          baseColor: new THREE.Color(0xffc172),
          baseIntensity: 10.5,
          distance: 18.0,
          decay: 2.0,
          role: 'station',
          phase: 2.3,
          priority: 1.14,
          firePitIndex: -1,
          followObject: null,
        });
        continue;
      }

      addVirtualLight({
        position: worldPos,
        baseColor: new THREE.Color(0xffae56),
        baseIntensity: 9.4,
        distance: 16.5,
        decay: 2.0,
        role: 'street',
        phase: streetIdx * 1.73,
        priority: 0.92,
        firePitIndex: -1,
        followObject: null,
      });
      streetIdx++;
    }

    // 5e. Safety sweep: detach any stray PointLights embedded inside world.marketGroup
    const strayMarketLights: THREE.PointLight[] = [];
    this.world.marketGroup.traverse((obj) => {
      if (obj instanceof THREE.PointLight && !harvestedLights.has(obj)) {
        strayMarketLights.push(obj);
      }
    });
    for (const light of strayMarketLights) {
      harvestedLights.add(light);
      const worldPos = light.getWorldPosition(new THREE.Vector3());
      light.parent?.remove(light);
      if (!isNearFirePit(worldPos)) {
        addVirtualLight({
          position: worldPos,
          baseColor: new THREE.Color(0xffae56),
          baseIntensity: 8.5,
          distance: 15.0,
          decay: 2.0,
          role: 'street',
          phase: streetIdx++ * 1.73,
          priority: 0.86,
          firePitIndex: -1,
          followObject: null,
        });
      }
    }

    // 5f. Virtualize moving Winterbahn carriage lantern PointLights so they only occupy
    //     pool slots when the train approaches or the player is riding aboard
    this.world.trainSockets.carriageLanterns.forEach((socket, idx) => {
      const childLights: THREE.PointLight[] = [];
      for (const child of socket.children) {
        if (child instanceof THREE.PointLight) {
          childLights.push(child);
        }
      }
      for (const cl of childLights) {
        cl.parent?.remove(cl);
      }
      addVirtualLight({
        position: socket.getWorldPosition(new THREE.Vector3()),
        baseColor: new THREE.Color(0xffbc66),
        baseIntensity: 6.8,
        distance: 11.5,
        decay: 2.0,
        role: 'carriage',
        phase: idx * 2.1 + 0.9,
        priority: 0.94,
        firePitIndex: -1,
        followObject: socket,
      });
    });

    // Cozy warm virtual lights for Santa's gift sleigh lantern & Victorian Carolers' pole lantern
    const santaGy = this.world.groundSampler(-4.9, 8.0).height;
    addVirtualLight({
      position: new THREE.Vector3(-4.9, santaGy + 2.05, 8.0),
      baseColor: new THREE.Color(0xffb864),
      baseIntensity: 7.4,
      distance: 13.5,
      decay: 2.0,
      role: 'street',
      phase: 1.35,
      priority: 1.1,
      firePitIndex: -1,
      followObject: null,
    });

    const carolerGy = this.world.groundSampler(2.9, 4.4).height;
    addVirtualLight({
      position: new THREE.Vector3(2.9, carolerGy + 2.25, 4.4),
      baseColor: new THREE.Color(0xffc06c),
      baseIntensity: 7.2,
      distance: 13.0,
      decay: 2.0,
      role: 'street',
      phase: 2.85,
      priority: 1.08,
      firePitIndex: -1,
      followObject: null,
    });

    // 6. Allocate hardware pool of MAX_POOLED_POINT_LIGHTS (8) lights; only `activeBudget`
    //    slots (4 / 6 / 8) are mounted onto `this.scene` by applyQualityHardwareSettings()
    for (let i = 0; i < MAX_POOLED_POINT_LIGHTS; i++) {
      const pl = new THREE.PointLight(0xffad5c, 0, 16, 2.0);
      pl.name = `UnifiedPooledPointLight_${i + 1}`;
      pl.castShadow = false;
      this.pooledPointLights.push(pl);
    }

    // Pre-allocate reusable scoring & assignment buffers (zero per-frame allocations!)
    const vplCount = this.virtualLights.length;
    this.vplScores = new Float64Array(vplCount);
    this.vplSelected = new Uint8Array(vplCount);
    this.vplAssignedSlot = new Int32Array(vplCount).fill(-1);
    this.lightPoolSortDirty = true;

    // Apply initial quality preset shadow sizes, update cadence & active pool slot budget
    this.applyQualityHardwareSettings();
  }

  private buildVolumetricLightCones(): void {
    interface ConeInstanceSpec {
      x: number;
      topY: number;
      z: number;
      radius: number;
      height: number;
      colorHex: number;
      baseOpacity: number;
      phase: number;
      auraMode: number; // 0 = downward lamp/stall cone, 1 = hero tree / Bethlehem star aura
    }

    const specs: ConeInstanceSpec[] = [];
    const seenLampXZ: Array<[number, number]> = [];
    const streetVpls = this.virtualLights.filter((v) => v.role === 'street');

    const findNearestStreetY = (x: number, z: number): number | null => {
      let bestDistSq = 1.44; // 1.2m radius
      let bestY: number | null = null;
      for (let i = 0; i < streetVpls.length; i++) {
        const dx = streetVpls[i].position.x - x;
        const dz = streetVpls[i].position.z - z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestY = streetVpls[i].position.y;
        }
      }
      return bestY;
    };

    const registerLampCone = (x: number, z: number, explicitY: number | null): void => {
      for (let i = 0; i < seenLampXZ.length; i++) {
        const dx = seenLampXZ[i][0] - x;
        const dz = seenLampXZ[i][1] - z;
        if (dx * dx + dz * dz < 1.44) return;
      }
      seenLampXZ.push([x, z]);
      const gy = this.world.groundSampler(x, z).height;
      const globeY =
        explicitY !== null
          ? explicitY
          : this.world.source.market === 'glb'
            ? Math.max(gy + 3.38, 3.38)
            : gy + 3.72;
      const topY = globeY - 0.06;
      const height = THREE.MathUtils.clamp(topY - gy + 0.16, 2.8, 3.85);
      const idx = seenLampXZ.length - 1;
      specs.push({
        x,
        topY,
        z,
        radius: 1.62,
        height,
        colorHex: idx % 2 === 0 ? 0xffba5c : 0xffc672,
        baseOpacity: 0.095,
        phase: idx * 1.37 + 0.4,
        auraMode: 0,
      });
    };

    // 1. All streetlamp globes (covers all 12 GLB streetlamps & all 10 procedural streetlamps)
    for (const col of this.world.colliders) {
      if (col.kind === 'cylinder' && col.center && col.id.toLowerCase().includes('streetlamp')) {
        const lx = col.center.x;
        const lz = col.center.z;
        registerLampCone(lx, lz, findNearestStreetY(lx, lz));
      }
    }
    for (const vpl of streetVpls) {
      registerLampCone(vpl.position.x, vpl.position.z, vpl.position.y);
    }

    // 2. All 6 market stall fronts (cozy warm awning glow spilling over snow-dusted counters)
    const stallInteractKinds = new Set([
      'gluhwein',
      'ornaments',
      'toys',
      'bakery',
      'lanterns',
      'station-bell',
    ]);
    const stallInteractables = this.world.interactables.filter((it) =>
      stallInteractKinds.has(it.kind),
    );
    const stallVpls = this.virtualLights.filter((v) => v.role === 'stall');
    stallVpls.forEach((sl, idx) => {
      let nearestIt: InteractableTarget | null = null;
      let bestDistSq = 30.25; // 5.5m max search
      for (const it of stallInteractables) {
        const dx = it.position.x - sl.position.x;
        const dz = it.position.z - sl.position.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          nearestIt = it;
        }
      }
      const fx = nearestIt
        ? THREE.MathUtils.lerp(sl.position.x, nearestIt.position.x, 0.52)
        : sl.position.x;
      const fz = nearestIt
        ? THREE.MathUtils.lerp(sl.position.z, nearestIt.position.z, 0.52)
        : sl.position.z;
      const gy = this.world.groundSampler(fx, fz).height;
      const topY = Math.max(gy + 2.35, sl.position.y + 0.34);
      const height = Math.max(2.2, topY - gy + 0.14);
      const isLanternStall = nearestIt?.kind === 'lanterns';

      specs.push({
        x: fx,
        topY,
        z: fz,
        radius: isLanternStall ? 2.4 : 2.25,
        height,
        colorHex: isLanternStall ? 0xffca72 : 0xffb256,
        baseOpacity: isLanternStall ? 0.082 : 0.064,
        phase: idx * 1.91 + 2.1,
        auraMode: 0,
      });
    });

    // 3. Winterbahn station canopy warm golden boarding glow
    const stationVpl = this.virtualLights.find((v) => v.role === 'station');
    const stX = stationVpl ? stationVpl.position.x : this.world.trackData.stationPosition[0];
    const stZ = stationVpl
      ? stationVpl.position.z
      : this.world.trackData.stationPosition[2] - 2.0;
    const stGy = this.world.groundSampler(stX, stZ).height;
    const stTopY = stationVpl ? Math.max(stGy + 2.75, stationVpl.position.y + 0.28) : stGy + 3.15;
    const stHeight = Math.max(2.6, stTopY - stGy + 0.14);

    specs.push({
      x: stX,
      topY: stTopY,
      z: stZ,
      radius: 2.85,
      height: stHeight,
      colorHex: 0xffc26e,
      baseOpacity: 0.078,
      phase: 4.7,
      auraMode: 0,
    });
    for (const sideOffset of [-2.4, 2.4]) {
      specs.push({
        x: stX + sideOffset,
        topY: stTopY - 0.08,
        z: stZ,
        radius: 2.05,
        height: Math.max(2.4, stHeight - 0.08),
        colorHex: 0xffb860,
        baseOpacity: 0.052,
        phase: 5.5 + sideOffset * 0.7,
        auraMode: 0,
      });
    }

    // 4. Tall delicate golden atmospheric aura rising through the 14m Hero Christmas Tree & Bethlehem Star
    const treePos = this.world.treePosition;
    const treeStarVpl = this.virtualLights.find((v) => v.role === 'tree-star');
    const starY = treeStarVpl
      ? treeStarVpl.position.y
      : Math.max(treePos.y + 14.3, this.treeStarBaseY);

    specs.push({
      x: treePos.x,
      topY: starY + 0.45,
      z: treePos.z,
      radius: 4.85,
      height: Math.max(12.4, starY - treePos.y + 0.25),
      colorHex: 0xffd278,
      baseOpacity: 0.058,
      phase: 0.85,
      auraMode: 1,
    });
    specs.push({
      x: treePos.x,
      topY: starY + 2.15,
      z: treePos.z,
      radius: 2.35,
      height: 4.6,
      colorHex: 0xffe8a6,
      baseOpacity: 0.082,
      phase: 2.65,
      auraMode: 1,
    });

    if (specs.length === 0) return;

    // Shared open-ended frustum cone geometry: local y = 0 at narrow apex, y = -1 at wide base
    const geo = new THREE.CylinderGeometry(0.16, 1.0, 1.0, 20, 4, true);
    geo.translate(0, -0.5, 0);

    const colorArr = new Float32Array(specs.length * 3);
    const paramArr = new Float32Array(specs.length * 3); // x = baseOpacity, y = phase, z = auraMode
    const tmpCol = new THREE.Color();

    for (let i = 0; i < specs.length; i++) {
      const s = specs[i];
      tmpCol.setHex(s.colorHex);
      colorArr[i * 3] = tmpCol.r;
      colorArr[i * 3 + 1] = tmpCol.g;
      colorArr[i * 3 + 2] = tmpCol.b;

      paramArr[i * 3] = s.baseOpacity;
      paramArr[i * 3 + 1] = s.phase;
      paramArr[i * 3 + 2] = s.auraMode;
    }

    geo.setAttribute('aConeColor', new THREE.InstancedBufferAttribute(colorArr, 3));
    geo.setAttribute('aConeParam', new THREE.InstancedBufferAttribute(paramArr, 3));

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'VolumetricLightConesTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.AdditiveBlending;
    mat.side = THREE.FrontSide;
    mat.fog = false;

    const vConeColor = varying(attribute('aConeColor', 'vec3'), 'vConeColor');
    const vConeParam = varying(attribute('aConeParam', 'vec3'), 'vConeParam');

    // High-power perspective Fresnel edge feathering — cones dissolve completely into winter mist!
    const viewDir = normalize(positionView.negate());
    const nDotV = max(dot(normalize(normalView), viewDir), 0.0001);
    const fresnelSoft = pow(nDotV, 2.85);

    // Vertical envelope: uv.y = 1 at narrow apex, 0 at ground/base skirt (strictly low < high for WGSL/GLSL!)
    const vY = uv().y;
    const coneTopSoft = float(1.0).sub(smoothstep(0.76, 1.0, vY));
    const coneBottomFade = pow(max(smoothstep(0.0, 0.88, vY), 0.0001), 1.65);
    const downwardProfile = coneTopSoft.mul(coneBottomFade);

    // Hero tree & Bethlehem star rising golden mist bell profile
    const auraProfile = smoothstep(0.0, 0.36, vY)
      .mul(float(1.0).sub(smoothstep(0.6, 1.0, vY)))
      .mul(float(0.72).add(vY.mul(0.42)));

    const verticalProfile = mix(downwardProfile, auraProfile, vConeParam.z);

    // Multi-scale drifting cold-mist noise modulation in world space (organic atmospheric shafts)
    const t = this.shaders.uniforms.time;
    const driftXZ = this.shaders.uniforms.windDirection.mul(t.mul(0.55));
    const mistUV1 = vec2(
      positionWorld.x.mul(0.45).sub(driftXZ.x).add(vConeParam.y),
      positionWorld.y.mul(0.52).add(positionWorld.z.mul(0.45).sub(driftXZ.y)),
    );
    const mistUV2 = vec2(
      positionWorld.z.mul(0.95).sub(driftXZ.y.mul(1.25)),
      positionWorld.y.mul(0.88).sub(t.mul(0.24)),
    );
    const wispField = sampleTrigFreeNoise2D(mistUV1)
      .mul(0.58)
      .add(sampleTrigFreeNoise2D(mistUV2).mul(0.42));
    const mistMod = mix(float(0.64), float(1.32), wispField);

    // Subtle Nordic Ice & Gold shimmer on the Hero Tree atmospheric aura when Mode 2 is active
    const nordicWeight = smoothstep(1.25, 1.85, this.shaders.uniforms.treeLightMode);
    const auraTint = mix(
      vConeColor,
      mix(vConeColor, color('#9cd6ff').rgb, float(0.45)),
      nordicWeight.mul(vConeParam.z),
    );
    // Slightly creamier warm core near apex transitioning to delicate cold-air mist below
    const finalColor = mix(auraTint, color('#fff2d4').rgb, smoothstep(0.56, 0.96, vY).mul(0.26)).mul(
      float(1.12),
    );

    // Smooth near-camera and far-fog fades
    const camDist = length(cameraPosition.sub(positionWorld));
    const nearFade = smoothstep(1.25, 3.2, camDist);
    const farFade = float(1.0).sub(smoothstep(34.0, 68.0, camDist));

    const finalAlpha = verticalProfile
      .mul(fresnelSoft)
      .mul(mistMod)
      .mul(nearFade)
      .mul(farFade)
      .mul(vConeParam.x)
      .mul(this.uVolumetricMistIntensity);

    mat.colorNode = finalColor;
    mat.opacityNode = clamp(finalAlpha, 0.0, 0.24);

    const conesMesh = new THREE.InstancedMesh(geo, mat, specs.length);
    conesMesh.name = 'VolumetricLightCones';
    conesMesh.castShadow = false;
    conesMesh.receiveShadow = false;
    conesMesh.frustumCulled = false;
    conesMesh.renderOrder = 3;

    const mtx = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const scl = new THREE.Vector3();

    for (let i = 0; i < specs.length; i++) {
      const s = specs[i];
      pos.set(s.x, s.topY, s.z);
      scl.set(s.radius, s.height, s.radius);
      mtx.compose(pos, quat, scl);
      conesMesh.setMatrixAt(i, mtx);
    }
    conesMesh.instanceMatrix.needsUpdate = true;

    this.scene.add(conesMesh);
    this.ownedGeometries.push(geo);
    this.ownedMaterials.push(mat);
  }

  // ---------------------------------------------------------------------------
  // Quality Preset, Adaptive 60 FPS DRS & Hardware Shadow/Light Configuration
  // ---------------------------------------------------------------------------

  private computeEffectivePixelRatio(): number {
    const cfg = QUALITY_PRESETS[this.qualityPreset];
    const baseDpr = Math.min(window.devicePixelRatio || 1, cfg.maxDpr);
    const scale = this.cinemaCaptureMode
      ? 1.0
      : cfg.drsEnabled
        ? this.drsScale
        : 1.0;
    return Math.max(0.5, Math.round(baseDpr * scale * 100) / 100);
  }

  private applyRendererScale(forceResize = false): void {
    this.applyEffectivePixelRatio(forceResize);
  }

  private applyEffectivePixelRatio(forceResize = false): void {
    if (!this.renderer) return;
    const width = Math.max(window.innerWidth, 1);
    const height = Math.max(window.innerHeight, 1);
    const nextDpr = this.computeEffectivePixelRatio();
    if (!forceResize && Math.abs(nextDpr - this.appliedPixelRatio) < 0.005) {
      return;
    }
    this.appliedPixelRatio = nextDpr;
    this.renderer.setPixelRatio(nextDpr);
    this.renderer.setSize(width, height, false);
    this.uScreenInvSize.value.set(
      1 / Math.max(1, Math.round(width * nextDpr)),
      1 / Math.max(1, Math.round(height * nextDpr)),
    );
  }

  private applyQualityHardwareSettings(): void {
    const cfg = QUALITY_PRESETS[this.qualityPreset];

    // Configure moonlight shadow resolution & frame update cadence
    if (this.moonLight) {
      if (
        this.moonLight.shadow.mapSize.width !== cfg.moonShadowSize ||
        this.moonLight.shadow.mapSize.height !== cfg.moonShadowSize
      ) {
        this.moonLight.shadow.mapSize.set(cfg.moonShadowSize, cfg.moonShadowSize);
      }
      this.moonLight.shadow.autoUpdate =
        this.cinemaCaptureMode || cfg.moonShadowUpdateInterval <= 1;
      this.moonLight.shadow.needsUpdate = true;
      this.moonShadowFrameCounter = 0;
    }

    // Configure locomotive headlamp spotlight shadow & staggered update cadence
    if (this.headlampSpot) {
      this.headlampSpot.castShadow = cfg.headlampCastShadow;
      if (
        this.headlampSpot.shadow.mapSize.width !== cfg.headlampShadowSize ||
        this.headlampSpot.shadow.mapSize.height !== cfg.headlampShadowSize
      ) {
        this.headlampSpot.shadow.mapSize.set(
          cfg.headlampShadowSize,
          cfg.headlampShadowSize,
        );
      }
      this.headlampSpot.shadow.autoUpdate =
        this.cinemaCaptureMode || cfg.headlampShadowUpdateInterval <= 1;
      this.headlampSpot.shadow.needsUpdate = true;
      this.headlampShadowFrameCounter = 0;
      this.headlampShadowStaticClean = false;
    }

    // Configure GPU snowfall instance budget per QualityPreset
    if (this.particles && typeof this.particles.setQualityScale === 'function') {
      this.particles.setQualityScale(cfg.particleQualityScale);
    }

    // Mount ONLY `activeBudget` hardware PointLights onto `this.scene` (4 / 6 / 8)
    // once per preset change so PBR fragment loops & scene traversal stay strictly lean!
    const activeBudget = Math.min(cfg.pointLightBudget, this.pooledPointLights.length);
    for (let i = 0; i < this.pooledPointLights.length; i++) {
      const pl = this.pooledPointLights[i];
      const active = i < activeBudget;
      pl.visible = active;
      if (active) {
        if (pl.parent !== this.scene) {
          this.scene.add(pl);
        }
      } else {
        if (pl.parent === this.scene) {
          this.scene.remove(pl);
        }
        pl.intensity = 0;
        const prevOwner = this.poolSlotOwners[i];
        if (prevOwner >= 0 && prevOwner < this.vplAssignedSlot.length) {
          this.vplAssignedSlot[prevOwner] = -1;
        }
        this.poolSlotOwners[i] = -1;
        this.poolSlotFade[i] = 0;
      }
    }
    this.lightPoolSortDirty = true;
  }

  private cycleQualityPreset(): void {
    this.ensureAudioUnlocked();
    const idx = QUALITY_CYCLE.indexOf(this.qualityPreset);
    const next = QUALITY_CYCLE[(idx + 1) % QUALITY_CYCLE.length];
    this.setQualityPreset(next, true);
  }

  private setQualityPreset(preset: QualityPreset, notify = false): void {
    if (this.qualityPreset === preset) return;
    this.qualityPreset = preset;

    // Reset adaptive DRS state with a brief warmup grace period
    this.drsScale = 1.0;
    this.drsSampleTime = 0;
    this.drsSampleFrames = 0;
    this.drsCooldownRemaining = 1.6;

    this.hudState.quality = preset;
    this.hudState.renderScale = this.drsScale;
    this.hudDirty = true;

    this.applyEffectivePixelRatio(true);
    this.applyQualityHardwareSettings();
    this.buildPostProcessingPipeline(
      this.pipelineFallbackTier === 'direct' ? 'direct' : 'standard',
    );

    if (notify) {
      const cfg = QUALITY_PRESETS[preset];
      this.soundscape.playSwitchClick();
      this.hud.showToast(`Quality: ${cfg.label} — ${cfg.toastDetail}`, 3400);
    }
  }

  private updateAdaptiveDRS(rawDt: number, dt: number): void {
    if (this.cinemaCaptureMode) return;
    const cfg = QUALITY_PRESETS[this.qualityPreset];
    if (!cfg.drsEnabled) return;
    if (typeof document !== 'undefined' && document.hidden) return;
    if (rawDt <= 0 || rawDt >= 0.5) return;

    if (this.drsCooldownRemaining > 0) {
      this.drsCooldownRemaining = Math.max(0, this.drsCooldownRemaining - dt);
      return;
    }

    this.drsSampleTime += rawDt;
    this.drsSampleFrames += 1;

    if (this.drsSampleTime < DRS_SAMPLE_INTERVAL_S) return;

    const avgFps = this.drsSampleFrames / this.drsSampleTime;
    this.drsSampleTime = 0;
    this.drsSampleFrames = 0;

    let nextScale = this.drsScale;
    if (avgFps < DRS_FPS_LOW && this.drsScale > cfg.drsMinScale) {
      nextScale = Math.max(
        cfg.drsMinScale,
        Math.round(this.drsScale * DRS_STEP_DOWN_FACTOR * 1000) / 1000,
      );
    } else if (avgFps > DRS_FPS_HIGH && this.drsScale < cfg.drsMaxScale) {
      nextScale = Math.min(
        cfg.drsMaxScale,
        Math.round(this.drsScale * DRS_STEP_UP_FACTOR * 1000) / 1000,
      );
      if (cfg.drsMaxScale - nextScale < 0.015) {
        nextScale = cfg.drsMaxScale;
      }
    }

    if (Math.abs(nextScale - this.drsScale) >= 0.005) {
      this.drsScale = nextScale;
      this.drsCooldownRemaining = DRS_CHANGE_COOLDOWN_S;
      this.hudState.renderScale = this.drsScale;
      this.applyEffectivePixelRatio(false);
    }
  }

  // ---------------------------------------------------------------------------
  // Node-Based Post-Processing Pipeline (Split Photo DoF + Quality Presets)
  // ---------------------------------------------------------------------------

  private wantsDofPass(): boolean {
    if (!this.dofSupported) return false;
    if (this.cinemaDofEnabled && this.cinemaDofAperture < 11) {
      return true;
    }
    const photo = this.hudState.photoMode;
    return photo.enabled && photo.aperture < 11;
  }

  private buildPostProcessingPipeline(
    tier: PipelineFallbackTier = 'standard',
  ): void {
    this.disposeRenderPipeline();
    this.pipelineFallbackTier = tier;

    if (tier === 'direct') {
      this.pipelineWithDof = false;
      this.renderPipeline = null;
      return;
    }

    const cfg = QUALITY_PRESETS[this.qualityPreset];
    const includeDof = tier === 'standard' && this.wantsDofPass();
    const includeMrtGtao = tier === 'standard' && cfg.useMrtGtao;
    const sceneSamples = this.cinemaCaptureMode ? 4 : cfg.sceneSamples;
    this.pipelineWithDof = includeDof;

    try {
      const pipeline = new THREE.RenderPipeline(this.renderer);
      const scenePass = pass(this.scene, this.camera, {
        samples: sceneSamples,
      });
      this.pipelineDisposables.push(scenePass);

      let hdrInput: THREE.Node<'vec4'>;
      let bloomInput: THREE.Node<'vec4'>;

      if (includeMrtGtao) {
        // Ultra preset: MRT (output + normalView) + lightweight half-res GTAO (scale 0.4, 6 samples)
        scenePass.setMRT(
          mrt({
            output,
            normal: normalView,
          }),
        );

        const sceneColor = scenePass.getTextureNode('output');
        const sceneNormal = scenePass.getTextureNode('normal');
        const sceneDepth = scenePass.getTextureNode('depth');

        const aoPass = ao(sceneDepth, sceneNormal, this.camera);
        aoPass.resolutionScale = cfg.gtaoScale;
        aoPass.radius.value = 0.44;
        aoPass.thickness.value = 0.85;
        aoPass.scale.value = 0.92;
        aoPass.samples.value = cfg.gtaoSamples;
        this.pipelineDisposables.push(aoPass);

        const aoValue = aoPass.getTextureNode().sample(screenUV).r;
        const aoFactor = mix(float(1.0), clamp(aoValue, 0.36, 1.0), float(0.4));
        hdrInput = vec4(sceneColor.rgb.mul(aoFactor), sceneColor.a);
        bloomInput = sceneColor;
      } else {
        // Balanced & Performance presets: single-pass 1x RGBA16F color (NO MRT, NO GTAO!)
        const sceneTex = scenePass.getTextureNode('output');
        bloomInput = sceneTex;
        if (sceneSamples === 1) {
          // Ultra-lean zero-RT 3-tap diagonal luma-guided edge anti-aliasing (40% fewer RGBA16F reads!)
          // Fed only to final composite (NOT bloom prefilter) so bloom stays 1-tap per pixel!
          const d = this.uScreenInvSize.mul(0.75);
          const cM = sceneTex.sample(screenUV);
          const cA = sceneTex.sample(screenUV.add(d)).rgb;
          const cB = sceneTex.sample(screenUV.sub(d)).rgb;
          const lumaW = vec3(0.2126, 0.7152, 0.0722);
          const lM = dot(cM.rgb, lumaW);
          const lAvg = dot(cA.add(cB), lumaW).mul(0.5);
          const edgeContrast = abs(lM.sub(lAvg)).div(max(lM.add(lAvg).mul(0.5), float(0.12)));
          const aaBlend = smoothstep(0.11, 0.4, edgeContrast).mul(0.42);
          const neighborAvg = cA.add(cB).mul(0.5);
          hdrInput = vec4(mix(cM.rgb, neighborAvg, aaBlend), cM.a);
        } else {
          hdrInput = sceneTex;
        }
      }

      // Lean Dual-Kawase soft-knee warm tungsten halation Bloom (5 RTs / 5 passes on balanced & perf!)
      let bloomOutput: THREE.Node<'vec4'>;
      if (tier === 'standard') {
        const kawaseBloom = new DualKawaseWarmBloomNode(
          bloomInput,
          this.uBloomStrength,
          cfg.bloomRadius,
          cfg.bloomThreshold,
          0.28,
          cfg.bloomResolutionScale,
          cfg.bloomMipCount,
        );
        this.pipelineDisposables.push(kawaseBloom);
        bloomOutput = kawaseBloom;
      } else {
        const fallbackBloom = bloom(
          bloomInput,
          this.uBloomStrength,
          cfg.bloomRadius,
          cfg.bloomThreshold,
        );
        fallbackBloom.setResolutionScale(cfg.bloomResolutionScale);
        fallbackBloom.smoothWidth.value = 0.24;
        fallbackBloom.bloomTintColors[0]?.set(1.0, 0.96, 0.89);
        fallbackBloom.bloomTintColors[1]?.set(1.0, 0.9, 0.74);
        fallbackBloom.bloomTintColors[2]?.set(1.0, 0.82, 0.56);
        fallbackBloom.bloomTintColors[3]?.set(0.98, 0.72, 0.44);
        fallbackBloom.bloomTintColors[4]?.set(0.96, 0.64, 0.36);
        this.pipelineDisposables.push(fallbackBloom);
        bloomOutput = fallbackBloom;
      }

      let postHDR: THREE.Node<'vec4'> = hdrInput.add(bloomOutput);

      // Construct & bind DepthOfFieldNode ONLY when Photo Mode or Cinema DoF is active with aperture < 11!
      if (includeDof) {
        const sceneViewZ = scenePass.getViewZNode();
        const dofPass = dof(
          postHDR,
          sceneViewZ,
          this.uDofFocusDistance,
          this.uDofFocalLength,
          this.uDofBokehScale,
        );
        this.pipelineDisposables.push(dofPass);
        postHDR = mix(
          postHDR,
          dofPass as unknown as THREE.Node<'vec4'>,
          this.uDofBlend,
        );
      }

      pipeline.outputNode = this.applyFilmFinishingNode(
        postHDR,
        cfg.enableFilmGrain,
      );
      this.renderPipeline = pipeline;
    } catch (err) {
      console.warn(
        `[Wintermarkt] Post-processing tier "${tier}" (${this.qualityPreset}, dof=${includeDof}) unavailable, falling back:`,
        err,
      );
      if (tier === 'standard') {
        if (includeDof) {
          this.dofSupported = false;
        }
        this.buildPostProcessingPipeline('lean');
      } else {
        this.buildPostProcessingPipeline('direct');
      }
    }
  }

  private applyFilmFinishingNode(
    inputNode: THREE.Node<'vec4'>,
    enableGrain: boolean,
  ): THREE.Node<'vec4'> {
    // Kodak Vision3 500T single-pass linear HDR night color grading calibrated for AgX (~0.04ms ALU)
    const rawRGB = max(inputNode.rgb, vec3(0.0));
    const lum = dot(rawRGB, vec3(0.2126, 0.7152, 0.0722));

    // 1. Subtle natural twilight split-toning: crisp velvet indigo shadows vs authentic warm 2650K mid-highs
    const shadowZone = float(1.0).sub(smoothstep(0.015, 0.28, lum));
    const midHighZone = smoothstep(0.22, 0.96, lum).mul(
      float(1.0).sub(smoothstep(1.4, 3.0, lum).mul(0.65)),
    );
    const splitShadow = mix(
      vec3(1.0, 1.0, 1.0),
      vec3(0.88, 0.95, 1.11),
      shadowZone.mul(0.56),
    );
    const splitTint = mix(
      splitShadow,
      vec3(1.045, 1.005, 0.935),
      midHighZone.mul(0.52),
    );
    const splitRGB = rawRGB.mul(splitTint);

    // 2. Refined filmic midtone contrast (crisp dark silhouettes, zero crushed muddy blacks)
    const midBand = smoothstep(0.012, 0.14, lum).mul(
      float(1.0).sub(smoothstep(0.7, 1.85, lum)),
    );
    const contrastSpan = float(0.14).add(this.uPhotoModeAmount.mul(0.05));
    const contrastScale = mix(
      float(1.0),
      clamp(float(0.92).add(smoothstep(0.035, 0.48, lum).mul(contrastSpan)), 0.9, 1.1),
      midBand,
    );
    const microSat = mix(
      vec3(lum),
      splitRGB,
      float(1.0).add(midBand.mul(float(0.045).add(this.uPhotoModeAmount.mul(0.025)))),
    );
    const contrastedRGB = microSat.mul(contrastScale);

    // 3. Natural creamy highlight roll-off (prevents orange-red neon clipping before AgX!)
    const hotFactor = smoothstep(1.05, 2.85, lum);
    const ivoryCore = vec3(1.0, 0.96, 0.89).mul(lum);
    const shoulderScale = float(1.0).div(
      float(1.0).add(max(lum.sub(1.35), float(0.0)).mul(0.16)),
    );
    const shoulderRGB = mix(contrastedRGB, ivoryCore, hotFactor.mul(0.32)).mul(
      mix(float(1.0), shoulderScale, hotFactor),
    );

    // 4. Deep velvet Prussian-midnight shadow floor (clean crisp blacks, zero muddy grey wash)
    const deepShadowMask = float(1.0).sub(smoothstep(0.0, 0.14, lum));
    const toeLift = vec3(0.0005, 0.0012, 0.0032).mul(deepShadowMask);
    const gradedRGB = shoulderRGB.add(toeLift);

    // 5. Refined photographic optical vignette (slightly deeper in Photo Mode)
    const centered = screenUV.sub(0.5).mul(vec2(1.18, 1.0));
    const r2 = dot(centered, centered);
    const vigMask = smoothstep(0.16, 0.9, r2);
    const vignette = float(1.0).sub(vigMask.mul(this.uVignetteStrength));
    const vigCoolCorner = mix(
      vec3(1.0, 1.0, 1.0),
      vec3(0.94, 0.97, 1.03),
      vigMask.mul(this.uVignetteStrength),
    );
    const vignettedRGB = gradedRGB.mul(vignette).mul(vigCoolCorner);

    if (!enableGrain) {
      return vec4(max(vignettedRGB, vec3(0.0)), inputNode.a);
    }

    // 6. Lightweight trig-free fine luma-weighted silver-halide film grain
    const grainSeed = vec3(
      screenUV.x.mul(1280.0),
      screenUV.y.mul(720.0),
      fract(this.uGrainTime.mul(17.37)).mul(97.0),
    );
    const p3 = fract(grainSeed.mul(vec3(0.1031, 0.103, 0.0973)));
    const pDot = dot(p3, vec3(p3.y, p3.x, p3.z).add(33.33));
    const grainNoise = fract(p3.x.add(pDot).mul(p3.y.add(p3.z))).sub(0.5);

    const grainEnv = smoothstep(0.003, 0.045, lum).mul(
      mix(float(1.0), float(0.24), smoothstep(0.12, 0.95, lum)),
    );
    const grainOffset = grainNoise.mul(0.011).mul(grainEnv);

    const finishedRGB = max(vignettedRGB.add(grainOffset), vec3(0.0));
    return vec4(finishedRGB, inputNode.a);
  }

  private disposeRenderPipeline(): void {
    for (let i = 0; i < this.pipelineDisposables.length; i++) {
      try {
        this.pipelineDisposables[i].dispose();
      } catch {
        // Ignore teardown warnings on pass swap
      }
    }
    this.pipelineDisposables.length = 0;

    if (this.renderPipeline) {
      try {
        this.renderPipeline.dispose();
      } catch {
        // Ignore teardown warnings on fallback swap
      }
      this.renderPipeline = null;
    }
  }

  private renderFrame(): void {
    const cfg = QUALITY_PRESETS[this.qualityPreset];
    if (this.cinemaCaptureMode) {
      // Force shadow updates every frame in cinema mode for deterministic 60 FPS renders
      if (this.moonLight) {
        this.moonLight.shadow.needsUpdate = true;
      }
      if (this.headlampSpot && this.headlampSpot.castShadow) {
        this.headlampSpot.shadow.needsUpdate = true;
      }
    } else {
      // Stagger directional moonlight & locomotive headlamp shadow passes across frames
      // so both shadow maps never spike the same frame's p95 latency!
      // Stretch moon shadow cadence 3x while the locomotive is stationary at Platform 1.
      let moonUpdatedThisFrame = false;
      const trainStopped = this.train && this.train.getState() === 'stopped';
      const baseMoonInterval = cfg.moonShadowUpdateInterval;
      const effectiveMoonInterval =
        baseMoonInterval > 1 && trainStopped
          ? baseMoonInterval * 3
          : baseMoonInterval;
      if (baseMoonInterval > 1 && this.moonLight) {
        this.moonShadowFrameCounter += 1;
        if (this.moonShadowFrameCounter >= effectiveMoonInterval) {
          this.moonLight.shadow.needsUpdate = true;
          this.moonShadowFrameCounter = 0;
          moonUpdatedThisFrame = true;
        }
      }

      const lampInterval = cfg.headlampShadowUpdateInterval;
      if (lampInterval > 1 && this.headlampSpot && this.headlampSpot.castShadow) {
        if (trainStopped) {
          // Skip redundant shadow renders while locomotive is stationary at Platform 1
          if (!this.headlampShadowStaticClean && !moonUpdatedThisFrame) {
            this.headlampSpot.shadow.needsUpdate = true;
            this.headlampShadowStaticClean = true;
          }
        } else {
          this.headlampShadowStaticClean = false;
          this.headlampShadowFrameCounter += 1;
          if (
            !moonUpdatedThisFrame &&
            this.headlampShadowFrameCounter >= lampInterval
          ) {
            this.headlampSpot.shadow.needsUpdate = true;
            this.headlampShadowFrameCounter = 0;
          }
        }
      }
    }

    if (!this.renderPipeline) {
      this.renderer.render(this.scene, this.camera);
      return;
    }

    try {
      this.renderPipeline.render();
    } catch (err) {
      console.warn(
        `[Wintermarkt] RenderPipeline "${this.pipelineFallbackTier}" (${this.qualityPreset}) error, degrading gracefully:`,
        err,
      );
      if (this.pipelineFallbackTier === 'standard') {
        if (this.pipelineWithDof) {
          this.dofSupported = false;
        }
        this.buildPostProcessingPipeline('lean');
      } else {
        this.buildPostProcessingPipeline('direct');
      }

      if (this.renderPipeline) {
        this.renderPipeline.render();
      } else {
        this.renderer.render(this.scene, this.camera);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Deterministic 60 FPS Cinema Capture API
  // ---------------------------------------------------------------------------

  public setCinemaCaptureMode(enabled: boolean): void {
    if (this.disposed) return;

    if (enabled) {
      if (this.rafId !== null && this.rafId !== 0) {
        window.cancelAnimationFrame(this.rafId);
      }
      this.rafId = 0;

      if (!this.cinemaCaptureMode) {
        this.savedDrsScale = this.drsScale;
      }

      this.cinemaCaptureMode = true;
      if (this.liveTourActive) {
        this.liveTourActive = false;
        this.liveTourLastAct = -1;
        this.hudState.tourActive = false;
        this.hudDirty = true;
      }
      this.drsScale = 1.0;
      this.hudState.renderScale = 1.0;
      this.applyRendererScale(true);
      this.controller.setCinemaMode(true);
      this.handheldProps?.setCinemaHidden(true);

      if (this.moonLight) {
        this.moonLight.shadow.autoUpdate = true;
        this.moonLight.shadow.needsUpdate = true;
      }
      if (this.headlampSpot) {
        this.headlampSpot.castShadow = true;
        this.headlampSpot.shadow.autoUpdate = true;
        this.headlampSpot.shadow.needsUpdate = true;
      }
      if (
        QUALITY_PRESETS[this.qualityPreset].sceneSamples !== 4 &&
        this.pipelineFallbackTier !== 'direct'
      ) {
        this.buildPostProcessingPipeline('standard');
      }
      return;
    }

    if (!this.cinemaCaptureMode) return;

    if (this.cinemaDofEnabled) {
      this.setCinemaDof(false);
    }

    this.cinemaCaptureMode = false;
    this.drsScale = this.savedDrsScale;
    this.hudState.renderScale = this.drsScale;
    this.applyRendererScale(true);
    this.controller.setCinemaMode(false);
    this.handheldProps?.setCinemaHidden(this.liveTourActive);

    const cfg = QUALITY_PRESETS[this.qualityPreset];
    if (this.moonLight) {
      this.moonLight.shadow.autoUpdate = cfg.moonShadowUpdateInterval <= 1;
      this.moonLight.shadow.needsUpdate = true;
    }
    if (this.headlampSpot) {
      this.headlampSpot.castShadow = cfg.headlampCastShadow;
      this.headlampSpot.shadow.autoUpdate = cfg.headlampShadowUpdateInterval <= 1;
      this.headlampSpot.shadow.needsUpdate = true;
      this.headlampShadowStaticClean = false;
    }
    if (cfg.sceneSamples !== 4 && this.pipelineFallbackTier !== 'direct') {
      this.buildPostProcessingPipeline('standard');
    }

    this.lastTimeMs = performance.now();
    if (this.rafId === null || this.rafId === 0) {
      this.rafId = window.requestAnimationFrame(this.animate);
    }
  }

  public async stepCinemaFrame(dt = 1 / 60): Promise<void> {
    if (this.disposed) return;
    await new Promise<void>((resolve, reject) => {
      window.requestAnimationFrame(() => {
        if (this.disposed) {
          resolve();
          return;
        }
        try {
          this.tickSimulation(dt);
          this.renderFrame();
          resolve();
        } catch (err) {
          reject(err);
        }
      });
    });
    await this.waitForGpuQueue();
  }

  public async captureCinemaFrameJpeg(quality = 0.94): Promise<Blob> {
    if (this.disposed) {
      throw new Error('[Wintermarkt] Cannot capture cinema frame after dispose().');
    }
    return new Promise<Blob>((resolve, reject) => {
      window.requestAnimationFrame(() => {
        if (this.disposed) {
          reject(new Error('[Wintermarkt] App disposed during cinema frame capture.'));
          return;
        }
        try {
          // Re-render current deterministic state and immediately invoke canvas.toBlob()
          // in the SAME rAF turn before WebGPU's swapchain texture is presented/cleared.
          this.renderFrame();
          this.encodeCanvasToJpeg(quality).then(resolve, reject);
        } catch (err) {
          reject(err);
        }
      });
    });
  }

  public async stepAndCaptureCinemaFrame(
    dt = 1 / 60,
    quality = 0.94,
  ): Promise<Blob> {
    if (this.disposed) {
      throw new Error('[Wintermarkt] Cannot capture cinema frame after dispose().');
    }
    return new Promise<Blob>((resolve, reject) => {
      window.requestAnimationFrame(() => {
        if (this.disposed) {
          reject(new Error('[Wintermarkt] App disposed during cinema frame capture.'));
          return;
        }
        try {
          this.tickSimulation(dt);
          this.renderFrame();
          // Capture synchronously before returning from this rAF callback so the
          // WebGPU swapchain texture is guaranteed populated and non-blank.
          this.encodeCanvasToJpeg(quality).then(resolve, reject);
        } catch (err) {
          reject(err);
        }
      });
    });
  }

  public setCinemaHudVisible(visible: boolean): void {
    if (visible) {
      this.hudRoot.style.visibility = '';
      this.hudRoot.style.opacity = '';
      this.hudRoot.style.pointerEvents = '';
    } else {
      this.hudRoot.style.visibility = 'hidden';
      this.hudRoot.style.opacity = '0';
      this.hudRoot.style.pointerEvents = 'none';
    }
  }

  public setCinemaCamera(
    pos: [number, number, number],
    lookAt: [number, number, number],
    fovDeg?: number,
  ): void {
    if (this.disposed) return;

    const dx = pos[0] - this.camera.position.x;
    const dy = pos[1] - this.camera.position.y;
    const dz = pos[2] - this.camera.position.z;
    if (dx * dx + dy * dy + dz * dz > 25.0) {
      // Camera cut (> 5m jump): snap pooled plaza lights immediately on next simulation step
      this.cinemaCameraCutPending = true;
      this.lightPoolSortDirty = true;
    }

    this.controller.setCinemaCameraPose(pos, lookAt, fovDeg);

    if (this.cinemaDofEnabled && this.cinemaDofAperture < 11) {
      const focusDist = this.controller.getFocusDistance();
      this.targetFocusDistance = focusDist;
      this.curFocusDistance = focusDist;
      this.uDofFocusDistance.value = focusDist;
    }
  }

  public setCinemaDof(
    enabled: boolean,
    aperture?: number,
    focusDistance?: number,
  ): void {
    if (this.disposed) return;

    this.cinemaDofEnabled = enabled;
    this.controller.enableDof(enabled);

    if (aperture !== undefined && Number.isFinite(aperture)) {
      const clampedAperture = THREE.MathUtils.clamp(aperture, 1.0, 22.0);
      this.cinemaDofAperture = clampedAperture;
      const params = computeDofParamsForAperture(clampedAperture);
      this.cinemaDofFocalLength = params.focalLength;
      this.cinemaDofBokehScale = params.bokehScale;
      this.controller.setAperture(params.snappedStop);
    }

    if (focusDistance !== undefined && Number.isFinite(focusDistance)) {
      const clampedDist = Math.max(0.5, focusDistance);
      this.controller.setFocusDistance(clampedDist);
      this.targetFocusDistance = clampedDist;
      this.curFocusDistance = clampedDist;
      this.uDofFocusDistance.value = clampedDist;
    } else if (enabled) {
      const dist = this.controller.getFocusDistance();
      this.targetFocusDistance = dist;
      this.curFocusDistance = dist;
      this.uDofFocusDistance.value = dist;
    }

    const needDof = this.wantsDofPass();
    if (needDof && this.cinemaDofEnabled) {
      this.curDofFocalLength = this.cinemaDofFocalLength;
      this.curDofBokehScale = this.cinemaDofBokehScale;
      this.curDofBlend = 1.0;
      this.uDofFocalLength.value = this.curDofFocalLength;
      this.uDofBokehScale.value = this.curDofBokehScale;
      this.uDofBlend.value = 1.0;
    } else if (!needDof) {
      this.curDofBlend = 0.0;
      this.curDofBokehScale = 0.0;
      this.uDofBlend.value = 0.0;
      this.uDofBokehScale.value = 0.0;
    }

    if (needDof !== this.pipelineWithDof && this.pipelineFallbackTier !== 'direct') {
      this.buildPostProcessingPipeline('standard');
    }
  }

  public setCinemaMood(mood: 'twilight' | 'night' | 'blizzard'): void {
    if (this.disposed) return;

    const mappedMood: TimeMood =
      mood === 'twilight'
        ? 'blue-hour'
        : mood === 'night'
          ? 'deep-night'
          : 'blizzard';

    this.mood = mappedMood;
    this.alpinePanorama?.setMood(mappedMood);
    this.hudState.mood = mappedMood;
    this.hudDirty = true;

    if (mappedMood === 'blizzard' && this.weather !== 'blizzard') {
      this.weather = 'blizzard';
      this.hudState.weather = this.weather;
      this.soundscape?.setWeather(this.weather);
    } else if (mappedMood !== 'blizzard' && this.weather === 'blizzard') {
      this.weather = 'snowfall';
      this.hudState.weather = this.weather;
      this.soundscape?.setWeather(this.weather);
    }
  }

  public cycleCinemaTreePattern(): void {
    if (this.disposed) return;

    this.treeModeIndex = (this.treeModeIndex + 1) % TREE_MODES.length;
    const nextTreeMode = TREE_MODES[this.treeModeIndex];
    this.hudState.treeMode = nextTreeMode.id;
    this.hudDirty = true;
  }

  public getLivingMarket(): LivingMarketSystem {
    return this.livingMarket;
  }

  public getFauna(): WinterFaunaSystem {
    return this.fauna;
  }

  public getWonderFx(): WinterWonderEffects {
    return this.wonderFx;
  }

  public getHandheldProps(): HandheldPropsAndSnowballs {
    return this.handheldProps;
  }

  public getTrain(): SteamTrainController {
    return this.train;
  }

  public getController(): FirstPersonController {
    return this.controller;
  }

  public toggleLiveTour(): void {
    if (this.disposed || this.cinemaCaptureMode) return;
    if (this.liveTourActive) {
      this.stopLiveTour(true);
    } else {
      this.startLiveTour();
    }
  }

  public launchFireworks(): void {
    if (this.disposed) return;
    this.ensureAudioUnlocked();
    this.soundscape.playFireworkLaunch(this.world.treePosition);
    this.wonderFx.launchFireworkSalvo();
    this.hud.showToast(
      'Christmas Eve Fireworks illuminate the alpine night sky!',
      3800,
    );
  }

  public tossSnowball(): boolean {
    if (this.disposed) return false;
    this.ensureAudioUnlocked();
    const thrown = this.handheldProps.throwSnowball(this.camera);
    if (thrown) {
      this.soundscape.playSnowballThrow();
    }
    return thrown;
  }

  public sipGluhwein(): boolean {
    if (this.disposed) return false;
    this.ensureAudioUnlocked();
    const sipped = this.handheldProps.triggerSip();
    if (sipped) {
      this.soundscape.playGluhweinSip();
      this.hud.showToast(
        'A cozy sip of steaming spiced Glühwein warms the winter chill',
        2600,
      );
    }
    return sipped;
  }

  public capturePostcardDataUrl(): string {
    if (this.disposed) return '';

    // Ensure a freshly rendered WebGPU/WebGL2 frame is ready before blitting
    this.renderFrame();

    const cssW = Math.max(1, this.canvas.clientWidth || this.canvas.width || 1280);
    const cssH = Math.max(1, this.canvas.clientHeight || this.canvas.height || 720);
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const width = Math.max(
      this.canvas.width || 0,
      Math.round(cssW * dpr),
    );
    const height = Math.max(
      this.canvas.height || 0,
      Math.round(cssH * dpr),
    );

    const offscreen = document.createElement('canvas');
    offscreen.width = width;
    offscreen.height = height;
    const ctx = offscreen.getContext('2d');
    if (!ctx) {
      return this.canvas.toDataURL('image/png');
    }

    // 1. Copy current 3D frame onto temporary 2D postcard canvas at crisp full viewport resolution
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.canvas, 0, 0, width, height);

    const minDim = Math.min(width, height);
    const outerMargin = Math.max(14, Math.round(minDim * 0.026));
    const innerGap = Math.max(5, Math.round(minDim * 0.0085));
    const innerMargin = outerMargin + innerGap;

    // 2. Soft lower vignette gradient for luminous caption legibility
    const vigHeight = Math.round(height * 0.22);
    const lowerGrad = ctx.createLinearGradient(0, height - vigHeight, 0, height);
    lowerGrad.addColorStop(0, 'rgba(8, 12, 22, 0)');
    lowerGrad.addColorStop(0.55, 'rgba(8, 12, 22, 0.28)');
    lowerGrad.addColorStop(1, 'rgba(7, 10, 18, 0.56)');
    ctx.fillStyle = lowerGrad;
    ctx.fillRect(0, height - vigHeight, width, vigHeight);

    // 3. Refined 1898 vintage postcard double hairline antique-gold border
    ctx.save();
    ctx.strokeStyle = 'rgba(240, 198, 120, 0.76)';
    ctx.lineWidth = Math.max(1.25, minDim * 0.0018);
    ctx.strokeRect(
      outerMargin + 0.5,
      outerMargin + 0.5,
      width - outerMargin * 2 - 1,
      height - outerMargin * 2 - 1,
    );

    ctx.strokeStyle = 'rgba(240, 198, 120, 0.42)';
    ctx.lineWidth = Math.max(0.85, minDim * 0.001);
    ctx.strokeRect(
      innerMargin + 0.5,
      innerMargin + 0.5,
      width - innerMargin * 2 - 1,
      height - innerMargin * 2 - 1,
    );

    // Delicate 1898 gold corner ticks
    const cornerLen = Math.max(10, Math.round(minDim * 0.018));
    ctx.strokeStyle = 'rgba(246, 214, 148, 0.68)';
    ctx.lineWidth = Math.max(1.2, minDim * 0.0015);
    const corners: ReadonlyArray<readonly [number, number, number, number]> = [
      [outerMargin, outerMargin, 1, 1],
      [width - outerMargin, outerMargin, -1, 1],
      [outerMargin, height - outerMargin, 1, -1],
      [width - outerMargin, height - outerMargin, -1, -1],
    ];
    for (let i = 0; i < corners.length; i++) {
      const [cx, cy, sx, sy] = corners[i];
      ctx.beginPath();
      ctx.moveTo(cx, cy + sy * cornerLen);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx + sx * cornerLen, cy);
      ctx.stroke();
    }

    // 4. Bottom-right antique serif postcard caption
    const fontSize = Math.max(14, Math.round(minDim * 0.025));
    const caption = 'Wintermarkt 1898 · Alpine Christmas Market';
    ctx.font = `500 ${fontSize}px "Cormorant Garamond", "Playfair Display", Georgia, "Times New Roman", serif`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.shadowColor = 'rgba(4, 7, 14, 0.84)';
    ctx.shadowBlur = Math.max(6, Math.round(fontSize * 0.45));
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 1;
    ctx.fillStyle = 'rgba(248, 232, 198, 0.94)';
    const textPadX = innerMargin + Math.max(14, Math.round(minDim * 0.022));
    const textPadY = innerMargin + Math.max(10, Math.round(minDim * 0.018));
    ctx.fillText(caption, width - textPadX, height - textPadY);
    ctx.restore();

    return offscreen.toDataURL('image/png');
  }

  private encodeCanvasToJpeg(quality: number): Promise<Blob> {
    return new Promise<Blob>((resolve, reject) => {
      this.canvas.toBlob(
        (blob) => {
          if (blob) {
            resolve(blob);
          } else {
            reject(
              new Error(
                '[Wintermarkt] canvas.toBlob("image/jpeg") returned null.',
              ),
            );
          }
        },
        'image/jpeg',
        quality,
      );
    });
  }

  private async waitForGpuQueue(): Promise<void> {
    const backend = this.renderer?.backend as
      | { device?: { queue?: { onSubmittedWorkDone?: () => Promise<void> } } }
      | undefined;
    const onSubmittedWorkDone = backend?.device?.queue?.onSubmittedWorkDone;
    if (typeof onSubmittedWorkDone === 'function') {
      await onSubmittedWorkDone.call(backend!.device!.queue);
    }
  }

  // ---------------------------------------------------------------------------
  // Main Frame Loop & Shared Deterministic Simulation Tick
  // ---------------------------------------------------------------------------

  private tickSimulation(dt: number): TrainFrameEvent {
    const clampedDt = Math.min(Math.max(dt, 0.0001), 0.1);
    this.elapsedSeconds += clampedDt;

    // 1. Advance Winterbahn 1898 steam locomotive kinematics & audio
    const trainEvent = this.train.update(clampedDt);
    this.soundscape.updateTrainAudio(trainEvent, clampedDt);
    this.handleTrainStateTransitions(trainEvent);

    // 1b. Advance Live 7-Act Cinematic Tour camera & act beats when active
    if (this.liveTourActive && !this.cinemaCaptureMode) {
      this.updateLiveTour(clampedDt);
    }

    // 2. Advance player walking / train riding / photo drone controller & audio listener
    this.controller.update(clampedDt, trainEvent);
    this.soundscape.updateListener(this.camera, clampedDt);

    // 3. Smoothly interpolate mood, weather, lighting & shader uniforms
    this.updateAtmosphereAndUniforms(clampedDt);

    // 4. Update camera world matrix once before light pooling, starfield & rendering
    this.camera.updateMatrixWorld();

    // 5. Sync moving locomotive lights, volumetric headlamp cone, and unified virtual light pool
    const forceLightsImmediate = this.cinemaCameraCutPending;
    this.cinemaCameraCutPending = false;
    this.syncLocomotiveLightsAndUniforms(clampedDt, this.elapsedSeconds);
    this.updateLocalLights(clampedDt, this.elapsedSeconds, forceLightsImmediate);

    // 6. Animate continuous festive props (Stall 3 wooden carousel & Bethlehem star shimmer)
    this.updateFestiveAnimations(clampedDt, this.elapsedSeconds);

    // 6b. Update strolling visitors, shopkeepers, carolers, Santa Claus, snowmen & breath wisps
    this.controller.getPosition(this.tmpPlayerPos);
    this.livingMarket.update({
      dt: clampedDt,
      elapsed: this.elapsedSeconds,
      camera: this.camera,
      playerPosition: this.tmpPlayerPos,
      trainEvent,
    });

    // 6c. Update articulated holiday reindeer (Rudolph & Dasher), winter robins & wonder effects
    this.fauna.update(
      clampedDt,
      this.elapsedSeconds,
      this.tmpPlayerPos,
      this.shaders.uniforms.windStrength.value,
    );
    this.wonderFx.update(
      clampedDt,
      this.elapsedSeconds,
      this.mood,
      this.weather,
    );

    // 6d. Update first-person Glühwein mug sway & airborne snowballs (zero allocations)
    let horizSpeed = 0;
    if (this.hasPrevCamPos && clampedDt > 0.0001) {
      const dx = this.camera.position.x - this.prevCamPos.x;
      const dz = this.camera.position.z - this.prevCamPos.z;
      horizSpeed = Math.min(Math.hypot(dx, dz) / clampedDt, 12.0);
    }
    this.prevCamPos.copy(this.camera.position);
    this.hasPrevCamPos = true;
    this.handheldProps.update(
      clampedDt,
      this.elapsedSeconds,
      horizSpeed,
      this.hudState.photoMode.enabled,
    );

    // 7. Update GPU snowfall, volumetric steam plumes, cocoa steam & embers
    this.train.getChimneyWorldPosition(this.tmpChimneyPos);
    this.train.getCylinderWorldPositions(this.tmpCylLeftPos, this.tmpCylRightPos);
    this.train.getFireboxWorldPosition(this.tmpFireboxPos);

    this.particles.update({
      dt: clampedDt,
      elapsed: this.elapsedSeconds,
      camera: this.camera,
      weather: this.weather,
      trainEvent,
      chimneyPos: this.tmpChimneyPos,
      cylinderLeftPos: this.tmpCylLeftPos,
      cylinderRightPos: this.tmpCylRightPos,
      fireboxPos: this.tmpFireboxPos,
    });

    // 8. Update starfield billboard camera basis & Photo Mode / Cinema DoF
    this.camera.matrixWorld.extractBasis(
      this.tmpCamRight,
      this.tmpCamUp,
      this.tmpCamBack,
    );
    this.uStarCamRight.value.copy(this.tmpCamRight).normalize();
    this.uStarCamUp.value.copy(this.tmpCamUp).normalize();
    this.updatePhotoModePostProcessing(clampedDt);

    return trainEvent;
  }

  private readonly animate = (nowMs: number): void => {
    if (this.disposed || this.cinemaCaptureMode) return;
    this.rafId = window.requestAnimationFrame(this.animate);

    const rawDt = (nowMs - this.lastTimeMs) * 0.001;
    this.lastTimeMs = nowMs;
    const dt = Math.min(Math.max(rawDt, 0.0001), 0.1);

    const trainEvent = this.tickSimulation(dt);

    // 9. Render through TSL RenderPipeline (or graceful fallback)
    this.renderFrame();

    // 10. Update adaptive DRS, smoothed FPS & throttled HUD telemetry
    if (!this.cinemaCaptureMode) {
      this.updateAdaptiveDRS(rawDt, dt);
    }
    this.updateFpsAndHUD(rawDt, dt, trainEvent);
  };

  // ---------------------------------------------------------------------------
  // Atmosphere, Lighting & Animation Updates
  // ---------------------------------------------------------------------------

  private updateAtmosphereAndUniforms(dt: number): void {
    const moodCfg = MOOD_PRESETS[this.mood];
    const weatherCfg = WEATHER_PRESETS[this.weather];
    const lerpAlpha = 1 - Math.exp(-2.4 * dt);

    // Advance global shader time (& grain time when film grain is enabled)
    this.shaders.uniforms.time.value = this.elapsedSeconds;
    if (QUALITY_PRESETS[this.qualityPreset].enableFilmGrain) {
      this.uGrainTime.value = this.elapsedSeconds;
    }

    // Smoothly blend mood weights (x = blue-hour, y = deep-night, z = blizzard)
    this.targetMoodMix.set(
      moodCfg.moodMix[0],
      moodCfg.moodMix[1],
      moodCfg.moodMix[2],
    );
    this.curMoodMix.lerp(this.targetMoodMix, lerpAlpha);
    this.shaders.uniforms.moodMix.value.copy(this.curMoodMix);

    // Smoothly transition hero tree choreography mode
    const targetTreeMode = TREE_MODES[this.treeModeIndex].index;
    this.curTreeLightMode +=
      (targetTreeMode - this.curTreeLightMode) * (1 - Math.exp(-4.2 * dt));
    this.shaders.uniforms.treeLightMode.value = this.curTreeLightMode;

    // Decay temporary ember glow surge from stoked fire baskets
    if (this.emberGlowBoost > 0) {
      this.emberGlowBoost = Math.max(0, this.emberGlowBoost - dt * 0.45);
    }

    // Wind, snow coverage, sparkle, fairy intensity, window warmth & ambient tint
    const u = this.shaders.uniforms;
    u.windStrength.value +=
      (weatherCfg.windStrength - u.windStrength.value) * lerpAlpha;

    // Subtle organic shifting wind direction
    const windAngle = 0.55 + Math.sin(this.elapsedSeconds * 0.14) * 0.24;
    u.windDirection.value.set(Math.cos(windAngle), Math.sin(windAngle));

    const targetSnowCoverage = THREE.MathUtils.clamp(
      moodCfg.snowCoverage + weatherCfg.snowCoverageBoost,
      0.45,
      1.0,
    );
    u.snowCoverage.value += (targetSnowCoverage - u.snowCoverage.value) * lerpAlpha;
    u.snowSparkle.value +=
      (moodCfg.snowSparkle - u.snowSparkle.value) * lerpAlpha;
    u.fairyIntensity.value +=
      (moodCfg.fairyIntensity - u.fairyIntensity.value) * lerpAlpha;
    u.windowWarmth.value +=
      (moodCfg.windowWarmth - u.windowWarmth.value) * lerpAlpha;

    const targetEmberGlow = 1.42 + this.emberGlowBoost * 0.9;
    u.emberGlow.value += (targetEmberGlow - u.emberGlow.value) * (1 - Math.exp(-5.0 * dt));
    u.ambientTint.value.lerp(moodCfg.ambientTint, lerpAlpha);

    // Fog, starfield visibility, moonlight, hemisphere light, IBL intensity & bloom
    this.fog.color.lerp(moodCfg.fogColor, lerpAlpha);
    const targetFogDensity = Math.max(
      0.0025,
      moodCfg.fogDensity + weatherCfg.fogDelta,
    );
    this.fog.density += (targetFogDensity - this.fog.density) * lerpAlpha;

    const weatherStarFactor = this.weather === 'blizzard' ? 0.18 : 1.0;
    const targetStarVis = moodCfg.starVisibility * weatherStarFactor;
    this.uStarVisibility.value +=
      (targetStarVis - this.uStarVisibility.value) * lerpAlpha;

    this.moonLight.color.lerp(moodCfg.moonColor, lerpAlpha);
    this.moonLight.intensity +=
      (moodCfg.moonIntensity - this.moonLight.intensity) * lerpAlpha;

    this.hemiLight.color.lerp(moodCfg.hemiSky, lerpAlpha);
    this.hemiLight.groundColor.lerp(moodCfg.hemiGround, lerpAlpha);
    this.hemiLight.intensity +=
      (moodCfg.hemiIntensity - this.hemiLight.intensity) * lerpAlpha;

    this.scene.environmentIntensity +=
      (moodCfg.envIntensity - this.scene.environmentIntensity) * lerpAlpha;

    this.curBloomStrength +=
      (moodCfg.bloomStrength - this.curBloomStrength) * lerpAlpha;
    this.uBloomStrength.value = this.curBloomStrength;

    this.renderer.toneMappingExposure +=
      (moodCfg.exposure - this.renderer.toneMappingExposure) * lerpAlpha;

    this.curHeadlampConeOpacity +=
      (weatherCfg.headlampConeOpacity - this.curHeadlampConeOpacity) * lerpAlpha;
    this.uHeadlampConeOpacity.value = this.curHeadlampConeOpacity;

    const moodMistScale =
      this.mood === 'blizzard'
        ? 1.24
        : this.mood === 'deep-night'
          ? 1.12
          : 0.96;
    const targetMistIntensity = weatherCfg.volumetricConeScale * moodMistScale;
    this.curVolumetricMistIntensity +=
      (targetMistIntensity - this.curVolumetricMistIntensity) * lerpAlpha;
    this.uVolumetricMistIntensity.value = this.curVolumetricMistIntensity;

    this.alpinePanorama?.setMood(this.mood);
    this.alpinePanorama?.update(this.elapsedSeconds);
  }

  private syncLocomotiveLightsAndUniforms(dt: number, elapsed: number): void {
    this.train.getHeadlampWorldPose(this.tmpHeadlampPos, this.tmpHeadlampDir);

    // Slightly pitch headlamp ray downward so the beam rakes dramatically over snow & rails
    this.tmpHeadlampDir.y -= 0.085;
    this.tmpHeadlampDir.normalize();

    this.headlampSpot.position.copy(this.tmpHeadlampPos);
    this.tmpHeadlampLook
      .copy(this.tmpHeadlampPos)
      .addScaledVector(this.tmpHeadlampDir, 12.0);
    this.headlampTarget.position.copy(this.tmpHeadlampLook);
    this.headlampTarget.updateMatrixWorld();

    // Subtle incandescent dynamo shimmer on the 1898 brass headlamp
    const dynamoPulse =
      0.96 +
      0.025 * Math.sin(elapsed * 7.3) +
      0.012 * Math.sin(elapsed * 23.1);
    const nightBoost = this.mood === 'deep-night' ? 1.12 : 1.0;
    this.headlampSpot.intensity = 48 * dynamoPulse * nightBoost;

    // Position and aim additive volumetric headlamp cone
    this.headlampConeMesh.position.copy(this.tmpHeadlampPos);
    this.headlampConeMesh.lookAt(this.tmpHeadlampLook);

    // Sync TSL shader uniforms (snow diamond headlamp sparkle + snowflake cone glow!)
    this.shaders.uniforms.headlampPos.value.copy(this.tmpHeadlampPos);
    this.shaders.uniforms.headlampDir.value.copy(this.tmpHeadlampDir);

    // Sync virtualized glowing coal firebox position (shares the pooled hardware light budget)
    this.train.getFireboxWorldPosition(this.tmpFireboxPos);
    if (this.fireboxVirtualLightIndex >= 0) {
      this.virtualLights[this.fireboxVirtualLightIndex].position.copy(
        this.tmpFireboxPos,
      );
    }

    // Decay fire-pit stoke boosts smoothly
    for (const pit of this.firePits) {
      if (pit.boost > 0) {
        pit.boost = Math.max(0, pit.boost - dt * 0.24);
      }
    }
  }

  private rebalanceVirtualLightPool(
    activeBudget: number,
    immediateFade: boolean,
  ): void {
    const vplCount = this.virtualLights.length;
    const targetCount = Math.min(activeBudget, vplCount);
    const camX = this.tmpCamPos.x;
    const camY = this.tmpCamPos.y;
    const camZ = this.tmpCamPos.z;
    const fwdX = this.tmpCamForward.x;
    const fwdY = this.tmpCamForward.y;
    const fwdZ = this.tmpCamForward.z;
    const ridingTrain = this.hudState.ridingTrain;
    const lanternBoosted = this.lanternModeIndex > 0;

    // 1. Score all virtual lights by role priority, distance, stoke boost, view bias & hysteresis
    for (let i = 0; i < vplCount; i++) {
      const vpl = this.virtualLights[i];
      const dx = vpl.position.x - camX;
      const dy = vpl.position.y - camY;
      const dz = vpl.position.z - camZ;
      const distSq = dx * dx + dy * dy + dz * dz;

      let dynamicBoost = 1.0;
      if (vpl.role === 'fire' && vpl.firePitIndex >= 0) {
        const pit = this.firePits[vpl.firePitIndex];
        if (pit && pit.boost > 0) {
          dynamicBoost += pit.boost * 0.75;
        }
      } else if (vpl.role === 'stall5' && lanternBoosted) {
        dynamicBoost = 1.15;
      } else if (vpl.role === 'carriage' && ridingTrain) {
        dynamicBoost = 1.55;
      }

      const distFactor =
        vpl.role === 'tree-star'
          ? 1.0 / (1.0 + distSq * 0.0022)
          : 1.0 / (1.0 + distSq * 0.012);

      let viewBias = 1.0;
      if (distSq > 72.25) {
        const invDist = 1.0 / Math.sqrt(distSq);
        const dotF = (dx * fwdX + dy * fwdY + dz * fwdZ) * invDist;
        viewBias = 0.78 + 0.22 * (dotF > 0 ? dotF : 0);
      }

      const assigned = this.vplAssignedSlot[i];
      const hysteresis = assigned >= 0 && assigned < activeBudget ? 1.16 : 1.0;

      this.vplScores[i] =
        vpl.priority * dynamicBoost * distFactor * viewBias * hysteresis;
    }

    // 2. Zero-allocation partial selection of top `targetCount` virtual lights
    this.vplSelected.fill(0);
    let selectedCount = 0;
    for (let k = 0; k < targetCount; k++) {
      let bestIdx = -1;
      let bestScore = -1;
      for (let i = 0; i < vplCount; i++) {
        if (this.vplSelected[i] === 0 && this.vplScores[i] > bestScore) {
          bestScore = this.vplScores[i];
          bestIdx = i;
        }
      }
      if (bestIdx < 0) break;
      this.vplSelected[bestIdx] = 1;
      this.vplTopIndices[selectedCount++] = bestIdx;
    }

    // 3. Sticky slot retention: keep slots whose current owner remains selected
    for (let slot = 0; slot < activeBudget; slot++) {
      const owner = this.poolSlotOwners[slot];
      if (owner >= 0 && this.vplSelected[owner] === 0) {
        this.vplAssignedSlot[owner] = -1;
        this.poolSlotOwners[slot] = -1;
        this.poolSlotFade[slot] = 0;
      }
    }

    // 4. Assign newly selected winners to vacated slots with smooth fade-in
    let winnerCursor = 0;
    for (let slot = 0; slot < activeBudget; slot++) {
      if (this.poolSlotOwners[slot] >= 0) continue;

      while (
        winnerCursor < selectedCount &&
        this.vplAssignedSlot[this.vplTopIndices[winnerCursor]] >= 0
      ) {
        winnerCursor++;
      }

      const pl = this.pooledPointLights[slot];
      if (winnerCursor >= selectedCount) {
        pl.intensity = 0;
        continue;
      }

      const nextOwner = this.vplTopIndices[winnerCursor++];
      const vpl = this.virtualLights[nextOwner];
      this.poolSlotOwners[slot] = nextOwner;
      this.vplAssignedSlot[nextOwner] = slot;
      this.poolSlotFade[slot] = immediateFade ? 1.0 : 0.05;

      pl.position.copy(vpl.position);
      pl.distance = vpl.distance;
      pl.decay = vpl.decay;
    }

    // 5. Ensure any slots outside the active quality budget stay dark
    for (let slot = activeBudget; slot < this.pooledPointLights.length; slot++) {
      this.pooledPointLights[slot].intensity = 0;
    }
  }

  private updateLocalLights(
    dt: number,
    elapsed: number,
    forceImmediate = false,
  ): void {
    const activeBudget = Math.min(
      QUALITY_PRESETS[this.qualityPreset].pointLightBudget,
      this.pooledPointLights.length,
    );
    if (activeBudget === 0 || this.virtualLights.length === 0) return;

    this.camera.getWorldPosition(this.tmpCamPos);
    this.camera.getWorldDirection(this.tmpCamForward);

    // Sync world positions of moving virtual lights (carriage lanterns)
    for (let i = 0; i < this.movingVirtualLightIndices.length; i++) {
      const vpl = this.virtualLights[this.movingVirtualLightIndices[i]];
      if (vpl.followObject) {
        vpl.followObject.getWorldPosition(vpl.position);
      }
    }

    // Rebalance pool ownership every 3rd frame (or immediately on startup / preset / cut / stoke)
    this.lightPoolFrameCounter += 1;
    if (
      forceImmediate ||
      this.lightPoolSortDirty ||
      this.lightPoolFrameCounter % 3 === 0
    ) {
      this.rebalanceVirtualLightPool(activeBudget, forceImmediate);
      this.lightPoolSortDirty = false;
    }

    const moodWarmScale =
      this.mood === 'deep-night'
        ? 1.12
        : this.mood === 'blizzard'
          ? 1.06
          : 1.0;
    const lanternPreset = LANTERN_MODES[this.lanternModeIndex];
    const treeMode = TREE_MODES[this.treeModeIndex].id;
    const fadeStep = forceImmediate ? 1.0 : dt * 4.8;

    // Modulate ONLY the active pooled slots (4 / 6 / 8 iterations) every frame for silky flicker
    for (let slot = 0; slot < activeBudget; slot++) {
      const pl = this.pooledPointLights[slot];
      const owner = this.poolSlotOwners[slot];
      if (owner < 0) {
        pl.intensity = 0;
        continue;
      }

      const vpl = this.virtualLights[owner];
      if (vpl.followObject || vpl.role === 'firebox') {
        pl.position.copy(vpl.position);
      }

      const rawFade = Math.min(1.0, this.poolSlotFade[slot] + fadeStep);
      this.poolSlotFade[slot] = rawFade;
      const fade = rawFade * rawFade * (3.0 - 2.0 * rawFade);

      const dist = this.tmpCamPos.distanceTo(vpl.position);

      if (vpl.role === 'firebox') {
        const distAtten = 1 - smoothstepJS(16, 30, dist);
        const fireboxLoad = this.train.getState() === 'accelerating' ? 1.28 : 1.0;
        const fireboxFlicker =
          0.84 +
          0.13 * Math.sin(elapsed * 13.7) +
          0.08 * Math.sin(elapsed * 29.4 + 1.1);
        pl.color.copy(vpl.baseColor);
        pl.intensity =
          vpl.baseIntensity *
          fireboxLoad *
          fireboxFlicker *
          moodWarmScale *
          distAtten *
          fade;
        continue;
      }

      if (vpl.role === 'tree-star') {
        const starAtten = 1 - smoothstepJS(36, 62, dist);
        if (treeMode === 'nordic-ice-gold') {
          const iceWave = 0.5 + 0.5 * Math.sin(elapsed * 2.1);
          this.tmpColorA.setHex(0xffdf8c);
          this.tmpColorB.setHex(0x9fd6ff);
          pl.color.copy(this.tmpColorA).lerp(this.tmpColorB, iceWave * 0.55);
          pl.intensity =
            vpl.baseIntensity *
            (0.95 + 0.22 * Math.sin(elapsed * 4.4)) *
            moodWarmScale *
            starAtten *
            fade;
        } else if (treeMode === 'twinkling-cascade') {
          pl.color.copy(vpl.baseColor);
          pl.intensity =
            vpl.baseIntensity *
            (0.84 + 0.34 * Math.pow(0.5 + 0.5 * Math.sin(elapsed * 3.1), 2)) *
            moodWarmScale *
            starAtten *
            fade;
        } else {
          pl.color.copy(vpl.baseColor);
          pl.intensity =
            vpl.baseIntensity *
            (0.92 + 0.1 * Math.sin(elapsed * 2.3 + vpl.phase)) *
            moodWarmScale *
            starAtten *
            fade;
        }
        continue;
      }

      if (vpl.role === 'fire') {
        const pit = vpl.firePitIndex >= 0 ? this.firePits[vpl.firePitIndex] : null;
        const boost = pit ? pit.boost : 0;
        const distAtten = 1 - smoothstepJS(22, 38, dist);
        const flameFlicker =
          0.78 +
          0.16 * Math.sin(elapsed * 10.4 + vpl.phase) +
          0.11 * Math.sin(elapsed * 23.8 + vpl.phase * 2.3) +
          0.06 * Math.cos(elapsed * 37.1 + vpl.phase);
        const stokeScale = 1.0 + boost * 1.15;

        this.tmpColorA.setHex(0xff6c22);
        this.tmpColorB.setHex(0xffbe58);
        pl.color.copy(this.tmpColorA).lerp(
          this.tmpColorB,
          THREE.MathUtils.clamp((flameFlicker - 0.72) * 1.1 + boost * 0.5, 0, 1),
        );
        pl.intensity =
          vpl.baseIntensity *
          flameFlicker *
          stokeScale *
          moodWarmScale *
          distAtten *
          fade;
        continue;
      }

      if (vpl.role === 'stall5') {
        const distAtten = 1 - smoothstepJS(24, 42, dist);
        let modePulse = 1.0;
        if (this.lanternModeIndex === 0) {
          // Cozy Candle
          modePulse =
            0.9 +
            0.09 * Math.sin(elapsed * 7.8 + vpl.phase) +
            0.05 * Math.sin(elapsed * 19.3 + vpl.phase * 2.1);
        } else if (this.lanternModeIndex === 1) {
          // Radiant Starlight
          modePulse = 0.96 + 0.08 * Math.sin(elapsed * 3.6 + vpl.phase);
        } else {
          // Festive Pulse traveling wave across the 3 brass star lanterns
          modePulse =
            0.55 +
            0.95 * (0.5 + 0.5 * Math.sin(elapsed * 3.2 - vpl.phase * 1.4));
        }

        pl.color.setHex(lanternPreset.colorHex);
        pl.intensity =
          vpl.baseIntensity *
          lanternPreset.intensityScale *
          modePulse *
          moodWarmScale *
          distAtten *
          fade;
        continue;
      }

      if (vpl.role === 'street') {
        const distAtten = 1 - smoothstepJS(22, 38, dist);
        const gasFlicker =
          0.93 +
          0.05 * Math.sin(elapsed * 6.2 + vpl.phase) +
          0.025 * Math.sin(elapsed * 15.7 + vpl.phase);
        pl.color.copy(vpl.baseColor);
        pl.intensity =
          vpl.baseIntensity * gasFlicker * moodWarmScale * distAtten * fade;
        continue;
      }

      if (vpl.role === 'carriage') {
        const distAtten = 1 - smoothstepJS(18, 32, dist);
        const lanternSway =
          0.94 +
          0.045 * Math.sin(elapsed * 5.8 + vpl.phase) +
          0.02 * Math.sin(elapsed * 14.3 + vpl.phase);
        pl.color.copy(vpl.baseColor);
        pl.intensity =
          vpl.baseIntensity * lanternSway * moodWarmScale * distAtten * fade;
        continue;
      }

      // Stall interior & station canopy warm filament gentle breathing
      const distAtten = 1 - smoothstepJS(24, 42, dist);
      const filamentBreath =
        0.95 +
        0.04 * Math.sin(elapsed * 4.6 + vpl.phase) +
        0.018 * Math.sin(elapsed * 18.5 + vpl.phase * 1.7);
      pl.color.copy(vpl.baseColor);
      pl.intensity =
        vpl.baseIntensity * filamentBreath * moodWarmScale * distAtten * fade;
    }
  }

  private updateFestiveAnimations(dt: number, elapsed: number): void {
    // Stall 3 miniature wooden holiday carousel continuous spin + wind-up speed boost
    if (this.carouselSpeedBoost > 0) {
      this.carouselSpeedBoost *= Math.exp(-0.42 * dt);
      if (this.carouselSpeedBoost < 0.01) {
        this.carouselSpeedBoost = 0;
      }
    }
    if (this.world.toyCarouselPivot) {
      this.world.toyCarouselPivot.rotation.y +=
        (0.55 + this.carouselSpeedBoost) * dt;
    }

    // Subtle star shimmer rotation & gentle hover on the Hero Christmas Tree star
    if (this.treeStarMesh) {
      this.treeStarMesh.rotation.y += dt * 0.42;
      this.treeStarMesh.position.y =
        this.treeStarBaseY + Math.sin(elapsed * 1.85) * 0.035;
    }
  }

  private updatePhotoModePostProcessing(dt: number): void {
    const photo = this.hudState.photoMode;
    const alpha = 1 - Math.exp(-7.5 * dt);

    // Smoothly deepen optical vignette & subtle optical clarity polish while in Photo Mode
    const targetVig = photo.enabled ? 0.36 : 0.22;
    if (Math.abs(targetVig - this.curVignetteStrength) > 0.0005) {
      this.curVignetteStrength += (targetVig - this.curVignetteStrength) * alpha;
      this.uVignetteStrength.value = this.curVignetteStrength;
    }

    const targetPhotoAmt = photo.enabled ? 1.0 : 0.0;
    if (Math.abs(targetPhotoAmt - this.curPhotoModeAmount) > 0.0005) {
      this.curPhotoModeAmount += (targetPhotoAmt - this.curPhotoModeAmount) * alpha;
      this.uPhotoModeAmount.value = this.curPhotoModeAmount;
    }

    if (this.cinemaDofEnabled) {
      if (this.cinemaDofAperture < 11) {
        const focusDist = this.controller.getFocusDistance();
        this.targetFocusDistance = focusDist;
        this.curFocusDistance = focusDist;
        this.uDofFocusDistance.value = focusDist;
        this.curDofFocalLength = this.cinemaDofFocalLength;
        this.uDofFocalLength.value = this.cinemaDofFocalLength;
        this.curDofBokehScale = this.cinemaDofBokehScale;
        this.uDofBokehScale.value = this.cinemaDofBokehScale;
        this.curDofBlend = 1.0;
        this.uDofBlend.value = 1.0;
      }
      return;
    }

    // NEVER raycast or evaluate DoF uniforms outside Photo Mode or at f/11!
    if (this.cinemaCaptureMode || !photo.enabled || photo.aperture >= 11) {
      return;
    }

    // Periodic lightweight center-frame autofocus raycast while Photo Mode DoF is active
    if (this.autofocusFrameCounter === 0) {
      this.raycaster.setFromCamera(this.centerNdc, this.camera);
      this.raycaster.far = 48;
      const hits = this.raycaster.intersectObjects(this.autofocusRoots, true);
      if (hits.length > 0) {
        this.targetFocusDistance = THREE.MathUtils.clamp(
          hits[0].distance,
          2.2,
          40.0,
        );
      } else {
        const distToTree = this.camera.position.distanceTo(
          this.world.treePosition,
        );
        this.targetFocusDistance = THREE.MathUtils.clamp(distToTree, 4.0, 36.0);
      }
    }
    this.autofocusFrameCounter = (this.autofocusFrameCounter + 1) % 6;

    const dofPreset = APERTURE_DOF_SETTINGS[photo.aperture];
    this.curDofBlend += (1.0 - this.curDofBlend) * alpha;
    this.curDofBokehScale += (dofPreset.bokehScale - this.curDofBokehScale) * alpha;
    this.curDofFocalLength +=
      (dofPreset.focalLength - this.curDofFocalLength) * alpha;
    this.curFocusDistance +=
      (this.targetFocusDistance - this.curFocusDistance) *
      (1 - Math.exp(-5.0 * dt));

    this.uDofBlend.value = this.curDofBlend;
    this.uDofBokehScale.value = this.curDofBokehScale;
    this.uDofFocalLength.value = this.curDofFocalLength;
    this.uDofFocusDistance.value = this.curFocusDistance;
  }

  // ---------------------------------------------------------------------------
  // Interactive World Actions & Callbacks
  // ---------------------------------------------------------------------------

  private handleEnterMarket(): void {
    this.welcomeDismissed = true;
    this.hud.showWelcome(false);
    this.ensureAudioUnlocked();
    this.controller.lock();
    this.hud.showToast(
      'Welcome to Wintermarkt 1898 — Explore the stalls or board the Winterbahn!',
      3800,
    );
  }

  private handleInteract(target: InteractableTarget): void {
    this.ensureAudioUnlocked();

    switch (target.kind) {
      case 'gluhwein': {
        this.holdingGluhwein = !this.holdingGluhwein;
        this.handheldProps.setHoldingGluhwein(this.holdingGluhwein);
        this.hudState.holdingGluhwein = this.holdingGluhwein;
        this.hudDirty = true;
        if (this.holdingGluhwein) {
          this.soundscape.playPourGluhwein();
          this.hud.showToast(
            'Steaming spiced Glühwein poured — warm aroma drifts into the winter night',
          );
        } else {
          this.soundscape.playSwitchClick();
          this.hud.showToast('Set down your Glühwein mug at the tavern counter');
        }
        break;
      }

      case 'ornaments': {
        this.ornamentPaletteIndex =
          (this.ornamentPaletteIndex + 1) % ORNAMENT_PALETTES.length;
        const paletteInfo = ORNAMENT_PALETTES[this.ornamentPaletteIndex];
        const matPalette = this.ornamentMaterials[this.ornamentPaletteIndex];

        if (matPalette && matPalette.length > 0) {
          this.world.ornamentMeshes.forEach((mesh, idx) => {
            const nextMat = matPalette[idx % matPalette.length];
            if (Array.isArray(mesh.material)) {
              mesh.material = mesh.material.map(() => nextMat);
            } else {
              mesh.material = nextMat;
            }
          });
        }

        this.soundscape.playSwitchClick();
        this.hud.showToast(`Glasbläserei display: ${paletteInfo.name}`);
        break;
      }

      case 'toys': {
        this.carouselSpeedBoost = 5.4;
        this.soundscape.playToyCarouselChime(target.position);
        this.hud.showToast(
          'Wound up the Erzgebirge wooden carousel — festive chimes echo across the square!',
        );
        break;
      }

      case 'bakery': {
        const brazierPos = this.findNearestFirePitPosition(target.position);
        this.stokeFireAt(brazierPos);
        this.soundscape.playFireStoke(brazierPos);
        this.hud.showToast(
          'Warm roasted Maroni & spiced Nürnberger Lebkuchen — chestnut brazier stoked!',
        );
        break;
      }

      case 'lanterns': {
        this.lanternModeIndex = (this.lanternModeIndex + 1) % LANTERN_MODES.length;
        const mode = LANTERN_MODES[this.lanternModeIndex];
        this.lightPoolSortDirty = true;
        this.soundscape.playSwitchClick();
        this.hud.showToast(`Winterlaternen pierced-brass stars: ${mode.name}`);
        break;
      }

      case 'station-bell': {
        this.soundscape.playBrassBell(target.position);
        this.hud.showToast(this.buildStationScheduleAnnouncement(), 3800);
        break;
      }

      case 'tree-switchbox': {
        this.treeModeIndex = (this.treeModeIndex + 1) % TREE_MODES.length;
        const nextTreeMode = TREE_MODES[this.treeModeIndex];
        this.hudState.treeMode = nextTreeMode.id;
        this.hudDirty = true;
        this.soundscape.playSwitchClick();
        this.hud.showToast(`Christmas Tree Lights: ${nextTreeMode.label}`);
        break;
      }

      case 'fire-basket': {
        const pitPos = this.findNearestFirePitPosition(target.position);
        this.stokeFireAt(pitPos);
        this.soundscape.playFireStoke(pitPos);
        this.hud.showToast(
          'Stoked the wrought-iron fire basket — bright embers whirl skyward!',
        );
        break;
      }

      case 'train-board': {
        this.soundscape.playSwitchClick();
        break;
      }

      case 'santa': {
        const result = this.livingMarket.triggerSantaGreeting();
        this.soundscape.playSantaGreeting(result.position);
        this.wonderFx.launchSingleFirework(-4.2, 7.6);
        this.hud.showToast(
          `Ho Ho Ho! Santa Claus hands you: ${result.giftName}!`,
          4200,
        );
        break;
      }

      case 'snowman': {
        const result = this.livingMarket.triggerSnowmanCheer(target.id);
        if (result) {
          this.soundscape.playSnowmanCheer(result.position);
          this.hud.showToast(
            `${result.name} tips their hat in a flurry of sparkling snow!`,
            3000,
          );
        }
        break;
      }

      case 'carolers': {
        const pos = this.livingMarket.triggerCarolerApplause();
        this.soundscape.playCarolerHarmony(pos);
        this.hud.showToast(
          'The Victorian Carolers bow and sing a warm winter hymn across the square!',
          3800,
        );
        break;
      }

      case 'reindeer': {
        const result = this.fauna.triggerReindeerPet(target.id);
        if (result) {
          this.soundscape.playReindeerBells(result.position);
          this.hud.showToast(
            `${result.name} nuzzles happily as you share a ${result.treatName}!`,
            3600,
          );
        }
        break;
      }
    }
  }

  private handleSnowballHit(ev: SnowballHitEvent): void {
    switch (ev.kind) {
      case 'snowman': {
        if (ev.targetId) {
          this.livingMarket.triggerSnowmanCheer(ev.targetId);
        }
        this.soundscape.playSnowballImpact(ev.position, 'snow');
        this.soundscape.playSnowmanCheer(ev.position);
        this.hud.showToast(
          'Direct hit! Snowman tips its hat in a joyful flurry!',
          3200,
        );
        break;
      }

      case 'bell': {
        this.soundscape.playSnowballImpact(ev.position, 'bell');
        this.hud.showToast(
          'Clang! Your snowball rang the Winterbahn brass bell!',
          3200,
        );
        break;
      }

      case 'fire': {
        this.soundscape.playSnowballImpact(ev.position, 'fire');
        this.hud.showToast(
          'Tsssss! The snowball hissed into warm hearth steam!',
          3000,
        );
        break;
      }

      case 'ground': {
        this.soundscape.playSnowballImpact(ev.position, 'snow');
        break;
      }
    }
  }

  private capturePhotoPostcard(): void {
    if (this.disposed) return;
    this.ensureAudioUnlocked();

    const dataUrl = this.capturePostcardDataUrl();
    this.soundscape.playCameraShutter();
    this.hud.triggerPhotoFlash();

    if (dataUrl) {
      try {
        const link = document.createElement('a');
        link.href = dataUrl;
        link.download = 'wintermarkt-1898-postcard.png';
        link.rel = 'noopener';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      } catch {
        // Ignore download blocks in automated/sandboxed browsers
      }
    }

    this.hud.showToast('Postcard saved — Wintermarkt 1898', 3000);
  }

  private startLiveTour(): void {
    if (this.disposed || this.cinemaCaptureMode || this.liveTourActive) return;

    this.ensureAudioUnlocked();

    if (!this.welcomeDismissed) {
      this.welcomeDismissed = true;
      this.hud.showWelcome(false);
    }

    if (this.controller.getPhotoModeState().enabled) {
      this.controller.setPhotoModeEnabled(false);
    }

    if (this.controller.isLocked()) {
      this.controller.unlock();
    }

    this.controller.getPosition(this.savedTourPlayerPos);
    this.controller.setCinemaMode(true);

    this.liveTourActive = true;
    this.liveTourElapsed = 0;
    this.liveTourTriggeredMask = 0;
    this.liveTourLastAct = -1;

    this.handheldProps?.setCinemaHidden(true);
    this.hudState.tourActive = true;
    this.hudDirty = true;
    this.cinemaCameraCutPending = true;
    this.lightPoolSortDirty = true;

    this.updateLiveTour(0);
    this.soundscape.playSwitchClick();
    this.hud.showToast(
      'Live Cinematic Tour — Press T or Esc anytime to return to strolling',
      3800,
    );
  }

  private stopLiveTour(showToast: boolean): void {
    if (!this.liveTourActive) return;

    this.liveTourActive = false;
    this.liveTourLastAct = -1;
    this.controller.setCinemaMode(false);

    if (!this.controller.isRidingTrain()) {
      this.controller.teleport(
        this.savedTourPlayerPos.x,
        this.savedTourPlayerPos.z,
      );
    }

    this.handheldProps?.setCinemaHidden(this.cinemaCaptureMode);
    this.hudState.tourActive = false;
    this.hudDirty = true;
    this.cinemaCameraCutPending = true;
    this.lightPoolSortDirty = true;

    if (showToast) {
      this.soundscape.playSwitchClick();
      this.hud.showToast(
        'Exited Live Cinematic Tour — returned to street-level stroll',
        2600,
      );
    }
  }

  private updateLiveTour(dt: number): void {
    this.liveTourElapsed += dt;
    if (this.liveTourElapsed >= LIVE_TOUR_DURATION_S) {
      this.liveTourElapsed %= LIVE_TOUR_DURATION_S;
      this.liveTourTriggeredMask = 0;
    }

    const t = this.liveTourElapsed;
    let actIdx = LIVE_TOUR_ACTS.length - 1;
    for (let i = 0; i < LIVE_TOUR_ACTS.length; i++) {
      if (t < LIVE_TOUR_ACTS[i].endSec) {
        actIdx = i;
        break;
      }
    }

    const act = LIVE_TOUR_ACTS[actIdx];
    const span = Math.max(0.001, act.endSec - act.startSec);
    const rawU = THREE.MathUtils.clamp((t - act.startSec) / span, 0, 1);
    // Smooth cinematic ease-in-out
    const u = rawU * rawU * (3 - 2 * rawU);

    this.tmpTourPos[0] = act.fromPos[0] + (act.toPos[0] - act.fromPos[0]) * u;
    this.tmpTourPos[1] = act.fromPos[1] + (act.toPos[1] - act.fromPos[1]) * u;
    this.tmpTourPos[2] = act.fromPos[2] + (act.toPos[2] - act.fromPos[2]) * u;

    this.tmpTourLook[0] =
      act.fromLook[0] + (act.toLook[0] - act.fromLook[0]) * u;
    this.tmpTourLook[1] =
      act.fromLook[1] + (act.toLook[1] - act.fromLook[1]) * u;
    this.tmpTourLook[2] =
      act.fromLook[2] + (act.toLook[2] - act.fromLook[2]) * u;

    const fov = act.fromFov + (act.toFov - act.fromFov) * u;

    if (actIdx !== this.liveTourLastAct) {
      this.liveTourLastAct = actIdx;
      this.cinemaCameraCutPending = true;
      this.lightPoolSortDirty = true;
    }

    this.controller.setCinemaCameraPose(this.tmpTourPos, this.tmpTourLook, fov);

    // Choreographed live world beats synchronized with each showcase act
    if (t >= 5.6 && (this.liveTourTriggeredMask & 1) === 0) {
      this.liveTourTriggeredMask |= 1;
      const santaRes = this.livingMarket.triggerSantaGreeting();
      this.soundscape.playSantaGreeting(santaRes.position);
    }
    if (t >= 7.8 && (this.liveTourTriggeredMask & 2) === 0) {
      this.liveTourTriggeredMask |= 2;
      const deerRes = this.fauna.triggerReindeerPet('Interact_Reindeer_Rudolph');
      if (deerRes) {
        this.soundscape.playReindeerBells(deerRes.position);
      }
    }
    if (t >= 11.2 && (this.liveTourTriggeredMask & 4) === 0) {
      this.liveTourTriggeredMask |= 4;
      this.tmpTourRefPos.set(-6.2, 0.6, 1.8);
      const pitPos = this.findNearestFirePitPosition(this.tmpTourRefPos);
      this.stokeFireAt(pitPos);
      this.soundscape.playFireStoke(pitPos);
    }
    if (t >= 15.6 && (this.liveTourTriggeredMask & 8) === 0) {
      this.liveTourTriggeredMask |= 8;
      const carolerPos = this.livingMarket.triggerCarolerApplause();
      this.soundscape.playCarolerHarmony(carolerPos);
    }
    if (t >= 20.8 && (this.liveTourTriggeredMask & 16) === 0) {
      this.liveTourTriggeredMask |= 16;
      const snowRes = this.livingMarket.triggerSnowmanCheer(
        'Interact_Snowman_Papa',
      );
      this.livingMarket.triggerSnowmanCheer('Interact_Snowman_Baby');
      if (snowRes) {
        this.soundscape.playSnowmanCheer(snowRes.position);
      }
    }
    if (t >= 30.4 && (this.liveTourTriggeredMask & 32) === 0) {
      this.liveTourTriggeredMask |= 32;
      this.soundscape.playFireworkLaunch(this.world.treePosition);
      this.wonderFx.launchFireworkSalvo();
    }
  }

  private handleRideChange(riding: boolean): void {
    this.ensureAudioUnlocked();
    this.hudState.ridingTrain = riding;
    this.hudDirty = true;
    this.lightPoolSortDirty = true;
    this.soundscape.playSwitchClick();

    if (riding) {
      this.hud.showToast(
        'All aboard the Winterbahn 1898! Press E anytime to step off.',
        3600,
      );
    } else {
      this.hud.showToast('Stepped off the Winterbahn onto the snowy plaza', 2600);
    }
  }

  private handlePhotoModeChange(photoState: PhotoModeState): void {
    const wasEnabled = this.hudState.photoMode.enabled;
    this.hudState.photoMode = { ...photoState };
    this.hudDirty = true;

    const needDof = this.wantsDofPass();
    if (needDof) {
      this.autofocusFrameCounter = 0;
      if (!this.pipelineWithDof && this.pipelineFallbackTier !== 'direct') {
        const dofPreset = APERTURE_DOF_SETTINGS[photoState.aperture];
        this.curDofFocalLength = this.cinemaDofEnabled
          ? this.cinemaDofFocalLength
          : dofPreset.focalLength;
        this.uDofFocalLength.value = this.curDofFocalLength;
        this.curDofBokehScale = this.cinemaDofEnabled
          ? this.cinemaDofBokehScale
          : dofPreset.bokehScale * 0.25;
        this.uDofBokehScale.value = this.curDofBokehScale;
        this.curDofBlend = this.cinemaDofEnabled ? 1.0 : 0.0;
        this.uDofBlend.value = this.curDofBlend;
        this.buildPostProcessingPipeline('standard');
      }
    } else {
      this.curDofBlend = 0.0;
      this.curDofBokehScale = 0.0;
      this.uDofBlend.value = 0.0;
      this.uDofBokehScale.value = 0.0;
      if (this.pipelineWithDof && this.pipelineFallbackTier !== 'direct') {
        // Tear down 64-tap DepthOfFieldNode immediately when exiting Photo Mode or using f/11
        this.buildPostProcessingPipeline('standard');
      }
    }

    if (photoState.enabled && !wasEnabled) {
      this.hud.showToast(
        `Photo / Drone Mode — ${photoState.focalLength}mm · f/${photoState.aperture} (WASD + Space/Q fly, [ ] Lens, 9/0 DoF)`,
        3800,
      );
    } else if (!photoState.enabled && wasEnabled) {
      this.hud.showToast('Returned to street-level stroll', 2200);
    }
  }

  private handleTrainStateTransitions(event: TrainFrameEvent): void {
    if (
      this.welcomeDismissed &&
      this.prevTrainState !== 'stopped' &&
      event.state === 'stopped'
    ) {
      this.hud.showToast(
        'Winterbahn 1898 has arrived at Platform 1 — Now Boarding!',
        3800,
      );
    }
    this.prevTrainState = event.state;
  }

  private selectMood(mood: TimeMood): void {
    this.ensureAudioUnlocked();
    this.mood = mood;
    this.alpinePanorama?.setMood(mood);
    this.hudState.mood = mood;
    this.hudDirty = true;

    // Pair Blizzard mood automatically with driving snow, and ease back when returning to clear skies
    if (mood === 'blizzard' && this.weather !== 'blizzard') {
      this.weather = 'blizzard';
      this.hudState.weather = this.weather;
      this.soundscape.setWeather(this.weather);
    } else if (mood !== 'blizzard' && this.weather === 'blizzard') {
      this.weather = 'snowfall';
      this.hudState.weather = this.weather;
      this.soundscape.setWeather(this.weather);
    }

    this.soundscape.playSwitchClick();
    this.hud.showToast(`Atmosphere: ${MOOD_PRESETS[mood].label}`);
  }

  private cycleWeather(): void {
    this.ensureAudioUnlocked();
    const idx = WEATHER_CYCLE.indexOf(this.weather);
    this.weather = WEATHER_CYCLE[(idx + 1) % WEATHER_CYCLE.length];
    this.hudState.weather = this.weather;
    this.hudDirty = true;
    this.soundscape.setWeather(this.weather);
    this.soundscape.playSwitchClick();
    this.hud.showToast(`Weather: ${WEATHER_PRESETS[this.weather].label}`);
  }

  private toggleMute(): void {
    this.ensureAudioUnlocked();
    const muted = this.soundscape.toggleMute();
    this.hudState.muted = muted;
    this.hudDirty = true;
    this.hud.showToast(
      muted ? '3D winter soundscape muted' : '3D winter soundscape unmuted',
      2000,
    );
  }

  private toggleMusicMute(): void {
    this.ensureAudioUnlocked();
    const musicMuted = this.soundscape.toggleMusicMuted();
    this.hudState.musicMuted = musicMuted;
    this.hudDirty = true;
    this.hud.showToast(
      musicMuted
        ? 'Christmas music muted (ambient soundscape active)'
        : 'Christmas music resumed',
      2200,
    );
  }

  private cycleChristmasCarol(): void {
    this.ensureAudioUnlocked();
    const title = this.soundscape.nextCarol();
    this.hudState.currentCarol = title;
    this.hudDirty = true;
    this.hud.showToast(`Now Playing: ♪ ${title}`, 2400);
  }

  private stepFocalLength(delta: -1 | 1): void {
    const current = this.controller.getPhotoModeState().focalLength;
    const idx = FOCAL_LENGTHS.indexOf(current);
    const nextIdx = THREE.MathUtils.clamp(idx + delta, 0, FOCAL_LENGTHS.length - 1);
    const nextMm = FOCAL_LENGTHS[nextIdx];
    if (nextMm !== current) {
      this.controller.setFocalLength(nextMm);
      this.soundscape.playSwitchClick();
      this.hud.showToast(`Lens: ${nextMm}mm`, 1600);
    }
  }

  private stepAperture(delta: -1 | 1): void {
    const current = this.controller.getPhotoModeState().aperture;
    const idx = APERTURES.indexOf(current);
    const nextIdx = THREE.MathUtils.clamp(idx + delta, 0, APERTURES.length - 1);
    const nextF = APERTURES[nextIdx];
    if (nextF !== current) {
      this.controller.setAperture(nextF);
      this.soundscape.playSwitchClick();
      this.hud.showToast(`Aperture DoF: f/${nextF}`, 1600);
    }
  }

  private stokeFireAt(pos: THREE.Vector3): void {
    this.particles.boostFirePit(pos);
    this.wonderFx?.stokeFireAt(pos);
    this.emberGlowBoost = Math.min(1.6, this.emberGlowBoost + 1.0);

    // Boost matching fire pit light record
    let nearest: FirePitRecord | null = null;
    let bestDistSq = Infinity;
    for (const pit of this.firePits) {
      const dSq = pit.position.distanceToSquared(pos);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        nearest = pit;
      }
    }
    if (nearest) {
      nearest.boost = 1.25;
      this.lightPoolSortDirty = true;
    }
  }

  private findNearestFirePitPosition(refPos: THREE.Vector3): THREE.Vector3 {
    let best = refPos;
    let bestDistSq = Infinity;
    for (const pit of this.firePits) {
      const dSq = pit.position.distanceToSquared(refPos);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = pit.position;
      }
    }
    return best;
  }

  private buildStationScheduleAnnouncement(): string {
    const state = this.train.getState();
    const remaining = Math.max(0, Math.ceil(this.train.getStationStopRemaining()));

    if (state === 'stopped') {
      return remaining > 0
        ? `Station Bell: Winterbahn boarding at Platform 1 — departs in ${remaining}s!`
        : 'Station Bell: All aboard! Winterbahn departing Platform 1!';
    }
    if (state === 'decelerating') {
      return 'Station Bell: Winterbahn Express pulling into Platform 1 now!';
    }

    const totalLen = this.train.getTotalTrackLength();
    const speed = Math.max(2.2, this.train.getCurrentSpeed());
    const [sx, sy, sz] = this.world.trackData.stationPosition;
    this.train.getHeadlampWorldPose(this.tmpHeadlampPos, this.tmpHeadlampDir);
    const straightDist = Math.hypot(
      this.tmpHeadlampPos.x - sx,
      this.tmpHeadlampPos.y - sy,
      this.tmpHeadlampPos.z - sz,
    );

    if (state === 'accelerating') {
      const fullLoopEta = Math.max(20, Math.round(totalLen / 3.5 + 4));
      return `Station Bell: Winterbahn just departed — next Platform 1 arrival in ~${fullLoopEta}s`;
    }

    // Estimate loop ETA smoothly based on straight distance vs half-perimeter
    const approxArc = Math.min(totalLen * 0.85, Math.max(8, straightDist * 1.45));
    const etaSec = Math.max(5, Math.round(approxArc / speed + 3));
    return `Station Bell: Winterbahn Express on market loop — next arrival in ~${etaSec}s`;
  }

  // ---------------------------------------------------------------------------
  // Setup & Event Helpers
  // ---------------------------------------------------------------------------

  private buildOrnamentPaletteMaterials(): void {
    this.ornamentMaterials = ORNAMENT_PALETTES.map((palette) =>
      palette.colors.map((hex) => this.shaders.createBaubleMaterial(hex, 0.06)),
    );
  }

  private locateTreeStarMesh(): void {
    this.world.marketGroup.traverse((obj) => {
      if (this.treeStarMesh) return;
      const lower = (obj.name ?? '').toLowerCase();
      if (
        lower === 'treestar' ||
        lower === 'herotreestar' ||
        (lower.includes('treestar') && !(obj instanceof THREE.Light))
      ) {
        this.treeStarMesh = obj;
        this.treeStarBaseY = obj.position.y;
      }
    });
  }

  private formatAssetSourceLabel(source: LoadedWorld['source']): string {
    if (source.market === 'glb' && source.train === 'glb') {
      return 'Blender GLB';
    }
    if (source.market === 'glb' || source.train === 'glb') {
      return 'Hybrid GLB';
    }
    return 'Procedural';
  }

  private syncInitialHUDState(): void {
    this.hudState.backend = this.backend;
    this.hudState.assetSource = this.assetSourceLabel;
    this.hudState.mood = this.mood;
    this.hudState.weather = this.weather;
    this.hudState.treeMode = TREE_MODES[this.treeModeIndex].id;
    this.hudState.holdingGluhwein = this.holdingGluhwein;
    this.hudState.ridingTrain = this.controller.isRidingTrain();
    this.hudState.trainState = this.train.getState();
    this.hudState.stationStopRemaining = this.train.getStationStopRemaining();
    this.hudState.photoMode = this.controller.getPhotoModeState();
    this.hudState.focusedInteractable = this.controller.getFocusedInteractable();
    this.hudState.headBobEnabled = this.controller.isHeadBobEnabled();
    this.hudState.muted = this.soundscape.isMuted();
    this.hudState.musicMuted = this.soundscape.isMusicMuted();
    this.hudState.currentCarol = this.soundscape.getCurrentCarolTitle();
    this.hudState.tourActive = this.liveTourActive;
    this.hudState.isLocked = this.controller.isLocked();
    this.hudState.quality = this.qualityPreset;
    this.hudState.renderScale = this.drsScale;
    this.hudDirty = false;
    this.hudTelemetryTimer = 0;
    this.hud.update(this.hudState);
  }

  private updateFpsAndHUD(
    rawDt: number,
    dt: number,
    trainEvent: TrainFrameEvent,
  ): void {
    if (rawDt > 0 && rawDt < 1) {
      this.fpsAccumTime += rawDt;
      this.fpsAccumFrames += 1;
      if (this.fpsAccumTime >= 0.35) {
        const instantFps = this.fpsAccumFrames / this.fpsAccumTime;
        this.smoothedFps = this.smoothedFps * 0.45 + instantFps * 0.55;
        this.fpsAccumTime = 0;
        this.fpsAccumFrames = 0;
      }
    }

    // Detect any discrete state changes immediately (0ms latency)
    const ridingTrain = this.controller.isRidingTrain();
    const focused = this.controller.getFocusedInteractable();
    const isLocked = this.controller.isLocked();

    if (
      trainEvent.state !== this.hudState.trainState ||
      ridingTrain !== this.hudState.ridingTrain ||
      focused !== this.hudState.focusedInteractable ||
      isLocked !== this.hudState.isLocked ||
      this.qualityPreset !== this.hudState.quality
    ) {
      this.hudState.trainState = trainEvent.state;
      this.hudState.ridingTrain = ridingTrain;
      this.hudState.focusedInteractable = focused;
      this.hudState.isLocked = isLocked;
      this.hudState.quality = this.qualityPreset;
      this.hudDirty = true;
    }

    // Throttle routine telemetry (fps, stationStopRemaining, renderScale) to ~10 Hz
    this.hudTelemetryTimer += dt;
    const telemetryDue = this.hudTelemetryTimer >= HUD_TELEMETRY_INTERVAL_S;
    if (!this.hudDirty && !telemetryDue) {
      return;
    }

    if (telemetryDue) {
      this.hudTelemetryTimer = 0;
    }
    this.hudDirty = false;

    this.hudState.fps = this.smoothedFps;
    this.hudState.stationStopRemaining = trainEvent.stationStopRemaining;
    this.hudState.renderScale = this.drsScale;
    this.hud.update(this.hudState);
  }

  private ensureAudioUnlocked(): void {
    if (!this.soundscape) return;
    this.audioGestureUnlocked = true;
    void this.soundscape.unlock();
  }

  private readonly handleResize = (): void => {
    if (this.disposed) return;
    const width = Math.max(window.innerWidth, 1);
    const height = Math.max(window.innerHeight, 1);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.applyEffectivePixelRatio(true);
  };

  private readonly handleGlobalKeyDown = (e: KeyboardEvent): void => {
    if (this.disposed || isEditableElement(e.target)) return;
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;

    if (!this.audioGestureUnlocked) {
      this.ensureAudioUnlocked();
    }

    // Escape cleanly exits Live Cinematic Tour Mode when active
    if (e.code === 'Escape' && this.liveTourActive) {
      e.preventDefault();
      this.stopLiveTour(true);
      return;
    }

    // Atmosphere moods (1 / 2 / 3)
    if (e.code === 'Digit1') {
      this.selectMood('blue-hour');
      return;
    }
    if (e.code === 'Digit2') {
      this.selectMood('deep-night');
      return;
    }
    if (e.code === 'Digit3') {
      this.selectMood('blizzard');
      return;
    }

    // Cycle snowfall weather (C)
    if (e.code === 'KeyC') {
      this.cycleWeather();
      return;
    }

    // Launch Christmas Eve Aerial Fireworks (F)
    if (e.code === 'KeyF' && this.welcomeDismissed) {
      this.launchFireworks();
      return;
    }

    // Toggle Live 7-Act Cinematic Tour Mode (T)
    if (e.code === 'KeyT' && this.welcomeDismissed && !this.cinemaCaptureMode) {
      this.toggleLiveTour();
      return;
    }

    // Toss playful snowball (G) when strolling (not welcome, not Photo/Tour mode)
    if (
      e.code === 'KeyG' &&
      this.welcomeDismissed &&
      !this.liveTourActive &&
      !this.hudState.photoMode.enabled &&
      !this.cinemaCaptureMode
    ) {
      this.tossSnowball();
      return;
    }

    // Sip hot spiced Glühwein (R) when holding mug (not welcome, not Photo/Tour mode)
    if (
      e.code === 'KeyR' &&
      this.welcomeDismissed &&
      this.holdingGluhwein &&
      !this.liveTourActive &&
      !this.hudState.photoMode.enabled &&
      !this.cinemaCaptureMode
    ) {
      this.sipGluhwein();
      return;
    }

    // Cycle quality preset (Q) — yield Q to drone descent while in Photo Mode
    if (e.code === 'KeyQ' && !this.hudState.photoMode.enabled) {
      this.cycleQualityPreset();
      return;
    }

    // Toggle walking head-bob (H)
    if (e.code === 'KeyH') {
      this.controller.toggleHeadBob();
      return;
    }

    // Cycle Christmas carol music track (N)
    if (e.code === 'KeyN') {
      this.cycleChristmasCarol();
      return;
    }

    // Mute / unmute Christmas music (Shift+M) or master 3D soundscape (M)
    if (e.code === 'KeyM') {
      if (e.shiftKey) {
        this.toggleMusicMute();
      } else {
        this.toggleMute();
      }
      return;
    }

    // Toggle controls help legend (? or Tab)
    if (e.key === '?' || e.code === 'Tab') {
      e.preventDefault();
      this.hud.toggleHelp();
      return;
    }

    // Photo Mode postcard capture (K) & lens / aperture shortcuts ([ / ] or 7 / 8 / 9 / 0)
    if (this.controller.getPhotoModeState().enabled) {
      if (e.code === 'KeyK') {
        e.preventDefault();
        this.capturePhotoPostcard();
        return;
      }
      if (e.code === 'BracketLeft') {
        e.preventDefault();
        if (e.shiftKey) {
          this.stepAperture(-1);
        } else {
          this.stepFocalLength(-1);
        }
        return;
      }
      if (e.code === 'BracketRight') {
        e.preventDefault();
        if (e.shiftKey) {
          this.stepAperture(1);
        } else {
          this.stepFocalLength(1);
        }
        return;
      }
      if (e.code === 'Digit7') {
        this.stepFocalLength(-1);
        return;
      }
      if (e.code === 'Digit8') {
        this.stepFocalLength(1);
        return;
      }
      if (e.code === 'Digit9' || e.code === 'Minus') {
        this.stepAperture(-1);
        return;
      }
      if (e.code === 'Digit0' || e.code === 'Equal') {
        this.stepAperture(1);
      }
    }
  };

  private readonly handleCanvasDoubleClick = (): void => {
    if (
      this.disposed ||
      !this.welcomeDismissed ||
      this.cinemaCaptureMode ||
      this.liveTourActive
    ) {
      return;
    }
    this.ensureAudioUnlocked();
    if (!this.controller.isLocked()) {
      this.controller.lock();
    }
  };

  private readonly handleFirstPointerUnlock = (): void => {
    if (!this.audioGestureUnlocked) {
      this.ensureAudioUnlocked();
    }
  };

  private bindGlobalListeners(): void {
    window.addEventListener('resize', this.handleResize);
    window.addEventListener('keydown', this.handleGlobalKeyDown);
    this.canvas.addEventListener('dblclick', this.handleCanvasDoubleClick);
    window.addEventListener('pointerdown', this.handleFirstPointerUnlock, {
      passive: true,
    });
  }

  private unbindGlobalListeners(): void {
    window.removeEventListener('resize', this.handleResize);
    window.removeEventListener('keydown', this.handleGlobalKeyDown);
    this.canvas.removeEventListener('dblclick', this.handleCanvasDoubleClick);
    window.removeEventListener('pointerdown', this.handleFirstPointerUnlock);
  }
}
