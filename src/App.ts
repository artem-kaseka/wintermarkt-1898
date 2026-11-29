import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  clamp,
  color,
  dot,
  float,
  fract,
  length,
  max,
  mix,
  mrt,
  mx_noise_float,
  normalView,
  normalWorld,
  normalize,
  output,
  pass,
  positionLocal,
  positionWorld,
  pow,
  screenUV,
  sin,
  smoothstep,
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
  RendererBackend,
  TimeMood,
  TrainFrameEvent,
  TrainState,
  TreeLightMode,
  TSLShaderBundle,
  WeatherIntensity,
} from './types/MarketTypes';
import { createTSLShaderBundle } from './materials/TSLShaders';
import { loadWintermarktWorld } from './world/MarketLoader';
import { SteamTrainController } from './world/SteamTrainController';
import { FirstPersonController } from './player/FirstPersonController';
import { WinterSoundscape } from './audio/WinterSoundscape';
import { WinterParticles } from './effects/WinterParticles';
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
    fogColor: new THREE.Color('#192942'),
    fogDensity: 0.0082,
    moonColor: new THREE.Color('#a8c7f0'),
    moonIntensity: 1.38,
    hemiSky: new THREE.Color('#243c63'),
    hemiGround: new THREE.Color('#2b1a10'),
    hemiIntensity: 0.88,
    envIntensity: 0.78,
    ambientTint: new THREE.Color('#7ca0d4'),
    fairyIntensity: 1.85,
    windowWarmth: 1.25,
    snowSparkle: 1.18,
    snowCoverage: 0.78,
    starVisibility: 0.74,
    bloomStrength: 0.46,
    exposure: 1.08,
  },
  'deep-night': {
    label: 'Deep Alpine Night',
    moodMix: [0, 1, 0],
    fogColor: new THREE.Color('#0a1222'),
    fogDensity: 0.0098,
    moonColor: new THREE.Color('#86aae2'),
    moonIntensity: 0.96,
    hemiSky: new THREE.Color('#13213b'),
    hemiGround: new THREE.Color('#24150c'),
    hemiIntensity: 0.56,
    envIntensity: 0.56,
    ambientTint: new THREE.Color('#5a7db8'),
    fairyIntensity: 2.12,
    windowWarmth: 1.48,
    snowSparkle: 1.32,
    snowCoverage: 0.82,
    starVisibility: 1.0,
    bloomStrength: 0.55,
    exposure: 1.04,
  },
  blizzard: {
    label: 'Heavy Alpine Blizzard',
    moodMix: [0, 0, 1],
    fogColor: new THREE.Color('#223044'),
    fogDensity: 0.0195,
    moonColor: new THREE.Color('#96aecb'),
    moonIntensity: 0.76,
    hemiSky: new THREE.Color('#2c3c54'),
    hemiGround: new THREE.Color('#281c14'),
    hemiIntensity: 0.94,
    envIntensity: 0.66,
    ambientTint: new THREE.Color('#879eb8'),
    fairyIntensity: 1.98,
    windowWarmth: 1.42,
    snowSparkle: 0.82,
    snowCoverage: 0.98,
    starVisibility: 0.06,
    bloomStrength: 0.52,
    exposure: 1.02,
  },
};

interface WeatherPreset {
  label: string;
  windStrength: number;
  fogDelta: number;
  snowCoverageBoost: number;
  headlampConeOpacity: number;
}

const WEATHER_PRESETS: Record<WeatherIntensity, WeatherPreset> = {
  calm: {
    label: 'Calm Crisp Air',
    windStrength: 0.16,
    fogDelta: -0.0016,
    snowCoverageBoost: -0.04,
    headlampConeOpacity: 0.075,
  },
  snowfall: {
    label: 'Gentle Snowfall',
    windStrength: 0.42,
    fogDelta: 0.0014,
    snowCoverageBoost: 0.02,
    headlampConeOpacity: 0.115,
  },
  blizzard: {
    label: 'Driving Blizzard',
    windStrength: 1.42,
    fogDelta: 0.0112,
    snowCoverageBoost: 0.14,
    headlampConeOpacity: 0.175,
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
  { name: 'Cozy Candle', intensityScale: 1.0, colorHex: 0xffbf5e },
  { name: 'Radiant Starlight', intensityScale: 1.85, colorHex: 0xffe4a8 },
  { name: 'Festive Pulse', intensityScale: 1.45, colorHex: 0xffcf78 },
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

const POOLED_FIRE_LIGHT_COUNT = 4;
const POOLED_STREET_LIGHT_COUNT = 4;
const STAR_COUNT = 1_400;

interface ManagedPointLight {
  light: THREE.PointLight;
  worldPos: THREE.Vector3;
  baseIntensity: number;
  baseColor: THREE.Color;
  phase: number;
  role: 'stall' | 'stall5' | 'station' | 'street' | 'tree-star';
}

interface FirePitRecord {
  position: THREE.Vector3;
  phase: number;
  boost: number;
}

interface StreetLampAnchor {
  position: THREE.Vector3;
  baseIntensity: number;
  baseColor: THREE.Color;
  phase: number;
}

type PostPipelineTier = 'full' | 'lean' | 'direct';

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
  private train!: SteamTrainController;
  private controller!: FirstPersonController;
  private soundscape!: WinterSoundscape;
  private particles!: WinterParticles;
  private hud!: HUD;

  // Post-processing state & TSL uniforms
  private renderPipeline: THREE.RenderPipeline | null = null;
  private pipelineTier: PostPipelineTier = 'full';
  private readonly uBloomStrength = uniform(0.46);
  private readonly uDofFocusDistance = uniform(12.5);
  private readonly uDofFocalLength = uniform(8.2);
  private readonly uDofBokehScale = uniform(0.0);
  private readonly uDofBlend = uniform(0.0);
  private readonly uVignetteStrength = uniform(0.24);
  private readonly uGrainTime = uniform(0.0);

  // Environment, sky, stars & mountains
  private envRenderTarget: THREE.RenderTarget | null = null;
  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly ownedMaterials: THREE.Material[] = [];
  private readonly uStarCamRight = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uStarCamUp = uniform(new THREE.Vector3(0, 1, 0));
  private readonly uStarVisibility = uniform(0.74);

  // Key, locomotive & pooled local lights
  private moonLight!: THREE.DirectionalLight;
  private hemiLight!: THREE.HemisphereLight;
  private headlampSpot!: THREE.SpotLight;
  private headlampTarget!: THREE.Object3D;
  private headlampConeMesh!: THREE.Mesh;
  private readonly uHeadlampConeOpacity = uniform(0.115);
  private fireboxLight!: THREE.PointLight;

  private readonly managedLights: ManagedPointLight[] = [];
  private readonly pooledFireLights: THREE.PointLight[] = [];
  private readonly firePits: FirePitRecord[] = [];
  private readonly pooledStreetLights: THREE.PointLight[] = [];
  private readonly streetLampAnchors: StreetLampAnchor[] = [];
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
  private curVignetteStrength = 0.24;
  private curBloomStrength = 0.46;
  private curHeadlampConeOpacity = 0.115;

  // Autofocus & frame telemetry
  private readonly raycaster = new THREE.Raycaster();
  private readonly centerNdc = new THREE.Vector2(0, 0);
  private autofocusFrameCounter = 0;
  private targetFocusDistance = 12.5;

  private rafId: number | null = null;
  private lastTimeMs = 0;
  private elapsedSeconds = 0;
  private fpsAccumTime = 0;
  private fpsAccumFrames = 0;
  private smoothedFps = 60;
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
  private readonly tmpCamRight = new THREE.Vector3();
  private readonly tmpCamUp = new THREE.Vector3();
  private readonly tmpCamBack = new THREE.Vector3();
  private readonly tmpColorA = new THREE.Color();
  private readonly tmpColorB = new THREE.Color();
  private readonly tmpSortIndices: number[] = [];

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
    isLocked: false,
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
        this.controller?.togglePhotoMode();
      },
      onSelectFocalLength: (mm) => {
        this.controller?.setFocalLength(mm);
      },
      onSelectAperture: (fStop) => {
        this.controller?.setAperture(fStop);
      },
      onToggleMute: () => this.toggleMute(),
    });
    this.hud.showWelcome(true);
    this.hud.setLoading('Initializing Three.js WebGPU renderer...');

    // 2. Initialize WebGPURenderer (with automatic WebGL2 fallback)
    this.renderer = new THREE.WebGPURenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = MOOD_PRESETS[this.mood].exposure;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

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
    this.buildStarfieldDome();

    // 7. Load Blender GLB world or seamless procedural fallback
    this.world = await loadWintermarktWorld(this.shaders, {
      onProgress: (stage) => this.hud.setLoading(stage),
    });
    this.scene.add(this.world.marketGroup);
    this.scene.add(this.world.trainSockets.root);

    this.assetSourceLabel = this.formatAssetSourceLabel(this.world.source);
    this.locateTreeStarMesh();

    // 8. Setup shadowed key, locomotive, and pooled plaza lighting rig
    this.setupLightingRig();

    // 9. Initialize Winterbahn 1898 steam locomotive controller
    this.train = new SteamTrainController(
      this.world.trainSockets,
      this.world.trackData,
    );
    this.prevTrainState = this.train.getState();

    // 10. Initialize GPU snowfall, locomotive steam plumes, cocoa wisps & embers
    this.hud.setLoading('Igniting fire baskets & winter snowfall...');
    this.particles = new WinterParticles({
      uniforms: this.shaders.uniforms,
      firePitPositions: this.world.firePitPositions,
      cocoaSteamPositions: this.world.cocoaSteamPositions,
      treePosition: this.world.treePosition,
    });
    this.scene.add(this.particles.group);

    // 11. Initialize spatial 3D Web Audio soundscape
    this.soundscape = new WinterSoundscape();
    this.soundscape.configureSceneSources(
      this.world.treePosition,
      this.world.firePitPositions,
    );
    this.soundscape.setWeather(this.weather);

    // 12. Initialize first-person / rideable-train / photo-drone controller
    this.controller = new FirstPersonController(
      this.camera,
      this.canvas,
      this.world,
      this.train,
      {
        onFootstep: (event) => this.soundscape.playFootstep(event),
        onInteract: (target) => this.handleInteract(target),
        onFocusChange: (target) => {
          this.hudState.focusedInteractable = target;
        },
        onLockChange: (locked) => {
          this.hudState.isLocked = locked;
        },
        onRideChange: (riding) => this.handleRideChange(riding),
        onPhotoModeChange: (photoState) => this.handlePhotoModeChange(photoState),
        onHeadBobChange: (enabled) => {
          this.hudState.headBobEnabled = enabled;
          this.hud.showToast(
            enabled ? 'Walking head-bob enabled' : 'Walking head-bob disabled',
            2000,
          );
        },
      },
    );

    // 13. Build resilient node-based RenderPipeline (GTAO + Bloom + Photo DoF + Vignette/Grain)
    this.hud.setLoading('Configuring TSL post-processing pipeline...');
    this.buildPostProcessingPipeline('full');

    // Sync initial transforms & uniforms before first visible frame
    this.syncInitialHUDState();
    this.syncLocomotiveLightsAndUniforms(0, 0);
    this.bindGlobalListeners();

    // Mark loading finished so "Click to Enter Market" activates smoothly
    this.hud.setLoading(null);

    // Start live animation loop immediately behind the frosted welcome card
    this.lastTimeMs = performance.now();
    this.rafId = window.requestAnimationFrame(this.animate);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    this.unbindGlobalListeners();

    this.controller?.dispose();
    this.train?.dispose();
    this.particles?.dispose();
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

    // Paint an equirectangular winter twilight gradient with subtle warm market horizon glow
    const w = 256;
    const h = 128;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');

    if (ctx) {
      const skyGrad = ctx.createLinearGradient(0, 0, 0, h);
      skyGrad.addColorStop(0.0, '#101d34');
      skyGrad.addColorStop(0.32, '#182942');
      skyGrad.addColorStop(0.47, '#283d5e');
      skyGrad.addColorStop(0.54, '#6e472c');
      skyGrad.addColorStop(0.61, '#3d281b');
      skyGrad.addColorStop(1.0, '#121826');
      ctx.fillStyle = skyGrad;
      ctx.fillRect(0, 0, w, h);

      // Subtle warm golden market glow patches along lower horizon for lively bauble/brass reflections
      const stallOrbCount = 8;
      for (let i = 0; i < stallOrbCount; i++) {
        const cx = ((i + 0.5) / stallOrbCount) * w;
        const cy = h * 0.54 + Math.sin(i * 1.9) * 4;
        const r = 22;
        const orb = ctx.createRadialGradient(cx, cy, 1, cx, cy, r);
        orb.addColorStop(0, 'rgba(255, 198, 114, 0.85)');
        orb.addColorStop(0.45, 'rgba(255, 155, 66, 0.38)');
        orb.addColorStop(1, 'rgba(255, 155, 66, 0)');
        ctx.fillStyle = orb;
        ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
      }

      // Cool moonlit specular key in upper sky
      const moonGrad = ctx.createRadialGradient(w * 0.34, h * 0.22, 1, w * 0.34, h * 0.22, 24);
      moonGrad.addColorStop(0, 'rgba(218, 236, 255, 0.92)');
      moonGrad.addColorStop(0.4, 'rgba(155, 192, 240, 0.35)');
      moonGrad.addColorStop(1, 'rgba(155, 192, 240, 0)');
      ctx.fillStyle = moonGrad;
      ctx.fillRect(w * 0.34 - 24, h * 0.22 - 24, 48, 48);
    }

    const envTex = new THREE.CanvasTexture(canvas);
    envTex.colorSpace = THREE.SRGBColorSpace;
    envTex.needsUpdate = true;

    const domeGeo = new THREE.SphereGeometry(32, 24, 16);
    const domeMat = new THREE.MeshBasicMaterial({
      map: envTex,
      side: THREE.BackSide,
    });
    const domeMesh = new THREE.Mesh(domeGeo, domeMat);
    envScene.add(domeMesh);

    // Add HDR warm accent lamps inside the PMREM scene so metallic & glass speculars pop cleanly
    const orbGeo = new THREE.SphereGeometry(1.4, 10, 8);
    const warmOrbMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(2.2, 1.45, 0.72),
    });
    for (let i = 0; i < 6; i++) {
      const angle = (i / 6) * Math.PI * 2 + 0.3;
      const orb = new THREE.Mesh(orbGeo, warmOrbMat);
      orb.position.set(Math.cos(angle) * 18, -1.6, Math.sin(angle) * 18);
      envScene.add(orb);
    }

    const moonOrbMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(1.75, 2.05, 2.55),
    });
    const moonOrb = new THREE.Mesh(orbGeo, moonOrbMat);
    moonOrb.position.set(-10, 21, -14);
    envScene.add(moonOrb);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    try {
      this.envRenderTarget = pmrem.fromScene(envScene, 0.04);
      this.scene.environment = this.envRenderTarget.texture;
      this.scene.environmentIntensity = MOOD_PRESETS[this.mood].envIntensity;
    } catch (err) {
      console.warn('[Wintermarkt] PMREM environment skipped:', err);
    } finally {
      pmrem.dispose();
      domeGeo.dispose();
      domeMat.dispose();
      orbGeo.dispose();
      warmOrbMat.dispose();
      moonOrbMat.dispose();
      envTex.dispose();
    }
  }

  private buildSkyDome(): void {
    const geo = new THREE.SphereGeometry(240, 40, 24);
    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WintermarktSkyDomeTSL';
    mat.side = THREE.BackSide;
    mat.depthWrite = false;
    mat.fog = false;

    const dir = normalize(positionLocal);
    const elev = clamp(dir.y, -0.25, 1.0);
    const horizonT = smoothstep(-0.08, 0.56, elev);
    const zenithT = smoothstep(0.18, 0.92, elev);

    // Blue-Hour Twilight palette
    const bhHorizon = color('#304a72').rgb;
    const bhMid = color('#192f54').rgb;
    const bhZenith = color('#0c1830').rgb;
    const bhSky = mix(mix(bhHorizon, bhMid, horizonT), bhZenith, zenithT);

    // Deep Alpine Night palette
    const dnHorizon = color('#14223a').rgb;
    const dnMid = color('#0a1326').rgb;
    const dnZenith = color('#040710').rgb;
    const dnSky = mix(mix(dnHorizon, dnMid, horizonT), dnZenith, zenithT);

    // Heavy Blizzard overcast sky with swirling storm cloud bands
    const bzHorizon = color('#34455b').rgb;
    const bzMid = color('#233248').rgb;
    const bzZenith = color('#152032').rgb;
    const cloudSamplePos = vec3(
      dir.x.mul(3.6).add(this.shaders.uniforms.time.mul(0.055)),
      dir.y.mul(5.2),
      dir.z.mul(3.6).add(this.shaders.uniforms.time.mul(0.032)),
    );
    const stormCloud = mx_noise_float(cloudSamplePos).mul(0.5).add(0.5);
    const bzSky = mix(mix(bzHorizon, bzMid, horizonT), bzZenith, zenithT).mul(
      float(0.84).add(stormCloud.mul(0.32)),
    );

    const moodWeights = this.shaders.uniforms.moodMix;
    const baseSky = bhSky
      .mul(moodWeights.x)
      .add(dnSky.mul(moodWeights.y))
      .add(bzSky.mul(moodWeights.z));

    // Cozy warm market-town skyglow wrapping softly along the lowest horizon band
    const villageBand = float(1.0).sub(smoothstep(-0.04, 0.24, elev));
    const villageGlowColor = mix(
      color('#69412b').rgb,
      color('#4a3122').rgb,
      moodWeights.y,
    );
    const withVillageGlow = baseSky.add(villageGlowColor.mul(villageBand).mul(0.52));

    // Soft silver-blue moonlight halo & crisp lunar disc (veiled during heavy blizzard)
    const moonDir = normalize(this.shaders.uniforms.moonDirection);
    const moonDot = max(dot(dir, moonDir), 0.0);
    const clearSkyFactor = float(1.0).sub(moodWeights.z.mul(0.88));
    const moonHalo = pow(moonDot, 16.0).mul(0.24).add(pow(moonDot, 110.0).mul(0.45));
    const moonDisc = smoothstep(0.9985, 0.9994, moonDot).mul(1.65);
    const moonRadiance = color('#d2e6ff')
      .rgb.mul(moonHalo.add(moonDisc))
      .mul(clearSkyFactor);

    mat.colorNode = withVillageGlow.add(moonRadiance);

    const skyMesh = new THREE.Mesh(geo, mat);
    skyMesh.name = 'AlpineSkyDome';
    skyMesh.frustumCulled = false;
    skyMesh.renderOrder = -10;
    this.scene.add(skyMesh);

    this.ownedGeometries.push(geo);
    this.ownedMaterials.push(mat);
  }

  private buildAlpineMountainRing(): void {
    // Two concentric procedural snow-dusted Alpine ridge rings behind the town rooftops
    const buildRidgeMesh = (
      name: string,
      innerRadius: number,
      peakRadius: number,
      outerRadius: number,
      baseHeight: number,
      peakScale: number,
      seedOffset: number,
      radialSegments: number,
    ): THREE.Mesh => {
      const rings = 5;
      const ringFractions = [0.0, 0.26, 0.52, 0.78, 1.0];
      const positions: number[] = [];
      const colors: number[] = [];
      const indices: number[] = [];

      const ridgeHeight = (theta: number, frac: number): number => {
        // Ridged multifractal harmonic alpine skyline profile
        const h1 = 1 - Math.abs(Math.sin(theta * 3.0 + 0.4 + seedOffset));
        const h2 = 1 - Math.abs(Math.sin(theta * 7.0 - 1.1 + seedOffset * 1.7));
        const h3 = 1 - Math.abs(Math.cos(theta * 13.0 + 2.3 + seedOffset * 0.6));
        const h4 = 0.5 + 0.5 * Math.sin(theta * 21.0 + seedOffset * 2.4);

        const rawPeak =
          Math.pow(h1, 1.55) * 0.52 +
          Math.pow(h2, 1.8) * 0.3 +
          Math.pow(h3, 2.0) * 0.14 +
          h4 * 0.06;

        // Bell profile across cross-section: ground -> foothills -> sharp ridge -> outer slope
        const crossProfile =
          frac === 0
            ? 0
            : frac === 0.26
              ? 0.42
              : frac === 0.52
                ? 1.0
                : frac === 0.78
                  ? 0.58
                  : 0.02;

        // Add slight angular ridge jitter on inner/mid slopes so faces catch moonlight crisply
        const shoulderJitter =
          frac === 0.26 || frac === 0.78
            ? 0.85 + 0.3 * Math.sin(theta * 11.0 + frac * 9.0 + seedOffset)
            : 1.0;

        return -2.5 + (baseHeight + rawPeak * peakScale) * crossProfile * shoulderJitter;
      };

      const rockColor = new THREE.Color('#1d2738');
      const snowColor = new THREE.Color('#c8daf0');
      const tempCol = new THREE.Color();

      for (let r = 0; r < rings; r++) {
        const frac = ringFractions[r];
        const baseRad =
          frac <= 0.52
            ? THREE.MathUtils.lerp(innerRadius, peakRadius, frac / 0.52)
            : THREE.MathUtils.lerp(peakRadius, outerRadius, (frac - 0.52) / 0.48);

        for (let s = 0; s <= radialSegments; s++) {
          const u = s / radialSegments;
          const theta = u * Math.PI * 2;
          const radWobble =
            Math.sin(theta * 5.0 + seedOffset) * 4.5 +
            Math.cos(theta * 11.0 - seedOffset) * 2.2;
          const rad = baseRad + radWobble * (frac > 0 && frac < 1 ? 1 : 0.4);
          const y = ridgeHeight(theta, frac);

          positions.push(Math.cos(theta) * rad, y, Math.sin(theta) * rad);

          const snowFactor = smoothstepJS(baseHeight * 0.45, baseHeight + peakScale * 0.72, y);
          tempCol.copy(rockColor).lerp(snowColor, snowFactor * 0.88);
          colors.push(tempCol.r, tempCol.g, tempCol.b);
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

      const mat = new THREE.MeshStandardNodeMaterial();
      mat.name = `${name}Material`;
      mat.roughness = 0.86;
      mat.metalness = 0.02;
      mat.fog = true;

      const vCol = vertexColor().rgb;
      const slopeSnow = smoothstep(0.32, 0.78, normalWorld.y);
      const heightSnow = smoothstep(10.0, 32.0, positionWorld.y);
      const snowBlend = clamp(
        slopeSnow.mul(0.62).add(heightSnow.mul(0.55)).mul(this.shaders.uniforms.snowCoverage),
        0.0,
        1.0,
      );
      const crispAlpineSnow = color('#d2e3f7').rgb;
      mat.colorNode = mix(vCol, crispAlpineSnow, snowBlend.mul(0.85));

      // Subtle cool moonlit ridge sheen so peaks read crisply against the night sky
      const moonDir = normalize(this.shaders.uniforms.moonDirection);
      const moonCatch = max(dot(normalWorld, moonDir), 0.0);
      mat.emissiveNode = this.shaders.uniforms.ambientTint.rgb
        .mul(snowBlend)
        .mul(float(0.06).add(moonCatch.mul(0.14)));

      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = name;
      mesh.castShadow = false;
      mesh.receiveShadow = false;

      this.ownedGeometries.push(geo);
      this.ownedMaterials.push(mat);
      return mesh;
    };

    const innerRidge = buildRidgeMesh(
      'AlpineFoothillRing',
      92,
      108,
      126,
      10,
      24,
      0.5,
      96,
    );
    const outerRidge = buildRidgeMesh(
      'AlpineSummitRing',
      122,
      142,
      166,
      22,
      46,
      2.15,
      112,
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
    const starGlow = pow(clamp(float(1.0).sub(d), 0.0, 1.0), 2.8);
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
  // Shadowed Key, Locomotive & Pooled Local Lighting Rig
  // ---------------------------------------------------------------------------

  private setupLightingRig(): void {
    const initialMood = MOOD_PRESETS[this.mood];

    // 1. Moonlight DirectionalLight (2048x2048 soft shadows across 60m plaza)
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
    this.moonLight.shadow.mapSize.set(2048, 2048);
    this.moonLight.shadow.camera.left = -34;
    this.moonLight.shadow.camera.right = 34;
    this.moonLight.shadow.camera.top = 34;
    this.moonLight.shadow.camera.bottom = -34;
    this.moonLight.shadow.camera.near = 6;
    this.moonLight.shadow.camera.far = 115;
    this.moonLight.shadow.bias = -0.0004;
    this.moonLight.shadow.normalBias = 0.035;
    this.scene.add(this.moonLight);

    // 2. HemisphereLight (cold twilight sky vs warm hearth cobblestone bounce)
    this.hemiLight = new THREE.HemisphereLight(
      initialMood.hemiSky.getHex(),
      initialMood.hemiGround.getHex(),
      initialMood.hemiIntensity,
    );
    this.hemiLight.name = 'WinterHemisphereLight';
    this.scene.add(this.hemiLight);

    // 3. Moving Locomotive Headlamp SpotLight (shadow-casting, warm 2600K) + volumetric cone
    this.headlampSpot = new THREE.SpotLight(
      0xffd59a,
      62,
      38,
      Math.PI / 5.2,
      0.54,
      1.5,
    );
    this.headlampSpot.name = 'LocomotiveHeadlampSpot';
    this.headlampSpot.castShadow = true;
    this.headlampSpot.shadow.mapSize.set(1024, 1024);
    this.headlampSpot.shadow.camera.near = 0.45;
    this.headlampSpot.shadow.camera.far = 38;
    this.headlampSpot.shadow.bias = -0.0006;
    this.headlampSpot.shadow.normalBias = 0.028;

    this.headlampTarget = new THREE.Object3D();
    this.headlampTarget.name = 'LocomotiveHeadlampTarget';
    this.scene.add(this.headlampSpot, this.headlampTarget);
    this.headlampSpot.target = this.headlampTarget;

    // Subtle additive volumetric headlamp beam cone mesh
    const coneLen = 13.5;
    const coneGeo = new THREE.CylinderGeometry(0.14, 2.7, coneLen, 24, 1, true);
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
    const startSoft = smoothstep(0.0, 0.07, along);
    const endFade = pow(float(1.0).sub(along), 1.85);
    // Soft fresnel grazing-edge fade so volumetric cone never shows sharp silhouette edges
    const viewDir = normalize(vec3(0.0, 0.0, 1.0));
    const edgeSoft = pow(abs(dot(normalize(normalView), viewDir)), 1.35);
    const beamAlpha = startSoft
      .mul(endFade)
      .mul(edgeSoft)
      .mul(this.uHeadlampConeOpacity);

    coneMat.colorNode = color('#ffd99a').rgb.mul(float(1.35));
    coneMat.opacityNode = clamp(beamAlpha, 0.0, 0.35);

    this.headlampConeMesh = new THREE.Mesh(coneGeo, coneMat);
    this.headlampConeMesh.name = 'LocomotiveHeadlampBeamCone';
    this.headlampConeMesh.frustumCulled = false;
    this.headlampConeMesh.renderOrder = 2;
    this.scene.add(this.headlampConeMesh);
    this.ownedGeometries.push(coneGeo);
    this.ownedMaterials.push(coneMat);

    // 4. Moving Locomotive Firebox PointLight
    this.fireboxLight = new THREE.PointLight(0xff6b1c, 11, 9.5, 1.75);
    this.fireboxLight.name = 'LocomotiveFireboxLight';
    this.fireboxLight.castShadow = false;
    this.scene.add(this.fireboxLight);

    // 5. Register & pool world plaza lights cleanly BEFORE first render
    //    (keeping visible light set constant prevents runtime shader recompiles!)
    this.world.marketGroup.updateMatrixWorld(true);

    if (this.world.treeStarLight) {
      this.managedLights.push({
        light: this.world.treeStarLight,
        worldPos: this.world.treeStarLight.getWorldPosition(new THREE.Vector3()),
        baseIntensity: this.world.treeStarLight.intensity,
        baseColor: this.world.treeStarLight.color.clone(),
        phase: 0.4,
        role: 'tree-star',
      });
    }

    this.world.stallLights.forEach((light, idx) => {
      this.managedLights.push({
        light,
        worldPos: light.getWorldPosition(new THREE.Vector3()),
        baseIntensity: light.intensity,
        baseColor: light.color.clone(),
        phase: idx * 1.41 + 0.7,
        role: 'stall',
      });
    });

    // Classify world.lanternLights: reclaim individual fire lights into our 4 pooled fire lights,
    // keep Stall 5 brass star lanterns & station canopy light, and pool streetlamp lights cleanly
    let streetIdx = 0;
    let stall5Idx = 0;

    for (const light of this.world.lanternLights) {
      const lower = (light.name ?? '').toLowerCase();
      const worldPos = light.getWorldPosition(new THREE.Vector3());

      if (
        lower.includes('fire') ||
        lower.includes('brazier') ||
        lower.includes('pit')
      ) {
        // Detach per-pit light so our 4 pooled fire-basket PointLights drive all pits efficiently
        light.parent?.remove(light);
        continue;
      }

      if (lower.includes('stall5') || lower.includes('lanternlight')) {
        this.managedLights.push({
          light,
          worldPos,
          baseIntensity: light.intensity,
          baseColor: light.color.clone(),
          phase: stall5Idx++ * 1.15,
          role: 'stall5',
        });
        continue;
      }

      if (lower.includes('station')) {
        this.managedLights.push({
          light,
          worldPos,
          baseIntensity: light.intensity,
          baseColor: light.color.clone(),
          phase: 2.3,
          role: 'station',
        });
        continue;
      }

      // Streetlamp light: pool nearest 4 if more than 4 exist
      this.streetLampAnchors.push({
        position: worldPos,
        baseIntensity: light.intensity,
        baseColor: light.color.clone(),
        phase: streetIdx * 1.73,
      });

      if (this.pooledStreetLights.length < POOLED_STREET_LIGHT_COUNT) {
        this.pooledStreetLights.push(light);
      } else {
        light.parent?.remove(light);
      }
      streetIdx++;
    }

    // Build fire pit records from world.firePitPositions and mount 4 pooled fire-basket PointLights
    this.world.firePitPositions.forEach((pos, idx) => {
      this.firePits.push({
        position: pos.clone(),
        phase: idx * 1.93 + 0.5,
        boost: 0,
      });
    });

    const firePoolSize = Math.min(
      POOLED_FIRE_LIGHT_COUNT,
      Math.max(1, this.firePits.length),
    );
    for (let i = 0; i < firePoolSize; i++) {
      const pl = new THREE.PointLight(0xff7426, 13.5, 12.5, 1.65);
      pl.name = `PooledFireBasketLight_${i + 1}`;
      pl.castShadow = false;
      const initialPos = this.firePits[i]?.position;
      if (initialPos) {
        pl.position.set(initialPos.x, initialPos.y + 0.42, initialPos.z);
      }
      this.scene.add(pl);
      this.pooledFireLights.push(pl);
    }
  }

  // ---------------------------------------------------------------------------
  // Node-Based Post-Processing Pipeline (RenderPipeline + Graceful Fallback)
  // ---------------------------------------------------------------------------

  private buildPostProcessingPipeline(tier: PostPipelineTier): void {
    this.disposeRenderPipeline();
    this.pipelineTier = tier;

    if (tier === 'direct') {
      this.renderPipeline = null;
      return;
    }

    try {
      const pipeline = new THREE.RenderPipeline(this.renderer);
      const scenePass = pass(this.scene, this.camera);

      if (tier === 'full') {
        // MRT pass for scene color + view-space normals -> GTAO + Bloom + Photo DoF + Vignette/Grain
        scenePass.setMRT(
          mrt({
            output,
            normal: normalView,
          }),
        );

        const sceneColor = scenePass.getTextureNode('output');
        const sceneNormal = scenePass.getTextureNode('normal');
        const sceneDepth = scenePass.getTextureNode('depth');
        const sceneViewZ = scenePass.getViewZNode();

        // Subtle half-res GTAO grounding cobblestones, timber eaves & train undercarriage
        const aoPass = ao(sceneDepth, sceneNormal, this.camera);
        aoPass.resolutionScale = 0.5;
        aoPass.radius.value = 0.44;
        aoPass.thickness.value = 0.85;
        aoPass.scale.value = 0.92;
        aoPass.samples.value = 12;

        const aoValue = aoPass.getTextureNode().sample(screenUV).r;
        const aoFactor = mix(float(1.0), clamp(aoValue, 0.36, 1.0), float(0.4));
        const aoScene = vec4(sceneColor.rgb.mul(aoFactor), sceneColor.a);

        // Thresholded warm Bloom for fairy bulbs, Bethlehem star, headlamp & embers
        const bloomPass = bloom(aoScene, this.uBloomStrength, 0.55, 0.92);
        const litHDR = aoScene.add(bloomPass);

        // Depth of Field smoothly activated in Photo Mode via aperture
        const dofPass = dof(
          litHDR,
          sceneViewZ,
          this.uDofFocusDistance,
          this.uDofFocalLength,
          this.uDofBokehScale,
        );
        const dofComposite = mix(
          litHDR,
          dofPass as unknown as THREE.Node<'vec4'>,
          this.uDofBlend,
        );

        pipeline.outputNode = this.applyFilmFinishingNode(dofComposite);
      } else {
        // Lean resilient pipeline (no MRT/GTAO/DoF): scene pass + Bloom + Vignette/Grain
        const sceneColor = scenePass.getTextureNode('output');
        const bloomPass = bloom(sceneColor, this.uBloomStrength, 0.55, 0.92);
        const litHDR = sceneColor.add(bloomPass);
        pipeline.outputNode = this.applyFilmFinishingNode(litHDR);
      }

      this.renderPipeline = pipeline;
    } catch (err) {
      console.warn(
        `[Wintermarkt] Post-processing tier "${tier}" unavailable, falling back:`,
        err,
      );
      if (tier === 'full') {
        this.buildPostProcessingPipeline('lean');
      } else {
        this.buildPostProcessingPipeline('direct');
      }
    }
  }

  private applyFilmFinishingNode(
    inputNode: THREE.Node<'vec4'>,
  ): THREE.Node<'vec4'> {
    // Subtle optical radial vignette (slightly deeper in Photo Mode)
    const centered = screenUV.sub(0.5).mul(vec2(1.16, 1.0));
    const vigDist = length(centered).mul(1.42);
    const vignette = float(1.0).sub(
      smoothstep(0.46, 1.32, vigDist).mul(this.uVignetteStrength),
    );

    // Lightweight trig-free fine animated film grain (stronger in shadows, subtle on snow)
    const grainSeed = vec3(
      screenUV.x.mul(1280.0),
      screenUV.y.mul(720.0),
      fract(this.uGrainTime.mul(17.37)).mul(97.0),
    );
    const p3 = fract(grainSeed.mul(vec3(0.1031, 0.103, 0.0973)));
    const pDot = dot(p3, vec3(p3.y, p3.x, p3.z).add(33.33));
    const grainNoise = fract(p3.x.add(pDot).mul(p3.y.add(p3.z))).sub(0.5);

    const lum = dot(inputNode.rgb, vec3(0.2126, 0.7152, 0.0722));
    const shadowWeight = mix(float(1.0), float(0.32), smoothstep(0.05, 0.85, lum));
    const grainOffset = grainNoise.mul(0.015).mul(shadowWeight);

    const finishedRGB = max(
      inputNode.rgb.mul(vignette).add(grainOffset),
      vec3(0.0),
    );
    return vec4(finishedRGB, inputNode.a);
  }

  private disposeRenderPipeline(): void {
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
    if (!this.renderPipeline) {
      this.renderer.render(this.scene, this.camera);
      return;
    }

    try {
      this.renderPipeline.render();
    } catch (err) {
      console.warn(
        `[Wintermarkt] RenderPipeline "${this.pipelineTier}" error, degrading gracefully:`,
        err,
      );
      if (this.pipelineTier === 'full') {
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
  // Main Frame Loop
  // ---------------------------------------------------------------------------

  private readonly animate = (nowMs: number): void => {
    if (this.disposed) return;
    this.rafId = window.requestAnimationFrame(this.animate);

    const rawDt = (nowMs - this.lastTimeMs) * 0.001;
    this.lastTimeMs = nowMs;
    const dt = Math.min(Math.max(rawDt, 0.0001), 0.1);
    this.elapsedSeconds += dt;

    // 1. Advance Winterbahn 1898 steam locomotive kinematics & audio
    const trainEvent = this.train.update(dt);
    this.soundscape.updateTrainAudio(trainEvent, dt);
    this.handleTrainStateTransitions(trainEvent);

    // 2. Advance player walking / train riding / photo drone controller & audio listener
    this.controller.update(dt, trainEvent);
    this.soundscape.updateListener(this.camera, dt);

    // 3. Smoothly interpolate mood, weather, lighting & shader uniforms
    this.updateAtmosphereAndUniforms(dt);

    // 4. Sync moving locomotive lights, volumetric headlamp cone, and plaza local lights
    this.syncLocomotiveLightsAndUniforms(dt, this.elapsedSeconds);
    this.updateLocalLights(dt, this.elapsedSeconds);

    // 5. Animate continuous festive props (Stall 3 wooden carousel & Bethlehem star shimmer)
    this.updateFestiveAnimations(dt, this.elapsedSeconds);

    // 6. Update GPU snowfall, volumetric steam plumes, cocoa steam & embers
    this.train.getChimneyWorldPosition(this.tmpChimneyPos);
    this.train.getCylinderWorldPositions(this.tmpCylLeftPos, this.tmpCylRightPos);
    this.train.getFireboxWorldPosition(this.tmpFireboxPos);

    this.particles.update({
      dt,
      elapsed: this.elapsedSeconds,
      camera: this.camera,
      weather: this.weather,
      trainEvent,
      chimneyPos: this.tmpChimneyPos,
      cylinderLeftPos: this.tmpCylLeftPos,
      cylinderRightPos: this.tmpCylRightPos,
      fireboxPos: this.tmpFireboxPos,
    });

    // 7. Update starfield billboard camera basis & Photo Mode autofocus DoF
    this.camera.updateMatrixWorld();
    this.camera.matrixWorld.extractBasis(
      this.tmpCamRight,
      this.tmpCamUp,
      this.tmpCamBack,
    );
    this.uStarCamRight.value.copy(this.tmpCamRight).normalize();
    this.uStarCamUp.value.copy(this.tmpCamUp).normalize();
    this.updatePhotoModePostProcessing(dt);

    // 8. Render through TSL RenderPipeline (or graceful fallback)
    this.renderFrame();

    // 9. Update smoothed FPS & push frame state to HUD
    this.updateFpsAndHUD(rawDt, trainEvent);
  };

  // ---------------------------------------------------------------------------
  // Atmosphere, Lighting & Animation Updates
  // ---------------------------------------------------------------------------

  private updateAtmosphereAndUniforms(dt: number): void {
    const moodCfg = MOOD_PRESETS[this.mood];
    const weatherCfg = WEATHER_PRESETS[this.weather];
    const lerpAlpha = 1 - Math.exp(-2.4 * dt);

    // Advance global shader time & grain time
    this.shaders.uniforms.time.value = this.elapsedSeconds;
    this.uGrainTime.value = this.elapsedSeconds;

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
      0.03 * Math.sin(elapsed * 7.3) +
      0.015 * Math.sin(elapsed * 23.1);
    const nightBoost = this.mood === 'deep-night' ? 1.18 : 1.0;
    this.headlampSpot.intensity = 62 * dynamoPulse * nightBoost;

    // Position and aim additive volumetric headlamp cone
    this.headlampConeMesh.position.copy(this.tmpHeadlampPos);
    this.headlampConeMesh.lookAt(this.tmpHeadlampLook);

    // Sync TSL shader uniforms (snow diamond headlamp sparkle + snowflake cone glow!)
    this.shaders.uniforms.headlampPos.value.copy(this.tmpHeadlampPos);
    this.shaders.uniforms.headlampDir.value.copy(this.tmpHeadlampDir);

    // Sync glowing coal firebox light with organic flame flicker
    this.train.getFireboxWorldPosition(this.tmpFireboxPos);
    this.fireboxLight.position.copy(this.tmpFireboxPos);
    const fireboxLoad = this.train.getState() === 'accelerating' ? 1.32 : 1.0;
    const fireboxFlicker =
      0.84 +
      0.14 * Math.sin(elapsed * 13.7) +
      0.09 * Math.sin(elapsed * 29.4 + 1.1);
    this.fireboxLight.intensity = 10.5 * fireboxLoad * fireboxFlicker;

    // Decay fire-pit stoke boosts smoothly
    for (const pit of this.firePits) {
      if (pit.boost > 0) {
        pit.boost = Math.max(0, pit.boost - dt * 0.24);
      }
    }
  }

  private updateLocalLights(dt: number, elapsed: number): void {
    this.camera.getWorldPosition(this.tmpCamPos);
    const moodWarmScale =
      this.mood === 'deep-night'
        ? 1.15
        : this.mood === 'blizzard'
          ? 1.08
          : 1.0;
    const lanternPreset = LANTERN_MODES[this.lanternModeIndex];
    const treeMode = TREE_MODES[this.treeModeIndex].id;

    // 1. Modulate stall lights, Stall 5 brass lanterns, station canopy & central tree star light
    for (let i = 0; i < this.managedLights.length; i++) {
      const entry = this.managedLights[i];
      const dist = this.tmpCamPos.distanceTo(entry.worldPos);

      if (entry.role === 'tree-star') {
        if (treeMode === 'nordic-ice-gold') {
          const iceWave = 0.5 + 0.5 * Math.sin(elapsed * 2.1);
          this.tmpColorA.setHex(0xffdf8c);
          this.tmpColorB.setHex(0x9fd6ff);
          entry.light.color.copy(this.tmpColorA).lerp(this.tmpColorB, iceWave * 0.55);
          entry.light.intensity =
            entry.baseIntensity * (0.95 + 0.22 * Math.sin(elapsed * 4.4)) * moodWarmScale;
        } else if (treeMode === 'twinkling-cascade') {
          entry.light.color.copy(entry.baseColor);
          entry.light.intensity =
            entry.baseIntensity *
            (0.84 + 0.34 * Math.pow(0.5 + 0.5 * Math.sin(elapsed * 3.1), 2)) *
            moodWarmScale;
        } else {
          entry.light.color.copy(entry.baseColor);
          entry.light.intensity =
            entry.baseIntensity *
            (0.92 + 0.1 * Math.sin(elapsed * 2.3 + entry.phase)) *
            moodWarmScale;
        }
        continue;
      }

      // Smooth distance attenuation for local plaza lights (keeps distant clutter calm)
      const distAtten = 1 - smoothstepJS(24, 42, dist);

      if (entry.role === 'stall5') {
        let modePulse = 1.0;
        if (this.lanternModeIndex === 0) {
          // Cozy Candle
          modePulse =
            0.9 +
            0.09 * Math.sin(elapsed * 7.8 + entry.phase) +
            0.05 * Math.sin(elapsed * 19.3 + entry.phase * 2.1);
        } else if (this.lanternModeIndex === 1) {
          // Radiant Starlight
          modePulse = 0.96 + 0.08 * Math.sin(elapsed * 3.6 + entry.phase);
        } else {
          // Festive Pulse traveling wave across the 3 brass star lanterns
          modePulse =
            0.55 + 0.95 * (0.5 + 0.5 * Math.sin(elapsed * 3.2 - entry.phase * 1.4));
        }

        entry.light.color.setHex(lanternPreset.colorHex);
        entry.light.intensity =
          entry.baseIntensity *
          lanternPreset.intensityScale *
          modePulse *
          moodWarmScale *
          distAtten;
        continue;
      }

      // Stall interior & station canopy warm 60Hz/filament gentle breathing
      const filamentBreath =
        0.95 +
        0.04 * Math.sin(elapsed * 4.6 + entry.phase) +
        0.018 * Math.sin(elapsed * 18.5 + entry.phase * 1.7);
      entry.light.intensity =
        entry.baseIntensity * filamentBreath * moodWarmScale * distAtten;
    }

    // 2. Update 4 pooled fire-basket PointLights tracking the 4 closest fire pits/brazier
    if (this.pooledFireLights.length > 0 && this.firePits.length > 0) {
      this.tmpSortIndices.length = this.firePits.length;
      for (let i = 0; i < this.firePits.length; i++) {
        this.tmpSortIndices[i] = i;
      }
      this.tmpSortIndices.sort((a, b) => {
        const da = this.firePits[a].position.distanceToSquared(this.tmpCamPos);
        const db = this.firePits[b].position.distanceToSquared(this.tmpCamPos);
        return da - db;
      });

      const posLerp = 1 - Math.exp(-12 * dt);
      for (let slot = 0; slot < this.pooledFireLights.length; slot++) {
        const pit = this.firePits[this.tmpSortIndices[slot]];
        const pl = this.pooledFireLights[slot];
        if (!pit) {
          pl.intensity = 0;
          continue;
        }

        const targetY = pit.position.y + 0.42;
        if (pl.position.distanceToSquared(pit.position) > 9) {
          pl.position.set(pit.position.x, targetY, pit.position.z);
        } else {
          pl.position.x += (pit.position.x - pl.position.x) * posLerp;
          pl.position.y += (targetY - pl.position.y) * posLerp;
          pl.position.z += (pit.position.z - pl.position.z) * posLerp;
        }

        const dist = this.tmpCamPos.distanceTo(pit.position);
        const distAtten = 1 - smoothstepJS(22, 38, dist);
        const flameFlicker =
          0.78 +
          0.16 * Math.sin(elapsed * 10.4 + pit.phase) +
          0.11 * Math.sin(elapsed * 23.8 + pit.phase * 2.3) +
          0.06 * Math.cos(elapsed * 37.1 + pit.phase);
        const stokeScale = 1.0 + pit.boost * 1.15;

        this.tmpColorA.setHex(0xff7224);
        this.tmpColorB.setHex(0xffbe54);
        pl.color.copy(this.tmpColorA).lerp(
          this.tmpColorB,
          THREE.MathUtils.clamp((flameFlicker - 0.72) * 1.1 + pit.boost * 0.5, 0, 1),
        );
        pl.intensity = 13.5 * flameFlicker * stokeScale * moodWarmScale * distAtten;
      }
    }

    // 3. Update pooled streetlamp PointLights tracking the closest lampposts
    if (
      this.pooledStreetLights.length > 0 &&
      this.streetLampAnchors.length > 0
    ) {
      this.tmpSortIndices.length = this.streetLampAnchors.length;
      for (let i = 0; i < this.streetLampAnchors.length; i++) {
        this.tmpSortIndices[i] = i;
      }
      this.tmpSortIndices.sort((a, b) => {
        const da = this.streetLampAnchors[a].position.distanceToSquared(
          this.tmpCamPos,
        );
        const db = this.streetLampAnchors[b].position.distanceToSquared(
          this.tmpCamPos,
        );
        return da - db;
      });

      for (let slot = 0; slot < this.pooledStreetLights.length; slot++) {
        const anchor = this.streetLampAnchors[this.tmpSortIndices[slot]];
        const pl = this.pooledStreetLights[slot];
        if (!anchor) {
          pl.intensity = 0;
          continue;
        }
        pl.position.copy(anchor.position);
        const dist = this.tmpCamPos.distanceTo(anchor.position);
        const distAtten = 1 - smoothstepJS(22, 38, dist);
        const gasFlicker =
          0.93 +
          0.05 * Math.sin(elapsed * 6.2 + anchor.phase) +
          0.025 * Math.sin(elapsed * 15.7 + anchor.phase);
        pl.intensity = anchor.baseIntensity * gasFlicker * moodWarmScale * distAtten;
      }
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
    const photo = this.controller.getPhotoModeState();
    const dofPreset = APERTURE_DOF_SETTINGS[photo.aperture];

    const targetBlend = photo.enabled ? 1.0 : 0.0;
    const targetBokeh = photo.enabled ? dofPreset.bokehScale : 0.0;
    const targetFocal = dofPreset.focalLength;
    const targetVig = photo.enabled ? 0.35 : 0.24;

    // Periodic lightweight center-frame autofocus raycast while in Photo Mode
    if (photo.enabled) {
      this.autofocusFrameCounter = (this.autofocusFrameCounter + 1) % 6;
      if (this.autofocusFrameCounter === 0) {
        this.raycaster.setFromCamera(this.centerNdc, this.camera);
        this.raycaster.far = 48;
        const hits = this.raycaster.intersectObjects(
          [this.world.marketGroup, this.world.trainSockets.root],
          true,
        );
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
    }

    const alpha = 1 - Math.exp(-7.5 * dt);
    this.curDofBlend += (targetBlend - this.curDofBlend) * alpha;
    this.curDofBokehScale += (targetBokeh - this.curDofBokehScale) * alpha;
    this.curDofFocalLength += (targetFocal - this.curDofFocalLength) * alpha;
    this.curFocusDistance +=
      (this.targetFocusDistance - this.curFocusDistance) * (1 - Math.exp(-5.0 * dt));
    this.curVignetteStrength += (targetVig - this.curVignetteStrength) * alpha;

    this.uDofBlend.value = this.curDofBlend;
    this.uDofBokehScale.value = this.curDofBokehScale;
    this.uDofFocalLength.value = this.curDofFocalLength;
    this.uDofFocusDistance.value = this.curFocusDistance;
    this.uVignetteStrength.value = this.curVignetteStrength;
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
        this.hudState.holdingGluhwein = this.holdingGluhwein;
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
    }
  }

  private handleRideChange(riding: boolean): void {
    this.ensureAudioUnlocked();
    this.hudState.ridingTrain = riding;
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
    this.hudState.mood = mood;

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
    this.soundscape.setWeather(this.weather);
    this.soundscape.playSwitchClick();
    this.hud.showToast(`Weather: ${WEATHER_PRESETS[this.weather].label}`);
  }

  private toggleMute(): void {
    this.ensureAudioUnlocked();
    const muted = this.soundscape.toggleMute();
    this.hudState.muted = muted;
    this.hud.showToast(
      muted ? '3D winter soundscape muted' : '3D winter soundscape unmuted',
      2000,
    );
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
    this.hudState.isLocked = this.controller.isLocked();
    this.hud.update(this.hudState);
  }

  private updateFpsAndHUD(rawDt: number, trainEvent: TrainFrameEvent): void {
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

    this.hudState.fps = this.smoothedFps;
    this.hudState.trainState = trainEvent.state;
    this.hudState.stationStopRemaining = trainEvent.stationStopRemaining;
    this.hudState.ridingTrain = this.controller.isRidingTrain();
    this.hudState.focusedInteractable = this.controller.getFocusedInteractable();
    this.hudState.isLocked = this.controller.isLocked();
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
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
  };

  private readonly handleGlobalKeyDown = (e: KeyboardEvent): void => {
    if (this.disposed || isEditableElement(e.target)) return;
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;

    if (!this.audioGestureUnlocked) {
      this.ensureAudioUnlocked();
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

    // Toggle walking head-bob (H)
    if (e.code === 'KeyH') {
      this.controller.toggleHeadBob();
      return;
    }

    // Mute / unmute 3D soundscape (M)
    if (e.code === 'KeyM') {
      this.toggleMute();
      return;
    }

    // Toggle controls help legend (? or Tab)
    if (e.key === '?' || e.code === 'Tab') {
      e.preventDefault();
      this.hud.toggleHelp();
      return;
    }

    // Photo Mode lens & aperture shortcuts ([ / ] or 7 / 8 / 9 / 0)
    if (this.controller.getPhotoModeState().enabled) {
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
    if (this.disposed || !this.welcomeDismissed) return;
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
