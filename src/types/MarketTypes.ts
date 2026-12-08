import type * as THREE from 'three/webgpu';
import type { ProceduralTextureLibrary } from '../materials/ProceduralTextures';

export type TimeMood = 'blue-hour' | 'deep-night' | 'blizzard';

export type TreeLightMode =
  | 'classic-warm'
  | 'twinkling-cascade'
  | 'nordic-ice-gold';

export type WeatherIntensity = 'calm' | 'snowfall' | 'blizzard';

export type SurfaceType = 'snow' | 'slush' | 'cobblestone' | 'wood';

export type RendererBackend = 'WebGPU' | 'WebGL2';

export type QualityPreset = 'performance' | 'balanced' | 'ultra';

export type FocalLengthMm = 24 | 35 | 50 | 85;

export type ApertureFStop = 1.4 | 2.8 | 5.6 | 11;

export type TrainState =
  | 'cruising'
  | 'decelerating'
  | 'stopped'
  | 'accelerating';

export interface StaticCollider {
  id: string;
  kind: 'box' | 'cylinder';
  /** World-space AABB minimum corner (used when kind === 'box'). */
  min?: THREE.Vector3;
  /** World-space AABB maximum corner (used when kind === 'box'). */
  max?: THREE.Vector3;
  /** World-space cylinder center (used when kind === 'cylinder'). */
  center?: THREE.Vector3;
  /** Horizontal radius in meters (used when kind === 'cylinder'). */
  radius?: number;
  /** Optional vertical half-height in meters (used when kind === 'cylinder'). */
  halfHeight?: number;
}

export type InteractableKind =
  | 'gluhwein'
  | 'ornaments'
  | 'toys'
  | 'bakery'
  | 'lanterns'
  | 'station-bell'
  | 'tree-switchbox'
  | 'fire-basket'
  | 'train-board'
  | 'santa'
  | 'snowman'
  | 'carolers'
  | 'reindeer';

export interface InteractableTarget {
  id: string;
  kind: InteractableKind;
  label: string;
  prompt: string;
  position: THREE.Vector3;
  radius: number;
  object: THREE.Object3D;
  meta?: Record<string, unknown>;
}

export interface TrackSplineData {
  closed: boolean;
  gauge: number;
  railHeight: number;
  stationT: number;
  stationPosition: [number, number, number];
  points: [number, number, number][];
}

export interface TrainSockets {
  root: THREE.Group;
  locomotive: THREE.Object3D;
  tender: THREE.Object3D;
  carriage: THREE.Object3D;
  chimney: THREE.Object3D;
  firebox: THREE.Object3D;
  headlamp: THREE.Object3D;
  cylinderL: THREE.Object3D;
  cylinderR: THREE.Object3D;
  wheels: {
    fl: THREE.Object3D;
    fr: THREE.Object3D;
    rl: THREE.Object3D;
    rr: THREE.Object3D;
  };
  rods: {
    left: THREE.Object3D;
    right: THREE.Object3D;
  };
  passengerSeat: THREE.Object3D;
  carriageLanterns: THREE.Object3D[];
  wheelRadius: number;
  crankRadius: number;
}

export interface GroundSample {
  height: number;
  snow: number;
  slush: number;
  cobble: number;
  surface: SurfaceType;
}

export interface LoadedWorld {
  marketGroup: THREE.Group;
  trainSockets: TrainSockets;
  trackData: TrackSplineData;
  colliders: StaticCollider[];
  interactables: InteractableTarget[];
  fairyLightMesh: THREE.InstancedMesh;
  firePitPositions: THREE.Vector3[];
  cocoaSteamPositions: THREE.Vector3[];
  treePosition: THREE.Vector3;
  treeStarLight?: THREE.PointLight;
  stallLights: THREE.PointLight[];
  ornamentMeshes: THREE.Mesh[];
  toyCarouselPivot?: THREE.Object3D;
  lanternLights: THREE.PointLight[];
  groundSampler: (x: number, z: number) => GroundSample;
  source: {
    market: 'glb' | 'procedural';
    train: 'glb' | 'procedural';
  };
}

export interface TrainFrameEvent {
  speed: number;
  wheelPhase: number;
  chuffPulse: boolean;
  cylinderSteam: boolean;
  railClick: boolean;
  whistleEvent: 'arrival' | 'departure' | null;
  state: TrainState;
  stationStopRemaining: number;
  locoPosition: THREE.Vector3;
  locoForward: THREE.Vector3;
  carriageMatrixWorld: THREE.Matrix4;
  carriageDeltaPos: THREE.Vector3;
  carriageDeltaYaw: number;
  movingColliders: StaticCollider[];
  isAtStation: boolean;
}

export interface FootstepEvent {
  surface: SurfaceType;
  position: THREE.Vector3;
  speed: number;
}

export interface PhotoModeState {
  enabled: boolean;
  focalLength: FocalLengthMm;
  aperture: ApertureFStop;
}

export interface HUDState {
  fps: number;
  backend: RendererBackend;
  assetSource: string;
  mood: TimeMood;
  weather: WeatherIntensity;
  treeMode: TreeLightMode;
  holdingGluhwein: boolean;
  ridingTrain: boolean;
  trainState: TrainState;
  stationStopRemaining: number;
  photoMode: PhotoModeState;
  focusedInteractable: InteractableTarget | null;
  headBobEnabled: boolean;
  muted: boolean;
  musicMuted?: boolean;
  currentCarol?: string;
  tourActive?: boolean;
  isLocked: boolean;
  quality?: QualityPreset;
  renderScale?: number;
}

export interface TSLShaderUniforms {
  /** Elapsed animation time in seconds. */
  time: THREE.UniformNode<'float'>;
  /** Blended mood weights (x = blue-hour, y = deep-night, z = blizzard). */
  moodMix: THREE.UniformNode<'vec3'>;
  /** Global snow accumulation / frost coverage factor [0..1]. */
  snowCoverage: THREE.UniformNode<'float'>;
  /** View-dependent snow crystal sparkle strength [0..2]. */
  snowSparkle: THREE.UniformNode<'float'>;
  /** Wind speed scalar [0..2] for foliage sway and snow shimmer. */
  windStrength: THREE.UniformNode<'float'>;
  /** Normalized horizontal wind vector (x, z). */
  windDirection: THREE.UniformNode<'vec2'>;
  /** Active tree light mode index (0 = classic-warm, 1 = twinkling-cascade, 2 = nordic-ice-gold). */
  treeLightMode: THREE.UniformNode<'float'>;
  /** Global HDR brightness multiplier for fairy light bulbs. */
  fairyIntensity: THREE.UniformNode<'float'>;
  /** Interior frosted window emissive warmth multiplier. */
  windowWarmth: THREE.UniformNode<'float'>;
  /** Emissive intensity multiplier for fire baskets and firebox embers. */
  emberGlow: THREE.UniformNode<'float'>;
  /** Atmospheric twilight/nocturnal tint color for frost rim lighting. */
  ambientTint: THREE.UniformNode<'color'>;
  /** Normalized world-space moonlight / skylight direction. */
  moonDirection: THREE.UniformNode<'vec3'>;
  /** World-space position of the moving steam locomotive headlamp. */
  headlampPos: THREE.UniformNode<'vec3'>;
  /** Normalized world-space forward direction of the locomotive headlamp. */
  headlampDir: THREE.UniformNode<'vec3'>;
}

export interface TSLShaderMaterials {
  groundSplat: THREE.MeshStandardNodeMaterial;
  snow: THREE.MeshStandardNodeMaterial;
  spruceTimber: THREE.MeshStandardNodeMaterial;
  shingleRoof: THREE.MeshStandardNodeMaterial;
  fachwerkWall: THREE.MeshStandardNodeMaterial;
  frostedWindow: THREE.MeshStandardNodeMaterial;
  castIron: THREE.MeshStandardNodeMaterial;
  brushedBrass: THREE.MeshStandardNodeMaterial;
  steelRail: THREE.MeshStandardNodeMaterial;
  glassBauble: THREE.MeshStandardNodeMaterial;
  fairyLight: THREE.NodeMaterial;
  embers: THREE.NodeMaterial;
  firNeedles: THREE.MeshStandardNodeMaterial;
  firBark: THREE.MeshStandardNodeMaterial;
  chalkboard: THREE.MeshStandardNodeMaterial;
  gravelBallast: THREE.MeshStandardNodeMaterial;
  coal: THREE.MeshStandardNodeMaterial;
  goldStar: THREE.MeshStandardNodeMaterial;
  woodCarved: THREE.MeshStandardNodeMaterial;
  fabricRed: THREE.MeshStandardNodeMaterial;
  fabricGold: THREE.MeshStandardNodeMaterial;
  giftWrapPalette: THREE.MeshStandardNodeMaterial[];
}

export interface TSLShaderBundle {
  uniforms: TSLShaderUniforms;
  materials: TSLShaderMaterials;
  textures: ProceduralTextureLibrary;
  createBaubleMaterial: (
    hexColor: number | string,
    roughness?: number,
  ) => THREE.MeshStandardNodeMaterial;
  createSignMaterial: (
    title: string,
    subtitle?: string,
  ) => THREE.MeshStandardNodeMaterial;
  dispose: () => void;
}
