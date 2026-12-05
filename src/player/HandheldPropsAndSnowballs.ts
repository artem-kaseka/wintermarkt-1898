import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  dot,
  float,
  length,
  max,
  mix,
  normalView,
  normalWorld,
  normalize,
  positionLocal,
  positionView,
  positionWorld,
  sin,
  smoothstep,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import type {
  LoadedWorld,
  StaticCollider,
  TSLShaderBundle,
} from '../types/MarketTypes';

export type SnowballHitKind = 'snowman' | 'bell' | 'fire' | 'ground';

export interface SnowballHitEvent {
  kind: SnowballHitKind;
  targetId?: string;
  position: THREE.Vector3;
}

// ---------------------------------------------------------------------------
// Tuning Constants
// ---------------------------------------------------------------------------

// First-person Glühwein mug camera-space rest pose & choreography
const MUG_REST_X = 0.25;
const MUG_REST_Y = -0.22;
const MUG_REST_Z = -0.44;
const MUG_REST_ROT_X = 0.16;
const MUG_REST_ROT_Y = -0.46;
const MUG_REST_ROT_Z = 0.06;

const MUG_HIDE_OFFSET_Y = -0.26;
const MUG_HIDE_OFFSET_Z = -0.05;
const MUG_SHOW_RATE = 9.0;
const MUG_HIDE_RATE = 11.0;

const SIP_DURATION_SEC = 1.35;
const MUG_STEAM_COUNT = 8;
const MUG_STEAM_CYCLE_SEC = 2.25;

// Snowball toss physics & collision radii
const SNOWBALL_COOLDOWN_SEC = 0.42;
const SNOWBALL_POOL_SIZE = 6;
const SNOWBALL_PARTICLE_POOL_SIZE = 108;
const SNOWBALL_THROW_SPEED = 15.5;
const SNOWBALL_THROW_UP_BOOST = 2.4;
const SNOWBALL_GRAVITY = -13.5;
const SNOWBALL_RADIUS = 0.068;
const SNOWBALL_MAX_AGE_SEC = 4.6;
const SNOWBALL_TRAIL_INTERVAL_SEC = 0.032;
const SNOWBALL_WORLD_BOUND = 46.0;

const HIT_RADIUS_SNOWMAN = 0.85;
const HIT_RADIUS_SNOWMAN_SQ = HIT_RADIUS_SNOWMAN * HIT_RADIUS_SNOWMAN;
const HIT_RADIUS_BELL = 0.95;
const HIT_RADIUS_BELL_SQ = HIT_RADIUS_BELL * HIT_RADIUS_BELL;
const HIT_RADIUS_FIRE = 0.85;
const HIT_RADIUS_FIRE_SQ = HIT_RADIUS_FIRE * HIT_RADIUS_FIRE;

const MAX_DT = 0.08;
const MAX_SUBSTEP_DT = 0.012;

interface SnowballSlot {
  active: boolean;
  age: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  spinX: number;
  spinY: number;
  spinZ: number;
  rotX: number;
  rotY: number;
  rotZ: number;
  trailAccum: number;
}

interface PowderParticle {
  active: boolean;
  /** 0 = crisp snow powder burst/trail, 1 = soft rising fire steam puff */
  kind: number;
  age: number;
  maxAge: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  startSize: number;
  endSize: number;
  rotX: number;
  rotY: number;
  rotZ: number;
  spinX: number;
  spinY: number;
  r: number;
  g: number;
  b: number;
  baseAlpha: number;
  gravity: number;
  drag: number;
}

interface MugSteamSlot {
  phase: number;
  seed: number;
  driftSign: number;
}

// ---------------------------------------------------------------------------
// Pure Helpers
// ---------------------------------------------------------------------------

function smoothstep01(t: number): number {
  const c = t <= 0 ? 0 : t >= 1 ? 1 : t;
  return c * c * (3 - 2 * c);
}

function initIdentityMatrices(mesh: THREE.InstancedMesh, count: number): void {
  const identity = new THREE.Matrix4();
  for (let i = 0; i < count; i++) {
    mesh.setMatrixAt(i, identity);
  }
  mesh.instanceMatrix.needsUpdate = true;
}

/**
 * Gently perturbs an icosphere's vertices deterministically with hand-compressed
 * palm facets and finger dimples so each thrown snowball has an authentic packed-snow relief.
 */
function buildHandPackedSnowballGeometry(): THREE.IcosahedronGeometry {
  const geo = new THREE.IcosahedronGeometry(SNOWBALL_RADIUS, 3);
  const posAttr = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < posAttr.count; i++) {
    const vx = posAttr.getX(i);
    const vy = posAttr.getY(i);
    const vz = posAttr.getZ(i);
    const len = Math.hypot(vx, vy, vz);
    if (len > 1e-6) {
      const nx = vx / len;
      const ny = vy / len;
      const nz = vz / len;
      // Subtle asymmetric packing + cupped palm flats + organic micro-lumps
      const asym = 1.0 + 0.045 * nx * ny - 0.032 * nz * nz;
      const lump =
        0.072 * Math.sin(nx * 5.4 + ny * 3.9) * Math.cos(nz * 5.1 - nx * 2.6) +
        0.042 * Math.sin(ny * 8.7 - nz * 6.9 + nx * 3.1) +
        0.022 * Math.cos(nx * 14.2 + nz * 12.6 - ny * 11.4);
      const scale = asym + lump;
      posAttr.setXYZ(i, vx * scale, vy * scale, vz * scale);
    }
  }
  posAttr.needsUpdate = true;
  geo.computeVertexNormals();
  return geo;
}

// ---------------------------------------------------------------------------
// HandheldPropsAndSnowballs System
// ---------------------------------------------------------------------------

export class HandheldPropsAndSnowballs {
  public readonly cameraGroup = new THREE.Group();
  public readonly worldGroup = new THREE.Group();

  private readonly world: LoadedWorld;
  private readonly shaders: TSLShaderBundle;
  private readonly onSnowballHit: (ev: SnowballHitEvent) => void;

  // Disposal tracking for geometries & materials owned by this system
  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly ownedMaterials: THREE.Material[] = [];

  // 1) First-person steaming Glühwein stoneware mug viewmodel
  private readonly mugPivot = new THREE.Group();
  private readonly mugSteamMesh: THREE.InstancedMesh;
  private readonly mugSteamPosArray = new Float32Array(MUG_STEAM_COUNT * 3);
  private readonly mugSteamMetaArray = new Float32Array(MUG_STEAM_COUNT * 4);
  private readonly mugSteamPosAttr: THREE.InstancedBufferAttribute;
  private readonly mugSteamMetaAttr: THREE.InstancedBufferAttribute;
  private readonly mugSteamSlots: MugSteamSlot[] = [];

  private holdingGluhwein = false;
  private cinemaHidden = false;
  private lastPhotoMode = false;
  private equipBlend = 0;
  private smoothedMoveSpeed = 0;
  private walkPhase = 0;
  private sipActive = false;
  private sipElapsed = 0;

  // 2) Playful interactive Snowball Toss pool (6 active snowballs)
  private readonly snowballMesh: THREE.InstancedMesh;
  private readonly snowballs: SnowballSlot[] = [];
  private readonly hitEvents: SnowballHitEvent[] = [];
  private throwCooldown = 0;
  private snowballAllocCursor = 0;

  // 3) 72 pooled snowy powder burst/trail & fire-steam particles (InstancedMesh)
  private readonly particleMesh: THREE.InstancedMesh;
  private readonly particleColorAlphaArray = new Float32Array(
    SNOWBALL_PARTICLE_POOL_SIZE * 4,
  );
  private readonly particleKindArray = new Float32Array(
    SNOWBALL_PARTICLE_POOL_SIZE,
  );
  private readonly particleColorAlphaAttr: THREE.InstancedBufferAttribute;
  private readonly particleKindAttr: THREE.InstancedBufferAttribute;
  private readonly particles: PowderParticle[] = [];
  private particleCursor = 0;
  private hadActiveSnowballs = false;
  private hadActiveParticles = false;

  // Reusable scratch math objects (strictly zero per-frame allocations)
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpMatrix = new THREE.Matrix4();
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpCamRight = new THREE.Vector3();
  private readonly tmpCamUp = new THREE.Vector3();
  private readonly tmpCamForward = new THREE.Vector3();
  private readonly tmpMouthPos = new THREE.Vector3();

  private disposed = false;

  constructor(
    world: LoadedWorld,
    shaders: TSLShaderBundle,
    onSnowballHit: (ev: SnowballHitEvent) => void,
  ) {
    this.world = world;
    this.shaders = shaders;
    this.onSnowballHit = onSnowballHit;

    this.cameraGroup.name = 'HandheldPropsCameraGroup';
    this.cameraGroup.visible = false;
    this.worldGroup.name = 'SnowballsWorldGroup';

    // Build 1898 glazed stoneware Glühwein mug viewmodel inside cameraGroup
    this.mugPivot.name = 'GluhweinMugPivot';
    this.mugPivot.position.set(
      MUG_REST_X,
      MUG_REST_Y + MUG_HIDE_OFFSET_Y,
      MUG_REST_Z + MUG_HIDE_OFFSET_Z,
    );
    this.mugPivot.rotation.set(MUG_REST_ROT_X, MUG_REST_ROT_Y, MUG_REST_ROT_Z);
    this.buildGluhweinMug();
    this.cameraGroup.add(this.mugPivot);

    // Build 5 pooled soft rising 3D steam puffs in cameraGroup space
    this.mugSteamPosAttr = new THREE.InstancedBufferAttribute(
      this.mugSteamPosArray,
      3,
    );
    this.mugSteamPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.mugSteamMetaAttr = new THREE.InstancedBufferAttribute(
      this.mugSteamMetaArray,
      4,
    );
    this.mugSteamMetaAttr.setUsage(THREE.DynamicDrawUsage);
    this.mugSteamMesh = this.buildMugSteamSystem();
    this.cameraGroup.add(this.mugSteamMesh);

    for (let i = 0; i < MUG_STEAM_COUNT; i++) {
      this.mugSteamSlots.push({
        phase: i / MUG_STEAM_COUNT,
        seed: 0.19 + i * 0.213,
        driftSign: i % 2 === 0 ? 1 : -1,
      });
    }

    // Build pooled snowball projectiles (6 instances)
    for (let i = 0; i < SNOWBALL_POOL_SIZE; i++) {
      this.snowballs.push({
        active: false,
        age: 0,
        x: 0,
        y: -50,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        spinX: 0,
        spinY: 0,
        spinZ: 0,
        rotX: 0,
        rotY: 0,
        rotZ: 0,
        trailAccum: 0,
      });
      this.hitEvents.push({
        kind: 'ground',
        targetId: undefined,
        position: new THREE.Vector3(),
      });
    }
    this.snowballMesh = this.buildSnowballPoolMesh();
    this.worldGroup.add(this.snowballMesh);

    // Build 72 pooled snowy powder burst/trail & steam particles (InstancedMesh)
    for (let i = 0; i < SNOWBALL_PARTICLE_POOL_SIZE; i++) {
      this.particles.push({
        active: false,
        kind: 0,
        age: 0,
        maxAge: 0.5,
        x: 0,
        y: -50,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        startSize: 0.04,
        endSize: 0.08,
        rotX: 0,
        rotY: 0,
        rotZ: 0,
        spinX: 0,
        spinY: 0,
        r: 0.94,
        g: 0.97,
        b: 1.0,
        baseAlpha: 0.85,
        gravity: -6.0,
        drag: 2.0,
      });
    }
    this.particleColorAlphaAttr = new THREE.InstancedBufferAttribute(
      this.particleColorAlphaArray,
      4,
    );
    this.particleColorAlphaAttr.setUsage(THREE.DynamicDrawUsage);
    this.particleKindAttr = new THREE.InstancedBufferAttribute(
      this.particleKindArray,
      1,
    );
    this.particleKindAttr.setUsage(THREE.DynamicDrawUsage);
    this.particleMesh = this.buildSnowballParticleSystem();
    this.worldGroup.add(this.particleMesh);
  }

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  public setHoldingGluhwein(holding: boolean): void {
    if (this.disposed) return;
    this.holdingGluhwein = holding;
    if (!holding) {
      this.sipActive = false;
      this.sipElapsed = 0;
    }
  }

  public triggerSip(): boolean {
    if (
      this.disposed ||
      !this.holdingGluhwein ||
      this.sipActive ||
      this.cinemaHidden ||
      this.lastPhotoMode
    ) {
      return false;
    }
    this.sipActive = true;
    this.sipElapsed = 0;
    return true;
  }

  public throwSnowball(camera: THREE.Camera): boolean {
    if (this.disposed || this.throwCooldown > 0) {
      return false;
    }

    // Extract camera basis directly from matrixWorld without heap allocations
    camera.updateWorldMatrix(true, false);
    const m = camera.matrixWorld.elements;
    this.tmpCamPos.set(m[12], m[13], m[14]);
    this.tmpCamRight.set(m[0], m[1], m[2]);
    const rLenSq = this.tmpCamRight.lengthSq();
    if (rLenSq > 1e-10) {
      this.tmpCamRight.multiplyScalar(1 / Math.sqrt(rLenSq));
    } else {
      this.tmpCamRight.set(1, 0, 0);
    }

    this.tmpCamUp.set(m[4], m[5], m[6]);
    const uLenSq = this.tmpCamUp.lengthSq();
    if (uLenSq > 1e-10) {
      this.tmpCamUp.multiplyScalar(1 / Math.sqrt(uLenSq));
    } else {
      this.tmpCamUp.set(0, 1, 0);
    }

    this.tmpCamForward.set(-m[8], -m[9], -m[10]);
    const fLenSq = this.tmpCamForward.lengthSq();
    if (fLenSq > 1e-10) {
      this.tmpCamForward.multiplyScalar(1 / Math.sqrt(fLenSq));
    } else {
      this.tmpCamForward.set(0, 0, -1);
    }

    // Prefer an inactive slot; otherwise recycle oldest ring slot
    let slotIndex = -1;
    for (let i = 0; i < SNOWBALL_POOL_SIZE; i++) {
      const idx = (this.snowballAllocCursor + i) % SNOWBALL_POOL_SIZE;
      if (!this.snowballs[idx].active) {
        slotIndex = idx;
        break;
      }
    }
    if (slotIndex === -1) {
      slotIndex = this.snowballAllocCursor;
    }
    this.snowballAllocCursor = (slotIndex + 1) % SNOWBALL_POOL_SIZE;

    const sb = this.snowballs[slotIndex];
    sb.active = true;
    sb.age = 0;
    sb.x =
      this.tmpCamPos.x +
      this.tmpCamForward.x * 0.6 +
      this.tmpCamRight.x * 0.18 -
      this.tmpCamUp.x * 0.12;
    sb.y =
      this.tmpCamPos.y +
      this.tmpCamForward.y * 0.6 +
      this.tmpCamRight.y * 0.18 -
      this.tmpCamUp.y * 0.12;
    sb.z =
      this.tmpCamPos.z +
      this.tmpCamForward.z * 0.6 +
      this.tmpCamRight.z * 0.18 -
      this.tmpCamUp.z * 0.12;

    sb.vx = this.tmpCamForward.x * SNOWBALL_THROW_SPEED;
    sb.vy =
      this.tmpCamForward.y * SNOWBALL_THROW_SPEED + SNOWBALL_THROW_UP_BOOST;
    sb.vz = this.tmpCamForward.z * SNOWBALL_THROW_SPEED;

    sb.rotX = Math.random() * Math.PI * 2;
    sb.rotY = Math.random() * Math.PI * 2;
    sb.rotZ = Math.random() * Math.PI * 2;
    sb.spinX = 8.5 + Math.random() * 5.5;
    sb.spinY = (Math.random() - 0.5) * 9.0;
    sb.spinZ = (Math.random() - 0.5) * 7.0;
    sb.trailAccum = 0;

    this.throwCooldown = SNOWBALL_COOLDOWN_SEC;

    // Tiny frosty release puff from throwing hand
    this.spawnPowderParticle(
      0,
      sb.x,
      sb.y,
      sb.z,
      sb.vx * 0.14 + (Math.random() - 0.5) * 0.5,
      sb.vy * 0.1 + 0.3,
      sb.vz * 0.14 + (Math.random() - 0.5) * 0.5,
      0.032,
      0.085,
      0.28,
      0.93,
      0.97,
      1.0,
      0.58,
      -2.2,
      3.4,
    );

    return true;
  }

  public setCinemaHidden(hidden: boolean): void {
    if (this.disposed) return;
    this.cinemaHidden = hidden;
    if (hidden && this.sipActive) {
      this.sipActive = false;
      this.sipElapsed = 0;
    }
  }

  public update(
    dt: number,
    elapsed: number,
    moveSpeed: number,
    isPhotoMode: boolean,
  ): void {
    if (this.disposed) return;

    const safeDt = Number.isFinite(dt)
      ? Math.min(Math.max(dt, 0), MAX_DT)
      : 0.016;
    const safeElapsed = Number.isFinite(elapsed) ? elapsed : 0;
    this.lastPhotoMode = isPhotoMode;

    if (this.throwCooldown > 0) {
      this.throwCooldown = Math.max(0, this.throwCooldown - safeDt);
    }

    this.updateGluhweinMug(safeDt, safeElapsed, moveSpeed, isPhotoMode);
    this.updateSnowballs(safeDt);
    this.updateSnowballParticles(safeDt);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (let i = 0; i < this.ownedGeometries.length; i++) {
      this.ownedGeometries[i].dispose();
    }
    this.ownedGeometries.length = 0;

    for (let i = 0; i < this.ownedMaterials.length; i++) {
      this.ownedMaterials[i].dispose();
    }
    this.ownedMaterials.length = 0;

    this.cameraGroup.clear();
    this.worldGroup.clear();
  }

  // ---------------------------------------------------------------------------
  // 1. 1898 Glazed Stoneware Glühwein Mug Viewmodel Builder
  // ---------------------------------------------------------------------------

  private registerGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.ownedGeometries.push(geo);
    return geo;
  }

  private registerMat<T extends THREE.Material>(mat: T): T {
    this.ownedMaterials.push(mat);
    return mat;
  }

  private buildGluhweinMug(): void {
    const uTime = this.shaders.uniforms.time;
    const uAmbient = this.shaders.uniforms.ambientTint;

    // 1a. Kiln-fired glazed stoneware Glühwein mug (TSL MeshStandardNodeMaterial)
    const ceramicMat = this.registerMat(new THREE.MeshStandardNodeMaterial());
    ceramicMat.name = 'GluhweinBurgundyCeramicTSL';
    ceramicMat.metalness = 0.05;
    ceramicMat.envMapIntensity = 1.65;
    ceramicMat.side = THREE.FrontSide;

    // Hand-thrown potter's wheel bands, kiln mineral glaze speckle & unglazed raw stoneware foot
    const hNorm = clamp(positionLocal.y.add(0.056).div(0.112), 0.0, 1.0);
    const unglazedFoot = float(1.0).sub(smoothstep(0.05, 0.13, hNorm));
    const wheelBand = sin(positionLocal.y.mul(235.0)).mul(0.022);
    const glazeSpeck = sin(
      positionLocal.x.mul(185.0).add(positionLocal.z.mul(165.0)),
    )
      .mul(cos(positionLocal.y.mul(210.0).sub(positionLocal.x.mul(130.0))))
      .mul(0.5)
      .add(0.5);
    const rimDrip = smoothstep(0.82, 0.98, hNorm);

    const rawClayFoot = vec3(0.28, 0.2, 0.145);
    const glazeDark = vec3(0.055, 0.006, 0.009);
    const glazeMid = vec3(0.16, 0.014, 0.019);
    const glazeLip = vec3(0.26, 0.032, 0.035);
    const glazedTone = mix(
      mix(glazeDark, glazeMid, smoothstep(0.08, 0.56, hNorm)),
      glazeLip,
      rimDrip.mul(0.65).add(smoothstep(0.66, 0.96, hNorm).mul(0.28)),
    ).mul(float(0.94).add(glazeSpeck.mul(0.12)).add(wheelBand));
    ceramicMat.colorNode = mix(glazedTone, rawClayFoot, unglazedFoot);

    // Rich glossy vitreous glaze sheen (roughness 0.12..0.24) vs tactile matte stoneware base (0.76)
    const glazeRough = clamp(
      float(0.22)
        .sub(smoothstep(0.2, 0.88, hNorm).mul(0.085))
        .sub(glazeSpeck.mul(0.028))
        .sub(wheelBand.mul(0.45)),
      0.11,
      0.29,
    );
    ceramicMat.roughnessNode = mix(glazeRough, float(0.76), unglazedFoot);

    const mugViewDir = normalize(positionView.negate());
    const mugNdotV = max(dot(normalize(normalView), mugViewDir), 0.0);
    const mugFresnel = float(1.0).sub(mugNdotV);
    const mugRim = mugFresnel.mul(mugFresnel).mul(mugFresnel);
    const glazeClearcoatGlint = mugRim
      .mul(float(1.0).sub(unglazedFoot))
      .mul(float(0.62).add(rimDrip.mul(0.38)));
    ceramicMat.emissiveNode = uAmbient.rgb
      .mul(glazeClearcoatGlint)
      .mul(0.16)
      .add(vec3(0.1, 0.034, 0.014).mul(mugFresnel.mul(mugFresnel)).mul(0.42))
      .add(vec3(0.012, 0.002, 0.002));

    // Turned stoneware profile (outer foot -> curved belly -> flared lip -> inner cavity)
    const profilePoints: THREE.Vector2[] = [
      new THREE.Vector2(0.0, -0.056),
      new THREE.Vector2(0.032, -0.056),
      new THREE.Vector2(0.0355, -0.0525),
      new THREE.Vector2(0.0345, -0.046),
      new THREE.Vector2(0.0395, -0.036),
      new THREE.Vector2(0.0432, -0.011),
      new THREE.Vector2(0.0424, 0.018),
      new THREE.Vector2(0.0406, 0.036),
      new THREE.Vector2(0.0434, 0.049),
      new THREE.Vector2(0.043, 0.0548),
      new THREE.Vector2(0.0405, 0.0565),
      new THREE.Vector2(0.038, 0.0548),
      new THREE.Vector2(0.037, 0.046),
      new THREE.Vector2(0.0358, 0.024),
      new THREE.Vector2(0.0, 0.024),
    ];
    const bodyGeo = this.registerGeo(new THREE.LatheGeometry(profilePoints, 32));
    const bodyMesh = new THREE.Mesh(bodyGeo, ceramicMat);
    bodyMesh.name = 'GluhweinMugBody';
    bodyMesh.castShadow = false;
    bodyMesh.receiveShadow = false;
    this.mugPivot.add(bodyMesh);

    // 1b. Curved artisanal ceramic ear handle (TubeGeometry along graceful C-curve)
    const handleCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.0365, 0.035, 0),
      new THREE.Vector3(0.057, 0.038, 0),
      new THREE.Vector3(0.071, 0.021, 0),
      new THREE.Vector3(0.0705, -0.006, 0),
      new THREE.Vector3(0.059, -0.027, 0),
      new THREE.Vector3(0.036, -0.033, 0),
    ]);
    const handleGeo = this.registerGeo(
      new THREE.TubeGeometry(handleCurve, 22, 0.0066, 10, false),
    );
    const handleMesh = new THREE.Mesh(handleGeo, ceramicMat);
    handleMesh.name = 'GluhweinMugHandle';
    handleMesh.castShadow = false;
    handleMesh.receiveShadow = false;
    this.mugPivot.add(handleMesh);

    // 1c. Golden embossed rim ring & 1898 heirloom waist bands
    const goldMat = this.registerMat(new THREE.MeshStandardNodeMaterial());
    goldMat.name = 'GluhweinGoldTrimTSL';
    goldMat.color = new THREE.Color('#dfba58');
    goldMat.metalness = 0.88;
    goldMat.roughness = 0.22;
    goldMat.envMapIntensity = 1.6;

    const goldViewDir = normalize(positionView.negate());
    const goldNdotV = max(dot(normalize(normalView), goldViewDir), 0.0);
    const goldSheen = float(1.0).sub(goldNdotV);
    goldMat.emissiveNode = vec3(0.24, 0.16, 0.045)
      .mul(float(0.32).add(goldSheen.mul(goldSheen).mul(0.85)));

    const rimRingGeo = this.registerGeo(
      new THREE.TorusGeometry(0.0414, 0.0023, 12, 36),
    );
    const rimRingMesh = new THREE.Mesh(rimRingGeo, goldMat);
    rimRingMesh.name = 'GluhweinGoldRimRing';
    rimRingMesh.rotation.x = Math.PI * 0.5;
    rimRingMesh.position.y = 0.0554;
    rimRingMesh.castShadow = false;
    rimRingMesh.receiveShadow = false;
    this.mugPivot.add(rimRingMesh);

    const collarBandGeo = this.registerGeo(
      new THREE.TorusGeometry(0.0413, 0.0014, 10, 36),
    );
    const collarBandMesh = new THREE.Mesh(collarBandGeo, goldMat);
    collarBandMesh.name = 'GluhweinGoldCollarBand';
    collarBandMesh.rotation.x = Math.PI * 0.5;
    collarBandMesh.position.y = 0.0365;
    collarBandMesh.castShadow = false;
    collarBandMesh.receiveShadow = false;
    this.mugPivot.add(collarBandMesh);

    const baseBandGeo = this.registerGeo(
      new THREE.TorusGeometry(0.0397, 0.0012, 8, 32),
    );
    const baseBandMesh = new THREE.Mesh(baseBandGeo, goldMat);
    baseBandMesh.name = 'GluhweinGoldBaseBand';
    baseBandMesh.rotation.x = Math.PI * 0.5;
    baseBandMesh.position.y = -0.0365;
    baseBandMesh.castShadow = false;
    baseBandMesh.receiveShadow = false;
    this.mugPivot.add(baseBandMesh);

    // 1d. Dark ruby spiced Glühwein liquid surface disc with warm shimmering sheen
    const wineMat = this.registerMat(new THREE.MeshStandardNodeMaterial());
    wineMat.name = 'GluhweinRubyLiquidTSL';
    wineMat.metalness = 0.04;
    wineMat.envMapIntensity = 1.75;

    const wineR = clamp(length(positionLocal.xy).div(0.0368), 0.0, 1.0);
    const rippleA = sin(
      positionLocal.x.mul(135.0).add(uTime.mul(1.9)),
    ).mul(cos(positionLocal.y.mul(120.0).sub(uTime.mul(1.5))));
    const rippleB = sin(wineR.mul(16.0).sub(uTime.mul(2.4))).mul(0.5);
    const liquidWave = rippleA.mul(0.6).add(rippleB.mul(0.4));

    const deepGarnet = vec3(0.045, 0.002, 0.004);
    const warmRuby = vec3(0.16, 0.009, 0.011);
    wineMat.colorNode = mix(warmRuby, deepGarnet, smoothstep(0.18, 0.96, wineR));
    wineMat.roughnessNode = clamp(
      float(0.085).add(liquidWave.mul(0.025)),
      0.05,
      0.16,
    );

    const wineViewDir = normalize(positionView.negate());
    const wineNdotV = max(dot(normalize(normalView), wineViewDir), 0.0);
    const wineFresnel = float(1.0).sub(wineNdotV);
    const shimmerGlint = clamp(liquidWave.mul(0.5).add(0.5), 0.0, 1.0);
    wineMat.emissiveNode = vec3(0.095, 0.008, 0.009)
      .mul(float(1.0).sub(wineR.mul(0.55)))
      .add(
        vec3(0.26, 0.085, 0.025)
          .mul(wineFresnel.mul(wineFresnel))
          .mul(float(0.28).add(shimmerGlint.mul(0.24))),
      );

    const wineGeo = this.registerGeo(new THREE.CircleGeometry(0.0368, 28));
    const wineMesh = new THREE.Mesh(wineGeo, wineMat);
    wineMesh.name = 'GluhweinLiquidDisc';
    wineMesh.rotation.x = -Math.PI * 0.5;
    wineMesh.position.y = 0.0405;
    wineMesh.castShadow = false;
    wineMesh.receiveShadow = false;
    this.mugPivot.add(wineMesh);

    // 1e. Rolled cinnamon stick dipping into the hot mulled wine
    const cinnamonMat = this.registerMat(new THREE.MeshStandardNodeMaterial());
    cinnamonMat.name = 'GluhweinCinnamonStickTSL';
    cinnamonMat.metalness = 0.02;
    cinnamonMat.roughness = 0.78;
    const barkStripes = sin(uv().x.mul(38.0).add(sin(uv().y.mul(14.0)).mul(1.2)))
      .mul(0.5)
      .add(0.5);
    cinnamonMat.colorNode = mix(
      vec3(0.24, 0.095, 0.042),
      vec3(0.46, 0.21, 0.088),
      barkStripes,
    );
    cinnamonMat.emissiveNode = vec3(0.05, 0.018, 0.008);

    const cinnamonGeo = this.registerGeo(
      new THREE.CylinderGeometry(0.0044, 0.0052, 0.094, 10),
    );
    const cinnamonMesh = new THREE.Mesh(cinnamonGeo, cinnamonMat);
    cinnamonMesh.name = 'GluhweinCinnamonStick';
    cinnamonMesh.position.set(-0.013, 0.047, -0.009);
    cinnamonMesh.rotation.set(0.24, 0.3, 0.44);
    cinnamonMesh.castShadow = false;
    cinnamonMesh.receiveShadow = false;
    this.mugPivot.add(cinnamonMesh);

    // 1f. Juicy half orange slice perched neatly on the mug rim (pure TSL citrus segments!)
    const orangeShape = new THREE.Shape();
    const orangeRadius = 0.0235;
    orangeShape.absarc(0, 0, orangeRadius, 0, Math.PI, false);
    orangeShape.closePath();

    const orangeGeo = this.registerGeo(
      new THREE.ExtrudeGeometry(orangeShape, {
        depth: 0.0042,
        bevelEnabled: true,
        bevelThickness: 0.0008,
        bevelSize: 0.0008,
        bevelSegments: 2,
        curveSegments: 20,
      }),
    );
    // Center extrusion depth on Z = 0
    orangeGeo.translate(0, 0, -0.0021);

    const orangeMat = this.registerMat(new THREE.MeshStandardNodeMaterial());
    orangeMat.name = 'GluhweinOrangeSliceTSL';
    orangeMat.metalness = 0.02;

    const rNorm = clamp(length(positionLocal.xy).div(orangeRadius), 0.0, 1.05);
    const isRind = smoothstep(0.86, 0.92, rNorm);
    const isPithRing = smoothstep(0.76, 0.81, rNorm).mul(float(1.0).sub(isRind));
    const isCenterCore = float(1.0).sub(smoothstep(0.08, 0.16, rNorm));

    // 4 interior segment divider lines at 36°, 72°, 108°, 144° (trig-free fragment math)
    const d1 = abs(dot(positionLocal.xy, vec2(-0.5878, 0.809)));
    const d2 = abs(dot(positionLocal.xy, vec2(-0.9511, 0.309)));
    const d3 = abs(dot(positionLocal.xy, vec2(-0.9511, -0.309)));
    const d4 = abs(dot(positionLocal.xy, vec2(-0.5878, -0.809)));
    const segLine = max(
      max(
        float(1.0).sub(smoothstep(0.0007, 0.0017, d1)),
        float(1.0).sub(smoothstep(0.0007, 0.0017, d2)),
      ),
      max(
        float(1.0).sub(smoothstep(0.0007, 0.0017, d3)),
        float(1.0).sub(smoothstep(0.0007, 0.0017, d4)),
      ),
    ).mul(float(1.0).sub(smoothstep(0.77, 0.83, rNorm)));

    const pithMask = clamp(isPithRing.add(isCenterCore).add(segLine.mul(0.82)), 0.0, 1.0);
    const juicyFlesh = mix(
      vec3(0.95, 0.47, 0.06),
      vec3(1.0, 0.68, 0.14),
      smoothstep(0.18, 0.72, rNorm),
    );
    const pithColor = vec3(0.96, 0.89, 0.74);
    const rindColor = vec3(0.88, 0.36, 0.04);

    orangeMat.colorNode = mix(mix(juicyFlesh, pithColor, pithMask), rindColor, isRind);
    orangeMat.roughnessNode = mix(
      mix(float(0.24), float(0.68), pithMask),
      float(0.46),
      isRind,
    );
    // Warm translucent citrus glow through the juicy amber pulp
    const pulpGlow = float(1.0).sub(clamp(isRind.add(pithMask), 0.0, 1.0));
    orangeMat.emissiveNode = vec3(0.32, 0.13, 0.02)
      .mul(pulpGlow)
      .add(vec3(0.08, 0.03, 0.005));

    const orangeMesh = new THREE.Mesh(orangeGeo, orangeMat);
    orangeMesh.name = 'GluhweinHalfOrangeSlice';
    orangeMesh.position.set(-0.033, 0.051, 0.023);
    orangeMesh.rotation.set(0.14, 0.62, 0.36);
    orangeMesh.castShadow = false;
    orangeMesh.receiveShadow = false;
    this.mugPivot.add(orangeMesh);
  }

  private buildMugSteamSystem(): THREE.InstancedMesh {
    const geo = this.registerGeo(new THREE.PlaneGeometry(1, 1));
    geo.setAttribute('aSteamPos', this.mugSteamPosAttr);
    geo.setAttribute('aSteamMeta', this.mugSteamMetaAttr);

    const mat = this.registerMat(new THREE.MeshBasicNodeMaterial());
    mat.name = 'GluhweinSteamPuffsTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.NormalBlending;
    mat.side = THREE.DoubleSide;
    mat.fog = false;
    mat.lights = false;

    const aSteamPos = attribute('aSteamPos', 'vec3');
    // x = size, y = alpha, z = z-rotation rad, w = seed
    const aSteamMeta = attribute('aSteamMeta', 'vec4');

    const cRot = cos(aSteamMeta.z);
    const sRot = sin(aSteamMeta.z);
    const rx = positionLocal.x.mul(cRot).sub(positionLocal.y.mul(sRot));
    const ry = positionLocal.x.mul(sRot).add(positionLocal.y.mul(cRot));

    // In cameraGroup space, softly elongated vertical XY quad curls like rising vapor wisps
    mat.positionNode = aSteamPos.add(
      vec3(
        rx.mul(aSteamMeta.x).mul(0.86),
        ry.mul(aSteamMeta.x).mul(1.26),
        float(0.0),
      ),
    );

    const vAlpha = varying(aSteamMeta.y, 'vMugSteamAlpha');
    const vSeed = varying(aSteamMeta.w, 'vMugSteamSeed');

    // Organic soft multi-lobe curling vapor tendril (zero hard quad edges)
    const p = uv().sub(0.5).mul(2.0);
    const t = this.shaders.uniforms.time;
    const swirlX = sin(p.y.mul(3.4).sub(t.mul(1.65)).add(vSeed.mul(14.0)))
      .mul(0.22)
      .add(cos(p.y.mul(6.2).sub(t.mul(2.4)).add(vSeed.mul(7.0))).mul(0.08));
    const swirlY = cos(p.x.mul(2.6).add(t.mul(1.15)).add(vSeed.mul(9.0))).mul(0.12);
    const q = p.add(vec2(swirlX, swirlY));

    const r2Core = dot(q, q);
    const lobeA = dot(q.sub(vec2(0.2, 0.24)), q.sub(vec2(0.2, 0.24)));
    const lobeB = dot(q.sub(vec2(-0.22, -0.14)), q.sub(vec2(-0.22, -0.14)));
    const lobeC = dot(q.sub(vec2(0.06, -0.32)), q.sub(vec2(0.06, -0.32)));
    const c0 = max(float(0.0), float(1.0).sub(r2Core));
    const c1 = max(float(0.0), float(1.0).sub(lobeA.mul(1.55)));
    const c2 = max(float(0.0), float(1.0).sub(lobeB.mul(1.55)));
    const c3 = max(float(0.0), float(1.0).sub(lobeC.mul(1.75)));
    const cloud = clamp(
      c0
        .mul(c0)
        .mul(0.62)
        .add(c1.mul(c1).mul(0.36))
        .add(c2.mul(c2).mul(0.34))
        .add(c3.mul(c3).mul(0.24)),
      0.0,
      1.0,
    );
    // Feathered outer circular vignette guarantees zero square clipping
    const edgeMask = max(float(0.0), float(1.0).sub(dot(p, p)));
    const feather = edgeMask.mul(edgeMask).mul(edgeMask);
    const density = cloud.mul(feather);

    // Warm spiced-lantern glow near mug rim transitioning to silky cool vapor higher up
    const warmSteam = vec3(1.0, 0.93, 0.82);
    const coolSteam = vec3(0.9, 0.94, 1.0);
    mat.colorNode = mix(warmSteam, coolSteam, smoothstep(-0.6, 0.8, p.y));
    mat.opacityNode = clamp(density.mul(vAlpha), 0.0, 0.4);

    const mesh = new THREE.InstancedMesh(geo, mat, MUG_STEAM_COUNT);
    mesh.name = 'GluhweinSteamPuffsMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 10;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    initIdentityMatrices(mesh, MUG_STEAM_COUNT);
    return mesh;
  }

  private updateGluhweinMug(
    dt: number,
    elapsed: number,
    moveSpeed: number,
    isPhotoMode: boolean,
  ): void {
    const shouldShow =
      this.holdingGluhwein && !isPhotoMode && !this.cinemaHidden;
    const targetEquip = shouldShow ? 1 : 0;
    const equipRate = shouldShow ? MUG_SHOW_RATE : MUG_HIDE_RATE;
    const equipAlpha = 1 - Math.exp(-equipRate * dt);
    this.equipBlend += (targetEquip - this.equipBlend) * equipAlpha;

    if (this.equipBlend < 0.002 && !shouldShow) {
      this.equipBlend = 0;
      this.cameraGroup.visible = false;
      this.sipActive = false;
      this.sipElapsed = 0;
      return;
    }
    if (this.equipBlend > 0.998 && shouldShow) {
      this.equipBlend = 1;
    }

    this.cameraGroup.visible = true;

    // Smooth inertial walk speed tracking
    const clampedSpeed = Number.isFinite(moveSpeed)
      ? Math.min(Math.max(moveSpeed, 0), 6.0)
      : 0;
    const speedAlpha = 1 - Math.exp(-8.5 * dt);
    this.smoothedMoveSpeed += (clampedSpeed - this.smoothedMoveSpeed) * speedAlpha;
    if (this.smoothedMoveSpeed < 0.005) {
      this.smoothedMoveSpeed = 0;
    }
    this.walkPhase += this.smoothedMoveSpeed * dt * 2.15;

    // Cozy 1.35s Sip Animation (raise -> gentle drinking tilt -> return)
    let sipLift = 0;
    let sipTilt = 0;
    if (this.sipActive) {
      this.sipElapsed += dt;
      if (this.sipElapsed >= SIP_DURATION_SEC) {
        this.sipActive = false;
        this.sipElapsed = 0;
      } else {
        const u = this.sipElapsed / SIP_DURATION_SEC;
        if (u < 0.34) {
          sipLift = smoothstep01(u / 0.34);
          sipTilt = smoothstep01((u - 0.14) / 0.36) * 0.55;
        } else if (u < 0.68) {
          sipLift = 1.0;
          const mid = (u - 0.34) / 0.34;
          // Smooth rise to full drinking tilt at midpoint and begin easing back
          sipTilt = 0.55 + 0.45 * Math.sin(mid * Math.PI);
        } else {
          const back = (u - 0.68) / 0.32;
          sipLift = 1.0 - smoothstep01(back);
          sipTilt = (1.0 - smoothstep01(back * 1.15)) * 0.55;
        }
      }
    }

    const equipSmooth = smoothstep01(this.equipBlend);
    const hideFactor = 1 - equipSmooth;

    // Inertial walk sway + gentle breathing bob (damped softly during a sip)
    const swayAtten = 1 - sipLift * 0.72;
    const walkWeight = Math.min(this.smoothedMoveSpeed / 3.1, 1.35) * swayAtten;
    const swayX = Math.cos(this.walkPhase) * 0.011 * walkWeight;
    const swayY = -Math.abs(Math.sin(this.walkPhase)) * 0.009 * walkWeight;
    const swayRoll = -Math.cos(this.walkPhase) * 0.044 * walkWeight;
    const swayPitch = Math.sin(this.walkPhase * 2.0) * 0.022 * walkWeight;

    const breathX = Math.cos(elapsed * 0.84) * 0.0022 * swayAtten;
    const breathY = Math.sin(elapsed * 1.62) * 0.0038 * swayAtten;
    const breathRoll = Math.sin(elapsed * 1.12) * 0.012 * swayAtten;

    // Pose interpolation: rest lower-right -> sip center-bottom + slide-out when hidden
    const posX = MUG_REST_X + (0.04 - MUG_REST_X) * sipLift + swayX + breathX;
    const posY =
      MUG_REST_Y +
      (-0.11 - MUG_REST_Y) * sipLift +
      MUG_HIDE_OFFSET_Y * hideFactor +
      swayY +
      breathY;
    const posZ =
      MUG_REST_Z +
      (-0.31 - MUG_REST_Z) * sipLift +
      MUG_HIDE_OFFSET_Z * hideFactor;

    const rotX =
      MUG_REST_ROT_X +
      0.16 * sipLift +
      0.38 * sipTilt -
      0.34 * hideFactor +
      swayPitch;
    const rotY = MUG_REST_ROT_Y + 0.24 * sipLift;
    const rotZ =
      MUG_REST_ROT_Z +
      0.14 * sipTilt -
      0.18 * hideFactor +
      swayRoll +
      breathRoll;

    this.mugPivot.position.set(posX, posY, posZ);
    this.mugPivot.rotation.set(rotX, rotY, rotZ);

    // Compute wine-surface mouth origin in cameraGroup space (zero allocations)
    this.tmpMouthPos.set(0, 0.052, 0).applyQuaternion(this.mugPivot.quaternion);
    const originX = posX + this.tmpMouthPos.x;
    const originY = posY + this.tmpMouthPos.y;
    const originZ = posZ + this.tmpMouthPos.z;

    // Update 5 pooled rising steam wisps floating vertically upward in camera space
    const phaseStep = dt / MUG_STEAM_CYCLE_SEC;
    const windDriftX = -swayX * 1.15;
    for (let i = 0; i < MUG_STEAM_COUNT; i++) {
      const slot = this.mugSteamSlots[i];
      slot.phase += phaseStep;
      if (slot.phase >= 1) {
        slot.phase -= Math.floor(slot.phase);
      }

      const p = slot.phase;
      const riseY = p * 0.145;
      const curl =
        Math.sin(p * Math.PI * 2.2 + elapsed * 1.35 + slot.seed * 18.0) *
        (0.005 + p * 0.017) *
        slot.driftSign;
      const depthCurl =
        Math.cos(p * Math.PI * 1.8 + elapsed * 1.05 + slot.seed * 13.0) *
        (0.003 + p * 0.009);

      const px = originX + curl + windDriftX * p;
      const py = originY + riseY;
      const pz = originZ + depthCurl;

      const fadeIn = smoothstep01(p / 0.2);
      const fadeOut = 1.0 - smoothstep01((p - 0.52) / 0.48);
      const alpha = fadeIn * fadeOut * 0.34 * equipSmooth * (1.0 - sipTilt * 0.35);
      const size = 0.028 + p * 0.068;
      const spin = slot.seed * Math.PI * 2 + p * 1.45 * slot.driftSign;

      const i3 = i * 3;
      this.mugSteamPosArray[i3] = px;
      this.mugSteamPosArray[i3 + 1] = py;
      this.mugSteamPosArray[i3 + 2] = pz;

      const i4 = i * 4;
      this.mugSteamMetaArray[i4] = size;
      this.mugSteamMetaArray[i4 + 1] = alpha;
      this.mugSteamMetaArray[i4 + 2] = spin;
      this.mugSteamMetaArray[i4 + 3] = slot.seed;
    }

    this.mugSteamPosAttr.needsUpdate = true;
    this.mugSteamMetaAttr.needsUpdate = true;
  }

  // ---------------------------------------------------------------------------
  // 2. Pooled Snowballs & Powder / Steam Burst Particles (worldGroup)
  // ---------------------------------------------------------------------------

  private buildSnowballPoolMesh(): THREE.InstancedMesh {
    const geo = this.registerGeo(buildHandPackedSnowballGeometry());

    const mat = this.registerMat(new THREE.MeshStandardNodeMaterial());
    mat.name = 'ThrownSnowballTSL';
    mat.metalness = 0.0;
    mat.envMapIntensity = 1.15;

    // Multi-frequency hand-packed snow grain relief + recessed icy shadows + fine frost twinkle
    const grainCoarse = sin(positionLocal.x.mul(48.0).add(positionLocal.y.mul(39.0)))
      .mul(cos(positionLocal.z.mul(52.0).sub(positionLocal.y.mul(31.0))))
      .mul(0.5)
      .add(0.5);
    const grainFine = sin(positionLocal.x.mul(135.0).sub(positionLocal.z.mul(122.0)))
      .mul(cos(positionLocal.y.mul(140.0).add(positionLocal.x.mul(98.0))))
      .mul(0.5)
      .add(0.5);
    const packedGrain = grainCoarse.mul(0.62).add(grainFine.mul(0.38));

    mat.colorNode = mix(
      vec3(0.78, 0.87, 0.97),
      vec3(0.98, 0.995, 1.0),
      packedGrain.mul(0.58).add(0.42),
    );
    mat.roughnessNode = mix(float(0.86), float(0.62), grainFine);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const nW = normalize(normalWorld);
    const ndotv = max(dot(nW, viewDir), 0.0);
    const rim = float(1.0).sub(ndotv);
    const topGlow = max(nW.y, 0.0);
    const crystalSpark = smoothstep(0.86, 0.99, grainFine)
      .mul(float(0.45).add(rim.mul(0.55)))
      .mul(this.shaders.uniforms.snowSparkle);
    mat.emissiveNode = this.shaders.uniforms.ambientTint.rgb
      .mul(rim.mul(rim))
      .mul(0.36)
      .add(vec3(0.14, 0.18, 0.25).mul(float(0.3).add(topGlow.mul(0.4))))
      .add(vec3(0.55, 0.65, 0.8).mul(crystalSpark));

    const mesh = new THREE.InstancedMesh(geo, mat, SNOWBALL_POOL_SIZE);
    mesh.name = 'SnowballProjectilePoolMesh';
    mesh.frustumCulled = false;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    initIdentityMatrices(mesh, SNOWBALL_POOL_SIZE);
    mesh.count = 0;
    mesh.visible = false;
    return mesh;
  }

  private buildSnowballParticleSystem(): THREE.InstancedMesh {
    // Soft volumetric 3D puff sphere — reads crisply from every camera angle (including Photo Mode!)
    const geo = this.registerGeo(new THREE.IcosahedronGeometry(0.5, 1));
    geo.setAttribute('aPartColorAlpha', this.particleColorAlphaAttr);
    geo.setAttribute('aPartKind', this.particleKindAttr);

    const mat = this.registerMat(new THREE.MeshBasicNodeMaterial());
    mat.name = 'SnowballPowderAndSteamTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.NormalBlending;
    mat.side = THREE.FrontSide;
    mat.fog = true;
    mat.lights = false;

    const aColorAlpha = attribute('aPartColorAlpha', 'vec4');
    const aKind = attribute('aPartKind', 'float');

    const vColor = varying(aColorAlpha.rgb, 'vSbPartColor');
    const vAlpha = varying(aColorAlpha.w, 'vSbPartAlpha');
    const vKind = varying(aKind, 'vSbPartKind');

    // View-space spherical Fresnel soft edge: crisp frosty powder (kind=0) vs silky billowing steam (kind=1)
    const viewDir = normalize(positionView.negate());
    const nDotV = max(dot(normalize(normalView), viewDir), 0.0);
    const snowEdge = smoothstep(0.06, 0.56, nDotV);
    const steamEdge = nDotV.mul(nDotV).mul(nDotV);
    const shapeMask = mix(snowEdge, steamEdge, vKind);

    // Subtle spherical top-hemisphere twilight shading so bursts have 3D volume
    const hemiShade = float(0.78).add(max(normalWorld.y, 0.0).mul(0.26));
    mat.colorNode = vColor.mul(hemiShade);
    mat.opacityNode = clamp(shapeMask.mul(vAlpha), 0.0, 0.92);

    const mesh = new THREE.InstancedMesh(geo, mat, SNOWBALL_PARTICLE_POOL_SIZE);
    mesh.name = 'SnowballPowderBurstMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 6;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    initIdentityMatrices(mesh, SNOWBALL_PARTICLE_POOL_SIZE);
    mesh.count = 0;
    mesh.visible = false;
    return mesh;
  }

  private updateSnowballs(dt: number): void {
    let anyActive = false;
    for (let i = 0; i < SNOWBALL_POOL_SIZE; i++) {
      if (this.snowballs[i].active) {
        anyActive = true;
        break;
      }
    }

    if (!anyActive) {
      if (this.hadActiveSnowballs) {
        this.snowballMesh.count = 0;
        this.snowballMesh.visible = false;
        this.hadActiveSnowballs = false;
      }
      return;
    }

    const substeps = Math.max(1, Math.min(8, Math.ceil(dt / MAX_SUBSTEP_DT)));
    const subDt = dt / substeps;

    let visibleCount = 0;

    for (let i = 0; i < SNOWBALL_POOL_SIZE; i++) {
      const sb = this.snowballs[i];
      if (!sb.active) continue;

      let hitThisFrame = false;

      for (let s = 0; s < substeps; s++) {
        sb.age += subDt;
        sb.vy += SNOWBALL_GRAVITY * subDt;
        sb.x += sb.vx * subDt;
        sb.y += sb.vy * subDt;
        sb.z += sb.vz * subDt;

        sb.rotX += sb.spinX * subDt;
        sb.rotY += sb.spinY * subDt;
        sb.rotZ += sb.spinZ * subDt;

        // Check collisions in strict priority order:
        // 1. Snowmen  2. Station Bell  3. Fire Baskets  4. Ground & Plaza Colliders
        if (this.checkSnowballCollision(i, sb)) {
          sb.active = false;
          hitThisFrame = true;
          break;
        }

        // Expire out-of-bounds or overly old snowballs cleanly
        if (
          sb.age >= SNOWBALL_MAX_AGE_SEC ||
          sb.y < -10 ||
          Math.abs(sb.x) > SNOWBALL_WORLD_BOUND ||
          Math.abs(sb.z) > SNOWBALL_WORLD_BOUND
        ) {
          sb.active = false;
          hitThisFrame = true;
          break;
        }
      }

      if (hitThisFrame || !sb.active) continue;

      // Delicate frosty powder trail wisps behind flying snowballs
      sb.trailAccum += dt;
      if (sb.trailAccum >= SNOWBALL_TRAIL_INTERVAL_SEC) {
        sb.trailAccum %= SNOWBALL_TRAIL_INTERVAL_SEC;
        this.spawnPowderParticle(
          0,
          sb.x - sb.vx * 0.012 + (Math.random() - 0.5) * 0.04,
          sb.y - sb.vy * 0.012 + (Math.random() - 0.5) * 0.04,
          sb.z - sb.vz * 0.012 + (Math.random() - 0.5) * 0.04,
          (Math.random() - 0.5) * 0.42,
          -0.25 + Math.random() * 0.35,
          (Math.random() - 0.5) * 0.42,
          0.032,
          0.072,
          0.26 + Math.random() * 0.16,
          0.91,
          0.96,
          1.0,
          0.54,
          -1.8,
          2.6,
        );
      }

      this.tmpPos.set(sb.x, sb.y, sb.z);
      this.tmpEuler.set(sb.rotX, sb.rotY, sb.rotZ);
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpScale.set(1, 1, 1);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.snowballMesh.setMatrixAt(visibleCount, this.tmpMatrix);
      visibleCount += 1;
    }

    this.snowballMesh.count = visibleCount;
    this.snowballMesh.visible = visibleCount > 0;
    this.hadActiveSnowballs = visibleCount > 0;
    if (visibleCount > 0) {
      this.snowballMesh.instanceMatrix.needsUpdate = true;
    }
  }

  private checkSnowballCollision(slotIndex: number, sb: SnowballSlot): boolean {
    const x = sb.x;
    const y = sb.y;
    const z = sb.z;

    // 1. Snowmen (world.interactables where kind === 'snowman', radius 0.85m)
    // 2. Station Bell (world.interactables where kind === 'station-bell', radius 0.95m)
    const interactables = this.world.interactables;
    const interactableCount = interactables.length;
    let bellHitId: string | undefined;

    for (let i = 0; i < interactableCount; i++) {
      const target = interactables[i];
      if (target.kind === 'snowman') {
        const dx = x - target.position.x;
        const dy = y - target.position.y;
        const dz = z - target.position.z;
        if (dx * dx + dy * dy + dz * dz <= HIT_RADIUS_SNOWMAN_SQ) {
          this.spawnSnowBurst(x, y, z, 18, 1.15, false);
          this.emitHitEvent(slotIndex, 'snowman', target.id, x, y, z);
          return true;
        }
      } else if (target.kind === 'station-bell' && bellHitId === undefined) {
        const dx = x - target.position.x;
        const dy = y - target.position.y;
        const dz = z - target.position.z;
        if (dx * dx + dy * dy + dz * dz <= HIT_RADIUS_BELL_SQ) {
          bellHitId = target.id;
        }
      }
    }

    if (bellHitId !== undefined) {
      this.spawnSnowBurst(x, y, z, 15, 1.05, true);
      this.emitHitEvent(slotIndex, 'bell', bellHitId, x, y, z);
      return true;
    }

    // 3. Fire Baskets (world.firePitPositions, radius 0.85m)
    const firePits = this.world.firePitPositions;
    const fireCount = firePits.length;
    for (let i = 0; i < fireCount; i++) {
      const fp = firePits[i];
      const dx = x - fp.x;
      const dy = y - fp.y;
      const dz = z - fp.z;
      if (dx * dx + dy * dy + dz * dz <= HIT_RADIUS_FIRE_SQ) {
        this.spawnFireSteamPuff(x, Math.max(y, fp.y + 0.05), z, 18);
        this.emitHitEvent(slotIndex, 'fire', undefined, x, y, z);
        return true;
      }
    }

    // 4a. Ground collision (world.groundSampler(x, z).height + 0.06)
    if (y < 4.5) {
      const groundY = this.world.groundSampler(x, z).height + 0.06;
      if (y <= groundY) {
        const hitY = groundY;
        this.spawnSnowBurst(x, hitY + 0.03, z, 14, 0.92, false);
        this.emitHitEvent(slotIndex, 'ground', undefined, x, hitY, z);
        return true;
      }
    }

    // 4b. Plaza static colliders (world.colliders)
    const colliders = this.world.colliders;
    const colCount = colliders.length;
    for (let i = 0; i < colCount; i++) {
      if (this.intersectsStaticCollider(colliders[i], x, y, z)) {
        this.spawnSnowBurst(x, y, z, 14, 0.95, false);
        this.emitHitEvent(slotIndex, 'ground', undefined, x, y, z);
        return true;
      }
    }

    return false;
  }

  private intersectsStaticCollider(
    col: StaticCollider,
    x: number,
    y: number,
    z: number,
  ): boolean {
    if (col.kind === 'box') {
      const min = col.min;
      const max = col.max;
      if (!min || !max) return false;
      return (
        x >= min.x - SNOWBALL_RADIUS &&
        x <= max.x + SNOWBALL_RADIUS &&
        y >= min.y - SNOWBALL_RADIUS &&
        y <= max.y + SNOWBALL_RADIUS &&
        z >= min.z - SNOWBALL_RADIUS &&
        z <= max.z + SNOWBALL_RADIUS
      );
    }

    if (col.kind === 'cylinder') {
      const center = col.center;
      const radius = col.radius;
      if (!center || radius === undefined || radius <= 0) return false;
      const rSum = radius + SNOWBALL_RADIUS;
      const dx = x - center.x;
      if (dx > rSum || dx < -rSum) return false;
      const dz = z - center.z;
      if (dz > rSum || dz < -rSum) return false;
      if (dx * dx + dz * dz > rSum * rSum) return false;

      if (col.halfHeight !== undefined) {
        const halfH = col.halfHeight + SNOWBALL_RADIUS;
        if (y < center.y - halfH || y > center.y + halfH) return false;
      } else if (y < center.y - 2.5 || y > center.y + 3.5) {
        return false;
      }
      return true;
    }

    return false;
  }

  private emitHitEvent(
    slotIndex: number,
    kind: SnowballHitKind,
    targetId: string | undefined,
    x: number,
    y: number,
    z: number,
  ): void {
    const ev = this.hitEvents[slotIndex];
    ev.kind = kind;
    ev.targetId = targetId;
    ev.position.set(x, y, z);
    this.onSnowballHit(ev);
  }

  private spawnSnowBurst(
    x: number,
    y: number,
    z: number,
    count: number,
    speedScale: number,
    addWarmBrassGlint: boolean,
  ): void {
    // 1. Crisp flying packed-snow chunks (heavier ballistic scatter on impact)
    const chunkCount = Math.max(6, Math.round(count * 0.55));
    for (let i = 0; i < chunkCount; i++) {
      const theta = Math.random() * Math.PI * 2;
      const upBias = 0.25 + Math.random() * 0.82;
      const speed = (1.35 + Math.random() * 3.1) * speedScale;
      const horiz = Math.sqrt(Math.max(0.05, 1.0 - upBias * upBias * 0.45));
      const vx = Math.cos(theta) * horiz * speed;
      const vy = (0.95 + Math.random() * 2.6) * speedScale;
      const vz = Math.sin(theta) * horiz * speed;

      const isGoldenGlint = addWarmBrassGlint && i < 3;
      const isCoolFlake = !isGoldenGlint && i % 3 === 0;
      const r = isGoldenGlint ? 1.0 : isCoolFlake ? 0.84 : 0.96;
      const g = isGoldenGlint ? 0.9 : isCoolFlake ? 0.92 : 0.98;
      const b = isGoldenGlint ? 0.68 : 1.0;

      this.spawnPowderParticle(
        0,
        x + (Math.random() - 0.5) * 0.1,
        y + (Math.random() - 0.5) * 0.08,
        z + (Math.random() - 0.5) * 0.1,
        vx,
        vy,
        vz,
        0.028 + Math.random() * 0.032,
        0.05 + Math.random() * 0.04,
        0.34 + Math.random() * 0.28,
        r,
        g,
        b,
        0.9,
        -9.4,
        1.8,
      );
    }

    // 2. Soft billowing snow-puff powder cloud hanging gently in the cold night air
    const puffCount = Math.max(8, Math.round(count * 0.85));
    for (let i = 0; i < puffCount; i++) {
      const theta = Math.random() * Math.PI * 2;
      const speed = (0.45 + Math.random() * 1.45) * speedScale;
      const vx = Math.cos(theta) * speed;
      const vy = (0.35 + Math.random() * 1.15) * speedScale;
      const vz = Math.sin(theta) * speed;

      this.spawnPowderParticle(
        1,
        x + (Math.random() - 0.5) * 0.14,
        y + (Math.random() - 0.5) * 0.1,
        z + (Math.random() - 0.5) * 0.14,
        vx,
        vy,
        vz,
        0.075 + Math.random() * 0.055,
        0.24 + Math.random() * 0.16,
        0.52 + Math.random() * 0.38,
        0.92,
        0.96,
        1.0,
        0.52,
        -1.6,
        3.8,
      );
    }
  }

  private spawnFireSteamPuff(
    x: number,
    y: number,
    z: number,
    count: number,
  ): void {
    for (let i = 0; i < count; i++) {
      const theta = Math.random() * Math.PI * 2;
      const spread = 0.35 + Math.random() * 0.95;
      const vx = Math.cos(theta) * spread;
      const vy = 1.45 + Math.random() * 1.95;
      const vz = Math.sin(theta) * spread;
      const warmTint = i < 5 ? 1.0 : 0.0;

      this.spawnPowderParticle(
        1,
        x + (Math.random() - 0.5) * 0.24,
        y + Math.random() * 0.16,
        z + (Math.random() - 0.5) * 0.24,
        vx,
        vy,
        vz,
        0.16 + Math.random() * 0.08,
        0.54 + Math.random() * 0.28,
        0.85 + Math.random() * 0.6,
        warmTint > 0.5 ? 1.0 : 0.95,
        warmTint > 0.5 ? 0.93 : 0.97,
        warmTint > 0.5 ? 0.85 : 1.0,
        0.64,
        0.65, // gentle upward thermal buoyancy
        1.75,
      );
    }
  }

  private spawnPowderParticle(
    kind: number,
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    startSize: number,
    endSize: number,
    maxAge: number,
    r: number,
    g: number,
    b: number,
    baseAlpha: number,
    gravity: number,
    drag: number,
  ): void {
    // Prefer an inactive slot before recycling ring cursor
    let p = this.particles[this.particleCursor];
    if (p.active) {
      for (let i = 1; i < SNOWBALL_PARTICLE_POOL_SIZE; i++) {
        const idx = (this.particleCursor + i) % SNOWBALL_PARTICLE_POOL_SIZE;
        if (!this.particles[idx].active) {
          this.particleCursor = idx;
          p = this.particles[idx];
          break;
        }
      }
    }
    this.particleCursor =
      (this.particleCursor + 1) % SNOWBALL_PARTICLE_POOL_SIZE;

    p.active = true;
    p.kind = kind;
    p.age = 0;
    p.maxAge = maxAge;
    p.x = x;
    p.y = y;
    p.z = z;
    p.vx = vx;
    p.vy = vy;
    p.vz = vz;
    p.startSize = startSize;
    p.endSize = endSize;
    p.rotX = Math.random() * Math.PI * 2;
    p.rotY = Math.random() * Math.PI * 2;
    p.rotZ = Math.random() * Math.PI * 2;
    p.spinX = (Math.random() - 0.5) * 4.5;
    p.spinY = (Math.random() - 0.5) * 4.5;
    p.r = r;
    p.g = g;
    p.b = b;
    p.baseAlpha = baseAlpha;
    p.gravity = gravity;
    p.drag = drag;
  }

  private updateSnowballParticles(dt: number): void {
    let activeCount = 0;

    for (let i = 0; i < SNOWBALL_PARTICLE_POOL_SIZE; i++) {
      const p = this.particles[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.maxAge) {
        p.active = false;
        continue;
      }

      const damp = Math.exp(-p.drag * dt);
      p.vx *= damp;
      p.vz *= damp;
      p.vy = (p.vy + p.gravity * dt) * (p.kind > 0.5 ? damp : 1.0);

      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;
      p.rotX += p.spinX * dt;
      p.rotY += p.spinY * dt;

      const u = p.age / p.maxAge;
      const size = p.startSize + (p.endSize - p.startSize) * u;
      const fadeIn = smoothstep01(u / 0.14);
      const fadeOut = 1.0 - smoothstep01((u - 0.35) / 0.65);
      const alpha = p.baseAlpha * fadeIn * fadeOut;

      this.tmpPos.set(p.x, p.y, p.z);
      this.tmpEuler.set(p.rotX, p.rotY, p.rotZ);
      this.tmpQuat.setFromEuler(this.tmpEuler);
      this.tmpScale.set(size, size, size);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.particleMesh.setMatrixAt(activeCount, this.tmpMatrix);

      const i4 = activeCount * 4;
      this.particleColorAlphaArray[i4] = p.r;
      this.particleColorAlphaArray[i4 + 1] = p.g;
      this.particleColorAlphaArray[i4 + 2] = p.b;
      this.particleColorAlphaArray[i4 + 3] = alpha;
      this.particleKindArray[activeCount] = p.kind;

      activeCount += 1;
    }

    if (activeCount === 0) {
      if (this.hadActiveParticles) {
        this.particleMesh.count = 0;
        this.particleMesh.visible = false;
        this.hadActiveParticles = false;
      }
      return;
    }

    this.particleMesh.count = activeCount;
    this.particleMesh.visible = true;
    this.hadActiveParticles = true;
    this.particleMesh.instanceMatrix.needsUpdate = true;
    this.particleColorAlphaAttr.needsUpdate = true;
    this.particleKindAttr.needsUpdate = true;
  }
}
