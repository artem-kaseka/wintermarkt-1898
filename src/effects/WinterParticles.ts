import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  color,
  cos,
  dot,
  float,
  fract,
  length,
  max,
  min,
  mix,
  normalize,
  positionLocal,
  sin,
  smoothstep,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import type {
  TrainFrameEvent,
  TSLShaderUniforms,
  WeatherIntensity,
} from '../types/MarketTypes';

// ---------------------------------------------------------------------------
// Configuration & Tuning Constants
// ---------------------------------------------------------------------------

const SNOW_COUNT = 16_000;
const MIN_SNOW_COUNT = 10_000;
const SNOW_VOLUME_X = 52;
const SNOW_VOLUME_Y = 24;
const SNOW_VOLUME_Z = 52;

const TRAIN_STEAM_COUNT = 260;
const COCOA_STEAM_COUNT = 64;
const TOTAL_STEAM_COUNT = TRAIN_STEAM_COUNT + COCOA_STEAM_COUNT;

const EMBER_COUNT = 180;

const MAX_DT = 0.08;
const WORLD_UP = new THREE.Vector3(0, 1, 0);

export interface WinterParticlesConfig {
  uniforms: TSLShaderUniforms;
  firePitPositions: THREE.Vector3[];
  cocoaSteamPositions: THREE.Vector3[];
  treePosition: THREE.Vector3;
}

export interface WinterParticlesUpdateInput {
  dt: number;
  elapsed: number;
  camera: THREE.Camera;
  weather: WeatherIntensity;
  trainEvent: TrainFrameEvent;
  chimneyPos: THREE.Vector3;
  cylinderLeftPos: THREE.Vector3;
  cylinderRightPos: THREE.Vector3;
  fireboxPos: THREE.Vector3;
}

interface SteamParticle {
  active: boolean;
  age: number;
  maxAge: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  startScale: number;
  endScale: number;
  rotation: number;
  rotSpeed: number;
  baseOpacity: number;
  warmth: number;
  drag: number;
  buoyancy: number;
  curlPhase: number;
  curlAmp: number;
}

interface EmberParticle {
  active: boolean;
  age: number;
  maxAge: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  size: number;
  heat: number;
  swirlPhase: number;
  swirlFreq: number;
  swirlAmp: number;
  flickerPhase: number;
}

interface FirePitBoost {
  position: THREE.Vector3;
  remaining: number;
}

// ---------------------------------------------------------------------------
// Deterministic Seeded PRNG & Procedural Cloud Texture Synthesis
// ---------------------------------------------------------------------------

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createVolumetricSteamTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    const rng = createSeededRng(189803);

    // Base soft cloud body so puff center always has organic volumetric cohesion
    const coreGrad = ctx.createRadialGradient(
      size * 0.5,
      size * 0.48,
      size * 0.04,
      size * 0.5,
      size * 0.5,
      size * 0.44,
    );
    coreGrad.addColorStop(0, 'rgba(248, 250, 255, 0.52)');
    coreGrad.addColorStop(0.45, 'rgba(225, 232, 244, 0.28)');
    coreGrad.addColorStop(0.78, 'rgba(190, 202, 220, 0.08)');
    coreGrad.addColorStop(1, 'rgba(180, 195, 215, 0)');
    ctx.fillStyle = coreGrad;
    ctx.fillRect(0, 0, size, size);

    // Multi-lobe turbulent billow puffs for soft wispy vapor silhouettes
    const lobeCount = 26;
    for (let i = 0; i < lobeCount; i++) {
      const angle = (i / lobeCount) * Math.PI * 2 + rng() * 0.55;
      const dist = (0.04 + Math.pow(rng(), 0.72) * 0.24) * size;
      const cx = size * 0.5 + Math.cos(angle) * dist;
      const cy = size * 0.5 + Math.sin(angle) * dist;
      const radius = (0.14 + rng() * 0.17) * size;
      const topLight = cy < size * 0.52 ? 255 : 220;
      const alpha = 0.08 + rng() * 0.14;

      const grad = ctx.createRadialGradient(cx, cy, radius * 0.05, cx, cy, radius);
      grad.addColorStop(0, `rgba(${topLight}, ${topLight}, 255, ${alpha.toFixed(3)})`);
      grad.addColorStop(
        0.52,
        `rgba(${topLight - 14}, ${topLight - 10}, 244, ${(alpha * 0.45).toFixed(3)})`,
      );
      grad.addColorStop(1, 'rgba(185, 198, 218, 0)');

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    // Soft outer feather vignette guaranteeing zero hard quad edges
    ctx.globalCompositeOperation = 'destination-in';
    const maskGrad = ctx.createRadialGradient(
      size * 0.5,
      size * 0.5,
      size * 0.14,
      size * 0.5,
      size * 0.5,
      size * 0.49,
    );
    maskGrad.addColorStop(0, 'rgba(255, 255, 255, 1)');
    maskGrad.addColorStop(0.68, 'rgba(255, 255, 255, 0.72)');
    maskGrad.addColorStop(0.92, 'rgba(255, 255, 255, 0.15)');
    maskGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
    ctx.fillStyle = maskGrad;
    ctx.fillRect(0, 0, size, size);
    ctx.globalCompositeOperation = 'source-over';
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

function initIdentityMatrices(mesh: THREE.InstancedMesh, count: number): void {
  const identity = new THREE.Matrix4();
  for (let i = 0; i < count; i++) {
    mesh.setMatrixAt(i, identity);
  }
  mesh.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// WinterParticles System
// ---------------------------------------------------------------------------

export class WinterParticles {
  public readonly group = new THREE.Group();

  private readonly uniforms: TSLShaderUniforms;
  private readonly firePitPositions: THREE.Vector3[];
  private readonly cocoaSteamPositions: THREE.Vector3[];
  private readonly treePosition: THREE.Vector3;

  // Shared camera basis & dynamic uniforms updated once per frame
  private readonly uCamRight = uniform(new THREE.Vector3(1, 0, 0));
  private readonly uCamUp = uniform(new THREE.Vector3(0, 1, 0));
  private readonly uVolumeCenter = uniform(new THREE.Vector3(0, 11, 0));
  private readonly uSnowDensity = uniform(0.68);
  private readonly uSnowFallDist = uniform(0.0);
  private readonly uSnowWindOffset = uniform(new THREE.Vector2(0, 0));
  private readonly uSnowOpacity = uniform(0.84);
  private readonly uTreeGlowPos = uniform(new THREE.Vector3(0, 5.8, 0));
  private readonly uFireboxPos = uniform(new THREE.Vector3(0, 1.3, 18));

  // 1) GPU-animated 16,000 snowflakes
  private readonly snowMesh: THREE.InstancedMesh;
  private readonly snowGeo: THREE.PlaneGeometry;
  private readonly snowMat: THREE.MeshBasicNodeMaterial;
  private maxSnowCount = SNOW_COUNT;
  private snowDensityValue = 0.68;
  private snowFallScaleValue = 1.0;
  private snowFallDistValue = 0.0;
  private snowOpacityValue = 0.84;

  // 2) Steam locomotive plumes (260) + Glühwein/brazier steam wisps (64)
  private readonly steamTexture: THREE.CanvasTexture;
  private readonly steamMesh: THREE.InstancedMesh;
  private readonly steamGeo: THREE.PlaneGeometry;
  private readonly steamMat: THREE.MeshBasicNodeMaterial;
  private readonly steamPosArray: Float32Array;
  private readonly steamParamArray: Float32Array;
  private readonly steamPosAttr: THREE.InstancedBufferAttribute;
  private readonly steamParamAttr: THREE.InstancedBufferAttribute;
  private readonly steamPool: SteamParticle[] = [];
  private trainSteamCursor = 0;
  private cocoaSteamCursor = TRAIN_STEAM_COUNT;
  private idleChimneyTimer = 0;
  private cylinderSteamTimer = 0;
  private cocoaSteamTimer = 0;

  // 3) Floating HDR orange-gold embers (180)
  private readonly emberMesh: THREE.InstancedMesh;
  private readonly emberGeo: THREE.PlaneGeometry;
  private readonly emberMat: THREE.MeshBasicNodeMaterial;
  private readonly emberPosArray: Float32Array;
  private readonly emberParamArray: Float32Array;
  private readonly emberPosAttr: THREE.InstancedBufferAttribute;
  private readonly emberParamAttr: THREE.InstancedBufferAttribute;
  private readonly emberPool: EmberParticle[] = [];
  private emberCursor = 0;
  private emberSpawnAccum = 0;
  private readonly fireBoosts: FirePitBoost[] = [];

  // Reusable scratch vectors (zero per-frame allocations)
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpCamRight = new THREE.Vector3();
  private readonly tmpCamUp = new THREE.Vector3();
  private readonly tmpCamBack = new THREE.Vector3();
  private readonly tmpTargetCenter = new THREE.Vector3();
  private readonly tmpLocoRight = new THREE.Vector3();

  private disposed = false;

  constructor(config: WinterParticlesConfig) {
    this.group.name = 'WinterParticlesRoot';
    this.uniforms = config.uniforms;
    this.firePitPositions = config.firePitPositions.map((p) => p.clone());
    this.cocoaSteamPositions = config.cocoaSteamPositions.map((p) => p.clone());
    this.treePosition = config.treePosition.clone();

    this.uTreeGlowPos.value.set(
      this.treePosition.x,
      this.treePosition.y + 5.8,
      this.treePosition.z,
    );

    // 1. Build 16,000 GPU-animated TSL snowflakes
    const snowBuilt = this.buildSnowSystem();
    this.snowGeo = snowBuilt.geo;
    this.snowMat = snowBuilt.mat;
    this.snowMesh = snowBuilt.mesh;
    this.group.add(this.snowMesh);

    // 2. Build volumetric steam plumes (locomotive chimney + cylinder jets + cocoa/brazier steam)
    this.steamTexture = createVolumetricSteamTexture();
    this.steamPosArray = new Float32Array(TOTAL_STEAM_COUNT * 3);
    this.steamParamArray = new Float32Array(TOTAL_STEAM_COUNT * 4);
    this.steamPosAttr = new THREE.InstancedBufferAttribute(this.steamPosArray, 3);
    this.steamParamAttr = new THREE.InstancedBufferAttribute(
      this.steamParamArray,
      4,
    );
    this.steamPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.steamParamAttr.setUsage(THREE.DynamicDrawUsage);

    const steamBuilt = this.buildSteamSystem();
    this.steamGeo = steamBuilt.geo;
    this.steamMat = steamBuilt.mat;
    this.steamMesh = steamBuilt.mesh;
    this.group.add(this.steamMesh);

    // 3. Build 180 floating HDR orange-gold embers
    this.emberPosArray = new Float32Array(EMBER_COUNT * 3);
    this.emberParamArray = new Float32Array(EMBER_COUNT * 4);
    this.emberPosAttr = new THREE.InstancedBufferAttribute(this.emberPosArray, 3);
    this.emberParamAttr = new THREE.InstancedBufferAttribute(
      this.emberParamArray,
      4,
    );
    this.emberPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.emberParamAttr.setUsage(THREE.DynamicDrawUsage);

    const emberBuilt = this.buildEmberSystem();
    this.emberGeo = emberBuilt.geo;
    this.emberMat = emberBuilt.mat;
    this.emberMesh = emberBuilt.mesh;
    this.group.add(this.emberMesh);

    // Seed initial cocoa steam and fire-pit embers so the plaza feels alive on frame 1
    this.seedAmbientParticles();
  }

  public boostFirePit(position: THREE.Vector3): void {
    if (this.disposed) return;

    // Immediate celebratory burst of bright orange-gold sparks
    const burstCount = 32;
    for (let i = 0; i < burstCount; i++) {
      this.spawnEmber(position, true);
    }

    // Refresh or register temporary thermal-draft boost for ~4.8 seconds
    for (const entry of this.fireBoosts) {
      if (entry.position.distanceToSquared(position) < 2.25) {
        entry.remaining = 4.8;
        return;
      }
    }
    this.fireBoosts.push({
      position: position.clone(),
      remaining: 4.8,
    });
  }

  /**
   * Adjusts active GPU snowflake budget smoothly between 10,000 and 16,000 instances
   * (default 1.0 => full 16,000 flakes) without allocating or rebuilding buffers.
   */
  public setQualityScale(scale: number): void {
    if (this.disposed) return;
    const minFraction = MIN_SNOW_COUNT / SNOW_COUNT;
    const clamped = THREE.MathUtils.clamp(scale, minFraction, 1.0);
    this.maxSnowCount =
      clamped >= 0.999 ? SNOW_COUNT : Math.max(MIN_SNOW_COUNT, Math.round(clamped * SNOW_COUNT));
    this.syncSnowMeshCount();
  }

  private syncSnowMeshCount(): void {
    // aSeed.w is strictly monotonic (i / SNOW_COUNT), so instances above (snowDensity + margin)
    // always have densityGate === 0 and can be skipped at draw-call level with zero visual change.
    const activeByWeather = Math.min(
      SNOW_COUNT,
      Math.ceil(Math.min(1.0, this.snowDensityValue + 0.015) * SNOW_COUNT),
    );
    this.snowMesh.count = Math.min(this.maxSnowCount, activeByWeather);
  }

  public update(input: WinterParticlesUpdateInput): void {
    if (this.disposed) return;

    const dt = Math.min(Math.max(input.dt, 0), MAX_DT);
    const { camera, weather } = input;

    // Extract camera billboard basis (works identically on WebGPU & WebGL2)
    camera.updateMatrixWorld();
    camera.matrixWorld.extractBasis(
      this.tmpCamRight,
      this.tmpCamUp,
      this.tmpCamBack,
    );
    this.uCamRight.value.copy(this.tmpCamRight).normalize();
    this.uCamUp.value.copy(this.tmpCamUp).normalize();

    // Smoothly track camera inside the plaza volume for the 16k snowfall box
    camera.getWorldPosition(this.tmpCamPos);
    this.tmpTargetCenter.set(
      THREE.MathUtils.clamp(this.tmpCamPos.x, -22, 22),
      THREE.MathUtils.clamp(this.tmpCamPos.y + 4.0, 9.5, 20.5),
      THREE.MathUtils.clamp(this.tmpCamPos.z, -22, 22),
    );
    const followAlpha = 1 - Math.exp(-3.2 * dt);
    this.uVolumeCenter.value.lerp(this.tmpTargetCenter, followAlpha);
    this.uFireboxPos.value.copy(input.fireboxPos);

    // Smoothly scale snowfall density, terminal fall speed, and opacity by weather preset
    let targetDensity = 0.68;
    let targetFallScale = 1.05;
    let targetOpacity = 0.86;
    if (weather === 'calm') {
      targetDensity = 0.28;
      targetFallScale = 0.65;
      targetOpacity = 0.72;
    } else if (weather === 'blizzard') {
      targetDensity = 1.0;
      targetFallScale = 1.72;
      targetOpacity = 0.96;
    }

    const weatherAlpha = 1 - Math.exp(-2.4 * dt);
    this.snowDensityValue += (targetDensity - this.snowDensityValue) * weatherAlpha;
    this.snowFallScaleValue +=
      (targetFallScale - this.snowFallScaleValue) * weatherAlpha;
    this.snowOpacityValue += (targetOpacity - this.snowOpacityValue) * weatherAlpha;

    // Integrate fall distance & wind advection incrementally so weather transitions never phase-jump
    this.snowFallDistValue += dt * this.snowFallScaleValue;
    const windSpeed = 0.35 + this.uniforms.windStrength.value * 2.85;
    this.uSnowWindOffset.value.x +=
      this.uniforms.windDirection.value.x * windSpeed * dt;
    this.uSnowWindOffset.value.y +=
      this.uniforms.windDirection.value.y * windSpeed * dt;

    this.uSnowDensity.value = this.snowDensityValue;
    this.uSnowFallDist.value = this.snowFallDistValue;
    this.uSnowOpacity.value = this.snowOpacityValue;
    this.syncSnowMeshCount();

    // Update locomotive steam, cocoa steam, and floating embers
    this.updateSteamPlumes(dt, input);
    this.updateEmbers(dt, input.elapsed);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.snowGeo.dispose();
    this.snowMat.dispose();

    this.steamGeo.dispose();
    this.steamMat.dispose();
    this.steamTexture.dispose();

    this.emberGeo.dispose();
    this.emberMat.dispose();

    this.group.clear();
  }

  // ---------------------------------------------------------------------------
  // 1. 16,000 GPU-Animated TSL Snowflakes
  // ---------------------------------------------------------------------------

  private buildSnowSystem(): {
    geo: THREE.PlaneGeometry;
    mat: THREE.MeshBasicNodeMaterial;
    mesh: THREE.InstancedMesh;
  } {
    const geo = new THREE.PlaneGeometry(1, 1);
    const rng = createSeededRng(18981224);

    const basePosArr = new Float32Array(SNOW_COUNT * 3);
    const seedArr = new Float32Array(SNOW_COUNT * 4);
    const speedArr = new Float32Array(SNOW_COUNT);
    const sizeArr = new Float32Array(SNOW_COUNT);

    for (let i = 0; i < SNOW_COUNT; i++) {
      basePosArr[i * 3] = rng();
      basePosArr[i * 3 + 1] = rng();
      basePosArr[i * 3 + 2] = rng();

      seedArr[i * 4] = rng() * Math.PI * 2; // phase
      seedArr[i * 4 + 1] = 0.68 + rng() * 0.95; // curl frequency
      seedArr[i * 4 + 2] = (rng() - 0.5) * 3.4; // tumble angular speed
      seedArr[i * 4 + 3] = i / SNOW_COUNT; // uniform density threshold [0..1)

      // Bias sizes slightly toward delicate fine flakes with occasional plump crystals
      const sizeRand = rng();
      speedArr[i] = 0.68 + rng() * 0.95;
      sizeArr[i] = 0.026 + Math.pow(sizeRand, 1.55) * 0.056;
    }

    geo.setAttribute('aBasePos', new THREE.InstancedBufferAttribute(basePosArr, 3));
    geo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seedArr, 4));
    geo.setAttribute('aSpeed', new THREE.InstancedBufferAttribute(speedArr, 1));
    geo.setAttribute('aSize', new THREE.InstancedBufferAttribute(sizeArr, 1));

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WintermarktSnowflakesTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.NormalBlending;
    mat.fog = true;
    mat.side = THREE.FrontSide;
    mat.lights = false;

    const aBasePos = attribute('aBasePos', 'vec3');
    const aSeed = attribute('aSeed', 'vec4');
    const aSpeed = attribute('aSpeed', 'float');
    const aSize = attribute('aSize', 'float');

    const t = this.uniforms.time;
    const windStr = this.uniforms.windStrength;
    const volCenter = this.uVolumeCenter;

    // Vertical world wrap inside the 24m height band (integrated fall distance avoids weather jumps)
    const rawY = aBasePos.y
      .mul(SNOW_VOLUME_Y)
      .sub(this.uSnowFallDist.mul(aSpeed));
    const relY = fract(rawY.sub(volCenter.y).div(SNOW_VOLUME_Y).add(0.5))
      .sub(0.5)
      .mul(SNOW_VOLUME_Y);
    const worldY = volCenter.y.add(relY);

    // Multi-frequency curl-like sinusoidal wind drift + integrated wind advection
    const speedWindFactor = float(0.74).add(aSpeed.mul(0.32));
    const advectX = this.uSnowWindOffset.x.mul(speedWindFactor);
    const advectZ = this.uSnowWindOffset.y.mul(speedWindFactor);

    const curlAmp = float(0.45).add(windStr.mul(0.58));
    const swirlX = sin(t.mul(1.12).mul(aSeed.y).add(aSeed.x).add(worldY.mul(0.38)))
      .mul(curlAmp)
      .add(cos(t.mul(2.05).mul(aSeed.y).add(aBasePos.z.mul(11.3))).mul(0.24));
    const swirlZ = cos(
      t.mul(1.04).mul(aSeed.y).add(aSeed.x.mul(1.37)).add(worldY.mul(0.34)),
    )
      .mul(curlAmp)
      .add(sin(t.mul(1.88).mul(aSeed.y).add(aBasePos.x.mul(11.7))).mul(0.24));

    const rawX = aBasePos.x.mul(SNOW_VOLUME_X).add(advectX).add(swirlX);
    const rawZ = aBasePos.z.mul(SNOW_VOLUME_Z).add(advectZ).add(swirlZ);

    const relX = fract(rawX.sub(volCenter.x).div(SNOW_VOLUME_X).add(0.5))
      .sub(0.5)
      .mul(SNOW_VOLUME_X);
    const relZ = fract(rawZ.sub(volCenter.z).div(SNOW_VOLUME_Z).add(0.5))
      .sub(0.5)
      .mul(SNOW_VOLUME_Z);

    const flakeCenter = vec3(
      volCenter.x.add(relX),
      worldY,
      volCenter.z.add(relZ),
    );

    // Smooth boundary + ground fade so flakes never pop at volume edges or below snow
    const edgeX = float(1.0).sub(
      smoothstep(SNOW_VOLUME_X * 0.36, SNOW_VOLUME_X * 0.5, abs(relX)),
    );
    const edgeZ = float(1.0).sub(
      smoothstep(SNOW_VOLUME_Z * 0.36, SNOW_VOLUME_Z * 0.5, abs(relZ)),
    );
    const edgeY = float(1.0).sub(
      smoothstep(SNOW_VOLUME_Y * 0.34, SNOW_VOLUME_Y * 0.5, abs(relY)),
    );
    const groundFade = smoothstep(-0.1, 0.45, worldY);

    // Weather density reveal (smooth transition across calm / snowfall / blizzard)
    const densityGate = float(1.0).sub(
      smoothstep(this.uSnowDensity.sub(0.12), this.uSnowDensity, aSeed.w),
    );

    // Distance fade near camera lens so no flake blocks the viewport abruptly
    const camDist = length(flakeCenter.sub(cameraPosition));
    const nearFade = smoothstep(0.45, 1.85, camDist);
    const farFade = float(1.0).sub(smoothstep(21.0, 29.5, camDist));
    const visibility = edgeX
      .mul(edgeZ)
      .mul(edgeY)
      .mul(groundFade)
      .mul(densityGate)
      .mul(nearFade)
      .mul(farFade);

    // Collapse invisible / density-gated / out-of-range flakes to zero area in vertex stage
    // and tighten billboard padding (~0.82x) to cut transparent corner overdraw by ~33%
    const activeScaleMask = smoothstep(0.0, 0.04, visibility);
    const flakeScale = aSize
      .mul(0.82)
      .mul(float(0.88).add(this.uSnowDensity.mul(0.26)))
      .mul(activeScaleMask);

    // Camera-facing FrontSide billboard (no trig spin needed for radially symmetric disc)
    const billboardOffset = this.uCamRight
      .mul(positionLocal.x)
      .add(this.uCamUp.mul(positionLocal.y))
      .mul(flakeScale);
    mat.positionNode = flakeCenter.add(billboardOffset);

    // --- VERTEX-STAGE LIGHTING (moved completely out of fragment shader) ---
    // Dynamic Warm Illumination Pickup #1: Moving Locomotive Headlamp Cone
    const fromLamp = flakeCenter.sub(this.uniforms.headlampPos);
    const lampDist = max(length(fromLamp), 0.25);
    const lampRay = fromLamp.div(lampDist);
    const lampForward = normalize(this.uniforms.headlampDir);
    const spotCos = dot(lampRay, lampForward);
    const spotCone = smoothstep(0.76, 0.965, spotCos);
    const lampAtten = float(1.0).div(
      float(1.0)
        .add(lampDist.mul(0.055))
        .add(lampDist.mul(lampDist).mul(0.0052)),
    );
    const headlampPickup = spotCone.mul(lampAtten);

    // Dynamic Warm Illumination Pickup #2: Central Hero Tree + Market Stall Ring
    const treeDist = length(flakeCenter.sub(this.uTreeGlowPos));
    const treeGlow = float(1.0).sub(smoothstep(2.5, 14.5, treeDist));

    const radialXZ = length(vec2(flakeCenter.x, flakeCenter.z));
    const stallRingDist = abs(radialXZ.sub(12.2));
    const stallRingGlow = float(1.0)
      .sub(smoothstep(1.2, 6.2, stallRingDist))
      .mul(float(1.0).sub(smoothstep(1.0, 6.8, abs(flakeCenter.y.sub(2.8)))));

    // Base twilight snow tint + warm golden local glow + HDR headlamp beam + twinkle glint
    const coolSkySnow = mix(
      color('#bfd4ee').rgb,
      color('#dce8f8').rgb,
      this.uniforms.ambientTint.b,
    );
    const warmMarketTint = color('#ffcb82')
      .rgb.mul(treeGlow.mul(0.55).add(stallRingGlow.mul(0.42)))
      .mul(this.uniforms.fairyIntensity.mul(0.42));
    const headlampGold = color('#ffda8c').rgb.mul(headlampPickup).mul(2.85);
    const glint = sin(t.mul(4.5).add(aSeed.x.mul(7.0)))
      .mul(0.08)
      .add(0.96);

    const flakeColor = coolSkySnow
      .add(warmMarketTint)
      .add(headlampGold)
      .mul(glint);
    const flakeAlphaScale = clamp(
      visibility.mul(this.uSnowOpacity.add(headlampPickup.mul(0.32))),
      0.0,
      0.98,
    );

    const vSnowColor = varying(flakeColor, 'vSnowColor');
    const vSnowAlpha = varying(flakeAlphaScale, 'vSnowAlpha');

    // --- ULTRA-FAST FRAGMENT STAGE: zero trig, zero sqrt, zero pow, zero lighting ALU ---
    const c = uv().sub(0.5).mul(2.0);
    const r2 = dot(c, c);
    const disc = max(float(0.0), float(1.0).sub(r2));
    const flakeMask = disc.mul(disc);

    mat.colorNode = vSnowColor;
    mat.opacityNode = flakeMask.mul(vSnowAlpha);

    const mesh = new THREE.InstancedMesh(geo, mat, SNOW_COUNT);
    mesh.name = 'SnowfallInstancedMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 4;
    initIdentityMatrices(mesh, SNOW_COUNT);

    return { geo, mat, mesh };
  }

  // ---------------------------------------------------------------------------
  // 2. Steam Locomotive Plumes (260) + Glühwein / Brazier Steam Wisps (64)
  // ---------------------------------------------------------------------------

  private buildSteamSystem(): {
    geo: THREE.PlaneGeometry;
    mat: THREE.MeshBasicNodeMaterial;
    mesh: THREE.InstancedMesh;
  } {
    for (let i = 0; i < TOTAL_STEAM_COUNT; i++) {
      this.steamPool.push({
        active: false,
        age: 0,
        maxAge: 1,
        x: 0,
        y: -50,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        startScale: 0.3,
        endScale: 1.8,
        rotation: 0,
        rotSpeed: 0,
        baseOpacity: 0,
        warmth: 0,
        drag: 1.2,
        buoyancy: 0.4,
        curlPhase: 0,
        curlAmp: 0.2,
      });
      this.steamPosArray[i * 3 + 1] = -50;
    }

    const geo = new THREE.PlaneGeometry(1, 1);
    geo.setAttribute('aPuffPos', this.steamPosAttr);
    geo.setAttribute('aPuffParams', this.steamParamAttr);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WintermarktSteamPlumesTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.NormalBlending;
    mat.fog = true;
    mat.side = THREE.FrontSide;
    mat.lights = false;

    const aPuffPos = attribute('aPuffPos', 'vec3');
    // x = scale, y = rotation, z = opacity, w = warmth tint [0..1]
    const aPuffParams = attribute('aPuffParams', 'vec4');

    const c = cos(aPuffParams.y);
    const s = sin(aPuffParams.y);
    const rx = positionLocal.x.mul(c).sub(positionLocal.y.mul(s));
    const ry = positionLocal.x.mul(s).add(positionLocal.y.mul(c));

    const billboardOffset = this.uCamRight
      .mul(rx)
      .add(this.uCamUp.mul(ry))
      .mul(aPuffParams.x);

    mat.positionNode = aPuffPos.add(billboardOffset);

    // --- VERTEX-STAGE STEAM LIGHTING (twilight vertical billow gradient + firebox + headlamp) ---
    // positionLocal.y + 0.5 matches uv().y linearly across the billboard quad
    const quadV = positionLocal.y.add(0.5);
    const verticalGrad = mix(float(0.76), float(1.12), quadV);
    const coolSteam = mix(
      color('#9cb0cc').rgb,
      color('#dbe5f2').rgb,
      verticalGrad.mul(0.85),
    );
    const warmSteam = color('#ffe3c2').rgb;

    const fireboxDist = length(aPuffPos.sub(this.uFireboxPos));
    const fireboxGlow = float(1.0)
      .sub(smoothstep(1.0, 5.2, fireboxDist))
      .mul(0.55);

    const fromLamp = aPuffPos.sub(this.uniforms.headlampPos);
    const lampDist = max(length(fromLamp), 0.3);
    const lampCos = dot(
      fromLamp.div(lampDist),
      normalize(this.uniforms.headlampDir),
    );
    const lampCatch = smoothstep(0.68, 0.94, lampCos)
      .mul(float(1.0).div(float(1.0).add(lampDist.mul(0.14))))
      .mul(0.95);

    const baseTint = mix(coolSteam, warmSteam, aPuffParams.w);
    const litSteam = baseTint
      .add(color('#ff923b').rgb.mul(fireboxGlow))
      .add(color('#ffd896').rgb.mul(lampCatch));

    const vSteamColor = varying(litSteam, 'vSteamColor');
    const vSteamOpacity = varying(aPuffParams.z, 'vSteamOpacity');

    // --- MINIMAL FRAGMENT STAGE: single cloud texture lookup * vertex-lit vSteamColor ---
    const cloudSample = texture(this.steamTexture, uv());
    mat.colorNode = cloudSample.rgb.mul(vSteamColor);
    mat.opacityNode = min(cloudSample.a.mul(vSteamOpacity), float(0.88));

    const mesh = new THREE.InstancedMesh(geo, mat, TOTAL_STEAM_COUNT);
    mesh.name = 'SteamPlumesInstancedMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 3;
    initIdentityMatrices(mesh, TOTAL_STEAM_COUNT);
    mesh.count = 0;

    return { geo, mat, mesh };
  }

  private spawnTrainPuff(
    pos: THREE.Vector3,
    vx: number,
    vy: number,
    vz: number,
    startScale: number,
    endScale: number,
    maxAge: number,
    baseOpacity: number,
    warmth: number,
    drag: number,
    buoyancy: number,
  ): void {
    const idx = this.trainSteamCursor;
    this.trainSteamCursor = (this.trainSteamCursor + 1) % TRAIN_STEAM_COUNT;
    const p = this.steamPool[idx];

    p.active = true;
    p.age = 0;
    p.maxAge = maxAge;
    p.x = pos.x + (Math.random() - 0.5) * 0.14;
    p.y = pos.y + (Math.random() - 0.5) * 0.08;
    p.z = pos.z + (Math.random() - 0.5) * 0.14;
    p.vx = vx;
    p.vy = vy;
    p.vz = vz;
    p.startScale = startScale;
    p.endScale = endScale;
    p.rotation = Math.random() * Math.PI * 2;
    p.rotSpeed = (Math.random() - 0.5) * 0.72;
    p.baseOpacity = baseOpacity;
    p.warmth = warmth;
    p.drag = drag;
    p.buoyancy = buoyancy;
    p.curlPhase = Math.random() * Math.PI * 2;
    p.curlAmp = 0.22 + Math.random() * 0.3;
  }

  private spawnCocoaWisp(pos: THREE.Vector3, initialAge = 0): void {
    const idx = this.cocoaSteamCursor;
    this.cocoaSteamCursor =
      TRAIN_STEAM_COUNT +
      ((this.cocoaSteamCursor - TRAIN_STEAM_COUNT + 1) % COCOA_STEAM_COUNT);
    const p = this.steamPool[idx];

    const maxAge = 2.4 + Math.random() * 1.4;
    p.active = true;
    p.age = Math.min(initialAge, maxAge * 0.85);
    p.maxAge = maxAge;
    p.x = pos.x + (Math.random() - 0.5) * 0.24;
    p.y = pos.y + 0.06 + p.age * 0.52;
    p.z = pos.z + (Math.random() - 0.5) * 0.24;
    p.vx = (Math.random() - 0.5) * 0.12;
    p.vy = 0.45 + Math.random() * 0.32;
    p.vz = (Math.random() - 0.5) * 0.12;
    p.startScale = 0.18 + Math.random() * 0.08;
    p.endScale = 0.62 + Math.random() * 0.24;
    p.rotation = Math.random() * Math.PI * 2;
    p.rotSpeed = (Math.random() - 0.5) * 0.45;
    p.baseOpacity = 0.26 + Math.random() * 0.1;
    p.warmth = 0.86;
    p.drag = 0.75;
    p.buoyancy = 0.25;
    p.curlPhase = Math.random() * Math.PI * 2;
    p.curlAmp = 0.18 + Math.random() * 0.14;
  }

  private updateSteamPlumes(dt: number, input: WinterParticlesUpdateInput): void {
    const {
      trainEvent,
      chimneyPos,
      cylinderLeftPos,
      cylinderRightPos,
      elapsed,
    } = input;

    const windX = this.uniforms.windDirection.value.x * this.uniforms.windStrength.value;
    const windZ = this.uniforms.windDirection.value.y * this.uniforms.windStrength.value;
    const fwd = trainEvent.locoForward;

    // 1) Smokestack Chugging Puffs (dense upward blast trailing behind locomotive)
    if (trainEvent.chuffPulse) {
      const loadBoost = trainEvent.state === 'accelerating' ? 1.25 : 1.0;
      const puffCount = trainEvent.state === 'accelerating' ? 4 : 3;
      const trailSpeed = Math.max(0.75, trainEvent.speed * 0.48);

      for (let i = 0; i < puffCount; i++) {
        const spreadX = (Math.random() - 0.5) * 0.45;
        const spreadZ = (Math.random() - 0.5) * 0.45;
        const upVel = (2.65 + Math.random() * 1.35) * loadBoost;
        this.spawnTrainPuff(
          chimneyPos,
          -fwd.x * trailSpeed + windX * 0.65 + spreadX,
          upVel,
          -fwd.z * trailSpeed + windZ * 0.65 + spreadZ,
          0.28 + Math.random() * 0.08,
          1.85 + Math.random() * 0.55,
          3.1 + Math.random() * 1.25,
          0.52 + Math.random() * 0.14,
          0.18,
          1.05,
          0.78,
        );
      }
    } else if (trainEvent.state === 'stopped' || trainEvent.speed < 0.25) {
      // Soft slow idle simmer wisps while waiting at Winterbahn Platform 1
      this.idleChimneyTimer += dt;
      if (this.idleChimneyTimer >= 0.26) {
        this.idleChimneyTimer = 0;
        this.spawnTrainPuff(
          chimneyPos,
          windX * 0.45 + (Math.random() - 0.5) * 0.22,
          0.95 + Math.random() * 0.48,
          windZ * 0.45 + (Math.random() - 0.5) * 0.22,
          0.22,
          1.35 + Math.random() * 0.35,
          2.8 + Math.random() * 1.0,
          0.32,
          0.25,
          0.75,
          0.45,
        );
      }
    }

    // 2) Bilateral Cylinder Drain-Cock Steam Jets (braking & departure along rails)
    if (trainEvent.cylinderSteam) {
      this.cylinderSteamTimer += dt;
      if (this.cylinderSteamTimer >= 0.055) {
        this.cylinderSteamTimer = 0;

        this.tmpLocoRight.crossVectors(WORLD_UP, fwd);
        if (this.tmpLocoRight.lengthSq() > 1e-6) {
          this.tmpLocoRight.normalize();
        } else {
          this.tmpLocoRight.set(1, 0, 0);
        }

        // Left cylinder shoots along +locoRight, right cylinder shoots along -locoRight
        const emitJet = (origin: THREE.Vector3, sideSign: number) => {
          const lateralSpeed = 2.4 + Math.random() * 1.5;
          const vx =
            this.tmpLocoRight.x * sideSign * lateralSpeed -
            fwd.x * (0.35 + Math.random() * 0.35) +
            windX * 0.35;
          const vz =
            this.tmpLocoRight.z * sideSign * lateralSpeed -
            fwd.z * (0.35 + Math.random() * 0.35) +
            windZ * 0.35;
          const vy = -0.15 + Math.random() * 0.32;

          this.spawnTrainPuff(
            origin,
            vx,
            vy,
            vz,
            0.22,
            1.05 + Math.random() * 0.32,
            0.85 + Math.random() * 0.48,
            0.48 + Math.random() * 0.14,
            0.34,
            2.35,
            0.85,
          );
        };

        emitJet(cylinderLeftPos, 1);
        emitJet(cylinderRightPos, -1);
      }
    } else {
      this.cylinderSteamTimer = 0.055;
    }

    // 3) Glühwein cauldron & chestnut brazier rising steam wisps
    if (this.cocoaSteamPositions.length > 0) {
      this.cocoaSteamTimer += dt;
      const interval = 0.16 / Math.max(1, this.cocoaSteamPositions.length * 0.5);
      while (this.cocoaSteamTimer >= interval) {
        this.cocoaSteamTimer -= interval;
        const idx = Math.floor(Math.random() * this.cocoaSteamPositions.length);
        this.spawnCocoaWisp(this.cocoaSteamPositions[idx]);
      }
    }

    // Integrate active steam billboards and compact into [0 .. activeSteamCount - 1]
    // so dead/inactive puffs submit 0 triangles and 0 GPU work.
    let activeSteamCount = 0;
    for (let i = 0; i < TOTAL_STEAM_COUNT; i++) {
      const p = this.steamPool[i];
      if (!p.active) continue;

      p.age += dt;
      if (p.age >= p.maxAge) {
        p.active = false;
        continue;
      }

      const life = p.age / p.maxAge;
      const dragFactor = Math.exp(-p.drag * dt);
      p.vx = p.vx * dragFactor + windX * 0.85 * dt;
      p.vz = p.vz * dragFactor + windZ * 0.85 * dt;
      p.vy = p.vy * Math.exp(-p.drag * 0.65 * dt) + p.buoyancy * dt;

      const swirlX = Math.sin(elapsed * 1.45 + p.curlPhase + life * 4.2) * p.curlAmp;
      const swirlZ = Math.cos(elapsed * 1.32 + p.curlPhase * 1.3 + life * 3.8) * p.curlAmp;

      p.x += (p.vx + swirlX) * dt;
      p.y += p.vy * dt;
      p.z += (p.vz + swirlZ) * dt;
      p.rotation += p.rotSpeed * dt;

      // Smooth cubic-out expansion + quick fade-in / gentle fade-out
      const oneMinusLife = 1 - life;
      const expandT = 1 - Math.pow(oneMinusLife, 2.2);
      const scale = p.startScale + (p.endScale - p.startScale) * expandT;
      const fadeIn = Math.min(1, life / 0.12);
      const fadeOut = Math.pow(oneMinusLife, 1.45);
      const opacity = p.baseOpacity * fadeIn * fadeOut;

      const posOffset = activeSteamCount * 3;
      const paramOffset = activeSteamCount * 4;
      this.steamPosArray[posOffset] = p.x;
      this.steamPosArray[posOffset + 1] = p.y;
      this.steamPosArray[posOffset + 2] = p.z;

      this.steamParamArray[paramOffset] = scale;
      this.steamParamArray[paramOffset + 1] = p.rotation;
      this.steamParamArray[paramOffset + 2] = opacity;
      this.steamParamArray[paramOffset + 3] = p.warmth;
      activeSteamCount++;
    }

    this.steamMesh.count = activeSteamCount;
    if (activeSteamCount > 0) {
      this.steamPosAttr.clearUpdateRanges();
      this.steamPosAttr.addUpdateRange(0, activeSteamCount * 3);
      this.steamPosAttr.needsUpdate = true;

      this.steamParamAttr.clearUpdateRanges();
      this.steamParamAttr.addUpdateRange(0, activeSteamCount * 4);
      this.steamParamAttr.needsUpdate = true;
    }
  }

  // ---------------------------------------------------------------------------
  // 3. 180 Floating HDR Orange-Gold Embers
  // ---------------------------------------------------------------------------

  private buildEmberSystem(): {
    geo: THREE.PlaneGeometry;
    mat: THREE.MeshBasicNodeMaterial;
    mesh: THREE.InstancedMesh;
  } {
    for (let i = 0; i < EMBER_COUNT; i++) {
      this.emberPool.push({
        active: false,
        age: 0,
        maxAge: 1,
        x: 0,
        y: -50,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        size: 0.04,
        heat: 1,
        swirlPhase: 0,
        swirlFreq: 2,
        swirlAmp: 0.35,
        flickerPhase: 0,
      });
      this.emberPosArray[i * 3 + 1] = -50;
    }

    const geo = new THREE.PlaneGeometry(1, 1);
    geo.setAttribute('aEmberPos', this.emberPosAttr);
    geo.setAttribute('aEmberParams', this.emberParamAttr);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'WintermarktEmbersTSL';
    mat.transparent = true;
    mat.depthWrite = false;
    mat.blending = THREE.AdditiveBlending;
    mat.fog = false;
    mat.side = THREE.FrontSide;
    mat.lights = false;

    const aEmberPos = attribute('aEmberPos', 'vec3');
    // x = size, y = heat [0..1], z = alpha, w = vertical stretch
    const aEmberParams = attribute('aEmberParams', 'vec4');

    const billboardOffset = this.uCamRight
      .mul(positionLocal.x)
      .add(this.uCamUp.mul(positionLocal.y).mul(aEmberParams.w))
      .mul(aEmberParams.x);
    mat.positionNode = aEmberPos.add(billboardOffset);

    // Evaluate blackbody base gradient per-vertex (constant per ember instance)
    const cCrimson = color('#b52306').rgb;
    const cOrange = color('#ff6514').rgb;
    const cGold = color('#ffcb52').rgb;
    const cCore = color('#fff3c4').rgb;

    const ramp1 = mix(cCrimson, cOrange, smoothstep(0.08, 0.48, aEmberParams.y));
    const ramp2 = mix(ramp1, cGold, smoothstep(0.45, 0.85, aEmberParams.y));

    const vEmberBaseColor = varying(ramp2, 'vEmberBaseColor');
    const vHeat = varying(aEmberParams.y, 'vEmberHeat');
    const vAlpha = varying(aEmberParams.z, 'vEmberAlpha');

    // Fast squared radial falloff (zero sqrt/length, zero pow in fragment stage)
    const c = uv().sub(0.5).mul(2.0);
    const r2 = dot(c, c);
    const disc = max(float(0.0), float(1.0).sub(r2));
    const disc2 = disc.mul(disc);
    const core = disc2.mul(disc2);
    const sparkShape = min(disc2.mul(0.65).add(core.mul(0.85)), float(1.0));
    const sparkColor = mix(vEmberBaseColor, cCore, core.mul(vHeat));

    // HDR radiance > 1.0 drives subtle golden-orange bloom halos on sparks
    mat.colorNode = sparkColor.mul(sparkShape).mul(vAlpha).mul(3.1);
    mat.opacityNode = clamp(sparkShape.mul(vAlpha), 0.0, 1.0);

    const mesh = new THREE.InstancedMesh(geo, mat, EMBER_COUNT);
    mesh.name = 'EmbersInstancedMesh';
    mesh.frustumCulled = false;
    mesh.renderOrder = 5;
    initIdentityMatrices(mesh, EMBER_COUNT);
    mesh.count = 0;

    return { geo, mat, mesh };
  }

  private spawnEmber(
    origin: THREE.Vector3,
    stoked: boolean,
    initialAge = 0,
  ): void {
    const idx = this.emberCursor;
    this.emberCursor = (this.emberCursor + 1) % EMBER_COUNT;
    const e = this.emberPool[idx];

    const angle = Math.random() * Math.PI * 2;
    const radial = Math.random() * (stoked ? 0.34 : 0.24);
    const maxAge = stoked ? 2.1 + Math.random() * 1.9 : 1.7 + Math.random() * 1.8;

    e.active = true;
    e.age = Math.min(initialAge, maxAge * 0.8);
    e.maxAge = maxAge;
    e.x = origin.x + Math.cos(angle) * radial;
    e.y = origin.y + 0.08 + Math.random() * 0.16 + e.age * 1.05;
    e.z = origin.z + Math.sin(angle) * radial;

    const burstSpeed = stoked ? 0.45 + Math.random() * 0.95 : 0.12 + Math.random() * 0.28;
    e.vx = Math.cos(angle) * burstSpeed;
    e.vz = Math.sin(angle) * burstSpeed;
    e.vy = stoked ? 1.55 + Math.random() * 1.45 : 0.78 + Math.random() * 0.92;

    e.size = stoked ? 0.036 + Math.random() * 0.044 : 0.026 + Math.random() * 0.036;
    e.heat = stoked ? 0.92 + Math.random() * 0.08 : 0.72 + Math.random() * 0.28;
    e.swirlPhase = Math.random() * Math.PI * 2;
    e.swirlFreq = 2.4 + Math.random() * 2.8;
    e.swirlAmp = 0.28 + Math.random() * 0.48;
    e.flickerPhase = Math.random() * Math.PI * 2;
  }

  private updateEmbers(dt: number, elapsed: number): void {
    const windX =
      this.uniforms.windDirection.value.x * this.uniforms.windStrength.value;
    const windZ =
      this.uniforms.windDirection.value.y * this.uniforms.windStrength.value;

    // Decay active fire-pit stoke boosts
    for (let i = this.fireBoosts.length - 1; i >= 0; i--) {
      this.fireBoosts[i].remaining -= dt;
      if (this.fireBoosts[i].remaining <= 0) {
        this.fireBoosts.splice(i, 1);
      }
    }

    // Continuous buoyant spark spawning across plaza fire baskets + Stall 4 brazier
    if (this.firePitPositions.length > 0) {
      const baseRate = 34 + this.uniforms.windStrength.value * 14;
      this.emberSpawnAccum += dt * baseRate;
      while (this.emberSpawnAccum >= 1) {
        this.emberSpawnAccum -= 1;
        const pitIdx = Math.floor(Math.random() * this.firePitPositions.length);
        this.spawnEmber(this.firePitPositions[pitIdx], false);
      }

      // Extra sparks from recently stoked pits
      for (const boost of this.fireBoosts) {
        const extraChance = Math.min(1, dt * 24 * Math.min(1, boost.remaining));
        if (Math.random() < extraChance) {
          this.spawnEmber(boost.position, true);
        }
      }
    }

    // Hoist per-frame damping factors and compact active embers into [0 .. activeEmberCount - 1]
    const damp = Math.exp(-1.15 * dt);
    const dampY = Math.exp(-0.28 * dt);
    let activeEmberCount = 0;

    for (let i = 0; i < EMBER_COUNT; i++) {
      const e = this.emberPool[i];
      if (!e.active) continue;

      e.age += dt;
      if (e.age >= e.maxAge) {
        e.active = false;
        continue;
      }

      const life = e.age / e.maxAge;
      const oneMinusLife = 1 - life;
      e.vx = e.vx * damp + windX * 1.15 * dt;
      e.vz = e.vz * damp + windZ * 1.15 * dt;
      e.vy = e.vy * dampY + 0.14 * dt;

      const swirlX = Math.cos(elapsed * e.swirlFreq + e.swirlPhase) * e.swirlAmp;
      const swirlZ = Math.sin(elapsed * e.swirlFreq * 0.92 + e.swirlPhase) * e.swirlAmp;

      e.x += (e.vx + swirlX) * dt;
      e.y += e.vy * dt;
      e.z += (e.vz + swirlZ) * dt;

      const flicker = 0.72 + 0.28 * Math.sin(elapsed * 16.5 + e.flickerPhase);
      const fadeIn = Math.min(1, life / 0.08);
      const fadeOut = Math.pow(oneMinusLife, 1.35);
      const heat = Math.max(0.06, e.heat * (1 - life * 0.72));
      const stretch = 1.0 + Math.min(1.1, Math.abs(e.vy) * 0.45);

      const posOffset = activeEmberCount * 3;
      const paramOffset = activeEmberCount * 4;
      this.emberPosArray[posOffset] = e.x;
      this.emberPosArray[posOffset + 1] = e.y;
      this.emberPosArray[posOffset + 2] = e.z;

      this.emberParamArray[paramOffset] = e.size * (0.65 + 0.35 * oneMinusLife);
      this.emberParamArray[paramOffset + 1] = heat;
      this.emberParamArray[paramOffset + 2] = fadeIn * fadeOut * flicker;
      this.emberParamArray[paramOffset + 3] = stretch;
      activeEmberCount++;
    }

    this.emberMesh.count = activeEmberCount;
    if (activeEmberCount > 0) {
      this.emberPosAttr.clearUpdateRanges();
      this.emberPosAttr.addUpdateRange(0, activeEmberCount * 3);
      this.emberPosAttr.needsUpdate = true;

      this.emberParamAttr.clearUpdateRanges();
      this.emberParamAttr.addUpdateRange(0, activeEmberCount * 4);
      this.emberParamAttr.needsUpdate = true;
    }
  }

  private seedAmbientParticles(): void {
    for (const pos of this.cocoaSteamPositions) {
      for (let i = 0; i < 10; i++) {
        this.spawnCocoaWisp(pos, Math.random() * 2.4);
      }
    }
    for (const pos of this.firePitPositions) {
      for (let i = 0; i < 18; i++) {
        this.spawnEmber(pos, false, Math.random() * 2.0);
      }
    }

    // Pack initially seeded particles contiguously so frame 0 renders exact active counts
    let activeSteamCount = 0;
    for (let i = 0; i < TOTAL_STEAM_COUNT; i++) {
      const p = this.steamPool[i];
      if (!p.active) continue;
      const life = p.age / p.maxAge;
      const oneMinusLife = 1 - life;
      const expandT = 1 - Math.pow(oneMinusLife, 2.2);
      const scale = p.startScale + (p.endScale - p.startScale) * expandT;
      const fadeIn = Math.min(1, life / 0.12);
      const fadeOut = Math.pow(oneMinusLife, 1.45);
      const posOffset = activeSteamCount * 3;
      const paramOffset = activeSteamCount * 4;
      this.steamPosArray[posOffset] = p.x;
      this.steamPosArray[posOffset + 1] = p.y;
      this.steamPosArray[posOffset + 2] = p.z;
      this.steamParamArray[paramOffset] = scale;
      this.steamParamArray[paramOffset + 1] = p.rotation;
      this.steamParamArray[paramOffset + 2] = p.baseOpacity * fadeIn * fadeOut;
      this.steamParamArray[paramOffset + 3] = p.warmth;
      activeSteamCount++;
    }
    this.steamMesh.count = activeSteamCount;
    if (activeSteamCount > 0) {
      this.steamPosAttr.clearUpdateRanges();
      this.steamPosAttr.addUpdateRange(0, activeSteamCount * 3);
      this.steamPosAttr.needsUpdate = true;
      this.steamParamAttr.clearUpdateRanges();
      this.steamParamAttr.addUpdateRange(0, activeSteamCount * 4);
      this.steamParamAttr.needsUpdate = true;
    }

    let activeEmberCount = 0;
    for (let i = 0; i < EMBER_COUNT; i++) {
      const e = this.emberPool[i];
      if (!e.active) continue;
      const life = e.age / e.maxAge;
      const oneMinusLife = 1 - life;
      const fadeIn = Math.min(1, life / 0.08);
      const fadeOut = Math.pow(oneMinusLife, 1.35);
      const posOffset = activeEmberCount * 3;
      const paramOffset = activeEmberCount * 4;
      this.emberPosArray[posOffset] = e.x;
      this.emberPosArray[posOffset + 1] = e.y;
      this.emberPosArray[posOffset + 2] = e.z;
      this.emberParamArray[paramOffset] = e.size * (0.65 + 0.35 * oneMinusLife);
      this.emberParamArray[paramOffset + 1] = Math.max(0.06, e.heat * (1 - life * 0.72));
      this.emberParamArray[paramOffset + 2] = fadeIn * fadeOut;
      this.emberParamArray[paramOffset + 3] = 1.0 + Math.min(1.1, Math.abs(e.vy) * 0.45);
      activeEmberCount++;
    }
    this.emberMesh.count = activeEmberCount;
    if (activeEmberCount > 0) {
      this.emberPosAttr.clearUpdateRanges();
      this.emberPosAttr.addUpdateRange(0, activeEmberCount * 3);
      this.emberPosAttr.needsUpdate = true;
      this.emberParamAttr.clearUpdateRanges();
      this.emberParamAttr.addUpdateRange(0, activeEmberCount * 4);
      this.emberParamAttr.needsUpdate = true;
    }
  }
}
