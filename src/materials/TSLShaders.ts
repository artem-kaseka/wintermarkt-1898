import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  color,
  cos,
  cross,
  dot,
  float,
  floor,
  fract,
  length,
  max,
  min,
  mix,
  normalMap,
  normalWorld,
  normalWorldGeometry,
  normalize,
  positionLocal,
  positionWorld,
  select,
  sin,
  smoothstep,
  step,
  texture,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vertexColor,
} from 'three/tsl';
import type {
  TSLShaderBundle,
  TSLShaderMaterials,
  TSLShaderUniforms,
} from '../types/MarketTypes';
import {
  createProceduralTextureLibrary,
  createVintageSignTexture,
  type PBRTextureSet,
  type ProceduralTextureLibrary,
} from './ProceduralTextures';

type FloatNode = THREE.Node<'float'>;
type Vec3Node = THREE.Node<'vec3'>;

/**
 * Trig-free 3D hash returning deterministic pseudo-random vec3 in [0, 1)^3.
 * Identical across WebGPU WGSL and WebGL2 GLSL backends without sin() precision drift.
 */
function hash33(p: Vec3Node): Vec3Node {
  const p3 = fract(p.mul(vec3(0.1031, 0.103, 0.0973)));
  const d = dot(p3, vec3(p3.y, p3.x, p3.z).add(33.33));
  const q = p3.add(d);
  return fract(
    vec3(q.x, q.x, q.y)
      .add(vec3(q.y, q.x, q.x))
      .mul(vec3(q.z, q.y, q.x)),
  );
}

/**
 * Trig-free C1-smooth periodic wave in [-1, 1] using fract + cubic Hermite.
 * Deterministic and fast across both WGSL (WebGPU) and GLSL (WebGL2).
 */
function smoothWave(x: FloatNode): FloatNode {
  const t = abs(fract(x).mul(2.0).sub(1.0));
  return t.mul(t).mul(float(3.0).sub(t.mul(2.0))).mul(2.0).sub(1.0);
}

/**
 * Ultra-lightweight trig-free 3D organic variation in [-1, 1] replacing heavy
 * MaterialX 3D Perlin gradient noise on large world surfaces.
 */
function fastOrganicDrift(p: Vec3Node): FloatNode {
  const a = smoothWave(p.x.mul(0.186).add(p.z.mul(0.132)));
  const b = smoothWave(p.z.mul(0.179).sub(p.y.mul(0.145)).add(0.25));
  const c = smoothWave(p.x.mul(0.29).sub(p.z.mul(0.23)).add(p.y.mul(0.21)));
  return a.mul(b).mul(0.65).add(c.mul(0.35));
}

interface SnowEffectNodes {
  sparkleAndSubsurface: Vec3Node;
  coldShadowFactor: FloatNode;
  headlampBeam: FloatNode;
  halfMoon: Vec3Node;
  halfLamp: Vec3Node;
  fresnel: FloatNode;
  plazaProx: FloatNode;
}

/**
 * Evaluates single-pass, trig-free 3D cell hash micro-crystal diamond snow sparkles
 * on quantized floor(positionWorld * 38.0) against view direction, moonlight,
 * moving locomotive headlamp cone, mood weights, and warm plaza subsurface wrap scatter.
 */
function buildSnowEffectNodes(
  worldPos: Vec3Node,
  worldNormal: Vec3Node,
  uniforms: TSLShaderUniforms,
): SnowEffectNodes {
  const toCam = cameraPosition.sub(worldPos);
  const camDist = max(length(toCam), 0.001);
  const viewDir = toCam.div(camDist);
  const distFade = float(1.0).sub(smoothstep(22.0, 58.0, camDist));

  // Single-pass, trig-free 3D cell hash micro-glitter on quantized floor(positionWorld * 38.0)
  const scaled = worldPos.mul(38.0);
  const cell = floor(scaled);
  const local = fract(scaled).sub(0.5);
  const rand = hash33(cell);
  const dLocal = local.sub(rand.sub(0.5).mul(0.48));
  // Squared radial crystal grain mask (zero sqrt) keeps close-up glints sharp pinpoints
  const grain = max(float(0.0), float(1.0).sub(dot(dLocal, dLocal).mul(6.0)));
  const facetN = normalize(worldNormal.add(rand.sub(0.5).mul(1.55)));

  // Mood-responsive moonlight sparkle weight (strongest in crisp deep-night / blue-hour)
  const moonMoodWeight = uniforms.moodMix.x
    .mul(1.0)
    .add(uniforms.moodMix.y.mul(1.24))
    .add(uniforms.moodMix.z.mul(0.72));

  // Moonlight diamond crystal glints (uniforms.moonDirection is unit-normalized on CPU)
  const moonDir = uniforms.moonDirection;
  const halfMoon = normalize(moonDir.add(viewDir));
  const moonAlign = max(dot(facetN, halfMoon).sub(0.915).mul(11.76), 0.0);
  const moonSq = moonAlign.mul(moonAlign);
  const moonSpec = moonSq.mul(moonSq).mul(grain);
  const crystalTint = mix(vec3(0.82, 0.93, 1.0), vec3(1.0, 0.96, 0.9), rand.z.mul(0.45));
  const moonSparkle = crystalTint.mul(moonSpec).mul(2.85).mul(moonMoodWeight);

  // Moving steam locomotive headlamp cone & golden crystal glints (headlampDir is unit-normalized)
  const toLamp = uniforms.headlampPos.sub(worldPos);
  const lampDist = max(length(toLamp), 0.35);
  const lampDir = toLamp.div(lampDist);
  const spotCos = dot(lampDir.negate(), uniforms.headlampDir);
  const spotCone = smoothstep(0.74, 0.96, spotCos);
  const lampAtten = float(1.0).div(
    float(1.0).add(lampDist.mul(0.055)).add(lampDist.mul(lampDist).mul(0.0065)),
  );
  const headlampBeam = spotCone.mul(lampAtten);

  const halfLamp = normalize(lampDir.add(viewDir));
  const lampAlign = max(dot(facetN, halfLamp).sub(0.895).mul(9.52), 0.0);
  const lampSq = lampAlign.mul(lampAlign);
  const lampSpec = lampSq.mul(lampSq).mul(grain);
  const lampSparkle = vec3(1.0, 0.87, 0.62).mul(lampSpec).mul(headlampBeam).mul(6.2);

  // Warm plaza fairy-light & stall glint catch near the market square (squared XZ dist, zero sqrt)
  const plazaDistSq = worldPos.x.mul(worldPos.x).add(worldPos.z.mul(worldPos.z));
  const plazaProx = float(1.0).sub(smoothstep(16.0, 1024.0, plazaDistSq));
  const halfPlaza = normalize(vec3(0.079, 0.99, 0.119).add(viewDir));
  const plazaAlign = max(dot(facetN, halfPlaza).sub(0.91).mul(11.11), 0.0);
  const plazaSq = plazaAlign.mul(plazaAlign);
  const plazaGlint = plazaSq.mul(plazaSq).mul(grain).mul(plazaProx);
  const plazaSparkle = vec3(1.0, 0.86, 0.64).mul(plazaGlint).mul(1.55);

  const totalSparkle = moonSparkle
    .add(lampSparkle)
    .add(plazaSparkle)
    .mul(uniforms.snowSparkle)
    .mul(distFade);

  // Cold-blue shadow tint (#9bb7db) + warm subsurface wrap scatter (#ffcca2)
  const moonNdotL = dot(worldNormal, moonDir);
  const coldShadowFactor = smoothstep(0.35, -0.35, moonNdotL);
  const oneMinusNdotV = float(1.0).sub(max(dot(worldNormal, viewDir), 0.0));
  const fresnel = oneMinusNdotV.mul(oneMinusNdotV).mul(oneMinusNdotV);

  const blizzardLift = uniforms.moodMix.z.mul(0.05);
  const coldRimAndShadow = color('#9bb7db')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(coldShadowFactor.mul(0.11).add(fresnel.mul(0.16)).add(blizzardLift));

  const wrapLamp = clamp(dot(worldNormal, lampDir).add(0.55).mul(0.64516), 0.0, 1.0);
  const warmSubsurface = color('#ffcca2').rgb.mul(
    wrapLamp
      .mul(headlampBeam)
      .mul(0.58)
      .add(plazaProx.mul(0.095).mul(float(0.6).add(fresnel.mul(0.4)))),
  );

  return {
    sparkleAndSubsurface: totalSparkle.add(warmSubsurface).add(coldRimAndShadow),
    coldShadowFactor,
    headlampBeam,
    halfMoon,
    halfLamp,
    fresnel,
    plazaProx,
  };
}

/**
 * Helper for architectural and natural surfaces with procedural top-facing snow dusting
 * via smoothstep(0.45, 0.85, normalWorld.y) scaled by snowCoverage.
 */
function buildSnowDustedSurfaceMaterial(
  texSet: PBRTextureSet,
  uniforms: TSLShaderUniforms,
  options: {
    name: string;
    uvScale?: [number, number];
    normalScale?: number;
    snowWeight: number;
    snowNoiseScale?: number;
    roughnessScale?: number;
    metalness?: number;
    tint?: string;
    doubleSide?: boolean;
    windSway?: boolean;
  },
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = options.name;
  mat.metalness = options.metalness ?? 0.02;
  if (options.doubleSide) {
    mat.side = THREE.DoubleSide;
  }

  const uvScale = options.uvScale ?? [1, 1];
  const baseUV = uv().mul(vec2(uvScale[0], uvScale[1]));
  const normStrength = options.normalScale ?? 1.0;

  const albedoTex = texture(texSet.albedo, baseUV).rgb;
  const tintedAlbedo = options.tint ? albedoTex.mul(color(options.tint).rgb) : albedoTex;
  const roughSample = texture(texSet.roughness, baseUV).g.mul(options.roughnessScale ?? 1.0);

  mat.normalNode = normalMap(
    texture(texSet.normal, baseUV).rgb,
    vec2(normStrength, normStrength),
  );

  // Top-facing snow accumulation mask with fast trig-free world-space organic edge breakup
  const noiseScale = options.snowNoiseScale ?? 1.65;
  const breakup = fastOrganicDrift(positionWorld.mul(noiseScale)).mul(0.28);
  const topSlope = smoothstep(0.45, 0.85, normalWorld.y.add(breakup));
  const snowMask = clamp(topSlope.mul(uniforms.snowCoverage).mul(options.snowWeight), 0.0, 1.0);

  const snowAlbedo = color('#eef4fc').rgb;
  mat.colorNode = mix(tintedAlbedo, snowAlbedo, snowMask);
  mat.roughnessNode = clamp(mix(roughSample, float(0.66), snowMask), 0.12, 0.96);

  // Subtle frost rim & single-pass crystal sparkle on snow-dusted ledges and boughs
  const snowFx = buildSnowEffectNodes(positionWorld, normalWorld, uniforms);
  mat.emissiveNode = snowFx.sparkleAndSubsurface.mul(snowMask).mul(0.75);

  if (options.windSway) {
    // Gentle outer-bough wind sway anchored at the central trunk axis (length(positionLocal.xz) = 0)
    const radialFlex = min(length(vec2(positionLocal.x, positionLocal.z)), 2.6);
    const waveA = sin(
      uniforms.time.mul(1.85).add(positionLocal.y.mul(1.25)).add(positionLocal.x.mul(0.9)),
    );
    const waveB = cos(
      uniforms.time.mul(3.15).add(positionLocal.z.mul(1.35)).sub(positionLocal.y.mul(0.7)),
    );
    const gust = waveA.mul(0.72).add(waveB.mul(0.28));
    const amp = radialFlex.mul(0.022).mul(uniforms.windStrength);
    const swayOffset = vec3(
      uniforms.windDirection.x.mul(gust).mul(amp),
      gust.mul(amp).mul(0.18),
      uniforms.windDirection.y.mul(gust).mul(amp),
    );
    mat.positionNode = positionLocal.add(swayOffset);
  }

  return mat;
}

/**
 * 1. Sparkling Snow & Ice material (MeshStandardNodeMaterial — zero clearcoat/sheen BRDF overhead,
 * preserving velvety cold-blue ice sheen and diamond glints analytically).
 */
function buildSnowMaterial(
  textures: ProceduralTextureLibrary,
  uniforms: TSLShaderUniforms,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktSnow';
  mat.metalness = 0.0;
  mat.envMapIntensity = 1.25;

  const snowUV = uv().mul(2.0);
  const macroDrift = fastOrganicDrift(positionWorld.mul(0.32)).mul(0.08);
  const baseSnow = texture(textures.snow.albedo, snowUV).rgb;

  mat.normalNode = normalMap(texture(textures.snow.normal, snowUV).rgb, vec2(0.85, 0.85));

  const snowFx = buildSnowEffectNodes(positionWorld, normalWorld, uniforms);
  const coldShadowCol = color('#9bb7db').rgb;
  const snowColor = mix(
    baseSnow,
    baseSnow.mul(coldShadowCol).mul(1.18),
    snowFx.coldShadowFactor.mul(0.32),
  );
  mat.colorNode = clamp(snowColor.add(macroDrift), 0.0, 1.0);

  const baseRough = texture(textures.snow.roughness, snowUV).g;
  mat.roughnessNode = clamp(baseRough.mul(0.84), 0.24, 0.88);

  // Analytical velvety ice sheen (#c8dff7) + crisp moonlit snow-crust specular replacing clearcoat/sheen BRDF
  const iceSheen = color('#c8dff7')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(snowFx.fresnel)
    .mul(0.24);
  const moonCrustDot = max(dot(normalWorld, snowFx.halfMoon), 0.0);
  const moonCrust2 = moonCrustDot.mul(moonCrustDot);
  const moonCrust4 = moonCrust2.mul(moonCrust2);
  const moonCrustSpec = color('#cfe3fc')
    .rgb.mul(moonCrust4.mul(moonCrust4))
    .mul(float(1.0).sub(snowFx.coldShadowFactor).mul(0.14));

  mat.emissiveNode = snowFx.sparkleAndSubsurface.add(iceSheen).add(moonCrustSpec);

  return mat;
}

/**
 * 2. Wet Cobblestone & Snow Splat Ground material (vertexColor R=snow, G=wet slush/puddles, B=cobbles).
 * Uses MeshStandardNodeMaterial (eliminating 2x clearcoat BRDF across 60%+ of screen pixels) with
 * low puddle roughness (0.05-0.14), envMapIntensity 1.25, and crisp analytical wet-puddle specular glints.
 */
function buildGroundSplatMaterial(
  textures: ProceduralTextureLibrary,
  uniforms: TSLShaderUniforms,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktGroundSplat';
  mat.metalness = 0.02;
  mat.envMapIntensity = 1.25;

  // World-space seamless UVs so ground tiles cleanly without UV stretching across the plaza
  const cobbleUV = vec2(positionWorld.x, positionWorld.z).mul(0.52);
  const snowUV = vec2(positionWorld.x, positionWorld.z).mul(0.22);

  // Vertex color splat weights: R = snow depth, G = wet slush puddles / packed ice, B = cobblestone
  const vCol = vertexColor();
  const rawSnow = clamp(vCol.r.mul(mix(0.45, 1.22, uniforms.snowCoverage)), 0.0, 1.0);
  const rawSlush = clamp(vCol.g, 0.0, 1.0);
  const rawCobble = clamp(vCol.b, 0.0, 1.0);
  const weightSum = max(rawSnow.add(rawSlush).add(rawCobble), 0.001);

  const wSnow = rawSnow.div(weightSum);
  const wSlush = rawSlush.div(weightSum);

  // Height-blended transition between snow and wet granite cobbles so snow settles into mortar crevices first
  const cobbleHeightTex = textures.cobblestone.height ?? textures.cobblestone.roughness;
  const snowHeightTex = textures.snow.height ?? textures.snow.roughness;
  const cobbleH = texture(cobbleHeightTex, cobbleUV).r;
  const snowH = texture(snowHeightTex, snowUV).r;

  const snowFill = smoothstep(
    cobbleH.mul(0.82).sub(0.08),
    cobbleH.mul(0.82).add(0.18),
    wSnow.mul(1.14).add(snowH.mul(0.14)),
  );

  // Wet slush/puddle pooling strongest in G channel and low stone hollows, suppressed under deep snow
  const puddleMask = clamp(
    wSlush.mul(1.38).sub(cobbleH.mul(0.28)),
    0.0,
    1.0,
  ).mul(float(1.0).sub(snowFill.mul(0.86)));

  // Animated crossing wind ripples on wet puddles driven by time, windStrength & windDirection
  const wDir = uniforms.windDirection;
  const wPerp = vec2(wDir.y.negate(), wDir.x);
  const worldXZ = vec2(positionWorld.x, positionWorld.z);
  const windRate = float(0.55).add(uniforms.windStrength);

  const phase1 = dot(worldXZ, wDir).mul(13.5).sub(uniforms.time.mul(3.2).mul(windRate));
  const phase2 = dot(worldXZ, wPerp.mul(0.72).add(wDir.mul(0.69)))
    .mul(20.5)
    .sub(uniforms.time.mul(4.4).mul(windRate));

  const rippleAmp = float(0.03).add(uniforms.windStrength.mul(0.05));
  const ripX = cos(phase1).mul(0.62).add(sin(phase2).mul(0.38)).mul(rippleAmp);
  const ripY = sin(phase1).mul(0.54).add(cos(phase2).mul(0.46)).mul(rippleAmp);
  const puddleNormalTS = vec3(float(0.5).add(ripX), float(0.5).add(ripY), float(1.0));

  // Blend tangent-space normals cleanly before single normalMap() projection to view space
  const cobbleNormalTS = texture(textures.cobblestone.normal, cobbleUV).rgb;
  const snowNormalTS = texture(textures.snow.normal, snowUV).rgb;
  const groundNormalTS = mix(cobbleNormalTS, snowNormalTS, snowFill);
  const finalNormalTS = mix(groundNormalTS, puddleNormalTS, puddleMask.mul(0.88));
  mat.normalNode = normalMap(finalNormalTS, vec2(1.15, 1.15));

  // Albedo: wet darkened granite cobbles -> mirror-darkened slush puddles -> crisp fluffy snow
  const cobbleAlbedo = texture(textures.cobblestone.albedo, cobbleUV).rgb;
  const snowAlbedo = texture(textures.snow.albedo, snowUV).rgb;
  const dampCobble = mix(
    cobbleAlbedo,
    cobbleAlbedo.mul(0.56).add(vec3(0.02, 0.03, 0.05)),
    puddleMask,
  );
  const blendedAlbedo = mix(dampCobble, snowAlbedo, snowFill);

  const snowFx = buildSnowEffectNodes(positionWorld, normalWorld, uniforms);
  const shadedGround = mix(
    blendedAlbedo,
    blendedAlbedo.mul(color('#9bb7db').rgb).mul(1.14),
    snowFill.mul(snowFx.coldShadowFactor).mul(0.28),
  );
  mat.colorNode = shadedGround;

  // Roughness: cobbles 0.24..0.54, snow 0.58..0.82, wet puddles/slush 0.05..0.14
  const cobbleRough = texture(textures.cobblestone.roughness, cobbleUV).g;
  const snowRough = texture(textures.snow.roughness, snowUV).g;
  const baseRough = mix(cobbleRough, snowRough, snowFill);
  const puddleRough = mix(float(0.14), float(0.05), puddleMask);
  mat.roughnessNode = clamp(mix(baseRough, puddleRough, puddleMask), 0.05, 0.94);

  // Crisp analytical wet-puddle glossy highlights (moonlight + locomotive headlamp + warm plaza sheen)
  const puddleN = normalize(vec3(ripX.mul(3.2), float(1.0), ripY.mul(3.2)));
  const puddleMoon = max(dot(puddleN, snowFx.halfMoon).sub(0.84).mul(6.25), 0.0);
  const puddleMoon2 = puddleMoon.mul(puddleMoon);
  const puddleMoonSpec = color('#c6defa').rgb.mul(puddleMoon2.mul(puddleMoon2)).mul(0.55);

  const puddleLamp = max(dot(puddleN, snowFx.halfLamp).sub(0.8).mul(5.0), 0.0);
  const puddleLamp2 = puddleLamp.mul(puddleLamp);
  const puddleLampSpec = vec3(1.0, 0.86, 0.6)
    .mul(puddleLamp2.mul(puddleLamp2).mul(1.15).add(0.18))
    .mul(snowFx.headlampBeam);

  const puddleWarmRim = color('#ffcf86')
    .rgb.mul(snowFx.fresnel)
    .mul(snowFx.plazaProx)
    .mul(uniforms.fairyIntensity)
    .mul(0.18);

  const puddleGlint = puddleMoonSpec
    .add(puddleLampSpec)
    .add(puddleWarmRim)
    .mul(puddleMask);

  mat.emissiveNode = snowFx.sparkleAndSubsurface.mul(snowFill).add(puddleGlint);

  return mat;
}

/**
 * 3. Frosted Window & Warm Interior Parallax material (MeshStandardNodeMaterial with glass Fresnel sheen).
 */
function buildFrostedWindowMaterial(
  textures: ProceduralTextureLibrary,
  uniforms: TSLShaderUniforms,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktFrostedWindow';
  mat.metalness = 0.08;
  mat.envMapIntensity = 1.35;

  const winUV = uv();
  const winAlbedo = texture(textures.frostedWindow.albedo, winUV).rgb;
  const winRough = texture(textures.frostedWindow.roughness, winUV).g;
  const winMaskTex = textures.frostedWindow.mask ?? textures.frostedWindow.roughness;
  const winMask = texture(winMaskTex, winUV);

  const paneMask = winMask.r;
  const texFrost = winMask.g;
  const mullionMask = winMask.b;

  mat.normalNode = normalMap(texture(textures.frostedWindow.normal, winUV).rgb, vec2(1.0, 1.0));

  // World-space orthonormal window basis for view-vector tangent parallax offset
  const N = normalize(normalWorldGeometry);
  const upRef = select(abs(N.y).lessThan(0.95), vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0));
  const T = normalize(cross(upRef, N));
  const B = cross(N, T);
  const viewW = normalize(cameraPosition.sub(positionWorld));
  const vDotN = max(abs(dot(viewW, N)), 0.28);
  const parallaxShift = vec2(dot(viewW, T), dot(viewW, B)).div(vDotN);

  // Two pseudo-interior parallax depth planes behind the glass
  const uvMid = winUV.sub(parallaxShift.mul(0.14));
  const uvBack = winUV.sub(parallaxShift.mul(0.34));

  // Cozy silhouetted interior chalet beams / shelf bars on mid plane
  const shelfBar = smoothstep(0.06, 0.015, abs(fract(uvMid.y.mul(2.4)).sub(0.36)));
  const rafterPost = smoothstep(0.075, 0.02, abs(fract(uvMid.x.mul(1.8)).sub(0.5)));
  const silhouette = clamp(max(shelfBar.mul(0.55), rafterPost.mul(0.42)), 0.0, 0.72);

  // Warm chandelier / tungsten hearth glow on deeper back-room plane
  const lampOrbDist = length(uvBack.sub(vec2(0.5, 0.64)).mul(vec2(1.15, 1.45)));
  const hearthDist = length(uvBack.sub(vec2(0.5, 0.26)).mul(vec2(1.05, 1.5)));
  const roomGradient = clamp(
    float(0.42)
      .add(float(1.0).sub(smoothstep(0.08, 0.65, lampOrbDist)).mul(0.85))
      .add(float(1.0).sub(smoothstep(0.1, 0.72, hearthDist)).mul(0.55)),
    0.0,
    1.6,
  );
  const backWallNoise = fastOrganicDrift(vec3(uvBack.x.mul(5.5), uvBack.y.mul(5.5), 1.7)).mul(0.18);

  // Per-window spatial seed so different chalet windows flicker independently
  const winCell = floor(positionWorld.mul(0.42));
  const winSeed = hash33(winCell).x;
  const flicker = float(0.88)
    .add(sin(uniforms.time.mul(4.1).add(winSeed.mul(27.0))).mul(0.07))
    .add(sin(uniforms.time.mul(9.3).add(winSeed.mul(53.0))).mul(0.04))
    .add(cos(uniforms.time.mul(14.7).add(winSeed.mul(13.0))).mul(0.025));

  // Frosted ice crystal rim modulated by snowCoverage
  const edgeRim = float(1.0).sub(
    smoothstep(
      0.05,
      0.26,
      min(min(winUV.x, float(1.0).sub(winUV.x)), min(winUV.y, float(1.0).sub(winUV.y))),
    ),
  );
  const frostDensity = clamp(
    texFrost
      .mul(mix(0.65, 1.25, uniforms.snowCoverage))
      .add(edgeRim.mul(0.25).mul(uniforms.snowCoverage)),
    0.0,
    1.0,
  ).mul(paneMask);

  // 2400K candlelight / tungsten interior color ramp
  const amberCore = color('#ffd88e').rgb;
  const tungstenMid = color('#ff9c3b').rgb;
  const hearthDeep = color('#a84414').rgb;
  const rawInterior = mix(
    hearthDeep,
    mix(tungstenMid, amberCore, clamp(roomGradient.sub(0.55), 0.0, 1.0)),
    clamp(roomGradient.mul(0.85), 0.0, 1.0),
  )
    .mul(float(1.0).sub(silhouette))
    .mul(float(0.92).add(backWallNoise));

  // Frosted crystal rim diffuses warm interior light into a soft golden-peach glow while keeping icy rim
  const diffusedWarm = mix(rawInterior, color('#ffbe73').rgb.mul(0.74), frostDensity.mul(0.72));
  const interiorEmissive = diffusedWarm
    .mul(paneMask)
    .mul(flicker)
    .mul(uniforms.windowWarmth)
    .mul(1.65);

  const frostRimTint = color('#b8d6f5')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(frostDensity)
    .mul(0.22);

  // Crisp dielectric grazing glass sheen replacing physical clearcoat
  const glassOneMinus = float(1.0).sub(vDotN);
  const glassFresnel = glassOneMinus.mul(glassOneMinus).mul(glassOneMinus);
  const glassSheen = color('#cfe2fa')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(glassFresnel)
    .mul(paneMask)
    .mul(float(1.0).sub(frostDensity.mul(0.55)))
    .mul(0.32);

  mat.colorNode = mix(winAlbedo, color('#dceafa').rgb, frostDensity.mul(0.45));
  mat.roughnessNode = clamp(
    mix(mix(winRough.mul(0.85), float(0.66), frostDensity), float(0.52), mullionMask),
    0.05,
    0.9,
  );
  mat.emissiveNode = interiorEmissive.add(frostRimTint).add(glassSheen);

  return mat;
}

/**
 * 4. Instanced Twinkling Fairy Light Material (MeshBasicNodeMaterial, HDR emissive for Bloom).
 * Reads per-instance attributes: aPhase (float), aGroup (float), aBaseColor (vec3).
 * Evaluates all 3 hero tree light modes and market bulb flicker per-vertex via varying.
 */
function buildFairyLightMaterial(uniforms: TSLShaderUniforms): THREE.NodeMaterial {
  const mat = new THREE.MeshBasicNodeMaterial();
  mat.name = 'WintermarktFairyLights';
  mat.lights = false;

  const aPhase = attribute('aPhase', 'float');
  const aGroup = attribute('aGroup', 'float');
  const rawBaseColor = attribute('aBaseColor', 'vec3');

  // Fallback-safe base bulb color (warm incandescent gold if aBaseColor is absent/zero)
  const baseCol = select(
    dot(rawBaseColor, rawBaseColor).greaterThan(0.0001),
    rawBaseColor,
    color('#ffcf78').rgb,
  );

  // Subtle spatial phase backup so even identical/default phases shimmer organically
  const spatialPhase = dot(positionWorld, vec3(1.13, 0.77, 1.31));
  const phase = aPhase.mul(6.2831853).add(spatialPhase.mul(0.15));

  // Smooth organic warm chromatic dimming (2200K deep amber <-> 2700K incandescent cream)
  const slowWave = sin(uniforms.time.mul(2.15).add(phase)).mul(0.5).add(0.5);
  const twinkleWave = sin(uniforms.time.mul(5.4).add(phase.mul(2.7))).mul(0.5).add(0.5);
  const organicPulse = slowWave.mul(0.68).add(twinkleWave.mul(0.32));

  const warm2200K = color('#ff8a28').rgb;
  const warm2700K = color('#ffe4ad').rgb;
  const chromaticWarm = mix(warm2200K, warm2700K, organicPulse);
  const filamentTint = mix(baseCol, baseCol.mul(chromaticWarm).mul(1.35), 0.65);

  // Hero tree light mode weights (0 = Classic Warm, 1 = Twinkling Cascade, 2 = Nordic Ice & Gold)
  const wClassic = float(1.0).sub(smoothstep(0.0, 0.5, uniforms.treeLightMode));
  const wCascade = smoothstep(0.25, 0.75, uniforms.treeLightMode).mul(
    float(1.0).sub(smoothstep(1.25, 1.75, uniforms.treeLightMode)),
  );
  const wNordic = smoothstep(1.25, 1.75, uniforms.treeLightMode);

  // Mode 0: Classic Warm Glow — cozy golden steady shimmer
  const classicBright = float(0.84).add(organicPulse.mul(0.34));
  const classicColor = filamentTint;

  // Mode 1: Twinkling Cascade — glowing wave cascading smoothly vertically along positionWorld.y
  const cascadeWave = sin(positionWorld.y.mul(1.18).sub(uniforms.time.mul(3.1)).add(aPhase.mul(2.2)))
    .mul(0.5)
    .add(0.5);
  const cascadeCrest = cascadeWave.mul(cascadeWave).mul(cascadeWave);
  const cascadeSpark = twinkleWave.mul(twinkleWave).mul(twinkleWave).mul(0.45);
  const cascadeBright = float(0.42).add(cascadeCrest.mul(1.35)).add(cascadeSpark);
  const cascadeColor = mix(warm2200K, color('#fff1c9').rgb, clamp(cascadeCrest.add(0.2), 0.0, 1.0));

  // Mode 2: Nordic Ice & Gold — sparkling alternation between crisp ice-blue (#9ad4ff) & warm gold (#ffcc66)
  const nordicSelector = sin(
    aPhase.mul(18.8495).add(positionWorld.y.mul(0.95)).add(uniforms.time.mul(0.85)),
  )
    .mul(0.5)
    .add(0.5);
  const iceMix = smoothstep(0.35, 0.65, nordicSelector);
  const nordicIce = color('#9ad4ff').rgb;
  const nordicGold = color('#ffcc66').rgb;
  const nordicWave = sin(uniforms.time.mul(6.8).add(phase.mul(3.4))).mul(0.5).add(0.5);
  const nordicSq = nordicWave.mul(nordicWave);
  const nordicSparkle = nordicSq.mul(nordicSq);
  const nordicColor = mix(nordicGold, nordicIce, iceMix);
  const nordicBright = float(0.72).add(nordicSparkle.mul(1.15));

  const treeColor = classicColor
    .mul(wClassic)
    .add(cascadeColor.mul(wCascade))
    .add(nordicColor.mul(wNordic));
  const treeBright = classicBright
    .mul(wClassic)
    .add(cascadeBright.mul(wCascade))
    .add(nordicBright.mul(wNordic));

  // Group 1 (stalls/garlands) & Group 2 (festoon/station) warm cozy flicker
  const isFestoon = step(1.5, aGroup);
  const stallBright = float(0.82).add(organicPulse.mul(0.38));
  const festoonBright = float(0.92).add(slowWave.mul(0.16));
  const marketBright = mix(stallBright, festoonBright, isFestoon);
  const marketColor = mix(
    filamentTint,
    mix(warm2200K, warm2700K, float(0.65).add(slowWave.mul(0.35))),
    isFestoon.mul(0.5),
  );

  // Select hero tree behavior for aGroup < 0.5
  const isHeroTree = float(1.0).sub(step(0.5, aGroup));
  const finalCol = mix(marketColor, treeColor, isHeroTree);
  const finalBright = mix(marketBright, treeBright, isHeroTree);

  // HDR radiance (> 1.0) evaluated per-vertex so tiny fairy bulbs do near-zero fragment ALU
  const vFairyRadiance = varying(
    finalCol.mul(finalBright).mul(uniforms.fairyIntensity).mul(1.75),
    'vFairyRadiance',
  );
  mat.colorNode = vFairyRadiance;

  return mat;
}

/**
 * 5. Glowing Firebox / Brazier Embers Material — Animated pulsing incandescent charcoal & orange-red coals.
 */
function buildEmbersMaterial(
  textures: ProceduralTextureLibrary,
  uniforms: TSLShaderUniforms,
): THREE.NodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktEmbers';
  mat.metalness = 0.08;

  const emberUV = uv().mul(2.0);
  const coalAlbedo = texture(textures.coal.albedo, emberUV).rgb;
  const coalRough = texture(textures.coal.roughness, emberUV).g;

  mat.normalNode = normalMap(texture(textures.coal.normal, emberUV).rgb, vec2(1.2, 1.2));
  mat.colorNode = coalAlbedo.mul(0.45);
  mat.roughnessNode = clamp(coalRough.mul(1.1), 0.35, 0.96);

  // Layered trig-free 3D convection drift & breathing air-draft pulse
  const flowPos = positionWorld
    .mul(4.8)
    .add(vec3(uniforms.time.mul(0.45), uniforms.time.mul(-0.95), uniforms.time.mul(0.35)));
  const n1 = fastOrganicDrift(flowPos).mul(0.5).add(0.5);
  const n2 = fastOrganicDrift(
    positionWorld.mul(11.5).sub(vec3(0.0, uniforms.time.mul(1.4), 0.0)),
  )
    .mul(0.5)
    .add(0.5);

  // Wind fans the brazier embers hotter
  const breath = sin(
    uniforms.time.mul(2.6).add(positionWorld.x.mul(3.1)).add(positionWorld.z.mul(2.7)),
  )
    .mul(0.5)
    .add(0.5);
  const draftBoost = float(0.85).add(uniforms.windStrength.mul(0.32));

  // Glow strongest in hot fissures (low coal height / high roughness crevices) & animated heat pockets
  const crackMask = smoothstep(0.28, 0.84, coalRough);
  const heatRaw = n1
    .mul(0.58)
    .add(n2.mul(0.42))
    .mul(float(0.62).add(breath.mul(0.48)))
    .add(crackMask.mul(0.36));
  const heat = clamp(heatRaw.mul(draftBoost), 0.0, 1.25);

  // Blackbody incandescence ramp: charred dark -> deep cherry crimson -> blazing orange -> hot yellow core
  const cDark = vec3(0.04, 0.005, 0.0);
  const cCrimson = color('#8c1404').rgb;
  const cOrange = color('#ff4b0a').rgb;
  const cYellow = color('#ffdf78').rgb;

  const band1 = mix(cDark, cCrimson, smoothstep(0.22, 0.52, heat));
  const band2 = mix(band1, cOrange, smoothstep(0.48, 0.78, heat));
  const emberColor = mix(band2, cYellow, smoothstep(0.76, 1.08, heat));

  mat.emissiveNode = emberColor.mul(uniforms.emberGlow).mul(3.4);

  return mat;
}

/**
 * Glossy blown-glass Christmas bauble factory (MeshPhysicalNodeMaterial, ior 1.52, clearcoat 1.0).
 * Reserved exclusively for hero blown-glass baubles.
 */
function buildBaubleMaterial(
  hexColor: number | string,
  roughness: number,
  uniforms: TSLShaderUniforms,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial();
  mat.name = `WintermarktBauble_${String(hexColor)}`;
  mat.ior = 1.52;
  mat.clearcoat = 1.0;
  mat.clearcoatRoughness = 0.035;
  mat.metalness = 0.38;
  mat.roughness = clampValue(roughness, 0.02, 0.65);

  const baseColor = new THREE.Color(hexColor);
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const oneMinusNdotV = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
  const fresnel = oneMinusNdotV.mul(oneMinusNdotV).mul(oneMinusNdotV);

  // Rich silvered-glass interior sheen with delicate festive rim reflection
  const colNode = color(baseColor).rgb;
  mat.colorNode = mix(colNode, colNode.mul(1.38).add(vec3(0.08, 0.06, 0.04)), fresnel.mul(0.45));

  // Soft reflective catch-light from warm market glow & cool twilight
  const warmCatch = color('#ffd896')
    .rgb.mul(fresnel)
    .mul(0.14)
    .mul(uniforms.fairyIntensity)
    .mul(0.5);
  const moonCatch = uniforms.ambientTint.rgb.mul(fresnel).mul(0.08);
  mat.emissiveNode = warmCatch.add(moonCatch);

  return mat;
}

function clampValue(v: number, minVal: number, maxVal: number): number {
  return v < minVal ? minVal : v > maxVal ? maxVal : v;
}

/**
 * Festive patterned gift-wrap palette (5 distinct Christmas gift wrap materials).
 */
function buildGiftWrapPalette(
  textures: ProceduralTextureLibrary,
): THREE.MeshStandardNodeMaterial[] {
  interface GiftSpec {
    name: string;
    primary: string;
    secondary: string;
    pattern: 'tartan' | 'stripes' | 'dots' | 'diamonds' | 'herringbone';
    metallicAccent: number;
  }

  const specs: readonly GiftSpec[] = [
    {
      name: 'GiftWrapCrimsonTartan',
      primary: '#8f1622',
      secondary: '#d9b159',
      pattern: 'tartan',
      metallicAccent: 0.35,
    },
    {
      name: 'GiftWrapAlpineEmerald',
      primary: '#194a31',
      secondary: '#e5c16c',
      pattern: 'stripes',
      metallicAccent: 0.42,
    },
    {
      name: 'GiftWrapMidnightGold',
      primary: '#182b4d',
      secondary: '#f0cf7b',
      pattern: 'dots',
      metallicAccent: 0.55,
    },
    {
      name: 'GiftWrapCreamBurgundy',
      primary: '#e8dcc6',
      secondary: '#8d1b28',
      pattern: 'diamonds',
      metallicAccent: 0.14,
    },
    {
      name: 'GiftWrapBrocadePlum',
      primary: '#5a1e38',
      secondary: '#e3bd72',
      pattern: 'herringbone',
      metallicAccent: 0.45,
    },
  ];

  return specs.map((spec) => {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = spec.name;
    mat.envMapIntensity = 1.15;

    const pUV = uv().mul(4.0);
    const fabricSample = texture(textures.fabric.albedo, uv().mul(2.0)).rgb;
    mat.normalNode = normalMap(texture(textures.fabric.normal, uv().mul(2.0)).rgb, vec2(0.45, 0.45));

    let accentMask: FloatNode;
    if (spec.pattern === 'tartan') {
      const sx = smoothstep(0.14, 0.08, abs(fract(pUV.x).sub(0.5)));
      const sy = smoothstep(0.14, 0.08, abs(fract(pUV.y).sub(0.5)));
      accentMask = clamp(max(sx, sy), 0.0, 1.0);
    } else if (spec.pattern === 'stripes') {
      const diag = fract(pUV.x.add(pUV.y));
      accentMask = smoothstep(0.16, 0.1, abs(diag.sub(0.5)));
    } else if (spec.pattern === 'dots') {
      const cell = fract(pUV.mul(1.5)).sub(0.5);
      accentMask = smoothstep(0.0484, 0.0196, dot(cell, cell));
    } else if (spec.pattern === 'diamonds') {
      const cell = fract(pUV).sub(0.5);
      const d = abs(cell.x).add(abs(cell.y));
      accentMask = smoothstep(0.06, 0.02, abs(d.sub(0.36)));
    } else {
      const zig = abs(fract(pUV.x).sub(0.5)).mul(2.0);
      const chevron = fract(pUV.y.add(zig.mul(0.5)));
      accentMask = smoothstep(0.18, 0.11, abs(chevron.sub(0.5)));
    }

    const colA = color(spec.primary).rgb;
    const colB = color(spec.secondary).rgb;
    mat.colorNode = mix(colA, colB, accentMask).mul(fabricSample).mul(1.12);
    mat.roughnessNode = mix(float(0.46), float(0.22), accentMask);
    mat.metalnessNode = accentMask.mul(spec.metallicAccent);

    return mat;
  });
}

/**
 * Creates the complete Wintermarkt 1898 TSL uniform and procedural PBR node material bundle.
 */
export function createTSLShaderBundle(): TSLShaderBundle {
  const textures = createProceduralTextureLibrary();
  const dynamicMaterials: THREE.Material[] = [];
  const dynamicTextures: THREE.Texture[] = [];

  const uniforms: TSLShaderUniforms = {
    time: uniform(0),
    moodMix: uniform(new THREE.Vector3(1, 0, 0)),
    snowCoverage: uniform(0.78),
    snowSparkle: uniform(1.15),
    windStrength: uniform(0.35),
    windDirection: uniform(new THREE.Vector2(0.85, 0.52).normalize()),
    treeLightMode: uniform(0),
    fairyIntensity: uniform(1.85),
    windowWarmth: uniform(1.25),
    emberGlow: uniform(1.4),
    ambientTint: uniform(new THREE.Color('#6f8fc2')),
    moonDirection: uniform(new THREE.Vector3(-0.35, 0.78, -0.52).normalize()),
    headlampPos: uniform(new THREE.Vector3(0, 2.2, 22)),
    headlampDir: uniform(new THREE.Vector3(1, -0.1, 0).normalize()),
  };

  // Core procedural TSL hero materials
  const snow = buildSnowMaterial(textures, uniforms);
  const groundSplat = buildGroundSplatMaterial(textures, uniforms);
  const frostedWindow = buildFrostedWindowMaterial(textures, uniforms);
  const fairyLight = buildFairyLightMaterial(uniforms);
  const embers = buildEmbersMaterial(textures, uniforms);

  // Architectural & Alpine natural materials with top-facing procedural snow dusting
  const spruceTimber = buildSnowDustedSurfaceMaterial(textures.spruceTimber, uniforms, {
    name: 'WintermarktSpruceTimber',
    uvScale: [1, 1],
    normalScale: 1.05,
    snowWeight: 0.85,
    snowNoiseScale: 1.4,
    roughnessScale: 1.0,
  });

  const shingleRoof = buildSnowDustedSurfaceMaterial(textures.shingleRoof, uniforms, {
    name: 'WintermarktShingleRoof',
    uvScale: [2, 2],
    normalScale: 1.15,
    snowWeight: 1.12,
    snowNoiseScale: 1.15,
    roughnessScale: 0.98,
  });

  const fachwerkWall = buildSnowDustedSurfaceMaterial(textures.fachwerkWall, uniforms, {
    name: 'WintermarktFachwerkWall',
    uvScale: [1, 1],
    normalScale: 1.0,
    snowWeight: 0.6,
    snowNoiseScale: 1.6,
    roughnessScale: 1.02,
  });

  const firBark = buildSnowDustedSurfaceMaterial(textures.firBark, uniforms, {
    name: 'WintermarktFirBark',
    uvScale: [1, 2],
    normalScale: 1.25,
    snowWeight: 0.78,
    snowNoiseScale: 2.1,
    roughnessScale: 1.0,
  });

  const firNeedles = buildSnowDustedSurfaceMaterial(textures.firNeedles, uniforms, {
    name: 'WintermarktFirNeedles',
    uvScale: [2, 2],
    normalScale: 1.0,
    snowWeight: 1.05,
    snowNoiseScale: 1.85,
    roughnessScale: 0.96,
    doubleSide: true,
    windSway: true,
  });

  const gravelBallast = buildSnowDustedSurfaceMaterial(textures.gravelBallast, uniforms, {
    name: 'WintermarktGravelBallast',
    uvScale: [3, 3],
    normalScale: 1.25,
    snowWeight: 0.55,
    snowNoiseScale: 1.9,
    roughnessScale: 1.0,
  });

  // Metals & Locomotive materials
  const castIron = new THREE.MeshStandardNodeMaterial();
  castIron.name = 'WintermarktCastIron';
  castIron.metalness = 0.84;
  {
    const ironUV = uv().mul(2.0);
    const ironAlbedo = texture(textures.castIron.albedo, ironUV).rgb;
    const ironRough = texture(textures.castIron.roughness, ironUV).g;
    castIron.normalNode = normalMap(texture(textures.castIron.normal, ironUV).rgb, vec2(1.1, 1.1));
    const frostRime = smoothstep(0.55, 0.92, normalWorld.y).mul(uniforms.snowCoverage).mul(0.28);
    castIron.colorNode = mix(ironAlbedo, color('#dce6f2').rgb, frostRime);
    castIron.roughnessNode = clamp(mix(ironRough, float(0.62), frostRime), 0.18, 0.88);
  }

  const brushedBrass = new THREE.MeshStandardNodeMaterial();
  brushedBrass.name = 'WintermarktBrushedBrass';
  brushedBrass.metalness = 0.94;
  {
    const brassUV = uv().mul(2.0);
    brushedBrass.colorNode = texture(textures.brushedBrass.albedo, brassUV).rgb;
    brushedBrass.normalNode = normalMap(
      texture(textures.brushedBrass.normal, brassUV).rgb,
      vec2(0.75, 0.75),
    );
    brushedBrass.roughnessNode = clamp(texture(textures.brushedBrass.roughness, brassUV).g, 0.14, 0.48);
  }

  const steelRail = new THREE.MeshStandardNodeMaterial();
  steelRail.name = 'WintermarktSteelRail';
  steelRail.metalness = 0.92;
  steelRail.roughness = 0.22;
  {
    const railUV = vec2(positionWorld.x.add(positionWorld.z).mul(0.65), uv().y.mul(2.0));
    const railWear = smoothstep(0.65, 0.96, normalWorld.y);
    const darkWeb = color('#4e545e').rgb;
    const polishedHead = color('#adb6c2').rgb;
    steelRail.colorNode = mix(darkWeb, polishedHead, railWear);
    steelRail.normalNode = normalMap(
      texture(textures.brushedBrass.normal, railUV).rgb,
      vec2(0.45, 0.45),
    );
    steelRail.roughnessNode = mix(float(0.38), float(0.22), railWear);
  }

  const coal = new THREE.MeshStandardNodeMaterial();
  coal.name = 'WintermarktCoal';
  coal.metalness = 0.14;
  {
    const coalUV = uv().mul(2.5);
    const coalBase = texture(textures.coal.albedo, coalUV).rgb;
    const coalRough = texture(textures.coal.roughness, coalUV).g;
    coal.normalNode = normalMap(texture(textures.coal.normal, coalUV).rgb, vec2(1.3, 1.3));
    const lightDust = smoothstep(0.62, 0.94, normalWorld.y).mul(uniforms.snowCoverage).mul(0.26);
    coal.colorNode = mix(coalBase, color('#e4edf8').rgb, lightDust);
    coal.roughnessNode = clamp(mix(coalRough, float(0.66), lightDust), 0.14, 0.92);
  }

  // Ornaments, star, carved wood, festive fabrics, chalkboard
  const glassBauble = buildBaubleMaterial('#b8182a', 0.07, uniforms);

  const goldStar = new THREE.MeshStandardNodeMaterial();
  goldStar.name = 'WintermarktGoldStar';
  goldStar.metalness = 0.96;
  goldStar.roughness = 0.14;
  goldStar.envMapIntensity = 1.35;
  {
    const starPulse = float(0.88).add(sin(uniforms.time.mul(2.4)).mul(0.12));
    goldStar.colorNode = color('#f7ca4f').rgb;
    goldStar.normalNode = normalMap(
      texture(textures.brushedBrass.normal, uv().mul(2.0)).rgb,
      vec2(0.4, 0.4),
    );
    goldStar.emissiveNode = color('#ffcf62')
      .rgb.mul(starPulse)
      .mul(uniforms.fairyIntensity)
      .mul(0.95);
  }

  const woodCarved = new THREE.MeshStandardNodeMaterial();
  woodCarved.name = 'WintermarktWoodCarved';
  woodCarved.metalness = 0.02;
  woodCarved.envMapIntensity = 1.15;
  {
    const woodUV = uv().mul(2.2);
    const grain = texture(textures.spruceTimber.albedo, woodUV).rgb;
    woodCarved.colorNode = grain.mul(color('#d8a675').rgb).mul(1.22);
    woodCarved.normalNode = normalMap(
      texture(textures.spruceTimber.normal, woodUV).rgb,
      vec2(0.55, 0.55),
    );
    woodCarved.roughnessNode = clamp(
      texture(textures.spruceTimber.roughness, woodUV).g.mul(0.46),
      0.22,
      0.48,
    );
  }

  const fabricRed = new THREE.MeshStandardNodeMaterial();
  fabricRed.name = 'WintermarktFabricRed';
  fabricRed.metalness = 0.04;
  fabricRed.side = THREE.DoubleSide;
  {
    const fabUV = uv().mul(2.0);
    const fabBase = texture(textures.fabric.albedo, fabUV).rgb;
    const fabRough = texture(textures.fabric.roughness, fabUV).g;
    fabricRed.normalNode = normalMap(texture(textures.fabric.normal, fabUV).rgb, vec2(0.85, 0.85));
    const frostTip = smoothstep(0.55, 0.9, normalWorld.y).mul(uniforms.snowCoverage).mul(0.32);
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const grazing = float(1.0).sub(abs(dot(normalWorld, viewDir)));
    const velvetSheen = color('#de4b59').rgb.mul(grazing.mul(grazing)).mul(0.28);
    fabricRed.colorNode = mix(
      fabBase.mul(color('#921622').rgb).add(velvetSheen),
      color('#ecf3fc').rgb,
      frostTip,
    );
    fabricRed.roughnessNode = clamp(mix(fabRough, float(0.72), frostTip), 0.58, 0.95);
  }

  const fabricGold = new THREE.MeshStandardNodeMaterial();
  fabricGold.name = 'WintermarktFabricGold';
  fabricGold.metalness = 0.42;
  fabricGold.envMapIntensity = 1.15;
  fabricGold.side = THREE.DoubleSide;
  {
    const fabUV = uv().mul(2.0);
    const fabBase = texture(textures.fabric.albedo, fabUV).rgb;
    const fabRough = texture(textures.fabric.roughness, fabUV).g;
    fabricGold.normalNode = normalMap(texture(textures.fabric.normal, fabUV).rgb, vec2(0.75, 0.75));
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const grazing = float(1.0).sub(abs(dot(normalWorld, viewDir)));
    const brocadeSheen = color('#ffe28a').rgb.mul(grazing.mul(grazing)).mul(0.24);
    fabricGold.colorNode = fabBase.mul(color('#d8ab4a').rgb).mul(1.08).add(brocadeSheen);
    fabricGold.roughnessNode = clamp(fabRough.mul(0.55), 0.28, 0.58);
  }

  const chalkboard = new THREE.MeshStandardNodeMaterial();
  chalkboard.name = 'WintermarktChalkboard';
  chalkboard.metalness = 0.02;
  {
    const boardUV = uv();
    const boardAlbedo = texture(textures.chalkboard.albedo, boardUV).rgb;
    chalkboard.colorNode = boardAlbedo;
    chalkboard.normalNode = normalMap(
      texture(textures.chalkboard.normal, boardUV).rgb,
      vec2(0.75, 0.75),
    );
    chalkboard.roughnessNode = clamp(texture(textures.chalkboard.roughness, boardUV).g, 0.55, 0.96);
    // Gentle warm legibility lift so the chalk menu reads clearly in lantern-lit stalls
    chalkboard.emissiveNode = boardAlbedo.mul(color('#ffdfa6').rgb).mul(0.14);
  }

  const giftWrapPalette = buildGiftWrapPalette(textures);

  const materials: TSLShaderMaterials = {
    groundSplat,
    snow,
    spruceTimber,
    shingleRoof,
    fachwerkWall,
    frostedWindow,
    castIron,
    brushedBrass,
    steelRail,
    glassBauble,
    fairyLight,
    embers,
    firNeedles,
    firBark,
    chalkboard,
    gravelBallast,
    coal,
    goldStar,
    woodCarved,
    fabricRed,
    fabricGold,
    giftWrapPalette,
  };

  function createBaubleMaterial(
    hexColor: number | string,
    roughness = 0.08,
  ): THREE.MeshStandardNodeMaterial {
    const baubleMat = buildBaubleMaterial(hexColor, roughness, uniforms);
    dynamicMaterials.push(baubleMat);
    return baubleMat;
  }

  function createSignMaterial(
    title: string,
    subtitle?: string,
  ): THREE.MeshStandardNodeMaterial {
    const signTex = createVintageSignTexture(title, subtitle);
    dynamicTextures.push(signTex);

    const signMat = new THREE.MeshStandardNodeMaterial();
    signMat.name = `WintermarktSign_${title}`;
    signMat.metalness = 0.06;

    const signUV = uv();
    const signAlbedo = texture(signTex, signUV).rgb;
    signMat.colorNode = signAlbedo;
    signMat.normalNode = normalMap(
      texture(textures.spruceTimber.normal, signUV.mul(vec2(1.0, 0.5))).rgb,
      vec2(0.42, 0.42),
    );
    signMat.roughnessNode = clamp(
      texture(textures.spruceTimber.roughness, signUV.mul(vec2(1.0, 0.5))).g.mul(0.78),
      0.42,
      0.86,
    );
    // Soft warm lantern-lit legibility on gold-painted stall titles
    signMat.emissiveNode = signAlbedo.mul(color('#ffdda0').rgb).mul(0.12);

    dynamicMaterials.push(signMat);
    return signMat;
  }

  function dispose(): void {
    const coreMaterials: readonly THREE.Material[] = [
      groundSplat,
      snow,
      spruceTimber,
      shingleRoof,
      fachwerkWall,
      frostedWindow,
      castIron,
      brushedBrass,
      steelRail,
      glassBauble,
      fairyLight,
      embers,
      firNeedles,
      firBark,
      chalkboard,
      gravelBallast,
      coal,
      goldStar,
      woodCarved,
      fabricRed,
      fabricGold,
      ...giftWrapPalette,
    ];

    for (const mat of coreMaterials) {
      mat.dispose();
    }
    for (const mat of dynamicMaterials) {
      mat.dispose();
    }
    dynamicMaterials.length = 0;

    for (const tex of dynamicTextures) {
      tex.dispose();
    }
    dynamicTextures.length = 0;

    textures.dispose();
  }

  return {
    uniforms,
    materials,
    createBaubleMaterial,
    createSignMaterial,
    dispose,
  };
}
