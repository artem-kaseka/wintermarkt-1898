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

interface PlazaLightAONodes {
  plazaUV: THREE.Node<'vec2'>;
  contactAO: FloatNode;
  plazaBounceRaw: Vec3Node;
  plazaBounce: Vec3Node;
  lightScale: FloatNode;
}

/**
 * Samples the baked 512x512 plaza warm bounce GI (RGB) & contact ambient occlusion (A) map
 * using world-space planar coordinates covering x, z in [-30, 30]m, adding subtle trig-free
 * candle/fire flicker modulated by time and fairyIntensity (1 texture fetch).
 */
function samplePlazaLightAO(
  worldPos: Vec3Node,
  textures: ProceduralTextureLibrary,
  uniforms: TSLShaderUniforms,
): PlazaLightAONodes {
  const plazaUV = vec2(worldPos.x.add(30.0), worldPos.z.add(30.0)).mul(1.0 / 60.0);
  const sample = texture(textures.plazaLightAO, plazaUV);
  const contactAO = sample.a;
  const plazaBounceRaw = sample.rgb;

  // Fiery orange-amber pools (high R-B delta) flicker gently more than steady tungsten lanterns
  const fireWeight = clamp(plazaBounceRaw.r.sub(plazaBounceRaw.b).mul(1.45), 0.0, 1.0);
  const waveA = smoothWave(
    uniforms.time.mul(1.35).add(worldPos.x.mul(0.29)).add(worldPos.z.mul(0.21)),
  );
  const waveB = smoothWave(
    uniforms.time.mul(2.85).sub(worldPos.x.mul(0.37)).add(worldPos.z.mul(0.31)),
  );
  const flickerMod = float(1.0).add(
    waveA
      .mul(0.055)
      .add(waveB.mul(0.038))
      .mul(float(0.26).add(fireWeight.mul(1.05))),
  );

  // Scale subtly with fairyIntensity so deep-night mood glows richer against darker twilight
  const lightScale = float(0.48).add(uniforms.fairyIntensity.mul(0.3));
  const plazaBounce = plazaBounceRaw.mul(flickerMod).mul(lightScale);

  return {
    plazaUV,
    contactAO,
    plazaBounceRaw,
    plazaBounce,
    lightScale,
  };
}

interface SnowEffectNodes {
  sparkleAndSubsurface: Vec3Node;
  coldShadowFactor: FloatNode;
  headlampBeam: FloatNode;
  halfMoon: Vec3Node;
  halfLamp: Vec3Node;
  viewDir: Vec3Node;
  fresnel: FloatNode;
  plazaProx: FloatNode;
}

/**
 * Evaluates fast trig-free, pow-free multi-scale 3D cell hash diamond snow crystal sparkles
 * (fine pinpoint + medium crystal facets) against view direction, moonlight, moving locomotive
 * headlamp cone, baked warm plaza bounce GI, deeper Alpine cerulean shadow contrast (#86a8d6),
 * and warm peach-amber snow subsurface scattering (#ffb974).
 */
function buildSnowEffectNodes(
  worldPos: Vec3Node,
  worldNormal: Vec3Node,
  uniforms: TSLShaderUniforms,
  plazaBounce?: Vec3Node,
  contactAO?: FloatNode,
  twoScaleSparkle = true,
): SnowEffectNodes {
  const toCam = cameraPosition.sub(worldPos);
  const camDist = max(length(toCam), 0.001);
  const viewDir = toCam.div(camDist);
  const nearDistFade = float(1.0).sub(smoothstep(14.0, 38.0, camDist));
  const farDistFade = float(1.0).sub(smoothstep(24.0, 58.0, camDist));

  // Scale 1: sharp close-range pinpoint diamond micro-crystals (38 cells/m)
  const scaled1 = worldPos.mul(38.0);
  const cell1 = floor(scaled1);
  const local1 = fract(scaled1).sub(0.5);
  const rand1 = hash33(cell1);
  const dLocal1 = local1.sub(rand1.sub(0.5).mul(0.48));
  const grain1 = max(float(0.0), float(1.0).sub(dot(dLocal1, dLocal1).mul(7.6)));
  const facetN1 = normalize(worldNormal.add(rand1.sub(0.5).mul(1.6)));

  // Optional Scale 2: broader mid-distance sparkling ice facets (16 cells/m, zero extra trig/pow)
  let grain2: FloatNode | null = null;
  let facetN2: Vec3Node | null = null;
  if (twoScaleSparkle) {
    const scaled2 = worldPos.mul(16.0).add(vec3(7.3, 3.1, 11.7));
    const cell2 = floor(scaled2);
    const local2 = fract(scaled2).sub(0.5);
    const rand2 = hash33(cell2);
    const dLocal2 = local2.sub(rand2.sub(0.5).mul(0.46));
    grain2 = max(float(0.0), float(1.0).sub(dot(dLocal2, dLocal2).mul(8.2)));
    facetN2 = normalize(worldNormal.add(rand2.sub(0.5).mul(1.52)));
  }

  // Mood-responsive moonlight sparkle weight (strongest in crisp deep-night / blue-hour)
  const moonMoodWeight = uniforms.moodMix.x
    .mul(1.0)
    .add(uniforms.moodMix.y.mul(1.26))
    .add(uniforms.moodMix.z.mul(0.72));

  // Moonlight diamond crystal glints (uniforms.moonDirection is unit-normalized on CPU)
  const moonDir = uniforms.moonDirection;
  const halfMoon = normalize(moonDir.add(viewDir));

  const moonAlign1 = max(dot(facetN1, halfMoon).sub(0.93).mul(14.28), 0.0);
  const moonSq1 = moonAlign1.mul(moonAlign1);
  let moonSpecTotal: FloatNode = moonSq1
    .mul(moonSq1)
    .mul(grain1)
    .mul(twoScaleSparkle ? nearDistFade : farDistFade);

  if (twoScaleSparkle && facetN2 && grain2) {
    const moonAlign2 = max(dot(facetN2, halfMoon).sub(0.936).mul(15.62), 0.0);
    const moonSq2 = moonAlign2.mul(moonAlign2);
    moonSpecTotal = moonSpecTotal.add(
      moonSq2.mul(moonSq2).mul(grain2).mul(farDistFade).mul(0.58),
    );
  }

  const crystalTint = mix(vec3(0.78, 0.92, 1.0), vec3(1.0, 0.96, 0.88), rand1.z.mul(0.45));
  const moonSparkle = crystalTint.mul(moonSpecTotal).mul(3.45).mul(moonMoodWeight);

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
  const lampAlign1 = max(dot(facetN1, halfLamp).sub(0.908).mul(10.87), 0.0);
  const lampSq1 = lampAlign1.mul(lampAlign1);
  let lampSpec: FloatNode = lampSq1
    .mul(lampSq1)
    .mul(grain1)
    .mul(twoScaleSparkle ? nearDistFade : farDistFade);
  if (twoScaleSparkle && facetN2 && grain2) {
    const lampAlign2 = max(dot(facetN2, halfLamp).sub(0.916).mul(11.9), 0.0);
    const lampSq2 = lampAlign2.mul(lampAlign2);
    lampSpec = lampSpec.add(lampSq2.mul(lampSq2).mul(grain2).mul(farDistFade).mul(0.52));
  }
  const lampSparkle = vec3(1.0, 0.87, 0.6).mul(lampSpec).mul(headlampBeam).mul(6.8);

  // Warm plaza fairy-light, stall & fire-pit crystal glints (driven directly by baked plazaBounce when wired)
  const plazaDistSq = worldPos.x.mul(worldPos.x).add(worldPos.z.mul(worldPos.z));
  const plazaProx = float(1.0).sub(smoothstep(16.0, 1024.0, plazaDistSq));
  const halfPlaza = normalize(vec3(0.079, 0.99, 0.119).add(viewDir));
  const plazaAlign1 = max(dot(facetN1, halfPlaza).sub(0.926).mul(13.51), 0.0);
  const plazaSq1 = plazaAlign1.mul(plazaAlign1);
  let plazaGlintRaw: FloatNode = plazaSq1
    .mul(plazaSq1)
    .mul(grain1)
    .mul(twoScaleSparkle ? nearDistFade : farDistFade);
  if (twoScaleSparkle && facetN2 && grain2) {
    const plazaAlign2 = max(dot(facetN2, halfPlaza).sub(0.932).mul(14.71), 0.0);
    const plazaSq2 = plazaAlign2.mul(plazaAlign2);
    plazaGlintRaw = plazaGlintRaw.add(
      plazaSq2.mul(plazaSq2).mul(grain2).mul(farDistFade).mul(0.54),
    );
  }

  const plazaSparkle = plazaBounce
    ? plazaBounce.add(vec3(0.18, 0.13, 0.07).mul(plazaProx)).mul(plazaGlintRaw).mul(3.05)
    : vec3(1.0, 0.86, 0.62).mul(plazaGlintRaw).mul(plazaProx).mul(1.85);

  const totalSparkle = moonSparkle
    .add(lampSparkle)
    .add(plazaSparkle)
    .mul(uniforms.snowSparkle);

  // Crisp Alpine twilight cerulean shadow tint (#749cd2) + grazing rim Fresnel (pow-free)
  const moonNdotL = dot(worldNormal, moonDir);
  const coldShadowFactor = smoothstep(0.4, -0.3, moonNdotL);
  const oneMinusNdotV = float(1.0).sub(max(dot(worldNormal, viewDir), 0.0));
  const fresnel = oneMinusNdotV.mul(oneMinusNdotV).mul(oneMinusNdotV);
  const aoAmbient = contactAO ? mix(float(0.45), float(1.0), contactAO) : float(1.0);

  const blizzardLift = uniforms.moodMix.z.mul(0.045);
  const coldRimAndShadow = color('#749cd2')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(coldShadowFactor.mul(0.145).add(fresnel.mul(0.16)).add(blizzardLift))
    .mul(aoAmbient);

  // Warm peach-amber Snow Subsurface Scattering (#ffb366) with soft highlight shoulder to prevent white blowout
  const wrapLamp = clamp(dot(worldNormal, lampDir).add(0.58).mul(0.6329), 0.0, 1.0);
  const sssTint = color('#ffb366').rgb;
  const lampSSS = sssTint.mul(wrapLamp.mul(headlampBeam).mul(0.58));
  const plazaSSS = plazaBounce
    ? (() => {
        const softBounce = plazaBounce.div(plazaBounce.mul(0.48).add(1.0));
        return mix(softBounce, softBounce.mul(sssTint).mul(1.26), 0.58)
          .mul(float(0.2).add(fresnel.mul(0.15)))
          .mul(mix(float(0.52), float(1.0), aoAmbient));
      })()
    : sssTint.mul(plazaProx.mul(0.088).mul(float(0.6).add(fresnel.mul(0.4))));

  return {
    sparkleAndSubsurface: totalSparkle.add(lampSSS).add(plazaSSS).add(coldRimAndShadow),
    coldShadowFactor,
    headlampBeam,
    halfMoon,
    halfLamp,
    viewDir,
    fresnel,
    plazaProx,
  };
}

/**
 * Helper for architectural and natural surfaces with procedural top-facing snow/frost accumulation
 * via smoothstep(0.45, 0.85, normalWorld.y), world-space macro tonal breakup, crisp cold twilight rim sheen
 * & optional warm plaza bounce.
 */
function buildSnowDustedSurfaceMaterial(
  texSet: PBRTextureSet,
  textures: ProceduralTextureLibrary,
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
    rimStrength?: number;
    plazaWarmCatch?: number;
    microContrast?: number;
    worldBreakup?: number;
    eaveWarmth?: number;
    sparkleScale?: number;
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
  const contrast = options.microContrast ?? 1.0;
  const contrastedAlbedo =
    contrast !== 1.0
      ? clamp(albedoTex.sub(0.5).mul(contrast).add(0.5), 0.0, 1.0)
      : albedoTex;
  let surfaceAlbedo: Vec3Node = options.tint
    ? contrastedAlbedo.mul(color(options.tint).rgb)
    : contrastedAlbedo;
  let roughSample: FloatNode = texture(texSet.roughness, baseUV).g.mul(options.roughnessScale ?? 1.0);

  // Optional world-space low-frequency tonal & patina variation so wide facades/walls never look tiled
  const worldBreakup = options.worldBreakup ?? 0;
  if (worldBreakup > 0) {
    const macroVar = fastOrganicDrift(positionWorld.mul(0.24).add(vec3(2.1, 0.7, -3.4)));
    const macroLuma = float(1.0).add(macroVar.mul(worldBreakup));
    const macroHue = mix(
      vec3(0.96, 0.98, 1.03),
      vec3(1.05, 1.0, 0.94),
      macroVar.mul(0.5).add(0.5),
    );
    surfaceAlbedo = clamp(surfaceAlbedo.mul(macroLuma).mul(macroHue), 0.0, 1.0);
    roughSample = clamp(roughSample.add(macroVar.mul(-0.05)), 0.14, 0.96);
  }

  // Optional aged honey/ochre warmth near eaves & inhabited upper window stories
  const eaveWarmth = options.eaveWarmth ?? 0;
  if (eaveWarmth > 0) {
    const storyBand = smoothWave(positionWorld.y.mul(0.28).add(0.18)).mul(0.5).add(0.5);
    const eavePatina = smoothstep(1.2, 5.2, positionWorld.y).mul(storyBand).mul(eaveWarmth);
    surfaceAlbedo = mix(
      surfaceAlbedo,
      surfaceAlbedo.mul(vec3(1.08, 0.99, 0.88)),
      clamp(eavePatina, 0.0, 0.38),
    );
  }

  mat.normalNode = normalMap(
    texture(texSet.normal, baseUV).rgb,
    vec2(normStrength, normStrength),
  );

  // Top-facing snow & frost accumulation mask with fast trig-free world-space organic edge breakup
  const noiseScale = options.snowNoiseScale ?? 1.65;
  const breakup = fastOrganicDrift(positionWorld.mul(noiseScale)).mul(0.28);
  const topSlope = smoothstep(0.45, 0.85, normalWorld.y.add(breakup));
  const snowMask = clamp(topSlope.mul(uniforms.snowCoverage).mul(options.snowWeight), 0.0, 1.0);
  // Subtle crystalline frost rime in upward-facing crevices just below the full snow line
  const creviceFrost = clamp(
    smoothstep(0.28, 0.64, normalWorld.y.add(breakup.mul(0.8)))
      .mul(roughSample)
      .mul(uniforms.snowCoverage)
      .mul(0.22),
    0.0,
    0.42,
  );

  // Slightly cool-shaded snow cap albedo with subtle drift variation to avoid flat-white clipping
  const snowAlbedo = color('#e4edf9').rgb.mul(float(0.96).add(breakup.mul(0.14)));
  const frostedBase = mix(surfaceAlbedo, color('#cfe0f5').rgb, creviceFrost);
  mat.colorNode = mix(frostedBase, snowAlbedo, snowMask);
  mat.roughnessNode = clamp(mix(roughSample, float(0.66), snowMask), 0.14, 0.96);

  // Subtle frost rim & single-pass crystal sparkle on snow-dusted ledges + crisp cold twilight silhouette rim sheen
  const snowFx = buildSnowEffectNodes(positionWorld, normalWorld, uniforms, undefined, undefined, false);
  const rimStrength = options.rimStrength ?? 0.12;
  const coldRim = uniforms.ambientTint.rgb
    .mul(color('#a8c8f0').rgb)
    .mul(snowFx.fresnel)
    .mul(rimStrength)
    .mul(float(0.45).add(max(normalWorld.y, 0.0).mul(0.55)));

  const sparkleMask = smoothstep(0.28, 0.76, snowMask).mul(options.sparkleScale ?? 0.65);
  let surfaceEmissive: Vec3Node = snowFx.sparkleAndSubsurface
    .mul(sparkleMask)
    .add(coldRim);

  // Optional warm plaza uplight bounce catch on chalet timber, fachwerk facades, fir boughs & ballast
  const warmCatch = options.plazaWarmCatch ?? 0;
  if (warmCatch > 0) {
    const plaza = samplePlazaLightAO(positionWorld, textures, uniforms);
    const heightAtten = float(1.0).sub(smoothstep(1.8, 9.5, positionWorld.y)).mul(0.82).add(0.18);
    // Soft shoulder compression keeps illuminated timber & snow-dusted boughs rich without clipping
    const softPlazaBounce = plaza.plazaBounce.div(plaza.plazaBounce.mul(0.4).add(1.0));
    const warmBounce = softPlazaBounce
      .mul(mix(surfaceAlbedo, snowAlbedo, snowMask))
      .mul(heightAtten)
      .mul(warmCatch);
    surfaceEmissive = surfaceEmissive.add(warmBounce);
  }

  mat.emissiveNode = surfaceEmissive;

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
 * 1. Sculpted Sparkling Snow & Ice material (MeshStandardNodeMaterial — zero clearcoat/sheen BRDF overhead).
 * Wired with baked plazaLightAO (contact AO + soft-compressed warm tungsten/fire bounce GI + peach-amber SSS),
 * sculpted wind-swept sastrugi trough shading in crisp cerulean twilight (#749cd2), and diamond crystal glints.
 */
function buildSnowMaterial(
  textures: ProceduralTextureLibrary,
  uniforms: TSLShaderUniforms,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktSnow';
  mat.metalness = 0.0;
  mat.envMapIntensity = 1.15;

  const snowUV = uv().mul(2.0);
  const macroDrift = fastOrganicDrift(positionWorld.mul(0.32)).mul(0.048).sub(0.015);
  const baseSnow = texture(textures.snow.albedo, snowUV).rgb;
  const snowHeightTex = textures.snow.height ?? textures.snow.roughness;
  const snowH = texture(snowHeightTex, snowUV).r;

  mat.normalNode = normalMap(texture(textures.snow.normal, snowUV).rgb, vec2(1.26, 1.26));

  // Sample baked 512x512 Plaza Warm Bounce GI & Contact AO (height-faded so roof snow stays clean)
  const plaza = samplePlazaLightAO(positionWorld, textures, uniforms);
  const groundContactWeight = float(1.0).sub(smoothstep(0.35, 1.35, positionWorld.y));
  const effContactAO = mix(float(1.0), plaza.contactAO, groundContactWeight);
  const heightBounceFade = float(1.0)
    .sub(smoothstep(1.2, 6.5, positionWorld.y))
    .mul(0.72)
    .add(0.28);
  const effBounce = plaza.plazaBounce.mul(heightBounceFade);

  const snowFx = buildSnowEffectNodes(
    positionWorld,
    normalWorld,
    uniforms,
    effBounce,
    effContactAO,
  );

  // Sculpted sastrugi troughs hold crisp cerulean twilight shadow (#749cd2) even under warm market lights,
  // preserving delicate surface texture instead of blowing bright snow drifts flat white
  const troughDepth = float(1.0).sub(smoothstep(0.18, 0.84, snowH));
  const coldShadowCol = color('#749cd2').rgb;
  const litSnow = baseSnow.mul(vec3(0.96, 0.97, 0.99));
  const shadowMix = clamp(
    snowFx.coldShadowFactor.mul(0.42).add(troughDepth.mul(0.24)),
    0.0,
    0.64,
  );
  const snowColor = mix(litSnow, baseSnow.mul(coldShadowCol).mul(1.06), shadowMix);
  mat.colorNode = clamp(snowColor.add(macroDrift), 0.0, 0.98).mul(effContactAO);

  const baseRough = texture(textures.snow.roughness, snowUV).g;
  mat.roughnessNode = clamp(baseRough.mul(0.88), 0.2, 0.9);

  // Soft-compressed warm tungsten/fire bounce diffuse wash accented subtly on raised wind crests
  const effBounceSoft = effBounce.div(effBounce.mul(0.55).add(1.0));
  const crestCatch = float(0.74).add(snowH.mul(0.34));
  const plazaWarmDiffuse = snowColor
    .mul(effBounceSoft)
    .mul(0.23)
    .mul(crestCatch)
    .mul(mix(float(0.55), float(1.0), effContactAO));

  // Analytical velvety ice sheen (#bcd8f6) + crisp moonlit sastrugi-crest specular (pow-free)
  const iceSheen = color('#bcd8f6')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(snowFx.fresnel)
    .mul(0.19)
    .mul(mix(float(0.45), float(1.0), effContactAO));
  const moonCrustDot = max(dot(normalWorld, snowFx.halfMoon), 0.0);
  const moonCrust2 = moonCrustDot.mul(moonCrustDot);
  const moonCrust4 = moonCrust2.mul(moonCrust2);
  const moonCrustSpec = color('#cde3fc')
    .rgb.mul(moonCrust4.mul(moonCrust4))
    .mul(float(1.0).sub(snowFx.coldShadowFactor).mul(0.15))
    .mul(float(0.62).add(snowH.mul(0.46)))
    .mul(effContactAO);

  mat.emissiveNode = snowFx.sparkleAndSubsurface
    .add(plazaWarmDiffuse)
    .add(iceSheen)
    .add(moonCrustSpec);

  return mat;
}

/**
 * 2. Wet Bavarian Cobblestone & Snow Splat Ground material (vertexColor R=snow, G=wet slush/puddles, B=cobbles).
 * Uses fast MeshStandardNodeMaterial (ZERO clearcoat BRDF overhead) wired with world-space macro tonal &
 * moisture breakup, icy mortar-trough glaze sheen, faceted wet stone crown amber lantern reflections,
 * baked plazaLightAO warm GI + contact AO, and sculpted snow twilight shadow contrast.
 */
function buildGroundSplatMaterial(
  textures: ProceduralTextureLibrary,
  uniforms: TSLShaderUniforms,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial();
  mat.name = 'WintermarktGroundSplat';
  mat.metalness = 0.03;
  mat.envMapIntensity = 1.25;

  // World-space seamless UVs so ground tiles cleanly without UV stretching across the plaza
  const cobbleUV = vec2(positionWorld.x, positionWorld.z).mul(0.52);
  const snowUV = vec2(positionWorld.x, positionWorld.z).mul(0.22);

  // Low-frequency world-space macro tonal & damp-vs-dry breakup so wide shots never look tiled
  const macroWarmth = fastOrganicDrift(positionWorld.mul(0.14).add(vec3(3.7, 0.0, 1.9)));
  const macroDampField = fastOrganicDrift(positionWorld.mul(0.29).add(vec3(9.1, 0.0, -5.3)));
  const macroDamp = smoothstep(-0.42, 0.62, macroDampField);

  // Sample baked 512x512 Plaza Warm Bounce GI & Contact AO (1 linear data fetch)
  const plaza = samplePlazaLightAO(positionWorld, textures, uniforms);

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

  // Keep central cobblestone promenade free of white mortar grout; snow creeps into crevices only near outer drifts
  const snowPresence = smoothstep(0.22, 0.46, wSnow);
  const snowFill = smoothstep(
    cobbleH.mul(0.75).add(0.08),
    cobbleH.mul(0.75).add(0.32),
    wSnow.mul(1.06).add(snowH.mul(0.14)).add(macroWarmth.mul(0.04)),
  ).mul(snowPresence);

  // Wet slush/puddle pooling strongest in G channel and low stone hollows, suppressed under deep snow
  const puddleMask = clamp(
    wSlush.mul(1.38).sub(cobbleH.mul(0.28)).add(macroDamp.mul(0.12).mul(wSlush)),
    0.0,
    1.0,
  ).mul(float(1.0).sub(snowFill.mul(0.86)));

  // Animated crossing micro-wind ripples on wet puddles driven by time, windStrength & windDirection
  const wDir = uniforms.windDirection;
  const wPerp = vec2(wDir.y.negate(), wDir.x);
  const worldXZ = vec2(positionWorld.x, positionWorld.z);
  const windRate = float(0.55).add(uniforms.windStrength);

  const phase1 = dot(worldXZ, wDir).mul(13.5).sub(uniforms.time.mul(3.2).mul(windRate));
  const phase2 = dot(worldXZ, wPerp.mul(0.72).add(wDir.mul(0.69)))
    .mul(20.5)
    .sub(uniforms.time.mul(4.4).mul(windRate));

  const rippleAmp = float(0.032).add(uniforms.windStrength.mul(0.052));
  const ripX = cos(phase1).mul(0.62).add(sin(phase2).mul(0.38)).mul(rippleAmp);
  const ripY = sin(phase1).mul(0.54).add(cos(phase2).mul(0.46)).mul(rippleAmp);
  const puddleNormalTS = vec3(float(0.5).add(ripX), float(0.5).add(ripY), float(1.0));

  // Blend tangent-space normals cleanly before single normalMap() projection to view space
  const cobbleNormalTS = texture(textures.cobblestone.normal, cobbleUV).rgb;
  const snowNormalTS = texture(textures.snow.normal, snowUV).rgb;
  const groundNormalTS = mix(cobbleNormalTS, snowNormalTS, snowFill);
  const finalNormalTS = mix(groundNormalTS, puddleNormalTS, puddleMask.mul(0.88));
  mat.normalNode = normalMap(finalNormalTS, vec2(1.28, 1.28));

  // Albedo: macro-varied Bavarian porphyry/granite cobbles -> damp stone & dark slush puddles -> sculpted snow
  const cobbleAlbedoRaw = texture(textures.cobblestone.albedo, cobbleUV).rgb;
  const macroLuma = float(1.0).add(macroWarmth.mul(0.13)).add(macroDampField.mul(0.06));
  const macroHueShift = mix(
    vec3(0.94, 0.98, 1.05),
    vec3(1.07, 1.0, 0.93),
    macroWarmth.mul(0.5).add(0.5),
  );
  const cobbleAlbedo = cobbleAlbedoRaw
    .mul(macroLuma)
    .mul(macroHueShift)
    .mul(mix(float(1.0), float(0.76), macroDamp));

  const snowAlbedoRaw = texture(textures.snow.albedo, snowUV).rgb;
  const snowAlbedo = clamp(
    snowAlbedoRaw.mul(vec3(0.96, 0.97, 0.99)).add(macroWarmth.mul(0.032)),
    0.0,
    0.98,
  );
  const dampCobble = mix(
    cobbleAlbedo,
    cobbleAlbedo.mul(0.5).add(vec3(0.012, 0.022, 0.04)),
    puddleMask,
  );
  const blendedAlbedo = mix(dampCobble, snowAlbedo, snowFill);

  const snowFx = buildSnowEffectNodes(
    positionWorld,
    normalWorld,
    uniforms,
    plaza.plazaBounce,
    plaza.contactAO,
  );

  // Crisp Alpine twilight cerulean snow shadows in moon-shadow & sastrugi troughs + Contact AO from plazaLightAO.a
  const snowTrough = float(1.0).sub(smoothstep(0.18, 0.84, snowH));
  const snowShadowAmt = clamp(
    snowFx.coldShadowFactor.mul(0.4).add(snowTrough.mul(0.2)),
    0.0,
    0.6,
  );
  const shadedGround = mix(
    blendedAlbedo,
    blendedAlbedo.mul(color('#749cd2').rgb).mul(1.06),
    snowFill.mul(snowShadowAmt),
  );
  mat.colorNode = shadedGround.mul(plaza.contactAO);

  // Exposed cobblestone masks: icy glazed mortar troughs vs traffic-polished damp stone crowns
  const exposedCobble = float(1.0).sub(snowFill).mul(float(1.0).sub(puddleMask));
  const mortarTrough = smoothstep(0.32, 0.06, cobbleH).mul(exposedCobble);
  const troughGlaze = mortarTrough.mul(mix(float(0.4), float(0.84), macroDamp));

  // Roughness: macro damp/dry granite crowns 0.12..0.64, icy mortar glaze 0.10..0.24, snow 0.42..0.86, mirror puddles 0.04..0.13
  const cobbleRoughRaw = texture(textures.cobblestone.roughness, cobbleUV).g;
  const cobbleRoughMod = clamp(
    cobbleRoughRaw.add(mix(float(0.11), float(-0.1), macroDamp)),
    0.08,
    0.82,
  );
  const cobbleRough = mix(cobbleRoughMod, float(0.11), troughGlaze);
  const snowRough = texture(textures.snow.roughness, snowUV).g;
  const baseRough = mix(cobbleRough, snowRough, snowFill);
  const puddleRough = mix(float(0.13), float(0.04), puddleMask);
  mat.roughnessNode = clamp(mix(baseRough, puddleRough, puddleMask), 0.04, 0.94);

  // Soft-compressed warm tungsten & fire-pit bounce diffuse GI (keeps wet cobbles & snow richly textured, zero washout)
  const aoBounceMod = mix(float(0.52), float(1.0), plaza.contactAO);
  const plazaBounceSoft = plaza.plazaBounce.div(plaza.plazaBounce.mul(0.52).add(1.0));
  const plazaDiffuseGI = blendedAlbedo
    .mul(plazaBounceSoft)
    .mul(mix(float(0.44), float(0.25).mul(float(0.76).add(snowH.mul(0.32))), snowFill))
    .mul(aoBounceMod);

  // Micro-faceted cobble bevel normals + wind-rippled puddles for Grazing Schlick Fresnel (pow-free f1^4)
  const cobbleTiltX = cobbleNormalTS.r.sub(0.5).mul(0.75).mul(exposedCobble);
  const cobbleTiltZ = cobbleNormalTS.g.sub(0.5).mul(0.75).mul(exposedCobble);
  const puddleN = normalize(vec3(ripX.mul(3.4), float(1.0), ripY.mul(3.4)));
  const facetedCobbleN = normalize(normalWorld.add(vec3(cobbleTiltX, float(0.0), cobbleTiltZ)));
  const wetSurfaceN = normalize(mix(facetedCobbleN, puddleN, clamp(puddleMask.mul(1.15), 0.0, 1.0)));
  const f1 = float(1.0).sub(max(dot(wetSurfaceN, snowFx.viewDir), 0.0));
  const f2 = f1.mul(f1);
  const schlickFresnel = f2.mul(f2);

  // Planar reflected light-pool lookup shifted along horizontal look ray + micro-cobble/ripple distortion
  // Breaks golden lantern & fire streaks naturally across curved damp stone crowns & icy mortar troughs
  const reflUV = plaza.plazaUV
    .sub(vec2(snowFx.viewDir.x, snowFx.viewDir.z).mul(2.85 / 60.0))
    .add(vec2(ripX, ripY).mul(0.06))
    .add(vec2(cobbleTiltX, cobbleTiltZ).mul(0.014));
  const reflBounceSample = texture(textures.plazaLightAO, reflUV).rgb.mul(plaza.lightScale);
  const reflBounce = mix(plaza.plazaBounce, reflBounceSample, 0.68);

  // Wet reflection mask: mirror slush puddles + glossy damp stone crowns + icy glaze sheen in mortar troughs
  const wetCrownGloss = smoothstep(0.3, 0.78, cobbleH)
    .mul(clamp(float(1.0).sub(cobbleRoughMod.mul(1.12)), 0.14, 0.92))
    .mul(mix(float(0.58), float(1.15), macroDamp));
  const wetReflMask = clamp(
    puddleMask.add(exposedCobble.mul(wetCrownGloss).mul(0.68)).add(troughGlaze.mul(0.64)),
    0.0,
    1.0,
  );

  // Rich warm amber lantern/fire streaks on damp crowns & icy troughs + cool steel-blue skylight at grazing angles
  const rippleShimmer = float(0.82).add(abs(ripX.add(ripY)).mul(5.5));
  const crownSpecLift = float(1.0).add(
    smoothstep(0.52, 0.88, cobbleH).mul(exposedCobble).mul(0.28),
  );
  const warmWetStreaks = reflBounce
    .mul(float(0.16).add(schlickFresnel.mul(0.98)))
    .mul(rippleShimmer)
    .mul(crownSpecLift)
    .mul(aoBounceMod);
  const skyWetReflection = color('#5a84c0')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(schlickFresnel)
    .mul(float(0.44).add(troughGlaze.mul(0.26)))
    .mul(mix(float(0.42), float(1.0), plaza.contactAO));

  // Crisp analytical moonlight & moving locomotive headlamp specular highlights on puddles, crowns & icy troughs
  const puddleMoon = max(dot(wetSurfaceN, snowFx.halfMoon).sub(0.85).mul(6.67), 0.0);
  const puddleMoon2 = puddleMoon.mul(puddleMoon);
  const puddleMoonSpec = color('#c6defa')
    .rgb.mul(puddleMoon2.mul(puddleMoon2))
    .mul(0.62)
    .mul(plaza.contactAO);

  const puddleLamp = max(dot(wetSurfaceN, snowFx.halfLamp).sub(0.81).mul(5.26), 0.0);
  const puddleLamp2 = puddleLamp.mul(puddleLamp);
  const puddleLampSpec = vec3(1.0, 0.86, 0.6)
    .mul(puddleLamp2.mul(puddleLamp2).mul(1.28).add(0.16))
    .mul(snowFx.headlampBeam);

  const wetReflections = warmWetStreaks
    .add(skyWetReflection)
    .add(puddleMoonSpec)
    .add(puddleLampSpec)
    .mul(wetReflMask);

  mat.emissiveNode = snowFx.sparkleAndSubsurface
    .mul(snowFill)
    .add(plazaDiffuseGI)
    .add(wetReflections);

  return mat;
}

/**
 * 3. Frosted Window & Inhabited Interior Parallax material (MeshStandardNodeMaterial).
 * Hashes floor(positionWorld / 2.2) per window pane for zero repetitive tiling: unique 2100K/2600K/3000K
 * interior color temperatures, ~15% cozy dim/unlit rooms, independent gentle flicker phases,
 * parallax curtain & rafter silhouettes, and cold Alpine moonlight reflection on outer frosted glass.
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

  mat.normalNode = normalMap(texture(textures.frostedWindow.normal, winUV).rgb, vec2(1.08, 1.08));

  // Per-window world-space spatial hash (zero repetitive townhouse tiling!)
  const winCell = floor(positionWorld.div(2.2));
  const winHash = hash33(winCell);
  const tempSeed = winHash.x; // selects 2100K candle / 2600K tungsten / 3000K ivory
  const litSeed = winHash.y; // ~15% cozy dim/unlit rooms, ~85% varied inhabited brightness
  const phaseSeed = winHash.z; // independent flicker phase & interior curtain/lamp offset

  // World-space orthonormal window basis for view-vector tangent parallax offset
  const N = normalize(normalWorldGeometry);
  const upRef = select(abs(N.y).lessThan(0.95), vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0));
  const T = normalize(cross(upRef, N));
  const B = cross(N, T);
  const viewW = normalize(cameraPosition.sub(positionWorld));
  const vDotN = max(abs(dot(viewW, N)), 0.25);
  const parallaxShift = vec2(dot(viewW, T), dot(viewW, B)).div(vDotN);

  // Two pseudo-interior parallax depth planes behind the leaded glass
  const uvMid = winUV.sub(parallaxShift.mul(0.14));
  const uvBack = winUV.sub(parallaxShift.mul(0.34));

  // Per-window parallax draped lace curtain edges & chalet interior beam/shelf silhouettes on mid plane
  const curtainInset = float(0.16).add(phaseSeed.mul(0.1));
  const midEdgeX = min(uvMid.x, float(1.0).sub(uvMid.x));
  const curtainSwag = curtainInset.sub(sin(clamp(uvMid.y, 0.0, 1.0).mul(3.14159)).mul(0.07));
  const curtainSil = float(1.0).sub(smoothstep(curtainSwag.sub(0.04), curtainSwag.add(0.04), midEdgeX));
  const shelfBar = smoothstep(
    0.055,
    0.014,
    abs(fract(uvMid.y.mul(2.3).add(phaseSeed.mul(0.45))).sub(0.36)),
  );
  const rafterPost = smoothstep(
    0.068,
    0.018,
    abs(fract(uvMid.x.mul(1.75).add(tempSeed.mul(0.6))).sub(0.5)),
  );
  const silhouette = clamp(
    max(max(shelfBar.mul(0.52), rafterPost.mul(0.38)), curtainSil.mul(0.34)),
    0.0,
    0.72,
  );

  // Shifted chandelier / oil lamp & hearth bokeh glow on deeper back-room plane
  const lampCenter = vec2(
    float(0.5).add(phaseSeed.sub(0.5).mul(0.28)),
    float(0.62).add(tempSeed.sub(0.5).mul(0.16)),
  );
  const hearthCenter = vec2(float(0.5).sub(phaseSeed.sub(0.5).mul(0.22)), float(0.25));
  const lampOrbDist = length(uvBack.sub(lampCenter).mul(vec2(1.15, 1.45)));
  const hearthDist = length(uvBack.sub(hearthCenter).mul(vec2(1.05, 1.5)));
  const roomGradient = clamp(
    float(0.38)
      .add(float(1.0).sub(smoothstep(0.07, 0.62, lampOrbDist)).mul(0.88))
      .add(float(1.0).sub(smoothstep(0.09, 0.7, hearthDist)).mul(0.54)),
    0.0,
    1.62,
  );
  const backWallNoise = fastOrganicDrift(
    vec3(uvBack.x.mul(5.5).add(phaseSeed.mul(4.0)), uvBack.y.mul(5.5), tempSeed.mul(3.0)),
  ).mul(0.16);

  // Unique interior color temperature per window: 2100K candle amber -> 2600K tungsten -> 3000K soft ivory
  const tWarmMid = smoothstep(0.18, 0.56, tempSeed);
  const tIvory = smoothstep(0.56, 0.92, tempSeed);

  const core2100 = color('#ffc46b').rgb;
  const mid2100 = color('#ff7f1f').rgb;
  const deep2100 = color('#8c2c08').rgb;

  const core2600 = color('#ffe099').rgb;
  const mid2600 = color('#ffa43d').rgb;
  const deep2600 = color('#a84616').rgb;

  const core3000 = color('#fff2d2').rgb;
  const mid3000 = color('#ffd084').rgb;
  const deep3000 = color('#b8743c').rgb;

  const amberCore = mix(mix(core2100, core2600, tWarmMid), core3000, tIvory);
  const tungstenMid = mix(mix(mid2100, mid2600, tWarmMid), mid3000, tIvory);
  const hearthDeep = mix(mix(deep2100, deep2600, tWarmMid), deep3000, tIvory);

  // ~15% cozy dim / unlit rooms vs varied inhabited warmth across the other ~85%
  const roomOccupancy = select(
    litSeed.lessThan(0.15),
    float(0.11).add(litSeed.mul(0.35)),
    mix(float(0.68), float(1.18), litSeed),
  );

  // Independent gentle candle/lamp flicker (stronger subtle life in 2100K candlelit windows)
  const candleActivity = float(1.0).sub(tIvory.mul(0.62));
  const flickerWave = sin(uniforms.time.mul(3.6).add(phaseSeed.mul(39.0)))
    .mul(0.065)
    .add(sin(uniforms.time.mul(8.4).add(tempSeed.mul(57.0))).mul(0.035))
    .add(cos(uniforms.time.mul(13.9).add(litSeed.mul(23.0))).mul(0.02));
  const flicker = float(0.91).add(flickerWave.mul(candleActivity));

  // Frosted dendritic ice crystal rim modulated by snowCoverage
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
      .add(edgeRim.mul(0.22).mul(uniforms.snowCoverage)),
    0.0,
    1.0,
  ).mul(paneMask);

  const rawInterior = mix(
    hearthDeep,
    mix(tungstenMid, amberCore, clamp(roomGradient.sub(0.55), 0.0, 1.0)),
    clamp(roomGradient.mul(0.85), 0.0, 1.0),
  )
    .mul(float(1.0).sub(silhouette))
    .mul(float(0.92).add(backWallNoise));

  // Frosted crystal rim diffuses warm interior light softly while keeping icy exterior edge contrast
  const diffusedWarm = mix(rawInterior, tungstenMid.mul(0.82), frostDensity.mul(0.68));
  const interiorEmissive = diffusedWarm
    .mul(paneMask)
    .mul(roomOccupancy)
    .mul(flicker)
    .mul(uniforms.windowWarmth)
    .mul(1.68);

  const frostRimTint = color('#a8ccf5')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(frostDensity)
    .mul(0.28);

  // Cold Alpine moonlight & crisp outer-glass specular glint across leaded panes (pow-free)
  const glassOneMinus = float(1.0).sub(vDotN);
  const glassF2 = glassOneMinus.mul(glassOneMinus);
  const glassFresnel = glassF2.mul(glassF2);
  const halfMoonWin = normalize(uniforms.moonDirection.add(viewW));
  const moonReflDot = max(abs(dot(N, halfMoonWin)).sub(0.87).mul(7.69), 0.0);
  const moonReflSq = moonReflDot.mul(moonReflDot);
  const moonGlassSpec = color('#d2e8ff')
    .rgb.mul(moonReflSq.mul(moonReflSq))
    .mul(0.58);
  const glassMoonSheen = color('#9cc2ee')
    .rgb.mul(uniforms.ambientTint.rgb)
    .mul(glassFresnel)
    .mul(0.46)
    .add(moonGlassSpec)
    .mul(paneMask)
    .mul(float(1.0).sub(frostDensity.mul(0.56)));

  // Darken glass albedo slightly in unlit/dim rooms so cold moonlight reflection reads authentically
  const roomGlassAlbedo = mix(winAlbedo.mul(0.42), winAlbedo, smoothstep(0.12, 0.35, roomOccupancy));
  mat.colorNode = mix(roomGlassAlbedo, color('#dceafa').rgb, frostDensity.mul(0.48));
  mat.roughnessNode = clamp(
    mix(mix(winRough.mul(0.82), float(0.64), frostDensity), float(0.46), mullionMask),
    0.04,
    0.9,
  );
  mat.emissiveNode = interiorEmissive.add(frostRimTint).add(glassMoonSheen);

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
 * 5. Glowing Firebox / Brazier Embers Material — High-contrast incandescent charcoal cracks & wind-fanned coals.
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

  mat.normalNode = normalMap(texture(textures.coal.normal, emberUV).rgb, vec2(1.35, 1.35));
  mat.colorNode = coalAlbedo.mul(0.36);
  mat.roughnessNode = clamp(coalRough.mul(1.12), 0.34, 0.96);

  // Layered trig-free 3D convection drift & breathing air-draft pulse
  const flowPos = positionWorld
    .mul(5.2)
    .add(vec3(uniforms.time.mul(0.48), uniforms.time.mul(-1.05), uniforms.time.mul(0.38)));
  const n1 = fastOrganicDrift(flowPos).mul(0.5).add(0.5);
  const n2 = fastOrganicDrift(
    positionWorld.mul(12.5).sub(vec3(0.0, uniforms.time.mul(1.55), 0.0)),
  )
    .mul(0.5)
    .add(0.5);

  // Wind fans the brazier embers hotter with richer glowing fissure contrast
  const breath = sin(
    uniforms.time.mul(2.85).add(positionWorld.x.mul(3.1)).add(positionWorld.z.mul(2.7)),
  )
    .mul(0.5)
    .add(0.5);
  const draftBoost = float(0.86).add(uniforms.windStrength.mul(0.36));

  // Glow intensely in deep charcoal fissures & animated convection pockets while leaving charred crust dark
  const crackMask = smoothstep(0.24, 0.82, coalRough);
  const crustCool = float(1.0).sub(crackMask).mul(0.22);
  const heatRaw = n1
    .mul(0.56)
    .add(n2.mul(0.44))
    .mul(float(0.6).add(breath.mul(0.5)))
    .add(crackMask.mul(0.44))
    .sub(crustCool);
  const heat = clamp(heatRaw.mul(draftBoost), 0.0, 1.3);

  // Blackbody incandescence ramp: charred ash -> deep cherry crimson -> blazing orange -> hot gold-white core
  const cDark = vec3(0.03, 0.004, 0.0);
  const cCrimson = color('#840e02').rgb;
  const cOrange = color('#ff4408').rgb;
  const cAmber = color('#ffa81c').rgb;
  const cYellow = color('#fff1a6').rgb;

  const band1 = mix(cDark, cCrimson, smoothstep(0.2, 0.46, heat));
  const band2 = mix(band1, cOrange, smoothstep(0.44, 0.72, heat));
  const band3 = mix(band2, cAmber, smoothstep(0.7, 0.94, heat));
  const emberColor = mix(band3, cYellow, smoothstep(0.92, 1.22, heat));

  mat.emissiveNode = emberColor.mul(uniforms.emberGlow).mul(3.65);

  return mat;
}

/**
 * Glossy blown-glass Christmas bauble factory (MeshPhysicalNodeMaterial, ior 1.52, clearcoat 1.0).
 * Crisp silvered mercury-glass Fresnel depth + dual pow-free pinpoint clearcoat specular catchlights
 * (moonlight diamond glint + warm market lantern gleam), scaled cleanly by roughness so satin
 * locomotive enamel finishes retain authentic Victorian lacquer sheen.
 */
function buildBaubleMaterial(
  hexColor: number | string,
  roughness: number,
  uniforms: TSLShaderUniforms,
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial();
  mat.name = `WintermarktBauble_${String(hexColor)}`;
  const clampedRough = clampValue(roughness, 0.02, 0.65);
  const glassGloss = clampValue(1.0 - clampedRough * 2.4, 0.16, 1.0);
  mat.ior = 1.52;
  mat.clearcoat = 1.0;
  mat.clearcoatRoughness = clampedRough < 0.18 ? 0.022 : 0.05;
  mat.metalness = clampedRough < 0.2 ? 0.5 : 0.36;
  mat.roughness = clampedRough;
  mat.envMapIntensity = clampedRough < 0.2 ? 1.65 : 1.3;

  const baseColor = new THREE.Color(hexColor);
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const nDotV = max(dot(normalWorld, viewDir), 0.0);
  const oneMinusNdotV = float(1.0).sub(nDotV);
  const f2 = oneMinusNdotV.mul(oneMinusNdotV);
  const fresnel3 = f2.mul(oneMinusNdotV);
  const fresnel4 = f2.mul(f2);

  // Hand-silvered Lauscha mercury-glass interior depth: rich saturated core -> luminous silvered rim
  const colNode = color(baseColor).rgb;
  const silverRim = colNode.mul(1.44).add(vec3(0.11, 0.09, 0.06));
  mat.colorNode = mix(colNode.mul(0.94), silverRim, fresnel3.mul(0.52));

  // Crisp pow-free pinpoint glass specular catchlights (d^8 via 3 squarings)
  const halfMoon = normalize(uniforms.moonDirection.add(viewDir));
  const moonDot = max(dot(normalWorld, halfMoon).sub(0.89).mul(9.09), 0.0);
  const moon2 = moonDot.mul(moonDot);
  const moon4 = moon2.mul(moon2);
  const moonPinpoint = color('#e2f0ff')
    .rgb.mul(moon4.mul(moon4))
    .mul(0.95 * glassGloss);

  const halfLantern = normalize(vec3(0.25, 0.9, 0.42).add(viewDir));
  const lanternDot = max(dot(normalWorld, halfLantern).sub(0.87).mul(7.69), 0.0);
  const lantern2 = lanternDot.mul(lanternDot);
  const lantern4 = lantern2.mul(lantern2);
  const lanternPinpoint = color('#ffe7b0')
    .rgb.mul(lantern4.mul(lantern4))
    .mul(0.62 * glassGloss)
    .mul(uniforms.fairyIntensity)
    .mul(0.55);

  // Soft reflective catch-light rim from warm market glow & cool twilight
  const warmCatch = color('#ffd996')
    .rgb.mul(fresnel4)
    .mul(0.18)
    .mul(uniforms.fairyIntensity)
    .mul(0.52);
  const moonCatch = uniforms.ambientTint.rgb.mul(fresnel4).mul(0.11);
  mat.emissiveNode = warmCatch.add(moonCatch).add(moonPinpoint).add(lanternPinpoint);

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

  // Architectural & Alpine natural materials with top-facing snow/frost, macro patina breakup & plaza bounce
  const spruceTimber = buildSnowDustedSurfaceMaterial(textures.spruceTimber, textures, uniforms, {
    name: 'WintermarktSpruceTimber',
    uvScale: [1, 1],
    normalScale: 1.1,
    snowWeight: 0.78,
    snowNoiseScale: 1.4,
    roughnessScale: 1.0,
    rimStrength: 0.12,
    plazaWarmCatch: 0.26,
    microContrast: 1.05,
    worldBreakup: 0.12,
    eaveWarmth: 0.1,
    sparkleScale: 0.42,
  });

  const shingleRoof = buildSnowDustedSurfaceMaterial(textures.shingleRoof, textures, uniforms, {
    name: 'WintermarktShingleRoof',
    uvScale: [2, 2],
    normalScale: 1.24,
    snowWeight: 0.82,
    snowNoiseScale: 1.15,
    roughnessScale: 0.98,
    rimStrength: 0.15,
    plazaWarmCatch: 0.16,
    microContrast: 1.08,
    worldBreakup: 0.14,
    sparkleScale: 0.22,
  });

  const fachwerkWall = buildSnowDustedSurfaceMaterial(textures.fachwerkWall, textures, uniforms, {
    name: 'WintermarktFachwerkWall',
    uvScale: [1, 1],
    normalScale: 1.24,
    snowWeight: 0.54,
    snowNoiseScale: 1.6,
    roughnessScale: 1.0,
    rimStrength: 0.11,
    plazaWarmCatch: 0.24,
    microContrast: 1.1,
    worldBreakup: 0.13,
    eaveWarmth: 0.15,
    sparkleScale: 0.4,
  });

  const firBark = buildSnowDustedSurfaceMaterial(textures.firBark, textures, uniforms, {
    name: 'WintermarktFirBark',
    uvScale: [1, 2],
    normalScale: 1.32,
    snowWeight: 0.72,
    snowNoiseScale: 2.1,
    roughnessScale: 1.0,
    rimStrength: 0.14,
    plazaWarmCatch: 0.22,
    microContrast: 1.12,
    sparkleScale: 0.42,
  });

  const firNeedles = buildSnowDustedSurfaceMaterial(textures.firNeedles, textures, uniforms, {
    name: 'WintermarktFirNeedles',
    uvScale: [2, 2],
    normalScale: 1.1,
    snowWeight: 0.34,
    snowNoiseScale: 2.1,
    roughnessScale: 0.94,
    doubleSide: true,
    windSway: true,
    rimStrength: 0.15,
    plazaWarmCatch: 0.3,
    microContrast: 1.12,
    sparkleScale: 0.36,
  });

  const gravelBallast = buildSnowDustedSurfaceMaterial(textures.gravelBallast, textures, uniforms, {
    name: 'WintermarktGravelBallast',
    uvScale: [3, 3],
    normalScale: 1.32,
    snowWeight: 0.58,
    snowNoiseScale: 1.9,
    roughnessScale: 1.0,
    rimStrength: 0.1,
    plazaWarmCatch: 0.24,
    microContrast: 1.1,
    sparkleScale: 0.48,
  });

  // Metals & Locomotive materials (fast MeshStandardNodeMaterial with smooth forged iron, satin brass & tarnish patina)
  const castIron = new THREE.MeshStandardNodeMaterial();
  castIron.name = 'WintermarktCastIron';
  castIron.metalness = 0.86;
  castIron.envMapIntensity = 1.15;
  {
    const ironUV = uv().mul(2.0);
    const ironAlbedo = texture(textures.castIron.albedo, ironUV).rgb;
    const ironRough = texture(textures.castIron.roughness, ironUV).g;
    castIron.normalNode = normalMap(texture(textures.castIron.normal, ironUV).rgb, vec2(0.8, 0.8));
    const forgeDrift = fastOrganicDrift(positionWorld.mul(1.9));
    const frostRime = clamp(
      smoothstep(0.64, 0.94, normalWorld.y.add(forgeDrift.mul(0.14))).mul(uniforms.snowCoverage).mul(0.22),
      0.0,
      0.28,
    );
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const rim1 = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim3 = rim1.mul(rim1).mul(rim1);
    const burnishMask = clamp(float(1.0).sub(ironRough.mul(1.1)), 0.15, 0.85);
    const contrastedIron = clamp(
      ironAlbedo.sub(0.5).mul(1.06).add(0.5).mul(float(1.0).add(forgeDrift.mul(0.08))),
      0.0,
      1.0,
    );
    castIron.colorNode = mix(contrastedIron, color('#d4e0ef').rgb, frostRime);
    castIron.roughnessNode = clamp(
      mix(ironRough.add(forgeDrift.mul(-0.04)), float(0.64), frostRime),
      0.28,
      0.82,
    );
    const moonIronRim = uniforms.ambientTint.rgb
      .mul(color('#94b8e4').rgb)
      .mul(rim3)
      .mul(float(0.08).add(burnishMask.mul(0.06)).add(frostRime.mul(0.14)));
    const warmForgeCatch = color('#ffb86b')
      .rgb.mul(rim3)
      .mul(burnishMask)
      .mul(0.045)
      .mul(uniforms.fairyIntensity)
      .mul(0.5);
    castIron.emissiveNode = moonIronRim.add(warmForgeCatch);
  }

  const brushedBrass = new THREE.MeshStandardNodeMaterial();
  brushedBrass.name = 'WintermarktBrushedBrass';
  brushedBrass.metalness = 0.95;
  brushedBrass.envMapIntensity = 1.4;
  {
    const brassUV = uv().mul(2.0);
    const brassAlbedo = texture(textures.brushedBrass.albedo, brassUV).rgb;
    const brassNormalTS = texture(textures.brushedBrass.normal, brassUV).rgb;
    const brassRough = texture(textures.brushedBrass.roughness, brassUV).g;
    // World-space antique patina breakup so brass trim, domes & bells carry warm aged variation
    const patinaWave = fastOrganicDrift(positionWorld.mul(1.65).add(vec3(1.7, 2.3, -1.1)));
    const worldTarnish = smoothstep(-0.35, 0.72, patinaWave).mul(0.28);
    const frostDust = smoothstep(0.76, 0.96, normalWorld.y).mul(uniforms.snowCoverage).mul(0.11);
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const rim1 = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim3 = rim1.mul(rim1).mul(rim1);

    const agedBrass = mix(
      clamp(brassAlbedo.sub(0.5).mul(1.08).add(0.5), 0.0, 1.0),
      color('#8f642a').rgb,
      worldTarnish,
    );
    brushedBrass.colorNode = mix(agedBrass, color('#e6eef8').rgb, frostDust);
    brushedBrass.normalNode = normalMap(brassNormalTS, vec2(0.45, 0.45));
    brushedBrass.roughnessNode = clamp(
      mix(brassRough.mul(0.95).add(worldTarnish.mul(0.22)), float(0.56), frostDust),
      0.14,
      0.6,
    );

    // Subtle satin-buffed micro-anisotropy highlight & warm Victorian gold grazing glint (pow-free)
    const brushTilt = brassNormalTS.r.sub(0.5).mul(0.15);
    const anisoN = normalize(normalWorld.add(vec3(brushTilt, float(0.0), brushTilt.negate())));
    const halfBrassWarm = normalize(vec3(0.28, 0.85, 0.5).add(viewDir));
    const anisoDot = max(dot(anisoN, halfBrassWarm).sub(0.74).mul(3.85), 0.0);
    const aniso2 = anisoDot.mul(anisoDot);
    const polishedWeight = clamp(float(1.0).sub(brassRough.mul(1.3)), 0.2, 1.0);
    const brushedSheen = color('#ffdf94')
      .rgb.mul(aniso2.mul(aniso2))
      .mul(0.18)
      .mul(polishedWeight)
      .mul(float(1.0).sub(worldTarnish));
    brushedBrass.emissiveNode = color('#ffd98c')
      .rgb.mul(rim3)
      .mul(0.11)
      .add(brushedSheen)
      .add(uniforms.ambientTint.rgb.mul(rim3).mul(0.05));
  }

  const steelRail = new THREE.MeshStandardNodeMaterial();
  steelRail.name = 'WintermarktSteelRail';
  steelRail.metalness = 0.94;
  steelRail.roughness = 0.2;
  steelRail.envMapIntensity = 1.4;
  {
    const railUV = vec2(positionWorld.x.add(positionWorld.z).mul(0.65), uv().y.mul(2.0));
    const railWear = smoothstep(0.62, 0.95, normalWorld.y);
    const darkWeb = color('#3e434d').rgb;
    const polishedHead = color('#c4cedb').rgb;
    const railFrost = smoothstep(0.55, 0.86, normalWorld.y)
      .mul(float(1.0).sub(railWear))
      .mul(uniforms.snowCoverage)
      .mul(0.32);
    steelRail.colorNode = mix(mix(darkWeb, polishedHead, railWear), color('#e0ecfa').rgb, railFrost);
    steelRail.normalNode = normalMap(
      texture(textures.brushedBrass.normal, railUV).rgb,
      vec2(0.5, 0.5),
    );
    steelRail.roughnessNode = clamp(mix(float(0.46), float(0.14), railWear), 0.12, 0.65);

    // Gleaming grazing moonlight + moving locomotive headlamp streak along polished steel rail crowns
    const toCam = cameraPosition.sub(positionWorld);
    const viewDir = toCam.div(max(length(toCam), 0.001));
    const rim1 = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim3 = rim1.mul(rim1).mul(rim1);

    const toLamp = uniforms.headlampPos.sub(positionWorld);
    const lampDist = max(length(toLamp), 0.35);
    const lampDir = toLamp.div(lampDist);
    const spotCone = smoothstep(0.72, 0.95, dot(lampDir.negate(), uniforms.headlampDir));
    const lampAtten = float(1.0).div(
      float(1.0).add(lampDist.mul(0.045)).add(lampDist.mul(lampDist).mul(0.0045)),
    );
    const halfLamp = normalize(lampDir.add(viewDir));
    const lampSpec1 = max(dot(normalWorld, halfLamp).sub(0.8).mul(5.0), 0.0);
    const lampSpec2 = lampSpec1.mul(lampSpec1);
    const railLampGleam = color('#ffdfa0')
      .rgb.mul(lampSpec2.mul(lampSpec2).mul(1.8).add(0.24))
      .mul(spotCone)
      .mul(lampAtten)
      .mul(railWear);

    const railMoonRim = uniforms.ambientTint.rgb
      .mul(color('#b4d2f7').rgb)
      .mul(rim3)
      .mul(float(0.12).add(railWear.mul(0.26)));

    steelRail.emissiveNode = railLampGleam.add(railMoonRim);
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
