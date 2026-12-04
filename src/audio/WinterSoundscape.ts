import * as THREE from 'three/webgpu';
import {
  CAROLER_CHOIR_PHRASES,
  CHRISTMAS_CAROLS,
  type CarolStep,
  type CarolerChoirPhrase,
  type ChristmasCarolTrack,
} from './ChristmasCarols';
import type {
  FootstepEvent,
  TrainFrameEvent,
  TrainState,
  WeatherIntensity,
} from '../types/MarketTypes';

type AudioContextCtor = typeof AudioContext;

interface FirePitRig {
  position: THREE.Vector3;
  panner: PannerNode;
  rumbleSource: AudioBufferSourceNode;
  rumbleFilter: BiquadFilterNode;
  rumbleGain: GainNode;
  phaseOffset: number;
  nextPopCooldown: number;
}

const MASTER_GAIN = 0.88;
const MUSIC_BUS_GAIN = 0.23;
const TREE_BUS_GAIN = 0.16;
const MUSIC_MUTE_RAMP_SEC = 0.06;
const CYLINDER_STEAM_COOLDOWN_SEC = 0.35;
const RAIL_CLICK_GAP_SEC = 0.095;
const CAROLER_PROXIMITY_RADIUS_SQ = 7.5 * 7.5;

// Distant Christmas Eve alpine church bell peal patterns (MIDI notes in G major)
const CHURCH_PEAL_PATTERNS: readonly (readonly number[])[] = [
  [71, 67, 69, 62], // B4 -> G4 -> A4 -> D4 (Westminster winter chime)
  [62, 69, 71, 67], // D4 -> A4 -> B4 -> G4 (Evening resolution)
  [74, 71, 69, 67], // D5 -> B4 -> A4 -> G4 (Alpine vespers)
];

// Santa's warm baritone "Ho! Ho! Ho!" laughing syllables
const SANTA_HO_SYLLABLES: readonly {
  readonly offsetSec: number;
  readonly pitchHz: number;
  readonly durSec: number;
  readonly gain: number;
}[] = [
  { offsetSec: 0.06, pitchHz: 146, durSec: 0.24, gain: 0.34 },
  { offsetSec: 0.38, pitchHz: 132, durSec: 0.25, gain: 0.38 },
  { offsetSec: 0.72, pitchHz: 118, durSec: 0.36, gain: 0.42 },
];

// Spatial & parameter automation throttling thresholds
const SPATIAL_MOVE_EPS_SQ = 0.01 * 0.01; // Skip panner/listener position updates when moved < 0.01m
const LISTENER_ROT_EPS_SQ = 1e-5; // Skip listener orientation updates when rotated < ~0.18 deg
const WIND_MOD_INTERVAL_SEC = 0.06; // ~16.6 Hz (faster than 140-250ms filter tau)
const CROWD_MOD_INTERVAL_SEC = 0.085; // ~11.8 Hz (faster than 240ms vocal formant tau)
const FIRE_FLICKER_INTERVAL_SEC = 0.055; // ~18 Hz (faster than 80ms rumble tau)
const BOILER_UPDATE_INTERVAL_SEC = 0.05; // ~20 Hz while speed changes; 0 Hz when steady
const FIRE_AUDIBLE_RADIUS_SQ = 24 * 24;
const FIRE_FLICKER_RADIUS_SQ = 28 * 28;

// Subtle warm plaza crowd murmur levels per weather intensity (hushes during blizzard)
const CROWD_GAIN_CALM = 0.095;
const CROWD_GAIN_SNOWFALL = 0.08;
const CROWD_GAIN_BLIZZARD = 0.036;

// Hard concurrent one-shot voice density caps to prevent Web Audio graph jitter
const MAX_AMBIENT_FIRE_CRACKLES = 4;
const MAX_TOTAL_FIRE_CRACKLES = 12;
const MAX_CONCURRENT_CHUFF_VOICES = 3;
const MAX_CONCURRENT_RAIL_CLICK_VOICES = 2;
const MAX_CONCURRENT_CYLINDER_STEAM_VOICES = 2;
const MAX_CONCURRENT_FOOTSTEP_VOICES = 3;
const MAX_CONCURRENT_SANTA_VOICES = 2;
const MAX_CONCURRENT_SNOWMAN_VOICES = 3;
const MAX_CONCURRENT_CAROLER_VOICES = 2;
const MAX_CONCURRENT_FIREWORK_LAUNCH_VOICES = 4;
const MAX_CONCURRENT_FIREWORK_BURST_VOICES = 4;
const MAX_CONCURRENT_REINDEER_VOICES = 2;
const MAX_CONCURRENT_SNOWBALL_THROW_VOICES = 3;
const MAX_CONCURRENT_SNOWBALL_IMPACT_VOICES = 4;
const MAX_CONCURRENT_SHUTTER_VOICES = 2;
const MAX_CONCURRENT_SIP_VOICES = 2;

const BELL_MODES: readonly { ratio: number; gain: number; decay: number }[] = [
  { ratio: 0.5, gain: 0.22, decay: 2.85 }, // Hum
  { ratio: 1.0, gain: 0.42, decay: 2.35 }, // Prime
  { ratio: 1.183, gain: 0.28, decay: 1.95 }, // Minor third tierce
  { ratio: 1.506, gain: 0.16, decay: 1.55 }, // Quint
  { ratio: 2.0, gain: 0.3, decay: 1.45 }, // Nominal
  { ratio: 2.514, gain: 0.13, decay: 1.05 }, // Superquint
  { ratio: 2.995, gain: 0.11, decay: 0.85 }, // Octave nominal
  { ratio: 4.07, gain: 0.06, decay: 0.52 }, // Bright bronze shimmer
];

const WHISTLE_CHIME_VOICES: readonly {
  hz: number;
  type: OscillatorType;
  gain: number;
}[] = [
  { hz: 523.25, type: 'triangle', gain: 0.34 },
  { hz: 525.1, type: 'sawtooth', gain: 0.12 },
  { hz: 659.25, type: 'triangle', gain: 0.28 },
  { hz: 783.99, type: 'triangle', gain: 0.24 },
  { hz: 786.2, type: 'sine', gain: 0.1 },
];

const CERAMIC_PARTIALS: readonly number[] = [1190, 2180, 3260];
const CAROUSEL_NOTES: readonly number[] = [79, 83, 86, 90, 91, 95, 98, 91];

// Sparkling brass sleigh-bell metallic chime cluster (2.8 - 6.4 kHz)
const SLEIGH_BELL_FREQS: readonly number[] = [2890, 3470, 4180, 4960, 5740, 6280];
// Bright cheerful reindeer harness jingle cluster
const REINDEER_BELL_FREQS: readonly number[] = [3120, 3860, 4640, 5620];
// Warm stoneware mug cavity resonance partials for cozy Glühwein sip
const SIP_MUG_RESONANCE_FREQS: readonly number[] = [1080, 1960];
// Warm festive brass & celesta major-ninth flourish (Gmaj9, harmonizes with tree waltz)
const SANTA_BRASS_NOTES: readonly number[] = [55, 59, 62, 69]; // G3, B3, D4, A4
const SANTA_CELESTA_NOTES: readonly number[] = [74, 79, 83, 90, 93]; // D5, G5, B5, F#6, A6

// Playful 3-note snowman glockenspiel / celesta winter giggle chime (C6 -> E6 -> G6)
const SNOWMAN_GIGGLE_NOTES: readonly number[] = [84, 88, 91];
const SNOWMAN_GIGGLE_OFFSETS: readonly number[] = [0.045, 0.135, 0.235];

const CAROLER_PART_GAINS: readonly [number, number, number, number] = [
  0.24, 0.21, 0.22, 0.26,
];

const midiToFreq = (midi: number): number => 440 * Math.pow(2, (midi - 69) / 12);

const getAudioContextCtor = (): AudioContextCtor | null => {
  if (typeof window === 'undefined') return null;
  const win = window as Window &
    typeof globalThis & { webkitAudioContext?: AudioContextCtor };
  return win.AudioContext ?? win.webkitAudioContext ?? null;
};

const clamp = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, value));

const randRange = (min: number, max: number): number =>
  min + Math.random() * (max - min);

/**
 * Pure Web Audio API 3D spatial procedural soundscape for Wintermarkt 1898.
 * Generates zero-asset footsteps, HRTF steam train audio, alpine wind,
 * warm festive plaza crowd murmur, crackling fire baskets, central tree
 * music-box waltz, stall foley, Santa sleigh-bell greetings, snowman cheers,
 * and Victorian caroler harmonies.
 */
export class WinterSoundscape {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private ambienceBus: GainNode | null = null;
  private sfxBus: GainNode | null = null;
  private trainBus: GainNode | null = null;
  private reverbSend: GainNode | null = null;
  private reverbConvolver: ConvolverNode | null = null;

  private whiteNoiseBuffer: AudioBuffer | null = null;
  private pinkNoiseBuffer: AudioBuffer | null = null;

  // Persistent wind rig
  private windLeftSource: AudioBufferSourceNode | null = null;
  private windRightSource: AudioBufferSourceNode | null = null;
  private windLeftFilter: BiquadFilterNode | null = null;
  private windRightFilter: BiquadFilterNode | null = null;
  private windLeftPan: StereoPannerNode | null = null;
  private windRightPan: StereoPannerNode | null = null;
  private windHowlFilter: BiquadFilterNode | null = null;
  private windHowlGain: GainNode | null = null;
  private windSubFilter: BiquadFilterNode | null = null;
  private windSubGain: GainNode | null = null;
  private windMasterGain: GainNode | null = null;
  private windClock = 0;
  private windModAccum = WIND_MOD_INTERVAL_SEC;

  // Persistent warm festive plaza crowd murmur rig (3 vocal formant bands)
  private crowdNoiseSource: AudioBufferSourceNode | null = null;
  private crowdFormant1: BiquadFilterNode | null = null;
  private crowdFormant2: BiquadFilterNode | null = null;
  private crowdFormant3: BiquadFilterNode | null = null;
  private crowdFormantGain1: GainNode | null = null;
  private crowdFormantGain2: GainNode | null = null;
  private crowdFormantGain3: GainNode | null = null;
  private crowdWarmFilter: BiquadFilterNode | null = null;
  private crowdMasterGain: GainNode | null = null;
  private crowdPanner: PannerNode | null = null;
  private crowdClock = 0;
  private crowdModAccum = CROWD_MOD_INTERVAL_SEC;

  // Persistent reusable HRTF footstep panner (avoids per-step HRTF convolver alloc/teardown)
  private footstepPanner: PannerNode | null = null;
  private readonly lastFootstepPos = new THREE.Vector3();
  private footstepPannerSynced = false;

  // Dedicated HRTF steam locomotive rig
  private trainPanner: PannerNode | null = null;
  private boilerNoiseSource: AudioBufferSourceNode | null = null;
  private boilerFilter: BiquadFilterNode | null = null;
  private boilerOsc: OscillatorNode | null = null;
  private boilerOscGain: GainNode | null = null;
  private boilerGain: GainNode | null = null;
  private valveHissSource: AudioBufferSourceNode | null = null;
  private valveHissFilter: BiquadFilterNode | null = null;
  private valveHissGain: GainNode | null = null;
  private readonly lastTrainPos = new THREE.Vector3(0, 1.5, -18);
  private readonly lastTrainPannerPos = new THREE.Vector3();
  private hasTrainPos = false;
  private trainPannerSynced = false;
  private lastBoilerState: TrainState | null = null;
  private lastBoilerSpeed = -1;
  private boilerUpdateAccum = BOILER_UPDATE_INTERVAL_SEC;
  private lastChuffTime = -10;
  private lastCylinderSteamTime = -10;
  private lastRailClickTime = -10;
  private lastWhistleTime = -10;
  private lastWhistleKind: 'arrival' | 'departure' | null = null;
  private chuffBeatIndex = 0;

  // Concurrent one-shot voice counters (bounded to prevent Chrome audio-thread jitter)
  private activeFireCrackleVoices = 0;
  private activeAmbientFireCrackles = 0;
  private activeChuffVoices = 0;
  private activeRailClickVoices = 0;
  private activeCylinderSteamVoices = 0;
  private activeFootstepVoices = 0;
  private activeSantaVoices = 0;
  private activeSnowmanVoices = 0;
  private activeCarolerVoices = 0;
  private activeFireworkLaunchVoices = 0;
  private activeFireworkBurstVoices = 0;
  private activeReindeerVoices = 0;
  private activeSnowballThrowVoices = 0;
  private activeSnowballImpactVoices = 0;
  private activeShutterVoices = 0;
  private activeSipVoices = 0;

  // Hybrid stereo + 3D spatial Christmas carol music ensemble
  private treePosition: THREE.Vector3 | null = null;
  private treePanner: PannerNode | null = null;
  private treeBusGain: GainNode | null = null;
  private musicBusGain: GainNode | null = null;
  private musicRevGain: GainNode | null = null;
  private musicTimerId: number | null = null;
  private nextCarolNoteTime = 0;
  private carolTrackIndex = 0;
  private carolStepIndex = 0;
  private carolerPhraseIndex = 0;
  private onCarolChangeCb: ((title: string) => void) | null = null;

  // Periodic Christmas Eve ambient sounds (distant church bells, passing sleigh bells & proximity carolers)
  private nextChurchBellTimer = 18;
  private churchBellPatternIndex = 0;
  private nextSleighBreezeTimer = 11;
  private carolerPosition: THREE.Vector3 | null = null;
  private inCarolerProximity = false;
  private nextCarolerHumTimer = 6.0;

  // Plaza crackling fire baskets
  private pendingFirePitPositions: THREE.Vector3[] = [];
  private fireRigs: FirePitRig[] = [];
  private fireClock = 0;
  private fireFlickerAccum = FIRE_FLICKER_INTERVAL_SEC;

  // State & lifecycle
  private weather: WeatherIntensity = 'snowfall';
  private muted = false;
  private musicMuted = false;
  private disposed = false;
  private unlockPromise: Promise<void> | null = null;
  private stepToggle = false;
  private listenerInitialized = false;

  // Scratch vectors to avoid per-frame allocations
  private readonly camPos = new THREE.Vector3();
  private readonly camForward = new THREE.Vector3();
  private readonly camUp = new THREE.Vector3();
  private readonly lastListenerPos = new THREE.Vector3();
  private readonly lastListenerFwd = new THREE.Vector3();
  private readonly lastListenerUp = new THREE.Vector3();

  public async unlock(): Promise<void> {
    if (this.disposed) return;

    if (this.unlockPromise) {
      await this.unlockPromise;
      return;
    }

    this.unlockPromise = this.performUnlock();
    try {
      await this.unlockPromise;
    } finally {
      this.unlockPromise = null;
    }
  }

  private async performUnlock(): Promise<void> {
    if (this.disposed) return;

    if (!this.ctx) {
      const Ctor = getAudioContextCtor();
      if (!Ctor) return;

      try {
        this.ctx = new Ctor({ latencyHint: 'interactive' });
      } catch {
        return;
      }

      this.initAudioGraph();
    }

    if (this.ctx && this.ctx.state === 'suspended') {
      try {
        await this.ctx.resume();
      } catch {
        // Autoplay restriction may remain until next user gesture; stay safe.
      }
    }

    if (this.ctx && this.ctx.state === 'running') {
      this.applyMasterGain(0.05);
      this.applyMusicMuteGain(MUSIC_MUTE_RAMP_SEC);
      this.applyWeatherImmediate(0.6);
      this.ensureMusicSchedulerRunning();
    }
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    this.applyMasterGain(0.045);
  }

  public toggleMute(): boolean {
    this.setMuted(!this.muted);
    return this.muted;
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setMusicMuted(muted: boolean): void {
    this.musicMuted = muted;
    this.applyMusicMuteGain(MUSIC_MUTE_RAMP_SEC);
  }

  public toggleMusicMuted(): boolean {
    this.setMusicMuted(!this.musicMuted);
    return this.musicMuted;
  }

  public isMusicMuted(): boolean {
    return this.musicMuted;
  }

  public setCarolerPosition(pos: THREE.Vector3): void {
    if (this.carolerPosition) {
      this.carolerPosition.copy(pos);
    } else {
      this.carolerPosition = pos.clone();
    }
  }

  public getCurrentCarolTitle(): string {
    return CHRISTMAS_CAROLS[this.carolTrackIndex]?.title ?? 'O Tannenbaum';
  }

  public setOnCarolChange(cb: ((title: string) => void) | null): void {
    this.onCarolChangeCb = cb;
  }

  public nextCarol(): string {
    this.carolTrackIndex = (this.carolTrackIndex + 1) % CHRISTMAS_CAROLS.length;
    this.carolStepIndex = 0;
    const title = this.getCurrentCarolTitle();

    const ctx = this.getRunningContext();
    if (ctx && this.musicBusGain) {
      this.nextCarolNoteTime = ctx.currentTime + 0.14;
      // Soft celebratory sleigh-bell shimmer signaling the new carol
      this.scheduleMusicSleighBell(ctx, this.musicBusGain, ctx.currentTime + 0.02, 0.42);
    }

    this.onCarolChangeCb?.(title);
    return title;
  }

  public setWeather(weather: WeatherIntensity): void {
    this.weather = weather;
    this.windModAccum = WIND_MOD_INTERVAL_SEC;
    this.applyWeatherImmediate(1.1);
  }

  public configureSceneSources(
    treePos: THREE.Vector3,
    firePitPositions: THREE.Vector3[],
  ): void {
    this.treePosition = treePos.clone();
    this.pendingFirePitPositions = firePitPositions.map((pos) => pos.clone());

    if (this.ctx && !this.disposed) {
      this.rebuildSceneSources();
    }
  }

  public updateListener(camera: THREE.Camera, dt: number): void {
    if (this.disposed || !this.ctx) return;

    const safeDt = Number.isFinite(dt) ? clamp(dt, 0.001, 0.2) : 0.016;

    // Single world-matrix sync + direct basis extraction (zero decompose(), zero allocations)
    camera.updateWorldMatrix(true, false);
    const m = camera.matrixWorld.elements;
    this.camPos.set(m[12], m[13], m[14]);
    this.camForward.set(-m[8], -m[9], -m[10]);
    const fwdLenSq = this.camForward.lengthSq();
    if (fwdLenSq > 1e-10) {
      this.camForward.multiplyScalar(1 / Math.sqrt(fwdLenSq));
    } else {
      this.camForward.set(0, 0, -1);
    }
    this.camUp.set(m[4], m[5], m[6]);
    const upLenSq = this.camUp.lengthSq();
    if (upLenSq > 1e-10) {
      this.camUp.multiplyScalar(1 / Math.sqrt(upLenSq));
    } else {
      this.camUp.set(0, 1, 0);
    }

    const now = this.ctx.currentTime;
    const posDeltaSq = this.listenerInitialized
      ? this.camPos.distanceToSquared(this.lastListenerPos)
      : Infinity;
    const fwdDeltaSq = this.listenerInitialized
      ? this.camForward.distanceToSquared(this.lastListenerFwd)
      : Infinity;
    const upDeltaSq = this.listenerInitialized
      ? this.camUp.distanceToSquared(this.lastListenerUp)
      : Infinity;

    const posChanged = !this.listenerInitialized || posDeltaSq >= SPATIAL_MOVE_EPS_SQ;
    const rotChanged =
      !this.listenerInitialized ||
      fwdDeltaSq >= LISTENER_ROT_EPS_SQ ||
      upDeltaSq >= LISTENER_ROT_EPS_SQ;

    if (posChanged || rotChanged) {
      const jumped = !this.listenerInitialized || posDeltaSq > 9;
      const smoothTau = jumped ? 0 : clamp(safeDt * 0.75, 0.006, 0.025);
      this.applyListenerPose(
        this.ctx.listener,
        this.camPos,
        this.camForward,
        this.camUp,
        now,
        smoothTau,
        posChanged,
        rotChanged,
      );
      if (posChanged) {
        this.lastListenerPos.copy(this.camPos);
      }
      if (rotChanged) {
        this.lastListenerFwd.copy(this.camForward);
        this.lastListenerUp.copy(this.camUp);
      }
      this.listenerInitialized = true;
    }

    if (this.ctx.state !== 'running') return;

    this.updateWindModulation(safeDt, now);
    this.updateCrowdModulation(safeDt, now);
    this.updateFireBaskets(safeDt, now);
    this.updateHolidayAmbience(safeDt, now);
  }

  public playFootstep(event: FootstepEvent): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.footstepPanner ||
      !this.whiteNoiseBuffer ||
      !this.pinkNoiseBuffer ||
      this.activeFootstepVoices >= MAX_CONCURRENT_FOOTSTEP_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const speedScale = clamp(event.speed / 4.2, 0.4, 1.28);
    const randGain = randRange(0.86, 1.14);
    const randPitch = randRange(0.91, 1.1);
    const sideSkew = this.stepToggle ? 1.03 : 0.97;
    this.stepToggle = !this.stepToggle;

    // Reuse persistent HRTF panner and only push coordinates when moved >= 0.01m
    const stepPos = event.position;
    if (
      !this.footstepPannerSynced ||
      this.lastFootstepPos.distanceToSquared(stepPos) >= SPATIAL_MOVE_EPS_SQ
    ) {
      this.setPannerPosition(
        this.footstepPanner,
        stepPos.x,
        stepPos.y,
        stepPos.z,
        now,
        0,
      );
      this.lastFootstepPos.copy(stepPos);
      this.footstepPannerSynced = true;
    }

    const stepOut = ctx.createGain();
    stepOut.gain.value = clamp(0.68 * speedScale * randGain, 0.18, 0.95);
    stepOut.connect(this.footstepPanner);

    this.activeFootstepVoices += 1;
    let remaining = 3;
    let sharedFilter: AudioNode | null = null;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(sharedFilter);
        this.safeDisconnect(stepOut);
        this.activeFootstepVoices = Math.max(0, this.activeFootstepVoices - 1);
      }
    };

    switch (event.surface) {
      case 'snow': {
        // 1. Crisp multi-band ice-crystal sparkle crunch (2.4 - 5.8 kHz, granular burst)
        const sparkleSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
        const sparkleBp = ctx.createBiquadFilter();
        sparkleBp.type = 'bandpass';
        sparkleBp.frequency.setValueAtTime(
          randRange(2750, 5200) * sideSkew,
          now,
        );
        sparkleBp.frequency.exponentialRampToValueAtTime(
          randRange(2400, 3900),
          now + 0.12,
        );
        sparkleBp.Q.value = randRange(1.7, 2.7);

        const sparkleEnv = ctx.createGain();
        sparkleEnv.gain.setValueAtTime(0.0001, now);
        sparkleEnv.gain.linearRampToValueAtTime(0.46, now + 0.011);
        sparkleEnv.gain.exponentialRampToValueAtTime(0.14, now + 0.036);
        sparkleEnv.gain.linearRampToValueAtTime(0.36, now + 0.054);
        sparkleEnv.gain.exponentialRampToValueAtTime(0.08, now + 0.095);
        sparkleEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.145);

        sparkleSrc.connect(sparkleBp);
        sparkleBp.connect(sparkleEnv);
        sparkleEnv.connect(stepOut);
        this.bindSourceCleanup(sparkleSrc, sparkleBp, sparkleEnv, null, onPartEnded);
        sparkleSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.2));
        sparkleSrc.stop(now + 0.16);

        // 2. Dry powdery snow body crunch (1.1 - 2.2 kHz)
        const bodySrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
        const bodyBp = ctx.createBiquadFilter();
        bodyBp.type = 'bandpass';
        bodyBp.frequency.value = randRange(1250, 1950) * randPitch;
        bodyBp.Q.value = 1.3;

        const bodyEnv = ctx.createGain();
        bodyEnv.gain.setValueAtTime(0.0001, now);
        bodyEnv.gain.linearRampToValueAtTime(0.34, now + 0.018);
        bodyEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.13);

        bodySrc.connect(bodyBp);
        bodyBp.connect(bodyEnv);
        bodyEnv.connect(stepOut);
        this.bindSourceCleanup(bodySrc, bodyBp, bodyEnv, null, onPartEnded);
        bodySrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.2));
        bodySrc.stop(now + 0.145);

        // 3. Soft muffled snow compression thump (150 - 240 Hz)
        const thumpOsc = ctx.createOscillator();
        thumpOsc.type = 'triangle';
        const startHz = randRange(205, 240) * randPitch;
        thumpOsc.frequency.setValueAtTime(startHz, now);
        thumpOsc.frequency.exponentialRampToValueAtTime(
          randRange(148, 175),
          now + 0.075,
        );

        const thumpLp = ctx.createBiquadFilter();
        thumpLp.type = 'lowpass';
        thumpLp.frequency.value = 340;

        const thumpEnv = ctx.createGain();
        thumpEnv.gain.setValueAtTime(0.0001, now);
        thumpEnv.gain.linearRampToValueAtTime(0.22, now + 0.012);
        thumpEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);

        thumpOsc.connect(thumpLp);
        thumpLp.connect(thumpEnv);
        thumpEnv.connect(stepOut);
        this.bindSourceCleanup(thumpOsc, thumpLp, thumpEnv, null, onPartEnded);
        thumpOsc.start(now);
        thumpOsc.stop(now + 0.1);
        break;
      }

      case 'cobblestone': {
        // 1. Crisp damp stone tap (tight bandpass 950 - 1700 Hz)
        const tapSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
        const tapBp = ctx.createBiquadFilter();
        tapBp.type = 'bandpass';
        tapBp.frequency.value = randRange(1020, 1660) * sideSkew;
        tapBp.Q.value = randRange(3.2, 4.6);

        const tapEnv = ctx.createGain();
        tapEnv.gain.setValueAtTime(0.0001, now);
        tapEnv.gain.linearRampToValueAtTime(0.56, now + 0.003);
        tapEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.042);

        tapSrc.connect(tapBp);
        tapBp.connect(tapEnv);
        tapEnv.connect(stepOut);
        this.bindSourceCleanup(tapSrc, tapBp, tapEnv, null, onPartEnded);
        tapSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.1));
        tapSrc.stop(now + 0.055);

        // 2. Hard boot heel knock on wet stone
        const heelOsc = ctx.createOscillator();
        heelOsc.type = 'sine';
        heelOsc.frequency.setValueAtTime(randRange(320, 410) * randPitch, now);
        heelOsc.frequency.exponentialRampToValueAtTime(145, now + 0.028);

        const heelEnv = ctx.createGain();
        heelEnv.gain.setValueAtTime(0.0001, now);
        heelEnv.gain.linearRampToValueAtTime(0.24, now + 0.003);
        heelEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.036);

        heelOsc.connect(heelEnv);
        heelEnv.connect(stepOut);
        this.bindSourceCleanup(heelOsc, heelEnv, null, null, onPartEnded);
        heelOsc.start(now);
        heelOsc.stop(now + 0.045);

        // 3. Tiny wet specular micro-splash tail
        const wetSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
        const wetHp = ctx.createBiquadFilter();
        wetHp.type = 'highpass';
        wetHp.frequency.value = randRange(3800, 5200);

        const wetEnv = ctx.createGain();
        wetEnv.gain.setValueAtTime(0.0001, now + 0.006);
        wetEnv.gain.linearRampToValueAtTime(0.11, now + 0.018);
        wetEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.088);

        wetSrc.connect(wetHp);
        wetHp.connect(wetEnv);
        wetEnv.connect(stepOut);
        this.bindSourceCleanup(wetSrc, wetHp, wetEnv, null, onPartEnded);
        wetSrc.start(
          now + 0.005,
          this.randomNoiseOffset(this.whiteNoiseBuffer, 0.15),
        );
        wetSrc.stop(now + 0.1);
        break;
      }

      case 'slush': {
        // 1. Wet icy-snow crackle layer
        const crackleSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
        const crackleBp = ctx.createBiquadFilter();
        crackleBp.type = 'bandpass';
        crackleBp.frequency.value = randRange(2350, 4600) * sideSkew;
        crackleBp.Q.value = 2.1;

        const crackleEnv = ctx.createGain();
        crackleEnv.gain.setValueAtTime(0.0001, now);
        crackleEnv.gain.linearRampToValueAtTime(0.35, now + 0.012);
        crackleEnv.gain.exponentialRampToValueAtTime(0.11, now + 0.048);
        crackleEnv.gain.linearRampToValueAtTime(0.22, now + 0.072);
        crackleEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);

        crackleSrc.connect(crackleBp);
        crackleBp.connect(crackleEnv);
        crackleEnv.connect(stepOut);
        this.bindSourceCleanup(crackleSrc, crackleBp, crackleEnv, null, onPartEnded);
        crackleSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.2));
        crackleSrc.stop(now + 0.155);

        // 2. Resonant wet squelch sweep
        const squelchSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
        const squelchBp = ctx.createBiquadFilter();
        squelchBp.type = 'bandpass';
        squelchBp.Q.value = randRange(4.4, 6.2);
        squelchBp.frequency.setValueAtTime(randRange(580, 760), now);
        squelchBp.frequency.exponentialRampToValueAtTime(
          randRange(1450, 1950),
          now + 0.055,
        );
        squelchBp.frequency.exponentialRampToValueAtTime(
          randRange(760, 980),
          now + 0.13,
        );

        const squelchEnv = ctx.createGain();
        squelchEnv.gain.setValueAtTime(0.0001, now);
        squelchEnv.gain.linearRampToValueAtTime(0.36, now + 0.022);
        squelchEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.15);

        squelchSrc.connect(squelchBp);
        squelchBp.connect(squelchEnv);
        squelchEnv.connect(stepOut);
        this.bindSourceCleanup(squelchSrc, squelchBp, squelchEnv, null, onPartEnded);
        squelchSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.2));
        squelchSrc.stop(now + 0.165);

        // 3. Damp low squish impact
        const lowOsc = ctx.createOscillator();
        lowOsc.type = 'sine';
        lowOsc.frequency.setValueAtTime(175 * randPitch, now);
        lowOsc.frequency.exponentialRampToValueAtTime(110, now + 0.06);

        const lowEnv = ctx.createGain();
        lowEnv.gain.setValueAtTime(0.0001, now);
        lowEnv.gain.linearRampToValueAtTime(0.18, now + 0.01);
        lowEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.075);

        lowOsc.connect(lowEnv);
        lowEnv.connect(stepOut);
        this.bindSourceCleanup(lowOsc, lowEnv, null, null, onPartEnded);
        lowOsc.start(now);
        lowOsc.stop(now + 0.085);
        break;
      }

      case 'wood': {
        // 1. Warm hollow timber plank resonance (~210 Hz fundamental + plank overtone)
        const baseFreq = randRange(196, 224) * sideSkew;

        const bodyOsc1 = ctx.createOscillator();
        bodyOsc1.type = 'triangle';
        bodyOsc1.frequency.setValueAtTime(baseFreq, now);
        bodyOsc1.frequency.exponentialRampToValueAtTime(
          baseFreq * 0.86,
          now + 0.09,
        );

        const bodyOsc2 = ctx.createOscillator();
        bodyOsc2.type = 'sine';
        bodyOsc2.frequency.setValueAtTime(baseFreq * 1.96, now);
        bodyOsc2.frequency.exponentialRampToValueAtTime(
          baseFreq * 1.78,
          now + 0.065,
        );

        const bodyLp = ctx.createBiquadFilter();
        bodyLp.type = 'lowpass';
        bodyLp.frequency.value = 780;
        sharedFilter = bodyLp;

        const bodyEnv1 = ctx.createGain();
        bodyEnv1.gain.setValueAtTime(0.0001, now);
        bodyEnv1.gain.linearRampToValueAtTime(0.36, now + 0.005);
        bodyEnv1.gain.exponentialRampToValueAtTime(0.0001, now + 0.115);

        const bodyEnv2 = ctx.createGain();
        bodyEnv2.gain.setValueAtTime(0.0001, now);
        bodyEnv2.gain.linearRampToValueAtTime(0.14, now + 0.004);
        bodyEnv2.gain.exponentialRampToValueAtTime(0.0001, now + 0.07);

        bodyOsc1.connect(bodyEnv1);
        bodyOsc2.connect(bodyEnv2);
        bodyEnv1.connect(bodyLp);
        bodyEnv2.connect(bodyLp);
        bodyLp.connect(stepOut);

        this.bindSourceCleanup(bodyOsc1, bodyEnv1, null, null, onPartEnded);
        this.bindSourceCleanup(bodyOsc2, bodyEnv2, null, null, onPartEnded);
        bodyOsc1.start(now);
        bodyOsc2.start(now);
        bodyOsc1.stop(now + 0.13);
        bodyOsc2.stop(now + 0.085);

        // 2. Crisp boot sole tap on wooden plank
        const bootSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
        const bootBp = ctx.createBiquadFilter();
        bootBp.type = 'bandpass';
        bootBp.frequency.value = randRange(1450, 2350) * randPitch;
        bootBp.Q.value = 2.6;

        const bootEnv = ctx.createGain();
        bootEnv.gain.setValueAtTime(0.0001, now);
        bootEnv.gain.linearRampToValueAtTime(0.42, now + 0.003);
        bootEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.032);

        bootSrc.connect(bootBp);
        bootBp.connect(bootEnv);
        bootEnv.connect(stepOut);
        this.bindSourceCleanup(bootSrc, bootBp, bootEnv, null, onPartEnded);
        bootSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.1));
        bootSrc.stop(now + 0.045);
        break;
      }
    }
  }

  public updateTrainAudio(event: TrainFrameEvent, dt: number): void {
    this.lastTrainPos.copy(event.locoPosition);
    this.hasTrainPos = true;

    const ctx = this.getRunningContext();
    if (!ctx || !this.trainPanner) return;

    const now = ctx.currentTime;
    const safeDt = Number.isFinite(dt) ? clamp(dt, 0.004, 0.1) : 0.016;

    // Only push HRTF panner coordinates when locomotive moved >= 0.01m (skips station stops & sub-cm frames)
    const lx = event.locoPosition.x;
    const ly = event.locoPosition.y;
    const lz = event.locoPosition.z;
    const dx = lx - this.lastTrainPannerPos.x;
    const dy = ly - this.lastTrainPannerPos.y;
    const dz = lz - this.lastTrainPannerPos.z;
    const movedSq = dx * dx + dy * dy + dz * dz;

    if (!this.trainPannerSynced || movedSq >= SPATIAL_MOVE_EPS_SQ) {
      this.setPannerPosition(
        this.trainPanner,
        lx,
        ly + 1.1,
        lz,
        now,
        this.trainPannerSynced ? clamp(safeDt * 0.8, 0.008, 0.035) : 0,
      );
      this.lastTrainPannerPos.set(lx, ly, lz);
      this.trainPannerSynced = true;
    }

    // Modulate continuous boiler rumble & steam valve simmer (throttled when steady)
    this.updateBoilerAndValve(event.speed, event.state, now, safeDt);

    // 1. Synchronized wheel-phase steam chuffing (density-capped)
    if (event.chuffPulse && now - this.lastChuffTime >= 0.035) {
      this.lastChuffTime = now;
      this.triggerSteamChuff(event.speed, event.state, now);
    }

    // 2. Metallic twin rail-joint clack-clack
    if (event.railClick && now - this.lastRailClickTime >= 0.16) {
      this.lastRailClickTime = now;
      this.triggerRailClick(event.speed, now);
    }

    // 3. Lateral cylinder steam jets (throttled to ~0.35s cooldown)
    if (
      event.cylinderSteam &&
      now - this.lastCylinderSteamTime >= CYLINDER_STEAM_COOLDOWN_SEC
    ) {
      this.lastCylinderSteamTime = now;
      this.triggerCylinderSteamJet(event.speed, now);
    }

    // 4. Dual-chime narrow-gauge steam whistle
    if (event.whistleEvent !== null) {
      const sameRecent =
        event.whistleEvent === this.lastWhistleKind &&
        now - this.lastWhistleTime < 0.5;
      if (!sameRecent) {
        this.lastWhistleKind = event.whistleEvent;
        this.lastWhistleTime = now;
        this.triggerSteamWhistle(event.whistleEvent, now);
      }
    }
  }

  public playBrassBell(position: THREE.Vector3): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.sfxBus || !this.whiteNoiseBuffer) return;

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 3.2, 55, 1.0);
    this.setPannerPosition(panner, position.x, position.y, position.z, now, 0);

    const bellOut = ctx.createGain();
    bellOut.gain.value = 0.44;
    bellOut.connect(panner);
    panner.connect(this.sfxBus);
    if (this.reverbSend) {
      panner.connect(this.reverbSend);
    }

    // Authentic bronze bell inharmonic modal ratios around ~535 Hz prime
    const prime = randRange(524, 548);
    // 8 modal oscs + 2 detuned beat oscs (i===1, i===4) + 1 clapper noise source
    let remaining = BELL_MODES.length + 3;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(bellOut);
        this.safeDisconnect(panner);
      }
    };

    for (let i = 0; i < BELL_MODES.length; i++) {
      const mode = BELL_MODES[i];
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = prime * mode.ratio;

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(mode.gain, now + 0.003);
      env.gain.exponentialRampToValueAtTime(0.0001, now + mode.decay);

      osc.connect(env);
      env.connect(bellOut);
      this.bindSourceCleanup(osc, env, null, null, onPartEnded);
      osc.start(now);
      osc.stop(now + mode.decay + 0.05);

      // Subtle second slightly detuned partial on prime & nominal for bronze shimmer beat
      if (i === 1 || i === 4) {
        const beatOsc = ctx.createOscillator();
        beatOsc.type = 'sine';
        beatOsc.frequency.value = prime * mode.ratio + randRange(1.6, 2.8);

        const beatEnv = ctx.createGain();
        beatEnv.gain.setValueAtTime(0.0001, now);
        beatEnv.gain.linearRampToValueAtTime(mode.gain * 0.48, now + 0.004);
        beatEnv.gain.exponentialRampToValueAtTime(0.0001, now + mode.decay * 0.88);

        beatOsc.connect(beatEnv);
        beatEnv.connect(bellOut);
        this.bindSourceCleanup(beatOsc, beatEnv, null, null, onPartEnded);
        beatOsc.start(now);
        beatOsc.stop(now + mode.decay);
      }
    }

    // Metallic clapper strike transient
    const clapperSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const clapperBp = ctx.createBiquadFilter();
    clapperBp.type = 'bandpass';
    clapperBp.frequency.value = 3400;
    clapperBp.Q.value = 3.6;

    const clapperEnv = ctx.createGain();
    clapperEnv.gain.setValueAtTime(0.0001, now);
    clapperEnv.gain.linearRampToValueAtTime(0.42, now + 0.002);
    clapperEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.024);

    clapperSrc.connect(clapperBp);
    clapperBp.connect(clapperEnv);
    clapperEnv.connect(bellOut);
    this.bindSourceCleanup(clapperSrc, clapperBp, clapperEnv, null, onPartEnded);
    clapperSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.1));
    clapperSrc.stop(now + 0.04);
  }

  public playPourGluhwein(): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.sfxBus || !this.pinkNoiseBuffer || !this.whiteNoiseBuffer) {
      return;
    }

    const now = ctx.currentTime;
    const out = ctx.createGain();
    out.gain.value = 0.56;
    out.connect(this.sfxBus);

    // pourSrc + glugOsc + splashSrc + 3 ceramic partials + thudOsc = 7 sources
    let remaining = 4 + CERAMIC_PARTIALS.length;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
      }
    };

    // 1. Warm resonant liquid pour sweep (rising mug cavity resonance)
    const pourDur = 0.94;
    const pourSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const pourBp = ctx.createBiquadFilter();
    pourBp.type = 'bandpass';
    pourBp.Q.value = 6.2;
    pourBp.frequency.setValueAtTime(350, now);
    pourBp.frequency.exponentialRampToValueAtTime(640, now + 0.48);
    pourBp.frequency.exponentialRampToValueAtTime(1180, now + pourDur);

    // Bubbly glug amplitude modulation
    const glugOsc = ctx.createOscillator();
    glugOsc.type = 'sine';
    glugOsc.frequency.setValueAtTime(14, now);
    glugOsc.frequency.linearRampToValueAtTime(22, now + pourDur);

    const glugDepth = ctx.createGain();
    glugDepth.gain.value = 0.11;

    const pourEnv = ctx.createGain();
    pourEnv.gain.setValueAtTime(0.0001, now);
    pourEnv.gain.linearRampToValueAtTime(0.32, now + 0.08);
    pourEnv.gain.setValueAtTime(0.3, now + pourDur - 0.16);
    pourEnv.gain.exponentialRampToValueAtTime(0.0001, now + pourDur + 0.04);

    glugOsc.connect(glugDepth);
    glugDepth.connect(pourEnv.gain);

    pourSrc.connect(pourBp);
    pourBp.connect(pourEnv);
    pourEnv.connect(out);

    this.bindSourceCleanup(pourSrc, pourBp, pourEnv, null, onPartEnded);
    this.bindSourceCleanup(glugOsc, glugDepth, null, null, onPartEnded);
    pourSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 1.1));
    pourSrc.stop(now + pourDur + 0.08);
    glugOsc.start(now);
    glugOsc.stop(now + pourDur + 0.08);

    // 2. Soft frothy splash high shimmer during pour
    const splashSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const splashBp = ctx.createBiquadFilter();
    splashBp.type = 'bandpass';
    splashBp.frequency.setValueAtTime(2200, now);
    splashBp.frequency.linearRampToValueAtTime(3400, now + pourDur);
    splashBp.Q.value = 1.6;

    const splashEnv = ctx.createGain();
    splashEnv.gain.setValueAtTime(0.0001, now);
    splashEnv.gain.linearRampToValueAtTime(0.08, now + 0.12);
    splashEnv.gain.exponentialRampToValueAtTime(0.0001, now + pourDur);

    splashSrc.connect(splashBp);
    splashBp.connect(splashEnv);
    splashEnv.connect(out);
    this.bindSourceCleanup(splashSrc, splashBp, splashEnv, null, onPartEnded);
    splashSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 1.1));
    splashSrc.stop(now + pourDur + 0.05);

    // 3. Cozy stoneware mug clink at finish
    const clinkAt = now + 0.88;
    for (let idx = 0; idx < CERAMIC_PARTIALS.length; idx++) {
      const freq = CERAMIC_PARTIALS[idx];
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = freq * randRange(0.985, 1.015);

      const env = ctx.createGain();
      const peak = idx === 0 ? 0.24 : idx === 1 ? 0.16 : 0.08;
      const decay = idx === 0 ? 0.16 : idx === 1 ? 0.11 : 0.075;
      env.gain.setValueAtTime(0.0001, clinkAt);
      env.gain.linearRampToValueAtTime(peak, clinkAt + 0.002);
      env.gain.exponentialRampToValueAtTime(0.0001, clinkAt + decay);

      osc.connect(env);
      env.connect(out);
      this.bindSourceCleanup(osc, env, null, null, onPartEnded);
      osc.start(clinkAt);
      osc.stop(clinkAt + decay + 0.02);
    }

    // Soft wooden counter set-down thud
    const thudOsc = ctx.createOscillator();
    thudOsc.type = 'triangle';
    thudOsc.frequency.setValueAtTime(195, clinkAt + 0.02);
    thudOsc.frequency.exponentialRampToValueAtTime(115, clinkAt + 0.065);

    const thudEnv = ctx.createGain();
    thudEnv.gain.setValueAtTime(0.0001, clinkAt + 0.02);
    thudEnv.gain.linearRampToValueAtTime(0.16, clinkAt + 0.026);
    thudEnv.gain.exponentialRampToValueAtTime(0.0001, clinkAt + 0.08);

    thudOsc.connect(thudEnv);
    thudEnv.connect(out);
    this.bindSourceCleanup(thudOsc, thudEnv, null, null, onPartEnded);
    thudOsc.start(clinkAt + 0.02);
    thudOsc.stop(clinkAt + 0.09);
  }

  public playFireStoke(position: THREE.Vector3): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.sfxBus || !this.pinkNoiseBuffer || !this.whiteNoiseBuffer) {
      return;
    }

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 2.5, 28, 1.2);
    this.setPannerPosition(panner, position.x, position.y + 0.6, position.z, now, 0);

    const stokeOut = ctx.createGain();
    stokeOut.gain.value = 0.72;
    stokeOut.connect(panner);
    panner.connect(this.sfxBus);

    let remaining = 1; // whooshSrc + each actually spawned crackle
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(stokeOut);
        this.safeDisconnect(panner);
      }
    };

    // 1. Warm air whoosh / flame flare-up
    const whooshSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const whooshBp = ctx.createBiquadFilter();
    whooshBp.type = 'bandpass';
    whooshBp.Q.value = 1.3;
    whooshBp.frequency.setValueAtTime(160, now);
    whooshBp.frequency.exponentialRampToValueAtTime(640, now + 0.18);
    whooshBp.frequency.exponentialRampToValueAtTime(240, now + 0.72);

    const whooshEnv = ctx.createGain();
    whooshEnv.gain.setValueAtTime(0.0001, now);
    whooshEnv.gain.linearRampToValueAtTime(0.46, now + 0.14);
    whooshEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.76);

    whooshSrc.connect(whooshBp);
    whooshBp.connect(whooshEnv);
    whooshEnv.connect(stokeOut);
    this.bindSourceCleanup(whooshSrc, whooshBp, whooshEnv, null, onPartEnded);
    whooshSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.9));
    whooshSrc.stop(now + 0.8);

    // 2. Bounded flurry of bright ember crackles & wood snaps
    const crackleCount = 8;
    for (let i = 0; i < crackleCount; i++) {
      const offset = 0.05 + Math.pow(Math.random(), 1.25) * 0.78;
      const t = now + offset;
      if (
        this.spawnFireCrackle(
          ctx,
          stokeOut,
          t,
          randRange(0.18, 0.45),
          false,
          onPartEnded,
        )
      ) {
        remaining += 1;
      }
    }
  }

  public playSwitchClick(): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.sfxBus || !this.whiteNoiseBuffer) return;

    const now = ctx.currentTime;
    const out = ctx.createGain();
    out.gain.value = 0.55;
    out.connect(this.sfxBus);

    let remaining = 3;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
      }
    };

    // Micro-impact 1: spring detent release
    const snap1 = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const bp1 = ctx.createBiquadFilter();
    bp1.type = 'bandpass';
    bp1.frequency.value = 1650;
    bp1.Q.value = 4.2;
    const env1 = ctx.createGain();
    env1.gain.setValueAtTime(0.0001, now);
    env1.gain.linearRampToValueAtTime(0.32, now + 0.0015);
    env1.gain.exponentialRampToValueAtTime(0.0001, now + 0.014);
    snap1.connect(bp1);
    bp1.connect(env1);
    env1.connect(out);
    this.bindSourceCleanup(snap1, bp1, env1, null, onPartEnded);
    snap1.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.05));
    snap1.stop(now + 0.02);

    // Micro-impact 2: crisp brass toggle seat (+18ms)
    const t2 = now + 0.018;
    const snap2 = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const bp2 = ctx.createBiquadFilter();
    bp2.type = 'bandpass';
    bp2.frequency.value = 2850;
    bp2.Q.value = 5.0;
    const env2 = ctx.createGain();
    env2.gain.setValueAtTime(0.0001, t2);
    env2.gain.linearRampToValueAtTime(0.54, t2 + 0.0015);
    env2.gain.exponentialRampToValueAtTime(0.0001, t2 + 0.022);
    snap2.connect(bp2);
    bp2.connect(env2);
    env2.connect(out);
    this.bindSourceCleanup(snap2, bp2, env2, null, onPartEnded);
    snap2.start(t2, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.05));
    snap2.stop(t2 + 0.03);

    // Subtle brass housing ping
    const housingOsc = ctx.createOscillator();
    housingOsc.type = 'triangle';
    housingOsc.frequency.setValueAtTime(430, t2);
    housingOsc.frequency.exponentialRampToValueAtTime(290, t2 + 0.03);
    const housingEnv = ctx.createGain();
    housingEnv.gain.setValueAtTime(0.0001, t2);
    housingEnv.gain.linearRampToValueAtTime(0.2, t2 + 0.002);
    housingEnv.gain.exponentialRampToValueAtTime(0.0001, t2 + 0.035);
    housingOsc.connect(housingEnv);
    housingEnv.connect(out);
    this.bindSourceCleanup(housingOsc, housingEnv, null, null, onPartEnded);
    housingOsc.start(t2);
    housingOsc.stop(t2 + 0.042);
  }

  public playToyCarouselChime(position: THREE.Vector3): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.sfxBus) return;

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 2.2, 32, 1.1);
    this.setPannerPosition(panner, position.x, position.y + 0.4, position.z, now, 0);

    const out = ctx.createGain();
    out.gain.value = 0.42;
    out.connect(panner);
    panner.connect(this.sfxBus);
    if (this.reverbSend) {
      panner.connect(this.reverbSend);
    }

    // Sparkling music-box arpeggio flourish (G major 9th festive twinkle)
    const spacing = 0.064;
    let remaining = CAROUSEL_NOTES.length;
    const onNoteEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.safeDisconnect(panner);
      }
    };

    for (let i = 0; i < CAROUSEL_NOTES.length; i++) {
      const t = now + i * spacing;
      const isFinal = i === CAROUSEL_NOTES.length - 1;
      this.scheduleMusicBoxTine(
        ctx,
        out,
        midiToFreq(CAROUSEL_NOTES[i]),
        t,
        isFinal ? 1.15 : 0.65,
        isFinal ? 0.24 : 0.18,
        onNoteEnded,
      );
    }
  }

  public playSantaGreeting(position: THREE.Vector3): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      this.activeSantaVoices >= MAX_CONCURRENT_SANTA_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 2.8, 42, 1.05);
    this.setPannerPosition(
      panner,
      position.x,
      position.y + 1.4,
      position.z,
      now,
      0,
    );

    const out = ctx.createGain();
    out.gain.value = 0.46;
    out.connect(panner);
    panner.connect(this.sfxBus);
    if (this.reverbSend) {
      panner.connect(this.reverbSend);
    }

    this.activeSantaVoices += 1;
    // 2 shakes * (6 sleigh-bell partials + 1 shimmer) + 4 brass + 5 celesta + 3 "Ho-Ho-Ho" vocal bursts
    let remaining =
      SLEIGH_BELL_FREQS.length * 2 +
      2 +
      SANTA_BRASS_NOTES.length +
      SANTA_CELESTA_NOTES.length +
      SANTA_HO_SYLLABLES.length * 2;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.safeDisconnect(panner);
        this.activeSantaVoices = Math.max(0, this.activeSantaVoices - 1);
      }
    };

    // 0. Jovial resonant baritone "Ho! Ho! Ho!" Santa belly laugh (vowel formants + breathy chest)
    for (let s = 0; s < SANTA_HO_SYLLABLES.length; s++) {
      const syl = SANTA_HO_SYLLABLES[s];
      const t0 = now + syl.offsetSec;
      const tEnd = t0 + syl.durSec;

      const voiceOsc = ctx.createOscillator();
      voiceOsc.type = 'triangle';
      voiceOsc.frequency.setValueAtTime(syl.pitchHz * 1.08, t0);
      voiceOsc.frequency.exponentialRampToValueAtTime(syl.pitchHz * 0.92, tEnd);

      const f1 = ctx.createBiquadFilter();
      f1.type = 'lowpass';
      f1.frequency.value = 540; // Warm mellow baritone chest resonance (zero nasal buzz)
      f1.Q.value = 1.6;

      const f2 = ctx.createBiquadFilter();
      f2.type = 'bandpass';
      f2.frequency.value = 840; // Rounded "Oh" vowel body
      f2.Q.value = 2.8;

      const laughSum = ctx.createGain();
      laughSum.gain.setValueAtTime(0.0001, t0);
      laughSum.gain.linearRampToValueAtTime(syl.gain * 0.72, t0 + 0.035);
      laughSum.gain.setValueAtTime(syl.gain * 0.62, t0 + syl.durSec * 0.55);
      laughSum.gain.exponentialRampToValueAtTime(0.0001, tEnd);

      voiceOsc.connect(f1);
      voiceOsc.connect(f2);
      f1.connect(laughSum);
      f2.connect(laughSum);
      laughSum.connect(out);
      this.bindSourceCleanup(voiceOsc, f1, f2, laughSum, onPartEnded);
      voiceOsc.start(t0);
      voiceOsc.stop(tEnd + 0.03);

      // Soft aspirated "H-" onset breath before each "Ho!"
      const breathSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
      const breathBp = ctx.createBiquadFilter();
      breathBp.type = 'bandpass';
      breathBp.frequency.value = 1050;
      breathBp.Q.value = 1.8;

      const breathEnv = ctx.createGain();
      breathEnv.gain.setValueAtTime(0.0001, Math.max(now, t0 - 0.025));
      breathEnv.gain.linearRampToValueAtTime(syl.gain * 0.24, t0 + 0.015);
      breathEnv.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.08);

      breathSrc.connect(breathBp);
      breathBp.connect(breathEnv);
      breathEnv.connect(out);
      this.bindSourceCleanup(breathSrc, breathBp, breathEnv, null, onPartEnded);
      breathSrc.start(
        Math.max(now, t0 - 0.025),
        this.randomNoiseOffset(this.whiteNoiseBuffer, 0.14),
      );
      breathSrc.stop(t0 + 0.1);
    }

    // 1. Two crisp rhythmic brass sleigh-bell jingle shakes (2.8 - 6.4 kHz + shimmer)
    for (let shakeIdx = 0; shakeIdx < 2; shakeIdx++) {
      const shakeAt = now + (shakeIdx === 0 ? 0 : 0.215);
      const shakeGain = shakeIdx === 0 ? 0.92 : 1.08;

      for (let j = 0; j < SLEIGH_BELL_FREQS.length; j++) {
        const hitAt = shakeAt + j * 0.008 + randRange(0, 0.007);
        const decay =
          (shakeIdx === 0 ? 0.13 : 0.22) + (SLEIGH_BELL_FREQS.length - 1 - j) * 0.015;

        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.value = SLEIGH_BELL_FREQS[j] * randRange(0.985, 1.015);

        const env = ctx.createGain();
        const peak = 0.135 * shakeGain * (1 - j * 0.07);
        env.gain.setValueAtTime(0.0001, hitAt);
        env.gain.linearRampToValueAtTime(peak, hitAt + 0.002);
        env.gain.exponentialRampToValueAtTime(0.0001, hitAt + decay);

        osc.connect(env);
        env.connect(out);
        this.bindSourceCleanup(osc, env, null, null, onPartEnded);
        osc.start(hitAt);
        osc.stop(hitAt + decay + 0.025);
      }

      // Bright filtered metallic rattle noise shimmer per shake
      const shimmerDur = shakeIdx === 0 ? 0.14 : 0.22;
      const shimmerSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
      const shimmerHp = ctx.createBiquadFilter();
      shimmerHp.type = 'highpass';
      shimmerHp.frequency.value = 2900;

      const shimmerBp = ctx.createBiquadFilter();
      shimmerBp.type = 'bandpass';
      shimmerBp.frequency.value = randRange(4450, 5100);
      shimmerBp.Q.value = 2.0;

      const shimmerEnv = ctx.createGain();
      shimmerEnv.gain.setValueAtTime(0.0001, shakeAt);
      shimmerEnv.gain.linearRampToValueAtTime(0.22 * shakeGain, shakeAt + 0.012);
      shimmerEnv.gain.exponentialRampToValueAtTime(
        0.085 * shakeGain,
        shakeAt + 0.048,
      );
      shimmerEnv.gain.linearRampToValueAtTime(0.16 * shakeGain, shakeAt + 0.068);
      shimmerEnv.gain.exponentialRampToValueAtTime(0.0001, shakeAt + shimmerDur);

      shimmerSrc.connect(shimmerHp);
      shimmerHp.connect(shimmerBp);
      shimmerBp.connect(shimmerEnv);
      shimmerEnv.connect(out);
      this.bindSourceCleanup(
        shimmerSrc,
        shimmerHp,
        shimmerBp,
        shimmerEnv,
        onPartEnded,
      );
      shimmerSrc.start(
        shakeAt,
        this.randomNoiseOffset(this.whiteNoiseBuffer, 0.35),
      );
      shimmerSrc.stop(shakeAt + shimmerDur + 0.03);
    }

    // 2. Warm joyful festive brass major-ninth swell
    const brassAt = now + 0.11;
    const brassDur = 0.92;
    for (let i = 0; i < SANTA_BRASS_NOTES.length; i++) {
      const freq = midiToFreq(SANTA_BRASS_NOTES[i]);
      const osc = ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.value = freq * randRange(0.998, 1.002);

      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.Q.value = 1.35;
      lp.frequency.setValueAtTime(460, brassAt);
      lp.frequency.linearRampToValueAtTime(1620, brassAt + 0.11);
      lp.frequency.exponentialRampToValueAtTime(720, brassAt + brassDur);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, brassAt);
      env.gain.linearRampToValueAtTime(i === 0 ? 0.14 : 0.115, brassAt + 0.06);
      env.gain.exponentialRampToValueAtTime(0.0001, brassAt + brassDur);

      osc.connect(lp);
      lp.connect(env);
      env.connect(out);
      this.bindSourceCleanup(osc, lp, env, null, onPartEnded);
      osc.start(brassAt);
      osc.stop(brassAt + brassDur + 0.04);
    }

    // 3. Sparkling celesta major-ninth holiday arpeggio flourish
    for (let i = 0; i < SANTA_CELESTA_NOTES.length; i++) {
      const t = now + 0.14 + i * 0.068;
      const isFinal = i === SANTA_CELESTA_NOTES.length - 1;
      this.scheduleMusicBoxTine(
        ctx,
        out,
        midiToFreq(SANTA_CELESTA_NOTES[i]),
        t,
        isFinal ? 1.05 : 0.62,
        isFinal ? 0.24 : 0.17,
        onPartEnded,
      );
    }
  }

  public playSnowmanCheer(position: THREE.Vector3): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      !this.pinkNoiseBuffer ||
      this.activeSnowmanVoices >= MAX_CONCURRENT_SNOWMAN_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 2.2, 34, 1.1);
    this.setPannerPosition(
      panner,
      position.x,
      position.y + 1.15,
      position.z,
      now,
      0,
    );

    const out = ctx.createGain();
    out.gain.value = 0.48;
    out.connect(panner);
    panner.connect(this.sfxBus);
    if (this.reverbSend) {
      panner.connect(this.reverbSend);
    }

    this.activeSnowmanVoices += 1;
    // 2 snow poof noise sources + 3 glockenspiel notes
    let remaining = 2 + SNOWMAN_GIGGLE_NOTES.length;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.safeDisconnect(panner);
        this.activeSnowmanVoices = Math.max(0, this.activeSnowmanVoices - 1);
      }
    };

    // 1a. Crisp soft powdery snow poof (high-pass + sweeping bandpass breathy puff)
    const puffSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const puffHp = ctx.createBiquadFilter();
    puffHp.type = 'highpass';
    puffHp.frequency.value = 1650;

    const puffBp = ctx.createBiquadFilter();
    puffBp.type = 'bandpass';
    puffBp.Q.value = 1.35;
    puffBp.frequency.setValueAtTime(3350, now);
    puffBp.frequency.exponentialRampToValueAtTime(1850, now + 0.18);

    const puffEnv = ctx.createGain();
    puffEnv.gain.setValueAtTime(0.0001, now);
    puffEnv.gain.linearRampToValueAtTime(0.42, now + 0.012);
    puffEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.185);

    puffSrc.connect(puffHp);
    puffHp.connect(puffBp);
    puffBp.connect(puffEnv);
    puffEnv.connect(out);
    this.bindSourceCleanup(puffSrc, puffHp, puffBp, puffEnv, onPartEnded);
    puffSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.28));
    puffSrc.stop(now + 0.21);

    // 1b. Tactile soft powdery snow body fluff
    const fluffSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const fluffBp = ctx.createBiquadFilter();
    fluffBp.type = 'bandpass';
    fluffBp.Q.value = 1.15;
    fluffBp.frequency.setValueAtTime(760, now);
    fluffBp.frequency.exponentialRampToValueAtTime(390, now + 0.14);

    const fluffEnv = ctx.createGain();
    fluffEnv.gain.setValueAtTime(0.0001, now);
    fluffEnv.gain.linearRampToValueAtTime(0.26, now + 0.015);
    fluffEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.15);

    fluffSrc.connect(fluffBp);
    fluffBp.connect(fluffEnv);
    fluffEnv.connect(out);
    this.bindSourceCleanup(fluffSrc, fluffBp, fluffEnv, null, onPartEnded);
    fluffSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.25));
    fluffSrc.stop(now + 0.17);

    // 2. Playful 3-note glockenspiel / celesta winter giggle chime (C6 -> E6 -> G6)
    for (let i = 0; i < SNOWMAN_GIGGLE_NOTES.length; i++) {
      const t = now + SNOWMAN_GIGGLE_OFFSETS[i];
      const isFinal = i === SNOWMAN_GIGGLE_NOTES.length - 1;
      this.scheduleGlockenspielNote(
        ctx,
        out,
        midiToFreq(SNOWMAN_GIGGLE_NOTES[i]),
        t,
        isFinal ? 0.86 : 0.46,
        isFinal ? 0.3 : 0.24,
        onPartEnded,
      );
    }
  }

  public playCarolerHarmony(position: THREE.Vector3, gainScale = 1.0): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      this.activeCarolerVoices >= MAX_CONCURRENT_CAROLER_VOICES
    ) {
      return;
    }

    const phrase =
      CAROLER_CHOIR_PHRASES[
        this.carolerPhraseIndex % CAROLER_CHOIR_PHRASES.length
      ];
    this.carolerPhraseIndex =
      (this.carolerPhraseIndex + 1) % CAROLER_CHOIR_PHRASES.length;

    const now = ctx.currentTime;
    const stopAt = now + phrase.durationSec + 0.12;

    const panner = this.createHrtfPanner(ctx, 3.2, 46, 1.0);
    this.setPannerPosition(
      panner,
      position.x,
      position.y + 1.5,
      position.z,
      now,
      0,
    );

    const out = ctx.createGain();
    out.gain.value = 0.46 * clamp(gainScale, 0.15, 1.25);
    out.connect(panner);
    panner.connect(this.sfxBus);

    // Warm snowy courtyard reverb halo for the Victorian choir
    let revTap: GainNode | null = null;
    if (this.reverbSend) {
      revTap = ctx.createGain();
      revTap.gain.value = 1.45;
      panner.connect(revTap);
      revTap.connect(this.reverbSend);
    }

    // Shared choral formant bank + soft brass lowpass foundation
    const choirBus = ctx.createGain();
    choirBus.gain.value = 1.0;

    const formant1 = ctx.createBiquadFilter();
    formant1.type = 'bandpass';
    formant1.frequency.value = 520;
    formant1.Q.value = 2.6;

    const formant1Gain = ctx.createGain();
    formant1Gain.gain.value = 0.6;

    const formant2 = ctx.createBiquadFilter();
    formant2.type = 'bandpass';
    formant2.frequency.value = 1180;
    formant2.Q.value = 3.2;

    const formant2Gain = ctx.createGain();
    formant2Gain.gain.value = 0.34;

    const brassLp = ctx.createBiquadFilter();
    brassLp.type = 'lowpass';
    brassLp.Q.value = 0.85;
    brassLp.frequency.setValueAtTime(660, now);
    brassLp.frequency.linearRampToValueAtTime(920, now + 1.2);
    brassLp.frequency.linearRampToValueAtTime(1080, now + 2.95);
    brassLp.frequency.exponentialRampToValueAtTime(560, now + 4.35);

    const brassGain = ctx.createGain();
    brassGain.gain.value = 0.44;

    // Expressive musical swell contour across the 4-part SATB Christmas carol phrase
    const choirEnv = ctx.createGain();
    choirEnv.gain.setValueAtTime(0.0001, now);
    choirEnv.gain.linearRampToValueAtTime(0.88, now + 0.28);
    for (let c = 1; c < phrase.chords.length; c++) {
      const tChord = now + phrase.chords[c].startSec;
      choirEnv.gain.linearRampToValueAtTime(0.76, Math.max(now + 0.3, tChord - 0.05));
      choirEnv.gain.linearRampToValueAtTime(0.95, tChord + 0.16);
    }
    choirEnv.gain.setValueAtTime(0.88, now + phrase.durationSec - 0.85);
    choirEnv.gain.exponentialRampToValueAtTime(0.0001, now + phrase.durationSec);

    choirBus.connect(formant1);
    formant1.connect(formant1Gain);
    formant1Gain.connect(choirEnv);

    choirBus.connect(formant2);
    formant2.connect(formant2Gain);
    formant2Gain.connect(choirEnv);

    choirBus.connect(brassLp);
    brassLp.connect(brassGain);
    brassGain.connect(choirEnv);

    choirEnv.connect(out);

    this.activeCarolerVoices += 1;
    // 1 vibrato LFO + 4 SATB parts * 2 choir oscs + 2 soft brass bass/tenor oscs = 11 sources
    let remaining = 1 + CAROLER_PART_GAINS.length * 2 + 2;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(choirBus);
        this.safeDisconnect(formant1);
        this.safeDisconnect(formant1Gain);
        this.safeDisconnect(formant2);
        this.safeDisconnect(formant2Gain);
        this.safeDisconnect(brassLp);
        this.safeDisconnect(brassGain);
        this.safeDisconnect(choirEnv);
        this.safeDisconnect(out);
        this.safeDisconnect(revTap);
        this.safeDisconnect(panner);
        this.activeCarolerVoices = Math.max(0, this.activeCarolerVoices - 1);
      }
    };

    // Gentle organic choral vibrato (±8.5 cents)
    const vibLfo = ctx.createOscillator();
    vibLfo.type = 'sine';
    vibLfo.frequency.value = 5.0;

    const vibDepth = ctx.createGain();
    vibDepth.gain.setValueAtTime(0.0001, now);
    vibDepth.gain.linearRampToValueAtTime(8.5, now + 0.48);
    vibDepth.gain.setValueAtTime(8.5, now + phrase.durationSec - 0.85);
    vibDepth.gain.exponentialRampToValueAtTime(0.0001, now + phrase.durationSec);

    vibLfo.connect(vibDepth);
    this.bindSourceCleanup(vibLfo, vibDepth, null, null, onPartEnded);
    vibLfo.start(now);
    vibLfo.stop(stopAt);

    // 4-part SATB detuned mellow triangle/sine choir + soft lower brass backing
    for (let v = 0; v < CAROLER_PART_GAINS.length; v++) {
      const partGain = CAROLER_PART_GAINS[v];

      // Primary warm triangle voice (detuned slightly flat for natural ensemble width)
      const triOsc = ctx.createOscillator();
      triOsc.type = 'triangle';
      const triRatio = 0.9974 * randRange(0.999, 1.001);
      this.scheduleCarolerPartLine(triOsc.frequency, phrase, v, triRatio, now);
      vibDepth.connect(triOsc.detune);

      const triGain = ctx.createGain();
      triGain.gain.value = partGain * 0.62;
      triOsc.connect(triGain);
      triGain.connect(choirBus);
      this.bindSourceCleanup(triOsc, triGain, null, null, onPartEnded);
      triOsc.start(now);
      triOsc.stop(stopAt);

      // Companion pure sine voice (detuned slightly sharp for velvety chorus shimmer)
      const sinOsc = ctx.createOscillator();
      sinOsc.type = 'sine';
      const sinRatio = 1.0028 * randRange(0.999, 1.001);
      this.scheduleCarolerPartLine(sinOsc.frequency, phrase, v, sinRatio, now);
      vibDepth.connect(sinOsc.detune);

      const sinGain = ctx.createGain();
      sinGain.gain.value = partGain * 0.48;
      sinOsc.connect(sinGain);
      sinGain.connect(choirBus);
      this.bindSourceCleanup(sinOsc, sinGain, null, null, onPartEnded);
      sinOsc.start(now);
      sinOsc.stop(stopAt);

      // Soft muted Victorian brass horn foundation on Bass & Tenor
      if (v < 2) {
        const brassOsc = ctx.createOscillator();
        brassOsc.type = 'sawtooth';
        const brassRatio = v === 0 ? 0.9988 : 1.0014;
        this.scheduleCarolerPartLine(brassOsc.frequency, phrase, v, brassRatio, now);
        vibDepth.connect(brassOsc.detune);

        const brassPartGain = ctx.createGain();
        brassPartGain.gain.value = v === 0 ? 0.13 : 0.11;
        brassOsc.connect(brassPartGain);
        brassPartGain.connect(brassLp);
        this.bindSourceCleanup(brassOsc, brassPartGain, null, null, onPartEnded);
        brassOsc.start(now);
        brassOsc.stop(stopAt);
      }
    }
  }

  public playFireworkLaunch(position: THREE.Vector3): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      !this.pinkNoiseBuffer ||
      this.activeFireworkLaunchVoices >= MAX_CONCURRENT_FIREWORK_LAUNCH_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 6.0, 95, 0.75);
    this.setPannerPosition(panner, position.x, position.y, position.z, now, 0);

    const out = ctx.createGain();
    out.gain.value = 0.44;
    out.connect(panner);
    panner.connect(this.sfxBus);
    if (this.reverbSend) {
      panner.connect(this.reverbSend);
    }

    this.activeFireworkLaunchVoices += 1;
    let remaining = 3;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.safeDisconnect(panner);
        this.activeFireworkLaunchVoices = Math.max(
          0,
          this.activeFireworkLaunchVoices - 1,
        );
      }
    };

    // 1. Soft rising whistling rocket shriek
    const whistleDur = randRange(0.76, 0.94);
    const whistleOsc = ctx.createOscillator();
    whistleOsc.type = 'sine';
    const startHz = randRange(580, 740);
    const peakHz = randRange(1650, 2180);
    whistleOsc.frequency.setValueAtTime(startHz, now);
    whistleOsc.frequency.exponentialRampToValueAtTime(peakHz, now + whistleDur * 0.85);
    whistleOsc.frequency.exponentialRampToValueAtTime(peakHz * 0.92, now + whistleDur);

    const whistleLp = ctx.createBiquadFilter();
    whistleLp.type = 'lowpass';
    whistleLp.frequency.value = 2600;
    whistleLp.Q.value = 0.9;

    const whistleEnv = ctx.createGain();
    whistleEnv.gain.setValueAtTime(0.0001, now);
    whistleEnv.gain.linearRampToValueAtTime(0.14, now + 0.09);
    whistleEnv.gain.setValueAtTime(0.11, now + whistleDur * 0.55);
    whistleEnv.gain.exponentialRampToValueAtTime(0.0001, now + whistleDur);

    whistleOsc.connect(whistleLp);
    whistleLp.connect(whistleEnv);
    whistleEnv.connect(out);
    this.bindSourceCleanup(whistleOsc, whistleLp, whistleEnv, null, onPartEnded);
    whistleOsc.start(now);
    whistleOsc.stop(now + whistleDur + 0.04);

    // 2. Pressurized rocket propellant airy whoosh
    const whooshSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const whooshBp = ctx.createBiquadFilter();
    whooshBp.type = 'bandpass';
    whooshBp.Q.value = 2.6;
    whooshBp.frequency.setValueAtTime(920, now);
    whooshBp.frequency.exponentialRampToValueAtTime(3400, now + whistleDur * 0.6);
    whooshBp.frequency.exponentialRampToValueAtTime(1950, now + whistleDur);

    const whooshEnv = ctx.createGain();
    whooshEnv.gain.setValueAtTime(0.0001, now);
    whooshEnv.gain.linearRampToValueAtTime(0.28, now + 0.06);
    whooshEnv.gain.exponentialRampToValueAtTime(0.0001, now + whistleDur);

    whooshSrc.connect(whooshBp);
    whooshBp.connect(whooshEnv);
    whooshEnv.connect(out);
    this.bindSourceCleanup(whooshSrc, whooshBp, whooshEnv, null, onPartEnded);
    whooshSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 1.05));
    whooshSrc.stop(now + whistleDur + 0.04);

    // 3. Soft mortar-tube lift thump
    const thumpSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const thumpLp = ctx.createBiquadFilter();
    thumpLp.type = 'lowpass';
    thumpLp.frequency.value = 260;

    const thumpEnv = ctx.createGain();
    thumpEnv.gain.setValueAtTime(0.0001, now);
    thumpEnv.gain.linearRampToValueAtTime(0.36, now + 0.012);
    thumpEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);

    thumpSrc.connect(thumpLp);
    thumpLp.connect(thumpEnv);
    thumpEnv.connect(out);
    this.bindSourceCleanup(thumpSrc, thumpLp, thumpEnv, null, onPartEnded);
    thumpSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.25));
    thumpSrc.stop(now + 0.19);
  }

  public playFireworkBurst(position: THREE.Vector3, intensity = 1.0): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      !this.pinkNoiseBuffer ||
      this.activeFireworkBurstVoices >= MAX_CONCURRENT_FIREWORK_BURST_VOICES
    ) {
      return;
    }

    const amp = clamp(Number.isFinite(intensity) ? intensity : 1.0, 0.25, 1.8);
    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 10.0, 120, 0.65);
    this.setPannerPosition(panner, position.x, position.y, position.z, now, 0);

    const out = ctx.createGain();
    out.gain.value = clamp(0.56 * amp, 0.16, 0.92);
    out.connect(panner);
    panner.connect(this.sfxBus);

    // Generous snowy alpine courtyard reverb halo for aerial boom + crackle scatter
    let revTap: GainNode | null = null;
    if (this.reverbSend) {
      revTap = ctx.createGain();
      revTap.gain.value = 1.65;
      panner.connect(revTap);
      revTap.connect(this.reverbSend);
    }

    const sparkleCount = 8;
    this.activeFireworkBurstVoices += 1;
    let remaining = 3 + sparkleCount;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.safeDisconnect(revTap);
        this.safeDisconnect(panner);
        this.activeFireworkBurstVoices = Math.max(
          0,
          this.activeFireworkBurstVoices - 1,
        );
      }
    };

    // 1. Warm distant booming aerial sub-thump
    const boomOsc = ctx.createOscillator();
    boomOsc.type = 'sine';
    boomOsc.frequency.setValueAtTime(randRange(108, 128), now);
    boomOsc.frequency.exponentialRampToValueAtTime(38, now + 0.42);

    const boomEnv = ctx.createGain();
    boomEnv.gain.setValueAtTime(0.0001, now);
    boomEnv.gain.linearRampToValueAtTime(0.64, now + 0.005);
    boomEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.64);

    boomOsc.connect(boomEnv);
    boomEnv.connect(out);
    this.bindSourceCleanup(boomOsc, boomEnv, null, null, onPartEnded);
    boomOsc.start(now);
    boomOsc.stop(now + 0.68);

    // 2. Concussive winter-sky low rumble bloom
    const bloomSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const bloomLp = ctx.createBiquadFilter();
    bloomLp.type = 'lowpass';
    bloomLp.Q.value = 0.85;
    bloomLp.frequency.setValueAtTime(520, now);
    bloomLp.frequency.exponentialRampToValueAtTime(125, now + 0.78);

    const bloomEnv = ctx.createGain();
    bloomEnv.gain.setValueAtTime(0.0001, now);
    bloomEnv.gain.linearRampToValueAtTime(0.58, now + 0.01);
    bloomEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.82);

    bloomSrc.connect(bloomLp);
    bloomLp.connect(bloomEnv);
    bloomEnv.connect(out);
    this.bindSourceCleanup(bloomSrc, bloomLp, bloomEnv, null, onPartEnded);
    bloomSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.95));
    bloomSrc.stop(now + 0.86);

    // 3. Crisp mid-air shell break transient
    const crackSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const crackBp = ctx.createBiquadFilter();
    crackBp.type = 'bandpass';
    crackBp.frequency.value = randRange(1050, 1420);
    crackBp.Q.value = 1.2;

    const crackEnv = ctx.createGain();
    crackEnv.gain.setValueAtTime(0.0001, now);
    crackEnv.gain.linearRampToValueAtTime(0.36, now + 0.003);
    crackEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.095);

    crackSrc.connect(crackBp);
    crackBp.connect(crackEnv);
    crackEnv.connect(out);
    this.bindSourceCleanup(crackSrc, crackBp, crackEnv, null, onPartEnded);
    crackSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.16));
    crackSrc.stop(now + 0.12);

    // 4. Sparkling high-frequency crackle scatter echoing into courtyard reverb
    for (let i = 0; i < sparkleCount; i++) {
      const delay = 0.075 + Math.pow(i / sparkleCount, 1.15) * 0.72 + randRange(0, 0.06);
      const t = now + delay;
      const dur = randRange(0.014, 0.034);
      const decayFactor = 1 - (i / sparkleCount) * 0.55;

      const sparkSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
      const sparkBp = ctx.createBiquadFilter();
      sparkBp.type = 'bandpass';
      sparkBp.frequency.value = randRange(3200, 6800);
      sparkBp.Q.value = randRange(4.4, 7.2);

      const sparkEnv = ctx.createGain();
      sparkEnv.gain.setValueAtTime(0.0001, t);
      sparkEnv.gain.linearRampToValueAtTime(
        randRange(0.18, 0.34) * decayFactor,
        t + 0.002,
      );
      sparkEnv.gain.exponentialRampToValueAtTime(0.0001, t + dur);

      sparkSrc.connect(sparkBp);
      sparkBp.connect(sparkEnv);
      sparkEnv.connect(out);
      this.bindSourceCleanup(sparkSrc, sparkBp, sparkEnv, null, onPartEnded);
      sparkSrc.start(t, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.08));
      sparkSrc.stop(t + dur + 0.015);
    }
  }

  public playReindeerBells(position: THREE.Vector3): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      !this.pinkNoiseBuffer ||
      this.activeReindeerVoices >= MAX_CONCURRENT_REINDEER_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 2.4, 36, 1.1);
    this.setPannerPosition(
      panner,
      position.x,
      position.y + 1.2,
      position.z,
      now,
      0,
    );

    const out = ctx.createGain();
    out.gain.value = 0.44;
    out.connect(panner);
    panner.connect(this.sfxBus);
    if (this.reverbSend) {
      panner.connect(this.reverbSend);
    }

    this.activeReindeerVoices += 1;
    // 2 harness shakes * (4 bells + 1 rattle shimmer) + 1 soft snort noise + 1 flutter LFO
    let remaining = 2 * (REINDEER_BELL_FREQS.length + 1) + 2;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.safeDisconnect(panner);
        this.activeReindeerVoices = Math.max(0, this.activeReindeerVoices - 1);
      }
    };

    // 1. Bright cheerful double harness jingle cluster
    for (let shakeIdx = 0; shakeIdx < 2; shakeIdx++) {
      const shakeAt = now + (shakeIdx === 0 ? 0 : 0.165);
      const shakeGain = shakeIdx === 0 ? 0.94 : 1.06;

      for (let j = 0; j < REINDEER_BELL_FREQS.length; j++) {
        const hitAt = shakeAt + j * 0.009 + randRange(0, 0.006);
        const decay = (shakeIdx === 0 ? 0.14 : 0.22) + (3 - j) * 0.016;

        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.value = REINDEER_BELL_FREQS[j] * randRange(0.985, 1.015);

        const env = ctx.createGain();
        const peak = 0.15 * shakeGain * (1 - j * 0.08);
        env.gain.setValueAtTime(0.0001, hitAt);
        env.gain.linearRampToValueAtTime(peak, hitAt + 0.002);
        env.gain.exponentialRampToValueAtTime(0.0001, hitAt + decay);

        osc.connect(env);
        env.connect(out);
        this.bindSourceCleanup(osc, env, null, null, onPartEnded);
        osc.start(hitAt);
        osc.stop(hitAt + decay + 0.025);
      }

      const shimmerDur = shakeIdx === 0 ? 0.12 : 0.19;
      const shimmerSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
      const shimmerHp = ctx.createBiquadFilter();
      shimmerHp.type = 'highpass';
      shimmerHp.frequency.value = 3100;

      const shimmerBp = ctx.createBiquadFilter();
      shimmerBp.type = 'bandpass';
      shimmerBp.frequency.value = randRange(4500, 5200);
      shimmerBp.Q.value = 2.2;

      const shimmerEnv = ctx.createGain();
      shimmerEnv.gain.setValueAtTime(0.0001, shakeAt);
      shimmerEnv.gain.linearRampToValueAtTime(0.2 * shakeGain, shakeAt + 0.01);
      shimmerEnv.gain.exponentialRampToValueAtTime(0.0001, shakeAt + shimmerDur);

      shimmerSrc.connect(shimmerHp);
      shimmerHp.connect(shimmerBp);
      shimmerBp.connect(shimmerEnv);
      shimmerEnv.connect(out);
      this.bindSourceCleanup(
        shimmerSrc,
        shimmerHp,
        shimmerBp,
        shimmerEnv,
        onPartEnded,
      );
      shimmerSrc.start(
        shakeAt,
        this.randomNoiseOffset(this.whiteNoiseBuffer, 0.25),
      );
      shimmerSrc.stop(shakeAt + shimmerDur + 0.03);
    }

    // 2. Warm gentle reindeer breathy snort with soft nostril flutter
    const snortAt = now + 0.21;
    const snortDur = 0.27;
    const snortSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const snortBp = ctx.createBiquadFilter();
    snortBp.type = 'bandpass';
    snortBp.Q.value = 2.6;
    snortBp.frequency.setValueAtTime(620, snortAt);
    snortBp.frequency.exponentialRampToValueAtTime(340, snortAt + snortDur);

    const flutterLfo = ctx.createOscillator();
    flutterLfo.type = 'sine';
    flutterLfo.frequency.value = 26;
    const flutterDepth = ctx.createGain();
    flutterDepth.gain.value = 95;
    flutterLfo.connect(flutterDepth);
    flutterDepth.connect(snortBp.frequency);
    this.bindSourceCleanup(flutterLfo, flutterDepth, null, null, onPartEnded);
    flutterLfo.start(snortAt);
    flutterLfo.stop(snortAt + snortDur + 0.03);

    const snortEnv = ctx.createGain();
    snortEnv.gain.setValueAtTime(0.0001, snortAt);
    snortEnv.gain.linearRampToValueAtTime(0.28, snortAt + 0.032);
    snortEnv.gain.setValueAtTime(0.22, snortAt + 0.13);
    snortEnv.gain.exponentialRampToValueAtTime(0.0001, snortAt + snortDur);

    snortSrc.connect(snortBp);
    snortBp.connect(snortEnv);
    snortEnv.connect(out);
    this.bindSourceCleanup(snortSrc, snortBp, snortEnv, null, onPartEnded);
    snortSrc.start(snortAt, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.35));
    snortSrc.stop(snortAt + snortDur + 0.03);
  }

  public playSnowballThrow(): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      !this.pinkNoiseBuffer ||
      this.activeSnowballThrowVoices >= MAX_CONCURRENT_SNOWBALL_THROW_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const out = ctx.createGain();
    out.gain.value = 0.48;
    out.connect(this.sfxBus);

    this.activeSnowballThrowVoices += 1;
    let remaining = 2;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.activeSnowballThrowVoices = Math.max(
          0,
          this.activeSnowballThrowVoices - 1,
        );
      }
    };

    // 1. Crisp winter-air flick whoosh
    const airSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const airBp = ctx.createBiquadFilter();
    airBp.type = 'bandpass';
    airBp.Q.value = 1.6;
    airBp.frequency.setValueAtTime(680 * randRange(0.94, 1.06), now);
    airBp.frequency.exponentialRampToValueAtTime(2350, now + 0.055);
    airBp.frequency.exponentialRampToValueAtTime(920, now + 0.17);

    const airEnv = ctx.createGain();
    airEnv.gain.setValueAtTime(0.0001, now);
    airEnv.gain.linearRampToValueAtTime(0.36, now + 0.038);
    airEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.175);

    airSrc.connect(airBp);
    airBp.connect(airEnv);
    airEnv.connect(out);
    this.bindSourceCleanup(airSrc, airBp, airEnv, null, onPartEnded);
    airSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.24));
    airSrc.stop(now + 0.2);

    // 2. Soft wool-sleeve arm swoosh weight
    const bodySrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const bodyBp = ctx.createBiquadFilter();
    bodyBp.type = 'bandpass';
    bodyBp.Q.value = 1.25;
    bodyBp.frequency.setValueAtTime(250, now);
    bodyBp.frequency.exponentialRampToValueAtTime(660, now + 0.065);
    bodyBp.frequency.exponentialRampToValueAtTime(300, now + 0.185);

    const bodyEnv = ctx.createGain();
    bodyEnv.gain.setValueAtTime(0.0001, now);
    bodyEnv.gain.linearRampToValueAtTime(0.3, now + 0.045);
    bodyEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.19);

    bodySrc.connect(bodyBp);
    bodyBp.connect(bodyEnv);
    bodyEnv.connect(out);
    this.bindSourceCleanup(bodySrc, bodyBp, bodyEnv, null, onPartEnded);
    bodySrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.25));
    bodySrc.stop(now + 0.21);
  }

  public playSnowballImpact(
    position: THREE.Vector3,
    kind: 'snow' | 'fire' | 'bell',
  ): void {
    if (kind === 'bell') {
      this.playBrassBell(position);
      return;
    }

    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      !this.pinkNoiseBuffer ||
      this.activeSnowballImpactVoices >= MAX_CONCURRENT_SNOWBALL_IMPACT_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 2.2, 38, 1.1);
    this.setPannerPosition(panner, position.x, position.y, position.z, now, 0);

    const out = ctx.createGain();
    out.gain.value = kind === 'fire' ? 0.56 : 0.52;
    out.connect(panner);
    panner.connect(this.sfxBus);
    if (this.reverbSend) {
      panner.connect(this.reverbSend);
    }

    this.activeSnowballImpactVoices += 1;
    let remaining = 3;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.safeDisconnect(panner);
        this.activeSnowballImpactVoices = Math.max(
          0,
          this.activeSnowballImpactVoices - 1,
        );
      }
    };

    if (kind === 'snow') {
      // 1. Soft damp packed-snow compression thump
      const thumpOsc = ctx.createOscillator();
      thumpOsc.type = 'triangle';
      thumpOsc.frequency.setValueAtTime(randRange(185, 228), now);
      thumpOsc.frequency.exponentialRampToValueAtTime(76, now + 0.088);

      const thumpLp = ctx.createBiquadFilter();
      thumpLp.type = 'lowpass';
      thumpLp.frequency.value = 340;

      const thumpEnv = ctx.createGain();
      thumpEnv.gain.setValueAtTime(0.0001, now);
      thumpEnv.gain.linearRampToValueAtTime(0.4, now + 0.005);
      thumpEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.095);

      thumpOsc.connect(thumpLp);
      thumpLp.connect(thumpEnv);
      thumpEnv.connect(out);
      this.bindSourceCleanup(thumpOsc, thumpLp, thumpEnv, null, onPartEnded);
      thumpOsc.start(now);
      thumpOsc.stop(now + 0.11);

      // 2. Powdery snow splat crunch body
      const bodySrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
      const bodyBp = ctx.createBiquadFilter();
      bodyBp.type = 'bandpass';
      bodyBp.Q.value = 1.3;
      bodyBp.frequency.setValueAtTime(randRange(920, 1320), now);
      bodyBp.frequency.exponentialRampToValueAtTime(460, now + 0.145);

      const bodyEnv = ctx.createGain();
      bodyEnv.gain.setValueAtTime(0.0001, now);
      bodyEnv.gain.linearRampToValueAtTime(0.44, now + 0.008);
      bodyEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.155);

      bodySrc.connect(bodyBp);
      bodyBp.connect(bodyEnv);
      bodyEnv.connect(out);
      this.bindSourceCleanup(bodySrc, bodyBp, bodyEnv, null, onPartEnded);
      bodySrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.22));
      bodySrc.stop(now + 0.175);

      // 3. Crisp ice-crystal powder scatter spray
      const spraySrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
      const sprayHp = ctx.createBiquadFilter();
      sprayHp.type = 'highpass';
      sprayHp.frequency.value = 2150;

      const sprayBp = ctx.createBiquadFilter();
      sprayBp.type = 'bandpass';
      sprayBp.frequency.value = randRange(3100, 4700);
      sprayBp.Q.value = 1.5;

      const sprayEnv = ctx.createGain();
      sprayEnv.gain.setValueAtTime(0.0001, now);
      sprayEnv.gain.linearRampToValueAtTime(0.36, now + 0.007);
      sprayEnv.gain.exponentialRampToValueAtTime(0.11, now + 0.055);
      sprayEnv.gain.linearRampToValueAtTime(0.18, now + 0.082);
      sprayEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.185);

      spraySrc.connect(sprayHp);
      sprayHp.connect(sprayBp);
      sprayBp.connect(sprayEnv);
      sprayEnv.connect(out);
      this.bindSourceCleanup(
        spraySrc,
        sprayHp,
        sprayBp,
        sprayEnv,
        onPartEnded,
      );
      spraySrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.26));
      spraySrc.stop(now + 0.21);
      return;
    }

    // kind === 'fire': dramatic sizzling steam hiss on hot embers
    // 1. Soft snow-on-coals impact puff
    const splashSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const splashLp = ctx.createBiquadFilter();
    splashLp.type = 'lowpass';
    splashLp.frequency.value = 390;

    const splashEnv = ctx.createGain();
    splashEnv.gain.setValueAtTime(0.0001, now);
    splashEnv.gain.linearRampToValueAtTime(0.28, now + 0.01);
    splashEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.11);

    splashSrc.connect(splashLp);
    splashLp.connect(splashEnv);
    splashEnv.connect(out);
    this.bindSourceCleanup(splashSrc, splashLp, splashEnv, null, onPartEnded);
    splashSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.18));
    splashSrc.stop(now + 0.13);

    // 2. Rising sizzling white-hot steam hiss
    const hissDur = 0.82;
    const hissSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const hissHp = ctx.createBiquadFilter();
    hissHp.type = 'highpass';
    hissHp.frequency.value = 1550;

    const hissBp = ctx.createBiquadFilter();
    hissBp.type = 'bandpass';
    hissBp.Q.value = 1.35;
    hissBp.frequency.setValueAtTime(4800, now);
    hissBp.frequency.exponentialRampToValueAtTime(2550, now + hissDur);

    const hissEnv = ctx.createGain();
    hissEnv.gain.setValueAtTime(0.0001, now);
    hissEnv.gain.linearRampToValueAtTime(0.48, now + 0.018);
    hissEnv.gain.setValueAtTime(0.32, now + 0.2);
    hissEnv.gain.exponentialRampToValueAtTime(0.0001, now + hissDur);

    hissSrc.connect(hissHp);
    hissHp.connect(hissBp);
    hissBp.connect(hissEnv);
    hissEnv.connect(out);
    this.bindSourceCleanup(hissSrc, hissHp, hissBp, hissEnv, onPartEnded);
    hissSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.95));
    hissSrc.stop(now + hissDur + 0.04);

    // 3. High-frequency water-on-ember fizz sparkle tail
    const fizzDur = 0.56;
    const fizzSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const fizzBp = ctx.createBiquadFilter();
    fizzBp.type = 'bandpass';
    fizzBp.frequency.value = 6100;
    fizzBp.Q.value = 2.1;

    const fizzEnv = ctx.createGain();
    fizzEnv.gain.setValueAtTime(0.0001, now + 0.01);
    fizzEnv.gain.linearRampToValueAtTime(0.24, now + 0.035);
    fizzEnv.gain.exponentialRampToValueAtTime(0.0001, now + fizzDur);

    fizzSrc.connect(fizzBp);
    fizzBp.connect(fizzEnv);
    fizzEnv.connect(out);
    this.bindSourceCleanup(fizzSrc, fizzBp, fizzEnv, null, onPartEnded);
    fizzSrc.start(now + 0.01, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.65));
    fizzSrc.stop(now + fizzDur + 0.03);

    // Subtle bounded ember pops triggered by rapid cooling
    for (let c = 0; c < 2; c++) {
      if (
        this.spawnFireCrackle(
          ctx,
          out,
          now + 0.04 + c * 0.14 + randRange(0, 0.05),
          randRange(0.18, 0.3),
          false,
          onPartEnded,
        )
      ) {
        remaining += 1;
      }
    }
  }

  public playCameraShutter(): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.whiteNoiseBuffer ||
      this.activeShutterVoices >= MAX_CONCURRENT_SHUTTER_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const out = ctx.createGain();
    out.gain.value = 0.52;
    out.connect(this.sfxBus);

    this.activeShutterVoices += 1;
    let remaining = 4;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.activeShutterVoices = Math.max(0, this.activeShutterVoices - 1);
      }
    };

    // 1. 1898 folding brass leaf-shutter opening snap ("click")
    const snap1 = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const bp1 = ctx.createBiquadFilter();
    bp1.type = 'bandpass';
    bp1.frequency.value = 3150;
    bp1.Q.value = 4.2;

    const env1 = ctx.createGain();
    env1.gain.setValueAtTime(0.0001, now);
    env1.gain.linearRampToValueAtTime(0.54, now + 0.0015);
    env1.gain.exponentialRampToValueAtTime(0.0001, now + 0.017);

    snap1.connect(bp1);
    bp1.connect(env1);
    env1.connect(out);
    this.bindSourceCleanup(snap1, bp1, env1, null, onPartEnded);
    snap1.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.06));
    snap1.stop(now + 0.024);

    // 2. Mahogany bellows & brass plate housing knock
    const bodyOsc = ctx.createOscillator();
    bodyOsc.type = 'triangle';
    bodyOsc.frequency.setValueAtTime(780, now + 0.002);
    bodyOsc.frequency.exponentialRampToValueAtTime(320, now + 0.025);

    const bodyEnv = ctx.createGain();
    bodyEnv.gain.setValueAtTime(0.0001, now + 0.002);
    bodyEnv.gain.linearRampToValueAtTime(0.26, now + 0.004);
    bodyEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.028);

    bodyOsc.connect(bodyEnv);
    bodyEnv.connect(out);
    this.bindSourceCleanup(bodyOsc, bodyEnv, null, null, onPartEnded);
    bodyOsc.start(now + 0.002);
    bodyOsc.stop(now + 0.035);

    // 3. Leaf-shutter closing detent ("clack", +58ms)
    const t2 = now + 0.058;
    const snap2 = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const bp2 = ctx.createBiquadFilter();
    bp2.type = 'bandpass';
    bp2.frequency.value = 2150;
    bp2.Q.value = 3.8;

    const env2 = ctx.createGain();
    env2.gain.setValueAtTime(0.0001, t2);
    env2.gain.linearRampToValueAtTime(0.48, t2 + 0.0015);
    env2.gain.exponentialRampToValueAtTime(0.0001, t2 + 0.023);

    snap2.connect(bp2);
    bp2.connect(env2);
    env2.connect(out);
    this.bindSourceCleanup(snap2, bp2, env2, null, onPartEnded);
    snap2.start(t2, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.06));
    snap2.stop(t2 + 0.032);

    // 4. Delicate brass clockwork escapement spring ping
    const pingOsc = ctx.createOscillator();
    pingOsc.type = 'sine';
    pingOsc.frequency.setValueAtTime(1890, t2 + 0.002);
    pingOsc.frequency.exponentialRampToValueAtTime(1620, t2 + 0.045);

    const pingEnv = ctx.createGain();
    pingEnv.gain.setValueAtTime(0.0001, t2 + 0.002);
    pingEnv.gain.linearRampToValueAtTime(0.14, t2 + 0.004);
    pingEnv.gain.exponentialRampToValueAtTime(0.0001, t2 + 0.048);

    pingOsc.connect(pingEnv);
    pingEnv.connect(out);
    this.bindSourceCleanup(pingOsc, pingEnv, null, null, onPartEnded);
    pingOsc.start(t2 + 0.002);
    pingOsc.stop(t2 + 0.056);
  }

  public playGluhweinSip(): void {
    const ctx = this.getRunningContext();
    if (
      !ctx ||
      !this.sfxBus ||
      !this.pinkNoiseBuffer ||
      !this.whiteNoiseBuffer ||
      this.activeSipVoices >= MAX_CONCURRENT_SIP_VOICES
    ) {
      return;
    }

    const now = ctx.currentTime;
    const out = ctx.createGain();
    out.gain.value = 0.5;
    out.connect(this.sfxBus);

    this.activeSipVoices += 1;
    let remaining = 2 + SIP_MUG_RESONANCE_FREQS.length;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.activeSipVoices = Math.max(0, this.activeSipVoices - 1);
      }
    };

    // 1. Warm cozy soft liquid sip contour
    const sipAt = now + 0.14;
    const sipDur = 0.42;
    const sipSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const sipBp = ctx.createBiquadFilter();
    sipBp.type = 'bandpass';
    sipBp.Q.value = 4.6;
    sipBp.frequency.setValueAtTime(420, sipAt);
    sipBp.frequency.exponentialRampToValueAtTime(940, sipAt + 0.22);
    sipBp.frequency.exponentialRampToValueAtTime(610, sipAt + sipDur);

    const sipEnv = ctx.createGain();
    sipEnv.gain.setValueAtTime(0.0001, sipAt);
    sipEnv.gain.linearRampToValueAtTime(0.24, sipAt + 0.09);
    sipEnv.gain.setValueAtTime(0.2, sipAt + 0.26);
    sipEnv.gain.exponentialRampToValueAtTime(0.0001, sipAt + sipDur);

    sipSrc.connect(sipBp);
    sipBp.connect(sipEnv);
    sipEnv.connect(out);
    this.bindSourceCleanup(sipSrc, sipBp, sipEnv, null, onPartEnded);
    sipSrc.start(sipAt, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.55));
    sipSrc.stop(sipAt + sipDur + 0.04);

    // 2. Subtle warm breathy steam airiness at mug rim
    const airAt = now + 0.1;
    const airDur = 0.36;
    const airSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const airBp = ctx.createBiquadFilter();
    airBp.type = 'bandpass';
    airBp.frequency.value = 1650;
    airBp.Q.value = 2.0;

    const airEnv = ctx.createGain();
    airEnv.gain.setValueAtTime(0.0001, airAt);
    airEnv.gain.linearRampToValueAtTime(0.068, airAt + 0.08);
    airEnv.gain.exponentialRampToValueAtTime(0.0001, airAt + airDur);

    airSrc.connect(airBp);
    airBp.connect(airEnv);
    airEnv.connect(out);
    this.bindSourceCleanup(airSrc, airBp, airEnv, null, onPartEnded);
    airSrc.start(airAt, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.45));
    airSrc.stop(airAt + airDur + 0.03);

    // 3. Subtle cozy stoneware mug ceramic cavity resonance as cup lowers
    const mugAt = now + 0.52;
    for (let i = 0; i < SIP_MUG_RESONANCE_FREQS.length; i++) {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = SIP_MUG_RESONANCE_FREQS[i] * randRange(0.985, 1.015);

      const decay = i === 0 ? 0.13 : 0.085;
      const peak = i === 0 ? 0.095 : 0.055;
      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, mugAt);
      env.gain.linearRampToValueAtTime(peak, mugAt + 0.004);
      env.gain.exponentialRampToValueAtTime(0.0001, mugAt + decay);

      osc.connect(env);
      env.connect(out);
      this.bindSourceCleanup(osc, env, null, null, onPartEnded);
      osc.start(mugAt);
      osc.stop(mugAt + decay + 0.025);
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (this.musicTimerId !== null) {
      window.clearInterval(this.musicTimerId);
      this.musicTimerId = null;
    }

    this.activeFireCrackleVoices = 0;
    this.activeAmbientFireCrackles = 0;
    this.activeChuffVoices = 0;
    this.activeRailClickVoices = 0;
    this.activeCylinderSteamVoices = 0;
    this.activeFootstepVoices = 0;
    this.activeSantaVoices = 0;
    this.activeSnowmanVoices = 0;
    this.activeCarolerVoices = 0;
    this.activeFireworkLaunchVoices = 0;
    this.activeFireworkBurstVoices = 0;
    this.activeReindeerVoices = 0;
    this.activeSnowballThrowVoices = 0;
    this.activeSnowballImpactVoices = 0;
    this.activeShutterVoices = 0;
    this.activeSipVoices = 0;
    this.inCarolerProximity = false;
    this.nextCarolerHumTimer = 6.0;

    this.teardownSceneSources();

    this.safeStopAndDisconnect(this.windLeftSource);
    this.safeStopAndDisconnect(this.windRightSource);
    this.safeStopAndDisconnect(this.crowdNoiseSource);
    this.safeStopAndDisconnect(this.boilerNoiseSource);
    this.safeStopAndDisconnect(this.boilerOsc);
    this.safeStopAndDisconnect(this.valveHissSource);

    this.safeDisconnect(this.windLeftFilter);
    this.safeDisconnect(this.windRightFilter);
    this.safeDisconnect(this.windLeftPan);
    this.safeDisconnect(this.windRightPan);
    this.safeDisconnect(this.windHowlFilter);
    this.safeDisconnect(this.windHowlGain);
    this.safeDisconnect(this.windSubFilter);
    this.safeDisconnect(this.windSubGain);
    this.safeDisconnect(this.windMasterGain);

    this.safeDisconnect(this.crowdFormant1);
    this.safeDisconnect(this.crowdFormant2);
    this.safeDisconnect(this.crowdFormant3);
    this.safeDisconnect(this.crowdFormantGain1);
    this.safeDisconnect(this.crowdFormantGain2);
    this.safeDisconnect(this.crowdFormantGain3);
    this.safeDisconnect(this.crowdWarmFilter);
    this.safeDisconnect(this.crowdMasterGain);
    this.safeDisconnect(this.crowdPanner);

    this.safeDisconnect(this.footstepPanner);

    this.safeDisconnect(this.boilerFilter);
    this.safeDisconnect(this.boilerOscGain);
    this.safeDisconnect(this.boilerGain);
    this.safeDisconnect(this.valveHissFilter);
    this.safeDisconnect(this.valveHissGain);
    this.safeDisconnect(this.trainPanner);

    this.safeDisconnect(this.reverbSend);
    this.safeDisconnect(this.reverbConvolver);
    this.safeDisconnect(this.ambienceBus);
    this.safeDisconnect(this.sfxBus);
    this.safeDisconnect(this.trainBus);
    this.safeDisconnect(this.compressor);
    this.safeDisconnect(this.masterGain);

    const ctx = this.ctx;
    this.ctx = null;
    if (ctx && ctx.state !== 'closed') {
      void ctx.close().catch(() => {
        // Ignore close errors during teardown.
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Private initialization & audio graph setup
  // ---------------------------------------------------------------------------

  private initAudioGraph(): void {
    const ctx = this.ctx;
    if (!ctx) return;

    this.whiteNoiseBuffer = this.buildWhiteNoiseBuffer(ctx, 2.5);
    this.pinkNoiseBuffer = this.buildPinkNoiseBuffer(ctx, 3.0);

    // Master chain: buses -> soft DynamicsCompressor -> masterGain -> destination
    this.compressor = ctx.createDynamicsCompressor();
    this.compressor.threshold.value = -13;
    this.compressor.knee.value = 18;
    this.compressor.ratio.value = 3.2;
    this.compressor.attack.value = 0.008;
    this.compressor.release.value = 0.18;

    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = this.muted ? 0 : MASTER_GAIN;

    this.ambienceBus = ctx.createGain();
    this.ambienceBus.gain.value = 0.92;

    this.sfxBus = ctx.createGain();
    this.sfxBus.gain.value = 0.95;

    this.trainBus = ctx.createGain();
    this.trainBus.gain.value = 0.96;

    this.ambienceBus.connect(this.compressor);
    this.sfxBus.connect(this.compressor);
    this.trainBus.connect(this.compressor);
    this.compressor.connect(this.masterGain);
    this.masterGain.connect(ctx.destination);

    // Subtle open-air snowy alpine courtyard early reflections for bells/whistle/music box
    try {
      this.reverbSend = ctx.createGain();
      this.reverbSend.gain.value = 0.16;
      this.reverbConvolver = ctx.createConvolver();
      this.reverbConvolver.buffer = this.buildCourtyardImpulse(ctx, 0.85);
      this.reverbSend.connect(this.reverbConvolver);
      this.reverbConvolver.connect(this.compressor);
    } catch {
      this.reverbSend = null;
      this.reverbConvolver = null;
    }

    this.footstepPanner = this.createHrtfPanner(ctx, 1.4, 22, 1.1);
    this.footstepPanner.connect(this.sfxBus);
    this.footstepPannerSynced = false;

    this.initWindRig(ctx);
    this.initCrowdRig(ctx);
    this.initTrainRig(ctx);
    this.rebuildSceneSources();
    this.applyWeatherImmediate(0.05);
  }

  private initWindRig(ctx: AudioContext): void {
    if (!this.pinkNoiseBuffer || !this.ambienceBus) return;

    const windMaster = ctx.createGain();
    windMaster.gain.value = 0.05;
    windMaster.connect(this.ambienceBus);
    this.windMasterGain = windMaster;

    // Stereo decorrelated pink-noise wind beds
    const leftSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer, true);
    const rightSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer, true);

    const leftFilter = ctx.createBiquadFilter();
    leftFilter.type = 'bandpass';
    leftFilter.frequency.value = 360;
    leftFilter.Q.value = 1.6;

    const rightFilter = ctx.createBiquadFilter();
    rightFilter.type = 'bandpass';
    rightFilter.frequency.value = 410;
    rightFilter.Q.value = 1.7;

    const leftPan = ctx.createStereoPanner();
    leftPan.pan.value = -0.58;
    const rightPan = ctx.createStereoPanner();
    rightPan.pan.value = 0.58;

    leftSrc.connect(leftFilter);
    leftFilter.connect(leftPan);
    leftPan.connect(windMaster);

    rightSrc.connect(rightFilter);
    rightFilter.connect(rightPan);
    rightPan.connect(windMaster);

    // Resonant alpine howl layer (emerges in snowfall, dramatic in blizzard)
    const howlFilter = ctx.createBiquadFilter();
    howlFilter.type = 'bandpass';
    howlFilter.frequency.value = 620;
    howlFilter.Q.value = 4.6;

    const howlGain = ctx.createGain();
    howlGain.gain.value = 0.04;

    leftSrc.connect(howlFilter);
    howlFilter.connect(howlGain);
    howlGain.connect(windMaster);

    // Deep sub-gust rumble layer for heavy snowfall & blizzard weight
    const subFilter = ctx.createBiquadFilter();
    subFilter.type = 'lowpass';
    subFilter.frequency.value = 125;
    subFilter.Q.value = 0.9;

    const subGain = ctx.createGain();
    subGain.gain.value = 0.08;

    rightSrc.connect(subFilter);
    subFilter.connect(subGain);
    subGain.connect(windMaster);

    const now = ctx.currentTime;
    leftSrc.start(now, 0);
    rightSrc.start(now, this.pinkNoiseBuffer.duration * 0.47);

    this.windLeftSource = leftSrc;
    this.windRightSource = rightSrc;
    this.windLeftFilter = leftFilter;
    this.windRightFilter = rightFilter;
    this.windLeftPan = leftPan;
    this.windRightPan = rightPan;
    this.windHowlFilter = howlFilter;
    this.windHowlGain = howlGain;
    this.windSubFilter = subFilter;
    this.windSubGain = subGain;
  }

  private initCrowdRig(ctx: AudioContext): void {
    if (!this.pinkNoiseBuffer || !this.ambienceBus) return;

    const now = ctx.currentTime;
    const panner = this.createHrtfPanner(ctx, 11, 54, 0.85);
    const cx = this.treePosition ? this.treePosition.x : 0;
    const cy = (this.treePosition ? this.treePosition.y : 0) + 1.65;
    const cz = this.treePosition ? this.treePosition.z : 0;
    this.setPannerPosition(panner, cx, cy, cz, now, 0);
    panner.connect(this.ambienceBus);

    const crowdMaster = ctx.createGain();
    crowdMaster.gain.value = CROWD_GAIN_SNOWFALL;
    crowdMaster.connect(panner);

    // Gentle high-cut keeps formant murmur warm and vocal without noise hiss
    const warmFilter = ctx.createBiquadFilter();
    warmFilter.type = 'lowpass';
    warmFilter.frequency.value = 1750;
    warmFilter.Q.value = 0.7;
    warmFilter.connect(crowdMaster);

    const noiseSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer, true);

    // 3 gently modulating vocal formant bandpass filters (~320 Hz, ~680 Hz, ~1150 Hz)
    const f1 = ctx.createBiquadFilter();
    f1.type = 'bandpass';
    f1.frequency.value = 320;
    f1.Q.value = 3.2;
    const g1 = ctx.createGain();
    g1.gain.value = 0.48;
    noiseSrc.connect(f1);
    f1.connect(g1);
    g1.connect(warmFilter);

    const f2 = ctx.createBiquadFilter();
    f2.type = 'bandpass';
    f2.frequency.value = 680;
    f2.Q.value = 3.8;
    const g2 = ctx.createGain();
    g2.gain.value = 0.36;
    noiseSrc.connect(f2);
    f2.connect(g2);
    g2.connect(warmFilter);

    const f3 = ctx.createBiquadFilter();
    f3.type = 'bandpass';
    f3.frequency.value = 1150;
    f3.Q.value = 4.4;
    const g3 = ctx.createGain();
    g3.gain.value = 0.18;
    noiseSrc.connect(f3);
    f3.connect(g3);
    g3.connect(warmFilter);

    // Offset start well away from wind/boiler offsets so murmur stays decorrelated
    noiseSrc.start(now, this.pinkNoiseBuffer.duration * 0.73);

    this.crowdNoiseSource = noiseSrc;
    this.crowdFormant1 = f1;
    this.crowdFormant2 = f2;
    this.crowdFormant3 = f3;
    this.crowdFormantGain1 = g1;
    this.crowdFormantGain2 = g2;
    this.crowdFormantGain3 = g3;
    this.crowdWarmFilter = warmFilter;
    this.crowdMasterGain = crowdMaster;
    this.crowdPanner = panner;
  }

  private initTrainRig(ctx: AudioContext): void {
    if (!this.pinkNoiseBuffer || !this.whiteNoiseBuffer || !this.trainBus) {
      return;
    }

    const panner = this.createHrtfPanner(ctx, 4, 65, 1.0);
    panner.connect(this.trainBus);
    this.trainPanner = panner;

    const now = ctx.currentTime;
    if (this.hasTrainPos) {
      this.setPannerPosition(
        panner,
        this.lastTrainPos.x,
        this.lastTrainPos.y + 1.1,
        this.lastTrainPos.z,
        now,
        0,
      );
      this.lastTrainPannerPos.copy(this.lastTrainPos);
      this.trainPannerSynced = true;
    }

    // Continuous boiler firebox rumble (lowpass 55 - 120 Hz)
    const boilerNoise = this.createNoiseSource(ctx, this.pinkNoiseBuffer, true);
    const boilerFilter = ctx.createBiquadFilter();
    boilerFilter.type = 'lowpass';
    boilerFilter.frequency.value = 82;
    boilerFilter.Q.value = 1.25;

    const boilerOsc = ctx.createOscillator();
    boilerOsc.type = 'triangle';
    boilerOsc.frequency.value = 58;

    const boilerOscGain = ctx.createGain();
    boilerOscGain.gain.value = 0.18;

    const boilerGain = ctx.createGain();
    boilerGain.gain.value = 0.14;

    boilerNoise.connect(boilerFilter);
    boilerFilter.connect(boilerGain);
    boilerOsc.connect(boilerOscGain);
    boilerOscGain.connect(boilerFilter);
    boilerGain.connect(panner);

    boilerNoise.start(now, 0.25);
    boilerOsc.start(now);

    this.boilerNoiseSource = boilerNoise;
    this.boilerFilter = boilerFilter;
    this.boilerOsc = boilerOsc;
    this.boilerOscGain = boilerOscGain;
    this.boilerGain = boilerGain;

    // Continuous pressurized steam valve simmer hiss
    const valveSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer, true);
    const valveFilter = ctx.createBiquadFilter();
    valveFilter.type = 'bandpass';
    valveFilter.frequency.value = 4100;
    valveFilter.Q.value = 1.35;

    const valveGain = ctx.createGain();
    valveGain.gain.value = 0.045;

    valveSrc.connect(valveFilter);
    valveFilter.connect(valveGain);
    valveGain.connect(panner);
    valveSrc.start(now, 0.4);

    this.valveHissSource = valveSrc;
    this.valveHissFilter = valveFilter;
    this.valveHissGain = valveGain;
  }

  private rebuildSceneSources(): void {
    const ctx = this.ctx;
    if (!ctx || !this.ambienceBus || !this.pinkNoiseBuffer) return;

    this.teardownSceneSources();
    const now = ctx.currentTime;

    // 1. Hybrid Stereo + 3D Spatial Christmas Carol Music Ensemble
    const musicBus = ctx.createGain();
    musicBus.gain.value = this.musicMuted ? 0 : MUSIC_BUS_GAIN;
    musicBus.connect(this.ambienceBus);
    if (this.reverbSend) {
      const musicRev = ctx.createGain();
      musicRev.gain.value = 1.35;
      musicBus.connect(musicRev);
      musicRev.connect(this.reverbSend);
      this.musicRevGain = musicRev;
    }
    this.musicBusGain = musicBus;

    if (this.treePosition) {
      const treePanner = this.createHrtfPanner(ctx, 5.5, 48, 1.05);
      this.setPannerPosition(
        treePanner,
        this.treePosition.x,
        this.treePosition.y + 2.6,
        this.treePosition.z,
        now,
        0,
      );

      const treeGain = ctx.createGain();
      treeGain.gain.value = this.musicMuted ? 0 : TREE_BUS_GAIN;
      treeGain.connect(treePanner);
      treePanner.connect(this.ambienceBus);
      if (this.reverbSend) {
        treePanner.connect(this.reverbSend);
      }

      this.treePanner = treePanner;
      this.treeBusGain = treeGain;

      // Anchor plaza crowd murmur gently over the central market promenade
      if (this.crowdPanner) {
        this.setPannerPosition(
          this.crowdPanner,
          this.treePosition.x,
          this.treePosition.y + 1.65,
          this.treePosition.z,
          now,
          0,
        );
      }
    }

    this.nextCarolNoteTime = now + 0.35;
    this.ensureMusicSchedulerRunning();

    // 2. Crackling Plaza Fire Baskets
    const maxFires = Math.min(this.pendingFirePitPositions.length, 10);
    for (let i = 0; i < maxFires; i++) {
      const pos = this.pendingFirePitPositions[i];
      const panner = this.createHrtfPanner(ctx, 2.4, 24, 1.35);
      this.setPannerPosition(panner, pos.x, pos.y + 0.85, pos.z, now, 0);

      const rumbleSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer, true);
      const rumbleFilter = ctx.createBiquadFilter();
      rumbleFilter.type = 'lowpass';
      rumbleFilter.frequency.value = randRange(175, 245);
      rumbleFilter.Q.value = 0.9;

      const rumbleGain = ctx.createGain();
      rumbleGain.gain.value = 0.18;

      rumbleSrc.connect(rumbleFilter);
      rumbleFilter.connect(rumbleGain);
      rumbleGain.connect(panner);
      panner.connect(this.ambienceBus);

      // Stagger buffer start offsets so neighboring baskets never comb-filter
      const offset =
        ((i + 0.37) / Math.max(1, maxFires)) * this.pinkNoiseBuffer.duration;
      rumbleSrc.start(now, offset % this.pinkNoiseBuffer.duration);

      this.fireRigs.push({
        position: pos.clone(),
        panner,
        rumbleSource: rumbleSrc,
        rumbleFilter,
        rumbleGain,
        phaseOffset: i * 1.93 + Math.random() * Math.PI,
        nextPopCooldown: randRange(0.15, 0.55),
      });
    }
  }

  private teardownSceneSources(): void {
    if (this.musicTimerId !== null) {
      window.clearInterval(this.musicTimerId);
      this.musicTimerId = null;
    }

    this.safeDisconnect(this.musicRevGain);
    this.safeDisconnect(this.musicBusGain);
    this.safeDisconnect(this.treeBusGain);
    this.safeDisconnect(this.treePanner);
    this.musicRevGain = null;
    this.musicBusGain = null;
    this.treeBusGain = null;
    this.treePanner = null;

    for (const rig of this.fireRigs) {
      this.safeStopAndDisconnect(rig.rumbleSource);
      this.safeDisconnect(rig.rumbleFilter);
      this.safeDisconnect(rig.rumbleGain);
      this.safeDisconnect(rig.panner);
    }
    this.fireRigs.length = 0;
  }

  // ---------------------------------------------------------------------------
  // Steam train synthesis helpers
  // ---------------------------------------------------------------------------

  private updateBoilerAndValve(
    speed: number,
    state: TrainState,
    now: number,
    dt: number,
  ): void {
    if (
      !this.boilerGain ||
      !this.boilerFilter ||
      !this.boilerOsc ||
      !this.valveHissGain ||
      !this.valveHissFilter
    ) {
      return;
    }

    this.boilerUpdateAccum += dt;
    const stateChanged = state !== this.lastBoilerState;
    const speedChanged = Math.abs(speed - this.lastBoilerSpeed) >= 0.06;
    if (!stateChanged && (!speedChanged || this.boilerUpdateAccum < BOILER_UPDATE_INTERVAL_SEC)) {
      return;
    }
    this.lastBoilerState = state;
    this.lastBoilerSpeed = speed;
    this.boilerUpdateAccum = 0;

    const speedNorm = clamp(Math.abs(speed) / 6.5, 0, 1);

    let targetBoilerGain = 0.16;
    let targetBoilerCutoff = 76;
    let targetBoilerOscHz = 56;
    let targetValveGain = 0.042;
    let targetValveFreq = 4100;

    switch (state) {
      case 'stopped':
        targetBoilerGain = 0.15;
        targetBoilerCutoff = 72;
        targetBoilerOscHz = 55;
        targetValveGain = 0.05;
        targetValveFreq = 4350;
        break;
      case 'accelerating':
        targetBoilerGain = 0.24 + speedNorm * 0.09;
        targetBoilerCutoff = 92 + speedNorm * 28;
        targetBoilerOscHz = 60 + speedNorm * 14;
        targetValveGain = 0.068 + speedNorm * 0.025;
        targetValveFreq = 3700 + speedNorm * 600;
        break;
      case 'cruising':
        targetBoilerGain = 0.2 + speedNorm * 0.06;
        targetBoilerCutoff = 88 + speedNorm * 22;
        targetBoilerOscHz = 62 + speedNorm * 10;
        targetValveGain = 0.052 + speedNorm * 0.018;
        targetValveFreq = 4000;
        break;
      case 'decelerating':
        targetBoilerGain = 0.17 + speedNorm * 0.04;
        targetBoilerCutoff = 76 + speedNorm * 18;
        targetBoilerOscHz = 57 + speedNorm * 8;
        targetValveGain = 0.075;
        targetValveFreq = 4650;
        break;
    }

    this.boilerGain.gain.setTargetAtTime(targetBoilerGain, now, 0.12);
    this.boilerFilter.frequency.setTargetAtTime(targetBoilerCutoff, now, 0.12);
    this.boilerOsc.frequency.setTargetAtTime(targetBoilerOscHz, now, 0.15);
    this.valveHissGain.gain.setTargetAtTime(targetValveGain, now, 0.14);
    this.valveHissFilter.frequency.setTargetAtTime(targetValveFreq, now, 0.16);
  }

  private triggerSteamChuff(
    speed: number,
    state: TrainState,
    now: number,
  ): void {
    const ctx = this.ctx;
    if (
      !ctx ||
      !this.trainPanner ||
      !this.pinkNoiseBuffer ||
      !this.whiteNoiseBuffer ||
      this.activeChuffVoices >= MAX_CONCURRENT_CHUFF_VOICES
    ) {
      return;
    }

    const speedNorm = clamp(Math.abs(speed) / 6.5, 0, 1);
    const beatAccent = this.chuffBeatIndex % 4 === 0 ? 1.15 : 0.94;
    this.chuffBeatIndex = (this.chuffBeatIndex + 1) % 4;

    const loadBoost = state === 'accelerating' ? 1.24 : state === 'decelerating' ? 0.72 : 1.0;
    const chuffDur = clamp(0.24 - speedNorm * 0.115, 0.105, 0.25);

    const chuffOut = ctx.createGain();
    chuffOut.gain.value = clamp(0.46 * beatAccent * loadBoost, 0.2, 0.72);
    chuffOut.connect(this.trainPanner);

    this.activeChuffVoices += 1;
    let remaining = 3;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(chuffOut);
        this.activeChuffVoices = Math.max(0, this.activeChuffVoices - 1);
      }
    };

    // 1. Sculpted pink+white steam exhaust bandpass puff (320 - 950 Hz)
    const puffSrc = this.createNoiseSource(ctx, this.pinkNoiseBuffer);
    const puffBp = ctx.createBiquadFilter();
    puffBp.type = 'bandpass';
    puffBp.Q.value = 1.4 + speedNorm * 0.7;
    const highFreq = clamp(620 + speedNorm * 310, 580, 950) * randRange(0.95, 1.06);
    const lowFreq = clamp(320 + speedNorm * 140, 320, 480);
    puffBp.frequency.setValueAtTime(highFreq, now);
    puffBp.frequency.exponentialRampToValueAtTime(lowFreq, now + chuffDur);

    const puffEnv = ctx.createGain();
    puffEnv.gain.setValueAtTime(0.0001, now);
    puffEnv.gain.linearRampToValueAtTime(0.85, now + 0.012);
    puffEnv.gain.exponentialRampToValueAtTime(0.0001, now + chuffDur);

    puffSrc.connect(puffBp);
    puffBp.connect(puffEnv);
    puffEnv.connect(chuffOut);
    this.bindSourceCleanup(puffSrc, puffBp, puffEnv, null, onPartEnded);
    puffSrc.start(now, this.randomNoiseOffset(this.pinkNoiseBuffer, 0.35));
    puffSrc.stop(now + chuffDur + 0.03);

    // 2. Crisp white-noise valve chiff edge
    const edgeSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const edgeBp = ctx.createBiquadFilter();
    edgeBp.type = 'bandpass';
    edgeBp.frequency.value = randRange(1350, 2100);
    edgeBp.Q.value = 1.8;

    const edgeEnv = ctx.createGain();
    edgeEnv.gain.setValueAtTime(0.0001, now);
    edgeEnv.gain.linearRampToValueAtTime(0.22 + speedNorm * 0.14, now + 0.008);
    edgeEnv.gain.exponentialRampToValueAtTime(0.0001, now + chuffDur * 0.58);

    edgeSrc.connect(edgeBp);
    edgeBp.connect(edgeEnv);
    edgeEnv.connect(chuffOut);
    this.bindSourceCleanup(edgeSrc, edgeBp, edgeEnv, null, onPartEnded);
    edgeSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.25));
    edgeSrc.stop(now + chuffDur * 0.65);

    // 3. Low chest punch (~110 Hz)
    const chestOsc = ctx.createOscillator();
    chestOsc.type = 'sine';
    chestOsc.frequency.setValueAtTime(122 * randRange(0.96, 1.04), now);
    chestOsc.frequency.exponentialRampToValueAtTime(84, now + chuffDur * 0.65);

    const chestEnv = ctx.createGain();
    chestEnv.gain.setValueAtTime(0.0001, now);
    chestEnv.gain.linearRampToValueAtTime(0.42 * loadBoost, now + 0.009);
    chestEnv.gain.exponentialRampToValueAtTime(0.0001, now + chuffDur * 0.72);

    chestOsc.connect(chestEnv);
    chestEnv.connect(chuffOut);
    this.bindSourceCleanup(chestOsc, chestEnv, null, null, onPartEnded);
    chestOsc.start(now);
    chestOsc.stop(now + chuffDur * 0.78);
  }

  private triggerRailClick(speed: number, now: number): void {
    const ctx = this.ctx;
    if (
      !ctx ||
      !this.trainPanner ||
      !this.whiteNoiseBuffer ||
      this.activeRailClickVoices >= MAX_CONCURRENT_RAIL_CLICK_VOICES
    ) {
      return;
    }

    const speedGain = clamp(0.22 + (Math.abs(speed) / 6.0) * 0.34, 0.18, 0.54);
    const out = ctx.createGain();
    out.gain.value = speedGain;
    out.connect(this.trainPanner);

    this.activeRailClickVoices += 1;
    let remaining = 6; // 2 hits * (2 modal oscs + 1 impact noise)
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(out);
        this.activeRailClickVoices = Math.max(0, this.activeRailClickVoices - 1);
      }
    };

    for (let idx = 0; idx < 2; idx++) {
      const hitTime = idx === 0 ? now : now + RAIL_CLICK_GAP_SEC;
      const pitchShift = idx === 0 ? 1.0 : 0.965;
      const hitGain = idx === 0 ? 1.0 : 0.84;

      // High-Q metallic resonant modes (1400 Hz & 2300 Hz)
      for (let m = 0; m < 2; m++) {
        const freq = (m === 0 ? 1400 : 2300) * pitchShift;
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.value = freq * randRange(0.98, 1.02);

        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = freq;
        bp.Q.value = 9.5;

        const env = ctx.createGain();
        env.gain.setValueAtTime(0.0001, hitTime);
        env.gain.linearRampToValueAtTime(
          (m === 0 ? 0.42 : 0.32) * hitGain,
          hitTime + 0.002,
        );
        env.gain.exponentialRampToValueAtTime(0.0001, hitTime + 0.036);

        osc.connect(bp);
        bp.connect(env);
        env.connect(out);
        this.bindSourceCleanup(osc, bp, env, null, onPartEnded);
        osc.start(hitTime);
        osc.stop(hitTime + 0.044);
      }

      // Steel-on-steel impact transient
      const impactSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
      const impactBp = ctx.createBiquadFilter();
      impactBp.type = 'bandpass';
      impactBp.frequency.value = 1850 * pitchShift;
      impactBp.Q.value = 6.5;

      const impactEnv = ctx.createGain();
      impactEnv.gain.setValueAtTime(0.0001, hitTime);
      impactEnv.gain.linearRampToValueAtTime(0.44 * hitGain, hitTime + 0.0015);
      impactEnv.gain.exponentialRampToValueAtTime(0.0001, hitTime + 0.024);

      impactSrc.connect(impactBp);
      impactBp.connect(impactEnv);
      impactEnv.connect(out);
      this.bindSourceCleanup(impactSrc, impactBp, impactEnv, null, onPartEnded);
      impactSrc.start(
        hitTime,
        this.randomNoiseOffset(this.whiteNoiseBuffer, 0.08),
      );
      impactSrc.stop(hitTime + 0.032);
    }
  }

  private triggerCylinderSteamJet(speed: number, now: number): void {
    const ctx = this.ctx;
    if (
      !ctx ||
      !this.trainPanner ||
      !this.whiteNoiseBuffer ||
      this.activeCylinderSteamVoices >= MAX_CONCURRENT_CYLINDER_STEAM_VOICES
    ) {
      return;
    }

    const jetDur = 0.29;
    const out = ctx.createGain();
    out.gain.value = clamp(0.28 + (Math.abs(speed) < 1.5 ? 0.1 : 0), 0.22, 0.4);
    out.connect(this.trainPanner);

    const hissSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 1150;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.Q.value = 1.25;
    bp.frequency.setValueAtTime(2400, now);
    bp.frequency.exponentialRampToValueAtTime(4200, now + 0.055);
    bp.frequency.exponentialRampToValueAtTime(1850, now + jetDur);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(0.85, now + 0.016);
    env.gain.setValueAtTime(0.68, now + 0.11);
    env.gain.exponentialRampToValueAtTime(0.0001, now + jetDur);

    hissSrc.connect(hp);
    hp.connect(bp);
    bp.connect(env);
    env.connect(out);

    this.activeCylinderSteamVoices += 1;
    this.bindSourceCleanup(hissSrc, hp, bp, env, () => {
      this.safeDisconnect(out);
      this.activeCylinderSteamVoices = Math.max(
        0,
        this.activeCylinderSteamVoices - 1,
      );
    });
    hissSrc.start(now, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.4));
    hissSrc.stop(now + jetDur + 0.04);
  }

  private triggerSteamWhistle(
    kind: 'arrival' | 'departure',
    now: number,
  ): void {
    const ctx = this.ctx;
    if (!ctx || !this.trainPanner || !this.whiteNoiseBuffer) return;

    const whistleBus = ctx.createGain();
    whistleBus.gain.value = 0.42;
    whistleBus.connect(this.trainPanner);

    let revSend: GainNode | null = null;
    if (this.reverbSend) {
      const dist = this.listenerInitialized
        ? this.camPos.distanceTo(this.lastTrainPos)
        : 12;
      revSend = ctx.createGain();
      revSend.gain.value = clamp(4 / Math.max(4, dist), 0.12, 1.0) * 0.7;
      whistleBus.connect(revSend);
      revSend.connect(this.reverbSend);
    }

    let blastsRemaining = kind === 'arrival' ? 2 : 1;
    const onBlastDone = (): void => {
      blastsRemaining -= 1;
      if (blastsRemaining <= 0) {
        this.safeDisconnect(whistleBus);
        this.safeDisconnect(revSend);
      }
    };

    if (kind === 'arrival') {
      // Friendly twin-toot European narrow-gauge brass whistle
      this.scheduleWhistleBlast(ctx, whistleBus, now, 0.28, false, onBlastDone);
      this.scheduleWhistleBlast(
        ctx,
        whistleBus,
        now + 0.42,
        0.36,
        true,
        onBlastDone,
      );
    } else {
      // Nostalgic sustained holiday brass chord (~1.35s) with pitch scoop on release
      this.scheduleWhistleBlast(ctx, whistleBus, now, 1.35, true, onBlastDone);
    }
  }

  private scheduleWhistleBlast(
    ctx: AudioContext,
    dest: AudioNode,
    startTime: number,
    duration: number,
    scoopOnRelease: boolean,
    onDone?: () => void,
  ): void {
    const toneFilter = ctx.createBiquadFilter();
    toneFilter.type = 'lowpass';
    toneFilter.frequency.setValueAtTime(1650, startTime);
    toneFilter.frequency.linearRampToValueAtTime(2250, startTime + 0.08);
    toneFilter.frequency.setValueAtTime(2100, startTime + Math.max(0.1, duration - 0.2));
    toneFilter.frequency.exponentialRampToValueAtTime(
      1100,
      startTime + duration + 0.08,
    );
    toneFilter.Q.value = 1.6;

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, startTime);
    env.gain.linearRampToValueAtTime(0.88, startTime + 0.055);
    env.gain.setValueAtTime(0.82, startTime + Math.max(0.08, duration - 0.18));
    env.gain.exponentialRampToValueAtTime(0.0001, startTime + duration + 0.11);

    toneFilter.connect(env);
    env.connect(dest);

    const hasAirNoise = this.whiteNoiseBuffer !== null;
    let remaining = 1 + WHISTLE_CHIME_VOICES.length + (hasAirNoise ? 1 : 0);
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(toneFilter);
        this.safeDisconnect(env);
        onDone?.();
      }
    };

    // Subtle organic steam vibrato
    const vibLfo = ctx.createOscillator();
    vibLfo.type = 'sine';
    vibLfo.frequency.value = 5.4;
    const vibDepth = ctx.createGain();
    vibDepth.gain.value = 3.2;
    vibLfo.connect(vibDepth);
    this.bindSourceCleanup(vibLfo, vibDepth, null, null, onPartEnded);
    vibLfo.start(startTime);
    vibLfo.stop(startTime + duration + 0.15);

    const releaseStart = startTime + Math.max(0.08, duration - 0.24);

    for (let i = 0; i < WHISTLE_CHIME_VOICES.length; i++) {
      const voice = WHISTLE_CHIME_VOICES[i];
      const osc = ctx.createOscillator();
      osc.type = voice.type;

      // Gentle pressure-onset pitch bloom
      osc.frequency.setValueAtTime(voice.hz * 0.975, startTime);
      osc.frequency.exponentialRampToValueAtTime(voice.hz, startTime + 0.06);

      if (scoopOnRelease) {
        osc.frequency.setValueAtTime(voice.hz, releaseStart);
        osc.frequency.exponentialRampToValueAtTime(
          voice.hz * 0.932,
          startTime + duration + 0.09,
        );
      }

      vibDepth.connect(osc.frequency);

      const vGain = ctx.createGain();
      vGain.gain.value = voice.gain;
      osc.connect(vGain);
      vGain.connect(toneFilter);

      this.bindSourceCleanup(osc, vGain, null, null, onPartEnded);
      osc.start(startTime);
      osc.stop(startTime + duration + 0.14);
    }

    // Breathy steam noise chiff attack + sustained airiness
    if (this.whiteNoiseBuffer) {
      const airSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
      const airBp = ctx.createBiquadFilter();
      airBp.type = 'bandpass';
      airBp.frequency.value = 1950;
      airBp.Q.value = 1.9;

      const airEnv = ctx.createGain();
      airEnv.gain.setValueAtTime(0.0001, startTime);
      airEnv.gain.linearRampToValueAtTime(0.32, startTime + 0.025);
      airEnv.gain.exponentialRampToValueAtTime(0.11, startTime + 0.11);
      airEnv.gain.setValueAtTime(
        0.1,
        startTime + Math.max(0.12, duration - 0.14),
      );
      airEnv.gain.exponentialRampToValueAtTime(
        0.0001,
        startTime + duration + 0.06,
      );

      airSrc.connect(airBp);
      airBp.connect(airEnv);
      airEnv.connect(dest);
      this.bindSourceCleanup(airSrc, airBp, airEnv, null, onPartEnded);
      airSrc.start(
        startTime,
        this.randomNoiseOffset(this.whiteNoiseBuffer, duration + 0.2),
      );
      airSrc.stop(startTime + duration + 0.1);
    }
  }

  // ---------------------------------------------------------------------------
  // Christmas Carol Music Ensemble (Celesta, Alpine Strings, Chimes & Sleigh Bells)
  // ---------------------------------------------------------------------------

  private ensureMusicSchedulerRunning(): void {
    if (
      this.disposed ||
      this.musicTimerId !== null ||
      (!this.musicBusGain && !this.treeBusGain)
    ) {
      return;
    }

    this.musicTimerId = window.setInterval(() => {
      this.pumpCarolScheduler();
    }, 85);
    this.pumpCarolScheduler();
  }

  private pumpCarolScheduler(): void {
    const ctx = this.getRunningContext();
    const dest = this.musicBusGain ?? this.treeBusGain;
    if (!ctx || !dest) return;

    const now = ctx.currentTime;
    // Prevent catch-up flood after tab backgrounding
    if (this.nextCarolNoteTime < now - 0.35) {
      this.nextCarolNoteTime = now + 0.1;
    }

    const lookaheadHorizon = now + 0.28;
    while (this.nextCarolNoteTime < lookaheadHorizon) {
      const track = CHRISTMAS_CAROLS[this.carolTrackIndex];
      const step = track.steps[this.carolStepIndex];
      const beatSec = 60 / track.bpm;
      const stepDurSec = step.beats * beatSec;

      this.scheduleCarolStep(ctx, dest, this.treeBusGain, track, step, this.nextCarolNoteTime, stepDurSec);

      this.carolStepIndex += 1;
      if (this.carolStepIndex >= track.steps.length) {
        this.carolStepIndex = 0;
        this.carolTrackIndex =
          (this.carolTrackIndex + 1) % CHRISTMAS_CAROLS.length;
        this.onCarolChangeCb?.(CHRISTMAS_CAROLS[this.carolTrackIndex].title);
      }
      this.nextCarolNoteTime += stepDurSec;
    }
  }

  private scheduleCarolStep(
    ctx: AudioContext,
    stereoDest: AudioNode,
    spatialTreeDest: AudioNode | null,
    track: ChristmasCarolTrack,
    step: CarolStep,
    time: number,
    stepDurSec: number,
  ): void {
    const isLullaby = track.style === 'lullaby';
    const isFestive = track.style === 'festive';

    if (step.melody !== undefined) {
      const dur = step.melodyDur ?? clamp(stepDurSec * 1.45, 0.45, 1.85);
      const melodyGain = isFestive ? 0.26 : 0.23;
      this.scheduleMusicBoxTine(
        ctx,
        stereoDest,
        midiToFreq(step.melody),
        time,
        dur,
        melodyGain,
      );
      // Mirror crisp celesta shimmer at the 14m Hero Christmas Tree for 3D spatial depth
      if (spatialTreeDest && spatialTreeDest !== stereoDest) {
        this.scheduleMusicBoxTine(
          ctx,
          spatialTreeDest,
          midiToFreq(step.melody),
          time + 0.004,
          dur * 0.9,
          melodyGain * 0.72,
        );
      }
    }

    if (step.harmony !== undefined) {
      const dur = clamp(stepDurSec * 1.35, 0.45, 1.55);
      this.scheduleMusicBoxTine(
        ctx,
        stereoDest,
        midiToFreq(step.harmony),
        time + 0.008,
        dur,
        0.115,
      );
    }

    if (step.sparkle !== undefined) {
      this.scheduleMusicBoxTine(
        ctx,
        spatialTreeDest ?? stereoDest,
        midiToFreq(step.sparkle),
        time + 0.055,
        1.25,
        0.15,
      );
    }

    if (step.chime !== undefined) {
      this.scheduleTubularChime(
        ctx,
        stereoDest,
        midiToFreq(step.chime),
        time,
        isLullaby ? 3.2 : 2.35,
        isLullaby ? 0.14 : 0.115,
      );
    }

    if (step.bass !== undefined) {
      this.scheduleWarmPadNote(
        ctx,
        stereoDest,
        midiToFreq(step.bass),
        time,
        clamp(stepDurSec * 1.6, 0.85, 2.2),
        0.185,
        true,
      );
    }

    if (step.chord) {
      const padDur = clamp(stepDurSec * (isLullaby ? 2.1 : 1.5), 0.72, 2.4);
      const perVoiceGain = (isLullaby ? 0.092 : 0.078) * (3 / Math.max(2, step.chord.length));
      for (const note of step.chord) {
        this.scheduleWarmPadNote(
          ctx,
          stereoDest,
          midiToFreq(note),
          time,
          padDur,
          perVoiceGain,
          false,
        );
      }
    }

    if (step.sleigh !== undefined && step.sleigh > 0) {
      this.scheduleMusicSleighBell(ctx, stereoDest, time, step.sleigh);
    }
  }

  private scheduleTubularChime(
    ctx: AudioContext,
    dest: AudioNode,
    freq: number,
    time: number,
    decaySec: number,
    peakGain: number,
  ): void {
    const partials: readonly { ratio: number; gain: number; decayMul: number }[] = [
      { ratio: 1.0, gain: 1.0, decayMul: 1.0 },
      { ratio: 2.0, gain: 0.42, decayMul: 0.72 },
      { ratio: 2.756, gain: 0.22, decayMul: 0.45 },
      { ratio: 3.98, gain: 0.09, decayMul: 0.26 },
    ];

    for (let i = 0; i < partials.length; i++) {
      const p = partials[i];
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = freq * p.ratio;

      const d = decaySec * p.decayMul;
      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, time);
      env.gain.linearRampToValueAtTime(peakGain * p.gain, time + 0.004);
      env.gain.exponentialRampToValueAtTime(0.0001, time + d);

      osc.connect(env);
      env.connect(dest);
      this.bindSourceCleanup(osc, env, null, null);
      osc.start(time);
      osc.stop(time + d + 0.04);
    }
  }

  private scheduleMusicSleighBell(
    ctx: AudioContext,
    dest: AudioNode,
    time: number,
    velocity: number,
  ): void {
    if (!this.whiteNoiseBuffer) return;
    const v = clamp(velocity, 0.1, 1.0);

    // Sparkling metallic rattle burst (filtered white noise)
    const dur = 0.085 + v * 0.055;
    const src = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 3400;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = randRange(4900, 5800);
    bp.Q.value = 2.6;

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(0.075 * v, time + 0.009);
    env.gain.exponentialRampToValueAtTime(0.0001, time + dur);

    src.connect(hp);
    hp.connect(bp);
    bp.connect(env);
    env.connect(dest);
    this.bindSourceCleanup(src, hp, bp, env);
    src.start(time, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.16));
    src.stop(time + dur + 0.02);

    // 2 delicate high brass jingle-bell rings
    const bellFreqs = [3460, 4880];
    for (let i = 0; i < bellFreqs.length; i++) {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = bellFreqs[i] * randRange(0.985, 1.015);

      const bEnv = ctx.createGain();
      const bAt = time + i * 0.006;
      const bDur = 0.085 + i * 0.02;
      bEnv.gain.setValueAtTime(0.0001, bAt);
      bEnv.gain.linearRampToValueAtTime(0.022 * v, bAt + 0.002);
      bEnv.gain.exponentialRampToValueAtTime(0.0001, bAt + bDur);

      osc.connect(bEnv);
      bEnv.connect(dest);
      this.bindSourceCleanup(osc, bEnv, null, null);
      osc.start(bAt);
      osc.stop(bAt + bDur + 0.02);
    }
  }

  private scheduleMusicBoxTine(
    ctx: AudioContext,
    dest: AudioNode,
    freq: number,
    time: number,
    decaySec: number,
    peakGain: number,
    onDone?: () => void,
  ): void {
    let remaining = 2;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        onDone?.();
      }
    };

    // Pure celesta / Swiss music-box tine fundamental
    const osc1 = ctx.createOscillator();
    osc1.type = 'sine';
    osc1.frequency.value = freq;

    const env1 = ctx.createGain();
    env1.gain.setValueAtTime(0.0001, time);
    env1.gain.linearRampToValueAtTime(peakGain, time + 0.004);
    env1.gain.exponentialRampToValueAtTime(0.0001, time + decaySec);

    osc1.connect(env1);
    env1.connect(dest);
    this.bindSourceCleanup(osc1, env1, null, null, onPartEnded);
    osc1.start(time);
    osc1.stop(time + decaySec + 0.03);

    // Delicate bell shimmer overtone (softened so never shrill)
    const osc2 = ctx.createOscillator();
    osc2.type = 'sine';
    osc2.frequency.value = freq * 2.756;

    const env2 = ctx.createGain();
    env2.gain.setValueAtTime(0.0001, time);
    env2.gain.linearRampToValueAtTime(peakGain * 0.14, time + 0.003);
    env2.gain.exponentialRampToValueAtTime(0.0001, time + decaySec * 0.32);

    osc2.connect(env2);
    env2.connect(dest);
    this.bindSourceCleanup(osc2, env2, null, null, onPartEnded);
    osc2.start(time);
    osc2.stop(time + decaySec * 0.36 + 0.02);
  }

  private scheduleGlockenspielNote(
    ctx: AudioContext,
    dest: AudioNode,
    freq: number,
    time: number,
    decaySec: number,
    peakGain: number,
    onDone?: () => void,
  ): void {
    let remaining = 3;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        onDone?.();
      }
    };

    // 1. Bright glockenspiel / celesta fundamental
    const osc1 = ctx.createOscillator();
    osc1.type = 'sine';
    osc1.frequency.value = freq;

    const env1 = ctx.createGain();
    env1.gain.setValueAtTime(0.0001, time);
    env1.gain.linearRampToValueAtTime(peakGain, time + 0.0025);
    env1.gain.exponentialRampToValueAtTime(0.0001, time + decaySec);

    osc1.connect(env1);
    env1.connect(dest);
    this.bindSourceCleanup(osc1, env1, null, null, onPartEnded);
    osc1.start(time);
    osc1.stop(time + decaySec + 0.03);

    // 2. Classic metallophone free-bar overtone (2.756x)
    const osc2 = ctx.createOscillator();
    osc2.type = 'sine';
    osc2.frequency.value = freq * 2.756;

    const env2 = ctx.createGain();
    env2.gain.setValueAtTime(0.0001, time);
    env2.gain.linearRampToValueAtTime(peakGain * 0.22, time + 0.002);
    env2.gain.exponentialRampToValueAtTime(0.0001, time + decaySec * 0.34);

    osc2.connect(env2);
    env2.connect(dest);
    this.bindSourceCleanup(osc2, env2, null, null, onPartEnded);
    osc2.start(time);
    osc2.stop(time + decaySec * 0.38 + 0.02);

    // 3. Delicate crystalline mallet ping (5.404x)
    const osc3 = ctx.createOscillator();
    osc3.type = 'sine';
    osc3.frequency.value = freq * 5.404;

    const env3 = ctx.createGain();
    env3.gain.setValueAtTime(0.0001, time);
    env3.gain.linearRampToValueAtTime(peakGain * 0.09, time + 0.0015);
    env3.gain.exponentialRampToValueAtTime(0.0001, time + 0.048);

    osc3.connect(env3);
    env3.connect(dest);
    this.bindSourceCleanup(osc3, env3, null, null, onPartEnded);
    osc3.start(time);
    osc3.stop(time + 0.065);
  }

  private scheduleCarolerPartLine(
    freqParam: AudioParam,
    phrase: CarolerChoirPhrase,
    partIndex: number,
    detuneRatio: number,
    startTime: number,
  ): void {
    let prevFreq = midiToFreq(phrase.chords[0].notes[partIndex]) * detuneRatio;
    freqParam.setValueAtTime(prevFreq, startTime);

    for (let c = 1; c < phrase.chords.length; c++) {
      const chord = phrase.chords[c];
      const nextFreq = midiToFreq(chord.notes[partIndex]) * detuneRatio;
      const changeAt = startTime + chord.startSec;
      freqParam.setValueAtTime(prevFreq, Math.max(startTime, changeAt - 0.02));
      freqParam.exponentialRampToValueAtTime(nextFreq, changeAt + 0.055);
      prevFreq = nextFreq;
    }
  }

  private scheduleWarmPadNote(
    ctx: AudioContext,
    dest: AudioNode,
    freq: number,
    time: number,
    durationSec: number,
    peakGain: number,
    isBass = false,
  ): void {
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = isBass ? 340 : 860;
    lp.Q.value = 0.72;

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(peakGain, time + (isBass ? 0.035 : 0.085));
    env.gain.setValueAtTime(peakGain * 0.78, time + durationSec * 0.55);
    env.gain.exponentialRampToValueAtTime(0.0001, time + durationSec);

    lp.connect(env);
    env.connect(dest);

    // Pair two softly detuned warm oscillators for velvety alpine string / organ chorus
    const detunes = isBass ? [1.0] : [0.9978, 1.0022];
    let remaining = detunes.length;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.safeDisconnect(lp);
        this.safeDisconnect(env);
      }
    };

    for (let i = 0; i < detunes.length; i++) {
      const osc = ctx.createOscillator();
      osc.type = i === 0 ? 'triangle' : 'sine';
      osc.frequency.value = freq * detunes[i];
      osc.connect(lp);
      this.bindSourceCleanup(osc, null, null, null, onPartEnded);
      osc.start(time);
      osc.stop(time + durationSec + 0.04);
    }
  }

  private updateHolidayAmbience(dt: number, now: number): void {
    const ctx = this.ctx;
    if (!ctx || !this.ambienceBus) return;

    // 1. Periodic distant Christmas Eve alpine church bells echoing over the rooftops
    this.nextChurchBellTimer -= dt;
    if (this.nextChurchBellTimer <= 0) {
      this.nextChurchBellTimer = randRange(30, 46);
      const pattern =
        CHURCH_PEAL_PATTERNS[
          this.churchBellPatternIndex % CHURCH_PEAL_PATTERNS.length
        ];
      this.churchBellPatternIndex =
        (this.churchBellPatternIndex + 1) % CHURCH_PEAL_PATTERNS.length;

      const bellGainScale = this.weather === 'blizzard' ? 0.48 : 0.85;
      const bellOut = ctx.createGain();
      bellOut.gain.value = 0.085 * bellGainScale;
      bellOut.connect(this.ambienceBus);
      if (this.reverbSend) {
        bellOut.connect(this.reverbSend);
      }

      const endCleanupSec = pattern.length * 0.82 + 3.6;
      for (let i = 0; i < pattern.length; i++) {
        this.scheduleTubularChime(
          ctx,
          bellOut,
          midiToFreq(pattern[i]),
          now + i * 0.82,
          i === pattern.length - 1 ? 3.5 : 2.2,
          0.42,
        );
      }
      window.setTimeout(() => {
        this.safeDisconnect(bellOut);
      }, Math.ceil(endCleanupSec * 1000) + 200);
    }

    // 2. Subtle spatialized winter sleigh bells drifting on the snowy breeze
    this.nextSleighBreezeTimer -= dt;
    if (this.nextSleighBreezeTimer <= 0) {
      this.nextSleighBreezeTimer = randRange(16, 26);
      if (this.weather !== 'blizzard' && this.whiteNoiseBuffer) {
        const pan = ctx.createStereoPanner();
        pan.pan.value = randRange(-0.72, 0.72);
        const gain = ctx.createGain();
        gain.gain.value = 0.24;
        gain.connect(pan);
        pan.connect(this.ambienceBus);
        if (this.reverbSend) {
          pan.connect(this.reverbSend);
        }

        // Triple passing sleigh-bell shimmer ("jing-jing-jingle!")
        this.scheduleMusicSleighBell(ctx, gain, now + 0.0, 0.36);
        this.scheduleMusicSleighBell(ctx, gain, now + 0.22, 0.48);
        this.scheduleMusicSleighBell(ctx, gain, now + 0.44, 0.32);

        window.setTimeout(() => {
          this.safeDisconnect(gain);
          this.safeDisconnect(pan);
        }, 900);
      }
    }

    // 3. Gentle proximity caroler ambient hum when strolling near the choir (<= 7.5m)
    if (this.carolerPosition && this.listenerInitialized) {
      const cdx = this.camPos.x - this.carolerPosition.x;
      const cdy = this.camPos.y - this.carolerPosition.y;
      const cdz = this.camPos.z - this.carolerPosition.z;
      const distSq = cdx * cdx + cdy * cdy + cdz * cdz;

      if (distSq <= CAROLER_PROXIMITY_RADIUS_SQ) {
        if (!this.inCarolerProximity) {
          this.inCarolerProximity = true;
          if (this.nextCarolerHumTimer <= 0) {
            this.nextCarolerHumTimer = 6.0;
          }
        }
        if (this.weather !== 'blizzard' && this.activeCarolerVoices === 0) {
          this.nextCarolerHumTimer -= dt;
          if (this.nextCarolerHumTimer <= 0) {
            this.nextCarolerHumTimer = randRange(20, 30);
            this.playCarolerHarmony(this.carolerPosition, 0.56);
          }
        }
      } else {
        this.inCarolerProximity = false;
        if (this.nextCarolerHumTimer > 6.0) {
          this.nextCarolerHumTimer = Math.max(6.0, this.nextCarolerHumTimer - dt);
        } else {
          this.nextCarolerHumTimer = 6.0;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Ambient wind, plaza crowd murmur & fire baskets dynamic modulation
  // ---------------------------------------------------------------------------

  private applyWeatherImmediate(rampSec: number): void {
    const ctx = this.ctx;
    if (
      !ctx ||
      !this.windMasterGain ||
      !this.windHowlGain ||
      !this.windSubGain ||
      !this.windLeftFilter ||
      !this.windRightFilter ||
      !this.windHowlFilter
    ) {
      return;
    }

    const now = ctx.currentTime;
    const tau = Math.max(0.05, rampSec * 0.35);

    if (this.weather === 'calm') {
      this.windMasterGain.gain.setTargetAtTime(0.042, now, tau);
      this.windHowlGain.gain.setTargetAtTime(0.012, now, tau);
      this.windSubGain.gain.setTargetAtTime(0.04, now, tau);
      this.windLeftFilter.Q.setTargetAtTime(1.15, now, tau);
      this.windRightFilter.Q.setTargetAtTime(1.25, now, tau);
      this.windHowlFilter.Q.setTargetAtTime(2.8, now, tau);
    } else if (this.weather === 'snowfall') {
      this.windMasterGain.gain.setTargetAtTime(0.11, now, tau);
      this.windHowlGain.gain.setTargetAtTime(0.085, now, tau);
      this.windSubGain.gain.setTargetAtTime(0.11, now, tau);
      this.windLeftFilter.Q.setTargetAtTime(2.1, now, tau);
      this.windRightFilter.Q.setTargetAtTime(2.3, now, tau);
      this.windHowlFilter.Q.setTargetAtTime(4.2, now, tau);
    } else {
      // 'blizzard'
      this.windMasterGain.gain.setTargetAtTime(0.245, now, tau);
      this.windHowlGain.gain.setTargetAtTime(0.32, now, tau);
      this.windSubGain.gain.setTargetAtTime(0.28, now, tau);
      this.windLeftFilter.Q.setTargetAtTime(3.2, now, tau);
      this.windRightFilter.Q.setTargetAtTime(3.4, now, tau);
      this.windHowlFilter.Q.setTargetAtTime(5.6, now, tau);
    }

    // Scale plaza crowd murmur down subtly during blizzard when wind rises and visitors hush
    if (this.crowdMasterGain) {
      const targetCrowdGain =
        this.weather === 'calm'
          ? CROWD_GAIN_CALM
          : this.weather === 'snowfall'
            ? CROWD_GAIN_SNOWFALL
            : CROWD_GAIN_BLIZZARD;
      this.crowdMasterGain.gain.setTargetAtTime(targetCrowdGain, now, tau);
    }
  }

  private updateWindModulation(dt: number, now: number): void {
    if (
      !this.windLeftFilter ||
      !this.windRightFilter ||
      !this.windHowlFilter ||
      !this.windMasterGain
    ) {
      return;
    }

    const speedMult =
      this.weather === 'blizzard' ? 1.55 : this.weather === 'snowfall' ? 1.0 : 0.6;
    this.windClock += dt * speedMult;

    this.windModAccum += dt;
    if (this.windModAccum < WIND_MOD_INTERVAL_SEC) {
      return;
    }
    this.windModAccum = 0;

    const waveA = Math.sin(this.windClock * 0.43);
    const waveB = Math.sin(this.windClock * 0.91 + 1.4);
    const gust = 0.5 + 0.5 * (0.62 * waveA + 0.38 * waveB);

    if (this.weather === 'calm') {
      this.windLeftFilter.frequency.setTargetAtTime(250 + gust * 150, now, 0.25);
      this.windRightFilter.frequency.setTargetAtTime(
        290 + (1 - gust) * 145,
        now,
        0.25,
      );
      this.windHowlFilter.frequency.setTargetAtTime(420 + gust * 140, now, 0.25);
    } else if (this.weather === 'snowfall') {
      this.windLeftFilter.frequency.setTargetAtTime(320 + gust * 380, now, 0.2);
      this.windRightFilter.frequency.setTargetAtTime(
        370 + (0.3 + 0.7 * (1 - gust)) * 340,
        now,
        0.2,
      );
      this.windHowlFilter.frequency.setTargetAtTime(510 + gust * 320, now, 0.2);
    } else {
      // Dramatic blizzard howling swells
      this.windLeftFilter.frequency.setTargetAtTime(410 + gust * 660, now, 0.14);
      this.windRightFilter.frequency.setTargetAtTime(
        460 + (0.2 + 0.8 * Math.abs(waveB)) * 620,
        now,
        0.14,
      );
      this.windHowlFilter.frequency.setTargetAtTime(
        520 + Math.pow(gust, 1.35) * 680,
        now,
        0.14,
      );
      this.windMasterGain.gain.setTargetAtTime(0.19 + gust * 0.125, now, 0.18);
    }
  }

  private updateCrowdModulation(dt: number, now: number): void {
    if (
      !this.crowdFormant1 ||
      !this.crowdFormant2 ||
      !this.crowdFormant3 ||
      !this.crowdFormantGain1 ||
      !this.crowdFormantGain2 ||
      !this.crowdFormantGain3
    ) {
      return;
    }

    const pace = this.weather === 'blizzard' ? 0.75 : 1.0;
    this.crowdClock += dt * pace;

    this.crowdModAccum += dt;
    if (this.crowdModAccum < CROWD_MOD_INTERVAL_SEC) {
      return;
    }
    this.crowdModAccum = 0;

    const t = this.crowdClock;

    // Gentle organic formant drift around ~320 Hz, ~680 Hz, ~1150 Hz
    const f1 = 320 + 28 * Math.sin(t * 0.41) + 14 * Math.sin(t * 1.13 + 0.7);
    const f2 =
      680 + 52 * Math.sin(t * 0.57 + 1.9) + 26 * Math.sin(t * 1.37 + 2.4);
    const f3 =
      1150 + 85 * Math.sin(t * 0.49 + 3.5) + 42 * Math.sin(t * 1.61 + 0.4);

    // Subtle conversational ebb & flow across vocal bands (zero allocations)
    const g1 =
      0.48 + 0.09 * Math.sin(t * 0.73 + 0.3) + 0.05 * Math.sin(t * 1.89 + 1.2);
    const g2 =
      0.36 + 0.08 * Math.sin(t * 0.89 + 2.1) + 0.045 * Math.sin(t * 2.17 + 0.8);
    const g3 =
      0.18 +
      0.045 * Math.sin(t * 1.07 + 4.0) +
      0.025 * Math.sin(t * 2.53 + 1.9);

    this.crowdFormant1.frequency.setTargetAtTime(f1, now, 0.24);
    this.crowdFormant2.frequency.setTargetAtTime(f2, now, 0.24);
    this.crowdFormant3.frequency.setTargetAtTime(f3, now, 0.24);
    this.crowdFormantGain1.gain.setTargetAtTime(g1, now, 0.22);
    this.crowdFormantGain2.gain.setTargetAtTime(g2, now, 0.22);
    this.crowdFormantGain3.gain.setTargetAtTime(g3, now, 0.22);
  }

  private updateFireBaskets(dt: number, now: number): void {
    const ctx = this.ctx;
    const count = this.fireRigs.length;
    if (!ctx || count === 0) return;

    this.fireClock += dt;
    this.fireFlickerAccum += dt;
    const pushFlicker = this.fireFlickerAccum >= FIRE_FLICKER_INTERVAL_SEC;
    if (pushFlicker) {
      this.fireFlickerAccum = 0;
    }

    let ambientSpawnedThisFrame = 0;
    const camX = this.camPos.x;
    const camY = this.camPos.y;
    const camZ = this.camPos.z;

    for (let i = 0; i < count; i++) {
      const rig = this.fireRigs[i];
      const dx = rig.position.x - camX;
      const dy = rig.position.y - camY;
      const dz = rig.position.z - camZ;
      const distSq = dx * dx + dy * dy + dz * dz;

      // Subtle organic hearth flame flicker on nearby fire pits (throttled to ~18 Hz)
      if (pushFlicker && distSq < FIRE_FLICKER_RADIUS_SQ) {
        const flicker =
          0.16 +
          0.042 * Math.sin(this.fireClock * 2.1 + rig.phaseOffset) +
          0.025 * Math.sin(this.fireClock * 5.3 + rig.phaseOffset * 1.7);
        rig.rumbleGain.gain.setTargetAtTime(flicker, now, 0.08);
      }

      // Stochastic bright wood snap pops when listener is within audible distance
      // Rate-limited to <= 1 per frame and concurrency-capped via MAX_AMBIENT_FIRE_CRACKLES
      rig.nextPopCooldown -= dt;
      if (rig.nextPopCooldown <= 0) {
        rig.nextPopCooldown = randRange(0.18, 0.58);
        if (
          ambientSpawnedThisFrame === 0 &&
          distSq < FIRE_AUDIBLE_RADIUS_SQ &&
          this.activeAmbientFireCrackles < MAX_AMBIENT_FIRE_CRACKLES &&
          this.spawnFireCrackle(ctx, rig.panner, now, randRange(0.12, 0.34), true)
        ) {
          ambientSpawnedThisFrame = 1;
        }
      }
    }
  }

  private spawnFireCrackle(
    ctx: AudioContext,
    dest: AudioNode,
    time: number,
    gainPeak: number,
    isAmbient = true,
    onDone?: () => void,
  ): boolean {
    if (!this.whiteNoiseBuffer) return false;
    if (this.activeFireCrackleVoices >= MAX_TOTAL_FIRE_CRACKLES) return false;
    if (isAmbient && this.activeAmbientFireCrackles >= MAX_AMBIENT_FIRE_CRACKLES) {
      return false;
    }

    this.activeFireCrackleVoices += 1;
    if (isAmbient) {
      this.activeAmbientFireCrackles += 1;
    }

    const hasPop = Math.random() < 0.28;
    let remaining = hasPop ? 2 : 1;
    const onPartEnded = (): void => {
      remaining -= 1;
      if (remaining <= 0) {
        this.activeFireCrackleVoices = Math.max(0, this.activeFireCrackleVoices - 1);
        if (isAmbient) {
          this.activeAmbientFireCrackles = Math.max(
            0,
            this.activeAmbientFireCrackles - 1,
          );
        }
        onDone?.();
      }
    };

    const snapSrc = this.createNoiseSource(ctx, this.whiteNoiseBuffer);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = randRange(1850, 5600);
    bp.Q.value = randRange(3.2, 6.8);

    const decay = randRange(0.008, 0.024);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(gainPeak, time + 0.0015);
    env.gain.exponentialRampToValueAtTime(0.0001, time + decay);

    snapSrc.connect(bp);
    bp.connect(env);
    env.connect(dest);
    this.bindSourceCleanup(snapSrc, bp, env, null, onPartEnded);
    snapSrc.start(time, this.randomNoiseOffset(this.whiteNoiseBuffer, 0.06));
    snapSrc.stop(time + decay + 0.015);

    // Occasional resonant hollow ember log pop
    if (hasPop) {
      const popOsc = ctx.createOscillator();
      popOsc.type = 'triangle';
      const f = randRange(520, 920);
      popOsc.frequency.setValueAtTime(f, time);
      popOsc.frequency.exponentialRampToValueAtTime(f * 0.55, time + 0.018);

      const popEnv = ctx.createGain();
      popEnv.gain.setValueAtTime(0.0001, time);
      popEnv.gain.linearRampToValueAtTime(gainPeak * 0.5, time + 0.002);
      popEnv.gain.exponentialRampToValueAtTime(0.0001, time + 0.022);

      popOsc.connect(popEnv);
      popEnv.connect(dest);
      this.bindSourceCleanup(popOsc, popEnv, null, null, onPartEnded);
      popOsc.start(time);
      popOsc.stop(time + 0.028);
    }

    return true;
  }

  // ---------------------------------------------------------------------------
  // Reusable buffers, spatial helpers & safety guards
  // ---------------------------------------------------------------------------

  private buildWhiteNoiseBuffer(
    ctx: AudioContext,
    durationSec: number,
  ): AudioBuffer {
    const length = Math.max(1024, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        data[i] = Math.random() * 2 - 1;
      }
      this.crossfadeLoopEdges(data, 1024);
    }
    return buffer;
  }

  private buildPinkNoiseBuffer(
    ctx: AudioContext,
    durationSec: number,
  ): AudioBuffer {
    const length = Math.max(1024, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      let b3 = 0;
      let b4 = 0;
      let b5 = 0;
      let b6 = 0;
      let maxAbs = 0.001;

      for (let i = 0; i < length; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.969 * b2 + white * 0.153852;
        b3 = 0.8665 * b3 + white * 0.3104856;
        b4 = 0.55 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.016898;
        const sample = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        b6 = white * 0.115926;
        data[i] = sample;
        const abs = Math.abs(sample);
        if (abs > maxAbs) maxAbs = abs;
      }

      const norm = 0.92 / maxAbs;
      for (let i = 0; i < length; i++) {
        data[i] *= norm;
      }
      this.crossfadeLoopEdges(data, 2048);
    }
    return buffer;
  }

  private buildCourtyardImpulse(
    ctx: AudioContext,
    durationSec: number,
  ): AudioBuffer {
    const length = Math.max(1024, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      let prev = 0;
      for (let i = 0; i < length; i++) {
        const t = i / length;
        // Soft damped snow-courtyard decay with gentle HF rolloff
        const env = Math.pow(1 - t, 3.4);
        const white = Math.random() * 2 - 1;
        prev = prev * 0.65 + white * 0.35;
        data[i] = prev * env * 0.5;
      }
    }
    return buffer;
  }

  private crossfadeLoopEdges(data: Float32Array, fadeSamples: number): void {
    const count = Math.min(fadeSamples, Math.floor(data.length / 6));
    for (let i = 0; i < count; i++) {
      const alpha = i / count;
      const tailIdx = data.length - count + i;
      data[i] = data[i] * alpha + data[tailIdx] * (1 - alpha);
    }
  }

  private createNoiseSource(
    ctx: AudioContext,
    buffer: AudioBuffer,
    loop = false,
  ): AudioBufferSourceNode {
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.loop = loop;
    return src;
  }

  private randomNoiseOffset(buffer: AudioBuffer, marginSec: number): number {
    const usable = Math.max(0.01, buffer.duration - marginSec);
    return Math.random() * usable;
  }

  private createHrtfPanner(
    ctx: AudioContext,
    refDistance: number,
    maxDistance: number,
    rolloffFactor: number,
  ): PannerNode {
    const panner = ctx.createPanner();
    panner.panningModel = 'HRTF';
    panner.distanceModel = 'inverse';
    panner.refDistance = refDistance;
    panner.maxDistance = maxDistance;
    panner.rolloffFactor = rolloffFactor;
    panner.coneInnerAngle = 360;
    panner.coneOuterAngle = 360;
    panner.coneOuterGain = 0;
    return panner;
  }

  private applyListenerPose(
    listener: AudioListener,
    pos: THREE.Vector3,
    fwd: THREE.Vector3,
    up: THREE.Vector3,
    now: number,
    smoothTau: number,
    updatePos: boolean,
    updateRot: boolean,
  ): void {
    if (
      !Number.isFinite(pos.x) ||
      !Number.isFinite(pos.y) ||
      !Number.isFinite(pos.z)
    ) {
      return;
    }

    const hasModernParams =
      typeof listener.positionX !== 'undefined' &&
      typeof listener.forwardX !== 'undefined' &&
      typeof listener.upX !== 'undefined';

    if (hasModernParams) {
      if (smoothTau > 0) {
        if (updatePos) {
          listener.positionX.setTargetAtTime(pos.x, now, smoothTau);
          listener.positionY.setTargetAtTime(pos.y, now, smoothTau);
          listener.positionZ.setTargetAtTime(pos.z, now, smoothTau);
        }
        if (updateRot) {
          listener.forwardX.setTargetAtTime(fwd.x, now, smoothTau);
          listener.forwardY.setTargetAtTime(fwd.y, now, smoothTau);
          listener.forwardZ.setTargetAtTime(fwd.z, now, smoothTau);
          listener.upX.setTargetAtTime(up.x, now, smoothTau);
          listener.upY.setTargetAtTime(up.y, now, smoothTau);
          listener.upZ.setTargetAtTime(up.z, now, smoothTau);
        }
      } else {
        if (updatePos) {
          listener.positionX.setValueAtTime(pos.x, now);
          listener.positionY.setValueAtTime(pos.y, now);
          listener.positionZ.setValueAtTime(pos.z, now);
        }
        if (updateRot) {
          listener.forwardX.setValueAtTime(fwd.x, now);
          listener.forwardY.setValueAtTime(fwd.y, now);
          listener.forwardZ.setValueAtTime(fwd.z, now);
          listener.upX.setValueAtTime(up.x, now);
          listener.upY.setValueAtTime(up.y, now);
          listener.upZ.setValueAtTime(up.z, now);
        }
      }
      return;
    }

    if (updatePos && typeof listener.setPosition === 'function') {
      listener.setPosition(pos.x, pos.y, pos.z);
    }
    if (updateRot && typeof listener.setOrientation === 'function') {
      listener.setOrientation(fwd.x, fwd.y, fwd.z, up.x, up.y, up.z);
    }
  }

  private setPannerPosition(
    panner: PannerNode,
    x: number,
    y: number,
    z: number,
    now: number,
    smoothTau: number,
  ): void {
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      return;
    }

    if (typeof panner.positionX !== 'undefined') {
      if (smoothTau > 0) {
        panner.positionX.setTargetAtTime(x, now, smoothTau);
        panner.positionY.setTargetAtTime(y, now, smoothTau);
        panner.positionZ.setTargetAtTime(z, now, smoothTau);
      } else {
        panner.positionX.setValueAtTime(x, now);
        panner.positionY.setValueAtTime(y, now);
        panner.positionZ.setValueAtTime(z, now);
      }
      return;
    }

    if (typeof panner.setPosition === 'function') {
      panner.setPosition(x, y, z);
    }
  }

  private applyMasterGain(rampSec: number): void {
    if (!this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    const target = this.muted ? 0 : MASTER_GAIN;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(target, now, Math.max(0.01, rampSec / 3));
  }

  private applyMusicMuteGain(rampSec: number): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const tau = Math.max(0.008, rampSec / 3);
    if (this.musicBusGain) {
      const targetMusic = this.musicMuted ? 0 : MUSIC_BUS_GAIN;
      this.musicBusGain.gain.cancelScheduledValues(now);
      this.musicBusGain.gain.setTargetAtTime(targetMusic, now, tau);
    }
    if (this.treeBusGain) {
      const targetTree = this.musicMuted ? 0 : TREE_BUS_GAIN;
      this.treeBusGain.gain.cancelScheduledValues(now);
      this.treeBusGain.gain.setTargetAtTime(targetTree, now, tau);
    }
  }

  private getRunningContext(): AudioContext | null {
    if (this.disposed || !this.ctx || this.ctx.state !== 'running') {
      return null;
    }
    return this.ctx;
  }

  private bindSourceCleanup(
    source: AudioScheduledSourceNode,
    nodeA: AudioNode | null,
    nodeB: AudioNode | null,
    nodeC: AudioNode | null,
    onEnded?: () => void,
  ): void {
    source.onended = () => {
      source.onended = null;
      this.safeDisconnect(source);
      if (nodeA) this.safeDisconnect(nodeA);
      if (nodeB) this.safeDisconnect(nodeB);
      if (nodeC) this.safeDisconnect(nodeC);
      if (onEnded) onEnded();
    };
  }

  private safeDisconnect(node: AudioNode | null): void {
    if (!node) return;
    try {
      node.disconnect();
    } catch {
      // Node may already be disconnected.
    }
  }

  private safeStopAndDisconnect(node: AudioScheduledSourceNode | null): void {
    if (!node) return;
    try {
      node.stop();
    } catch {
      // Source may not have started or already stopped.
    }
    this.safeDisconnect(node);
  }
}
