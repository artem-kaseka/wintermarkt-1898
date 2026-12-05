import * as THREE from 'three/webgpu';
import type {
  ApertureFStop,
  FocalLengthMm,
  FootstepEvent,
  InteractableTarget,
  LoadedWorld,
  PhotoModeState,
  StaticCollider,
  TrainFrameEvent,
} from '../types/MarketTypes';
import type { SteamTrainController } from '../world/SteamTrainController';

export interface FirstPersonCallbacks {
  onFootstep?: (event: FootstepEvent) => void;
  onInteract?: (target: InteractableTarget) => void;
  onFocusChange?: (target: InteractableTarget | null) => void;
  onLockChange?: (locked: boolean) => void;
  onRideChange?: (riding: boolean) => void;
  onPhotoModeChange?: (state: PhotoModeState) => void;
  onHeadBobChange?: (enabled: boolean) => void;
}

// Player locomotion & collision constants
const SPAWN_X = 0;
const SPAWN_Z = 14.5;
const WALK_SPEED = 2.75; // m/s
const JOG_SPEED = 4.9; // m/s
const CARRIAGE_WALK_SPEED = 1.65; // m/s inside passenger carriage
const MOVE_ACCEL_RATE = 9.6; // smooth weighted acceleration factor
const COBBLE_DAMP_RATE = 9.2; // crisp firm cobblestone/wood stopping traction
const SNOW_DAMP_RATE = 6.8; // cushioned powdery snow deceleration
const GROUND_FOLLOW_RATE = 15.0;

const PLAYER_RADIUS = 0.42; // m capsule radius
const PLAYER_RADIUS_SQ = PLAYER_RADIUS * PLAYER_RADIUS;
const PLAYER_HEIGHT = 1.85; // m collision span height
const EYE_HEIGHT = 1.68; // m eye level above feet
const PLAZA_BOUND = 27.5; // m half-extent [-27.5, 27.5]
const COLLISION_PASSES = 3;

// Organic figure-8 stride, head-bob, idle breathing, landing cushion & footsteps
const STRIDE_LENGTH = 1.45; // m per footstep
const HEAD_BOB_VERTICAL_WALK = 0.029; // m
const HEAD_BOB_VERTICAL_JOG = 0.048; // m
const HEAD_BOB_LATERAL_WALK = 0.014; // m
const HEAD_BOB_LATERAL_JOG = 0.021; // m
const HEAD_BOB_ROLL_WALK = 0.0052; // rad subtle stance-foot lean
const HEAD_BOB_ROLL_JOG = 0.0092; // rad
const HEAD_BOB_PITCH_WALK = 0.0032; // rad subtle stride nod
const HEAD_BOB_PITCH_JOG = 0.0055; // rad
const IDLE_BREATH_RATE = 1.48; // rad/s (~4.25s natural winter breath cycle)
const LANDING_SPRING_K = 115.0;
const LANDING_SPRING_DAMP = 18.5;

// Look controls
const MAX_PITCH_RAD = THREE.MathUtils.degToRad(82);
const POINTER_LOCK_SENSITIVITY = 0.0022;
const DRAG_LOOK_SENSITIVITY = 0.0032;
const MAX_POINTER_DELTA = 250;

// Train interaction & carriage deck bounds
const TRAIN_INTERACT_RADIUS = 4.2; // m
const TRAIN_AUTO_BOARD_MAX_SPEED = 1.2; // m/s
const TRAIN_AUTO_BOARD_CHECK_RADIUS = 2.6; // m broadphase reject before 4x4 matrix invert
const CARRIAGE_DECK_HALF_X = 0.6; // m local x in [-0.6, 0.6]
const CARRIAGE_DECK_HALF_Z = 1.4; // m local z in [-1.4, 1.4]
const AUTO_BOARD_FOOTPRINT_X = 0.78;
const AUTO_BOARD_FOOTPRINT_Z = 1.55;
const ALIGHT_REBOARD_COOLDOWN = 1.25; // seconds before auto-boarding can re-trigger

// Interaction raycaster cone threshold
const INTERACT_VIEW_CONE_DOT = 0.55;
const INTERACT_VIEW_CONE_DOT_SQ = INTERACT_VIEW_CONE_DOT * INTERACT_VIEW_CONE_DOT;

// Photo / Cinematic Drone Mode constants
const DRONE_NORMAL_SPEED = 6.2; // m/s
const DRONE_FAST_SPEED = 13.5; // m/s
const DRONE_ACCEL_RATE = 5.6;
const DRONE_DAMP_RATE = 4.8;
const DRONE_BOUND_XZ = 28.0; // m [-28, 28]
const DRONE_MIN_Y = 0.6; // m
const DRONE_MAX_Y = 26.0; // m

const MAX_DT = 0.1;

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

function wrapAnglePi(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export class FirstPersonController {
  private readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;
  private readonly world: LoadedWorld;
  private readonly train: SteamTrainController;
  private readonly callbacks: FirstPersonCallbacks;

  private readonly baseFov: number;

  // Input state
  private readonly keys = new Set<string>();
  private pointerLocked = false;
  private isDragging = false;
  private activePointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;

  // Player physical & orientation state
  private readonly playerPos = new THREE.Vector3();
  private readonly velocity = new THREE.Vector3();
  private playerYaw = 0;
  private playerPitch = 0;
  private currentSpeed = 0;

  // Head-bob, idle breathing, momentum ramp, landing cushion & footstep state
  private headBobEnabled = true;
  private stridePhase = 0;
  private strideAccum = 0;
  private bobWeight = 0;
  private breathTime = 0;
  private moveInputRamp = 0;
  private landingDip = 0;
  private landingVel = 0;
  private prevSampledGroundY = Number.NaN;

  // Rideable train state
  private ridingTrain = false;
  private alightCooldown = 0;
  private readonly carriageLocalOffset = new THREE.Vector3(0, 0.5, 0);
  private carriageFloorLocalY = 0.5;
  private carriageEyeLocalY = 2.05;
  private fallbackCarriageYaw = 0;
  private hasFallbackCarriageYaw = false;

  // Dynamic train interactable targets (reused in place, zero per-frame allocations)
  private readonly trainBoardTarget: InteractableTarget;
  private readonly trainAlightTarget: InteractableTarget;
  private focusedInteractable: InteractableTarget | null = null;
  private focusedPrompt = '';

  // Reusable footstep event payload (zero per-footstep allocations)
  private readonly footstepEvent: FootstepEvent = {
    surface: 'snow',
    position: new THREE.Vector3(),
    speed: 0,
  };

  // Ground sampler cache (avoids GroundSample allocations while stationary/hovering)
  private lastGroundX = Number.NaN;
  private lastGroundZ = Number.NaN;
  private cachedGroundHeight = 0;
  private cachedGroundSurface: FootstepEvent['surface'] = 'snow';
  private lastDroneGroundX = Number.NaN;
  private lastDroneGroundZ = Number.NaN;
  private cachedDroneGroundY = 0;

  // Photo / Cinematic Drone Mode state + cached immutable snapshot (zero per-frame allocations)
  private readonly photoMode: PhotoModeState & { focusDistance: number } = {
    enabled: false,
    focalLength: 35,
    aperture: 2.8,
    focusDistance: 12.5,
  };
  private photoModeSnapshot: PhotoModeState = {
    enabled: false,
    focalLength: 35,
    aperture: 2.8,
  };
  private readonly dronePos = new THREE.Vector3();
  private readonly droneVel = new THREE.Vector3();
  private droneYaw = 0;
  private dronePitch = 0;

  // Deterministic Cinema Capture Mode state
  private cinemaMode = false;
  private savedFov = 62;
  private dofEnabled = false;
  private lastCinemaLookDist = 12.5;

  // Reusable scratch math objects
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpWish = new THREE.Vector3();
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpCamForward = new THREE.Vector3();
  private readonly tmpPlayerCenter = new THREE.Vector3();
  private readonly tmpCarriagePos = new THREE.Vector3();
  private readonly tmpCarriageQuat = new THREE.Quaternion();
  private readonly tmpCarriageInvQuat = new THREE.Quaternion();
  private readonly tmpCarriageMatrix = new THREE.Matrix4();
  private readonly tmpCarriageInvMatrix = new THREE.Matrix4();
  private readonly tmpLocalPos = new THREE.Vector3();
  private readonly tmpLocalMove = new THREE.Vector3();
  private readonly tmpEyePos = new THREE.Vector3();
  private readonly tmpSeatWorld = new THREE.Vector3();
  private readonly tmpAlightPos = new THREE.Vector3();
  private readonly tmpUnitScale = new THREE.Vector3(1, 1, 1);
  private readonly tmpDecomposeScale = new THREE.Vector3();
  private readonly tmpCinemaLookAt = new THREE.Vector3();

  private disposed = false;

  constructor(
    camera: THREE.PerspectiveCamera,
    domElement: HTMLElement,
    world: LoadedWorld,
    train: SteamTrainController,
    callbacks: FirstPersonCallbacks = {},
  ) {
    this.camera = camera;
    this.domElement = domElement;
    this.world = world;
    this.train = train;
    this.callbacks = callbacks;
    this.baseFov = camera.fov;
    this.savedFov = camera.fov;

    this.camera.rotation.order = 'YXZ';

    // Initialize dynamic train interactable descriptors
    this.trainBoardTarget = {
      id: 'train-board',
      kind: 'train-board',
      label: 'Winterbahn Carriage',
      prompt: 'Press E to board the Winterbahn',
      position: new THREE.Vector3(),
      radius: TRAIN_INTERACT_RADIUS,
      object: this.world.trainSockets.carriage,
      meta: { action: 'board' },
    };

    this.trainAlightTarget = {
      id: 'train-alight',
      kind: 'train-board',
      label: 'Winterbahn Carriage',
      prompt: 'Press E to step off the Winterbahn',
      position: new THREE.Vector3(),
      radius: 10,
      object: this.world.trainSockets.carriage,
      meta: { action: 'alight' },
    };

    // Spawn at southern plaza entry (0, groundY, 14.5) looking north-northwest
    // directly at the illuminated 14m Hero Christmas Tree, surrounding stalls, and perimeter train
    const spawnGround = this.world.groundSampler(SPAWN_X, SPAWN_Z).height;
    this.playerPos.set(SPAWN_X, spawnGround, SPAWN_Z);
    this.resolveCollisions(undefined);
    this.playerPos.y = this.world.groundSampler(
      this.playerPos.x,
      this.playerPos.z,
    ).height;

    const treePos = this.world.treePosition;
    const lookTargetX = treePos.x - 0.85;
    const lookTargetY = treePos.y + 4.2;
    const lookTargetZ = treePos.z;

    const dx = lookTargetX - this.playerPos.x;
    const dy = lookTargetY - (this.playerPos.y + EYE_HEIGHT);
    const dz = lookTargetZ - this.playerPos.z;
    const horizDist = Math.hypot(dx, dz);

    // Camera forward at (yaw, pitch) with YXZ is (-sin(yaw)*cos(pitch), sin(pitch), -cos(yaw)*cos(pitch))
    this.playerYaw = Math.atan2(-dx, -dz);
    this.playerPitch = THREE.MathUtils.clamp(
      Math.atan2(dy, Math.max(horizDist, 0.001)),
      -MAX_PITCH_RAD,
      MAX_PITCH_RAD,
    );

    this.dronePos.set(
      this.playerPos.x,
      this.playerPos.y + EYE_HEIGHT,
      this.playerPos.z,
    );
    this.droneYaw = this.playerYaw;
    this.dronePitch = this.playerPitch;

    this.applyPlayerCameraPose(0, 0);
    this.bindEvents();
  }

  public update(dt: number, trainEvent?: TrainFrameEvent): void {
    if (this.disposed) return;

    if (this.cinemaMode) {
      // Scripted cinema camera owns the lens: skip WASD/mouse/drone/gravity/collision overrides
      // while keeping Photo Mode DoF focus distance cleanly synced.
      if (this.dofEnabled || this.photoMode.enabled) {
        this.photoMode.focusDistance = Math.max(0.5, this.photoMode.focusDistance);
      }
      this.setFocusedInteractable(null);
      return;
    }

    const clampedDt = Math.min(Math.max(dt, 0), MAX_DT);
    if (this.alightCooldown > 0) {
      this.alightCooldown = Math.max(0, this.alightCooldown - clampedDt);
    }

    const carriageMatrix = this.resolveCarriageMatrix(trainEvent);
    const carriageDeltaYaw = this.resolveCarriageDeltaYaw(trainEvent);

    if (this.photoMode.enabled) {
      // Keep player body anchored to the train if they activated Photo Mode while riding
      if (this.ridingTrain) {
        this.playerYaw += carriageDeltaYaw;
        this.syncPlayerOnCarriage(carriageMatrix);
      }
      this.updatePhotoDrone(clampedDt);
      this.setFocusedInteractable(null);
      return;
    }

    if (this.ridingTrain) {
      this.updateRidingTrain(clampedDt, carriageMatrix, carriageDeltaYaw);
    } else {
      this.updateWalking(clampedDt, trainEvent, carriageMatrix);
    }

    this.updateInteractableFocus();
  }

  public lock(): void {
    if (this.disposed) return;
    try {
      const maybePromise = this.domElement.requestPointerLock?.() as unknown as
        | Promise<void>
        | undefined;
      if (maybePromise && typeof maybePromise.catch === 'function') {
        maybePromise.catch(() => {
          // Ignore browser pointer lock rejection (e.g., user escaped recently)
        });
      }
    } catch {
      // Fallback click-drag look remains active when PointerLock is unavailable
    }
  }

  public unlock(): void {
    if (this.disposed) return;
    if (document.pointerLockElement === this.domElement) {
      document.exitPointerLock?.();
    }
  }

  public isLocked(): boolean {
    return this.pointerLocked;
  }

  public toggleHeadBob(): boolean {
    this.headBobEnabled = !this.headBobEnabled;
    this.callbacks.onHeadBobChange?.(this.headBobEnabled);
    return this.headBobEnabled;
  }

  public setHeadBobEnabled(enabled: boolean): void {
    if (this.headBobEnabled === enabled) return;
    this.headBobEnabled = enabled;
    this.callbacks.onHeadBobChange?.(this.headBobEnabled);
  }

  public isHeadBobEnabled(): boolean {
    return this.headBobEnabled;
  }

  public getFocusedInteractable(): InteractableTarget | null {
    return this.focusedInteractable;
  }

  public triggerInteract(): boolean {
    if (this.disposed || this.photoMode.enabled) return false;

    const target = this.focusedInteractable;
    if (!target) {
      if (this.ridingTrain) {
        return this.alightTrain();
      }
      return false;
    }

    if (target.kind === 'train-board') {
      if (this.ridingTrain || target.id === 'train-alight') {
        return this.alightTrain();
      }
      return this.boardTrain();
    }

    this.callbacks.onInteract?.(target);
    return true;
  }

  public isRidingTrain(): boolean {
    return this.ridingTrain;
  }

  public boardTrain(initialLocalOffset?: THREE.Vector3): boolean {
    if (this.disposed || this.ridingTrain) return false;

    const carriageMatrix = this.resolveCarriageMatrix(undefined);
    this.tmpCarriageInvMatrix.copy(carriageMatrix).invert();

    // Compute seat/deck local reference height inside the carriage
    this.train.getCarriageBoardingPosition(this.tmpSeatWorld);
    this.tmpLocalPos
      .copy(this.tmpSeatWorld)
      .applyMatrix4(this.tmpCarriageInvMatrix);

    const seatLocalY = this.tmpLocalPos.y;
    if (seatLocalY >= 1.45) {
      // passengerSeat already marks eye level
      this.carriageFloorLocalY = Math.max(0.5, seatLocalY - 1.3);
      this.carriageEyeLocalY = Math.min(seatLocalY, 1.95);
    } else if (seatLocalY >= 0.85) {
      // passengerSeat marks bench/cushion height (e.g. 1.05m under arched 2.23m canopy roof)
      this.carriageFloorLocalY = Math.max(0.55, seatLocalY - 0.45);
      this.carriageEyeLocalY = Math.min(seatLocalY + 0.82, 1.95);
    } else if (seatLocalY >= 0.2) {
      // passengerSeat marks floor deck level (e.g. 0.55m - 0.70m)
      this.carriageFloorLocalY = seatLocalY;
      this.carriageEyeLocalY = Math.min(seatLocalY + 1.35, 1.95);
    } else {
      this.carriageFloorLocalY = 0.58;
      this.carriageEyeLocalY = 1.9;
    }

    const startX = initialLocalOffset
      ? THREE.MathUtils.clamp(
          initialLocalOffset.x,
          -CARRIAGE_DECK_HALF_X,
          CARRIAGE_DECK_HALF_X,
        )
      : THREE.MathUtils.clamp(
          this.tmpLocalPos.x,
          -CARRIAGE_DECK_HALF_X,
          CARRIAGE_DECK_HALF_X,
        );
    const startZ = initialLocalOffset
      ? THREE.MathUtils.clamp(
          initialLocalOffset.z,
          -CARRIAGE_DECK_HALF_Z,
          CARRIAGE_DECK_HALF_Z,
        )
      : THREE.MathUtils.clamp(
          this.tmpLocalPos.z,
          -CARRIAGE_DECK_HALF_Z,
          CARRIAGE_DECK_HALF_Z,
        );

    this.carriageLocalOffset.set(startX, this.carriageFloorLocalY, startZ);
    this.ridingTrain = true;
    this.velocity.set(0, 0, 0);
    this.currentSpeed = 0;
    this.bobWeight = 0;
    this.strideAccum = 0;

    this.syncPlayerOnCarriage(carriageMatrix);
    if (!this.photoMode.enabled) {
      this.applyCarriageCameraPose(carriageMatrix, 0, 0);
    }

    this.callbacks.onRideChange?.(true);
    this.updateInteractableFocus();
    return true;
  }

  public alightTrain(): boolean {
    if (this.disposed || !this.ridingTrain) return false;

    this.ridingTrain = false;
    this.alightCooldown = ALIGHT_REBOARD_COOLDOWN;

    this.train.getCarriageAlightPosition(this.tmpAlightPos);
    this.tmpAlightPos.x = THREE.MathUtils.clamp(
      this.tmpAlightPos.x,
      -PLAZA_BOUND,
      PLAZA_BOUND,
    );
    this.tmpAlightPos.z = THREE.MathUtils.clamp(
      this.tmpAlightPos.z,
      -PLAZA_BOUND,
      PLAZA_BOUND,
    );

    const groundY = this.world.groundSampler(
      this.tmpAlightPos.x,
      this.tmpAlightPos.z,
    ).height;
    this.playerPos.set(this.tmpAlightPos.x, groundY, this.tmpAlightPos.z);

    // Ensure alighting mid-loop never places the player inside a static prop or stall
    this.resolveCollisions(undefined);
    this.playerPos.y = this.world.groundSampler(
      this.playerPos.x,
      this.playerPos.z,
    ).height;

    this.velocity.set(0, 0, 0);
    this.currentSpeed = 0;
    this.bobWeight = 0;
    this.strideAccum = 0;
    this.moveInputRamp = 0;
    this.prevSampledGroundY = this.playerPos.y;
    // Tactile landing weight cushion when stepping off the Winterbahn carriage onto snow
    this.landingDip = 0;
    this.landingVel = this.headBobEnabled ? -0.34 : 0;

    if (!this.photoMode.enabled) {
      this.applyPlayerCameraPose(0, 0, 0, 0);
    }

    this.callbacks.onRideChange?.(false);
    this.updateInteractableFocus();
    return true;
  }

  public togglePhotoMode(): PhotoModeState {
    return this.setPhotoModeEnabled(!this.photoMode.enabled);
  }

  public setPhotoModeEnabled(enabled: boolean): PhotoModeState {
    if (this.disposed || this.photoMode.enabled === enabled) {
      return this.getPhotoModeState();
    }

    this.photoMode.enabled = enabled;

    if (enabled) {
      // Detach smoothly from current player camera pose into 6-DOF drone airspace
      this.velocity.set(0, 0, 0);
      this.dronePos.copy(this.camera.position);
      const minY = Math.max(
        DRONE_MIN_Y,
        this.world.groundSampler(this.dronePos.x, this.dronePos.z).height +
          0.55,
      );
      this.dronePos.x = THREE.MathUtils.clamp(
        this.dronePos.x,
        -DRONE_BOUND_XZ,
        DRONE_BOUND_XZ,
      );
      this.dronePos.z = THREE.MathUtils.clamp(
        this.dronePos.z,
        -DRONE_BOUND_XZ,
        DRONE_BOUND_XZ,
      );
      this.dronePos.y = THREE.MathUtils.clamp(
        this.dronePos.y,
        minY,
        DRONE_MAX_Y,
      );
      this.droneVel.set(0, 0, 0);
      this.droneYaw = this.playerYaw;
      this.dronePitch = this.playerPitch;

      this.applyFocalLengthToCamera(this.photoMode.focalLength);
      this.setFocusedInteractable(null);
    } else {
      // Seamlessly restore player eye pose and normal FOV
      this.droneVel.set(0, 0, 0);
      this.camera.fov = this.baseFov;
      this.camera.updateProjectionMatrix();

      if (this.ridingTrain) {
        const carriageMatrix = this.resolveCarriageMatrix(undefined);
        this.syncPlayerOnCarriage(carriageMatrix);
        this.applyCarriageCameraPose(carriageMatrix, 0, 0);
      } else {
        this.applyPlayerCameraPose(0, 0);
      }

      this.updateInteractableFocus();
    }

    this.refreshPhotoModeSnapshot();
    this.callbacks.onPhotoModeChange?.(this.photoModeSnapshot);
    return this.photoModeSnapshot;
  }

  public getPhotoModeState(): PhotoModeState {
    return this.photoModeSnapshot;
  }

  public setFocalLength(mm: FocalLengthMm): void {
    this.photoMode.focalLength = mm;
    this.refreshPhotoModeSnapshot();
    this.applyFocalLengthToCamera(mm);
    this.callbacks.onPhotoModeChange?.(this.photoModeSnapshot);
  }

  public setAperture(fStop: ApertureFStop): void {
    this.photoMode.aperture = fStop;
    this.refreshPhotoModeSnapshot();
    this.callbacks.onPhotoModeChange?.(this.photoModeSnapshot);
  }

  public enableDof(enabled: boolean): void {
    this.dofEnabled = enabled;
    if (enabled && this.cinemaMode && this.lastCinemaLookDist > 0) {
      this.photoMode.focusDistance = this.lastCinemaLookDist;
    }
  }

  public isDofEnabled(): boolean {
    return this.dofEnabled;
  }

  public setFocusDistance(dist: number): void {
    if (!Number.isFinite(dist)) return;
    this.photoMode.focusDistance = Math.max(0.5, dist);
  }

  public getFocusDistance(): number {
    return this.photoMode.focusDistance;
  }

  public isCinemaMode(): boolean {
    return this.cinemaMode;
  }

  public setCinemaMode(enabled: boolean): void {
    if (this.disposed) return;

    if (enabled) {
      this.unlock();
      this.keys.clear();
      this.isDragging = false;
      this.activePointerId = null;
      this.velocity.set(0, 0, 0);
      this.droneVel.set(0, 0, 0);
      this.currentSpeed = 0;
      this.setFocusedInteractable(null);

      if (!this.cinemaMode) {
        this.savedFov = this.camera.fov;
      }
      this.cinemaMode = true;
      return;
    }

    if (!this.cinemaMode) return;
    this.cinemaMode = false;
    this.camera.fov = this.savedFov;
    this.camera.updateProjectionMatrix();
  }

  public setCinemaCameraPose(
    pos: [number, number, number],
    lookAt: [number, number, number],
    fovDeg?: number,
  ): void {
    if (this.disposed) return;

    this.camera.position.set(pos[0], pos[1], pos[2]);
    this.tmpCinemaLookAt.set(lookAt[0], lookAt[1], lookAt[2]);
    this.camera.lookAt(this.tmpCinemaLookAt);

    // Sync playerPos so proximity-triggered breath wisps, soundscape & Santa tracking
    // respond naturally to the cinema lens position.
    this.playerPos.set(pos[0], Math.max(0, pos[1] - EYE_HEIGHT), pos[2]);

    const lookDist = Math.max(
      0.5,
      Math.hypot(
        lookAt[0] - pos[0],
        lookAt[1] - pos[1],
        lookAt[2] - pos[2],
      ),
    );
    this.lastCinemaLookDist = lookDist;
    if (this.dofEnabled || this.photoMode.enabled) {
      this.photoMode.focusDistance = lookDist;
    }

    if (fovDeg !== undefined && Math.abs(this.camera.fov - fovDeg) > 0.01) {
      this.camera.fov = fovDeg;
      this.camera.updateProjectionMatrix();
    }

    this.camera.updateMatrixWorld();
  }

  private refreshPhotoModeSnapshot(): void {
    this.photoModeSnapshot = {
      enabled: this.photoMode.enabled,
      focalLength: this.photoMode.focalLength,
      aperture: this.photoMode.aperture,
    };
  }

  private sampleGroundCached(x: number, z: number): void {
    if (x === this.lastGroundX && z === this.lastGroundZ) return;
    const sample = this.world.groundSampler(x, z);
    this.lastGroundX = x;
    this.lastGroundZ = z;
    this.cachedGroundHeight = sample.height;
    this.cachedGroundSurface = sample.surface;
  }

  private sampleDroneGroundCached(x: number, z: number): number {
    if (x !== this.lastDroneGroundX || z !== this.lastDroneGroundZ) {
      this.cachedDroneGroundY = this.world.groundSampler(x, z).height;
      this.lastDroneGroundX = x;
      this.lastDroneGroundZ = z;
    }
    return this.cachedDroneGroundY;
  }

  public getPosition(out = new THREE.Vector3()): THREE.Vector3 {
    return out.copy(this.playerPos);
  }

  public getCameraForward(out = new THREE.Vector3()): THREE.Vector3 {
    this.camera.getWorldDirection(out);
    return out;
  }

  public getSpeed(): number {
    return this.currentSpeed;
  }

  public teleport(x: number, z: number, yaw?: number): void {
    if (this.ridingTrain) {
      this.ridingTrain = false;
      this.callbacks.onRideChange?.(false);
    }
    const clampedX = THREE.MathUtils.clamp(x, -PLAZA_BOUND, PLAZA_BOUND);
    const clampedZ = THREE.MathUtils.clamp(z, -PLAZA_BOUND, PLAZA_BOUND);
    const groundY = this.world.groundSampler(clampedX, clampedZ).height;
    this.playerPos.set(clampedX, groundY, clampedZ);
    this.velocity.set(0, 0, 0);
    this.currentSpeed = 0;
    if (yaw !== undefined) {
      this.playerYaw = yaw;
    }
    this.resolveCollisions(undefined);
    this.playerPos.y = this.world.groundSampler(
      this.playerPos.x,
      this.playerPos.z,
    ).height;
    if (!this.photoMode.enabled) {
      this.applyPlayerCameraPose(0, 0);
    }
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unbindEvents();
    if (document.pointerLockElement === this.domElement) {
      document.exitPointerLock?.();
    }
    this.keys.clear();
    this.isDragging = false;
    this.activePointerId = null;
    this.pointerLocked = false;
  }

  private applyFocalLengthToCamera(mm: FocalLengthMm): void {
    // Exact 35mm full-frame vertical FOV: 2 * atan(sensorHeight / (2 * f))
    const verticalFovDeg = (2 * Math.atan(24 / (2 * mm)) * 180) / Math.PI;
    this.camera.fov = verticalFovDeg;
    this.camera.updateProjectionMatrix();
  }

  private updateWalking(
    dt: number,
    trainEvent: TrainFrameEvent | undefined,
    carriageMatrix: THREE.Matrix4,
  ): void {
    let moveForward = 0;
    let moveRight = 0;
    let sprinting = false;
    if (this.keys.size > 0) {
      moveForward =
        (this.keys.has('KeyW') || this.keys.has('ArrowUp') ? 1 : 0) -
        (this.keys.has('KeyS') || this.keys.has('ArrowDown') ? 1 : 0);
      moveRight =
        (this.keys.has('KeyD') || this.keys.has('ArrowRight') ? 1 : 0) -
        (this.keys.has('KeyA') || this.keys.has('ArrowLeft') ? 1 : 0);
      sprinting =
        this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    }

    const hasInput = moveForward !== 0 || moveRight !== 0;
    if (hasInput) {
      // Smooth ease-in momentum ramp over the initial ~0.18s so first steps feel grounded & weighted
      this.moveInputRamp = Math.min(1, this.moveInputRamp + dt * 5.6);
      const rampEase =
        this.moveInputRamp * this.moveInputRamp * (3 - 2 * this.moveInputRamp);

      // Horizontal forward and right unit vectors from playerYaw
      const sinYaw = Math.sin(this.playerYaw);
      const cosYaw = Math.cos(this.playerYaw);
      this.tmpForward.set(-sinYaw, 0, -cosYaw);
      this.tmpRight.set(cosYaw, 0, -sinYaw);

      this.tmpWish
        .set(0, 0, 0)
        .addScaledVector(this.tmpForward, moveForward)
        .addScaledVector(this.tmpRight, moveRight);

      const targetSpeed = (sprinting ? JOG_SPEED : WALK_SPEED) * (0.35 + 0.65 * rampEase);
      this.tmpWish.normalize().multiplyScalar(targetSpeed);
    } else {
      this.moveInputRamp = Math.max(0, this.moveInputRamp - dt * 7.0);
      this.tmpWish.set(0, 0, 0);
    }

    // Surface-aware exponential acceleration & deceleration (crisp cobbles vs cushioned powdery snow)
    const dampRate =
      this.cachedGroundSurface === 'cobblestone' || this.cachedGroundSurface === 'wood'
        ? COBBLE_DAMP_RATE
        : SNOW_DAMP_RATE;
    const rate = hasInput ? MOVE_ACCEL_RATE : dampRate;
    const alpha = 1 - Math.exp(-rate * dt);
    this.velocity.x += (this.tmpWish.x - this.velocity.x) * alpha;
    this.velocity.z += (this.tmpWish.z - this.velocity.z) * alpha;

    if (!hasInput && this.velocity.x * this.velocity.x + this.velocity.z * this.velocity.z < 1e-4) {
      this.velocity.x = 0;
      this.velocity.z = 0;
    }

    const prevX = this.playerPos.x;
    const prevZ = this.playerPos.z;
    const targetX = prevX + this.velocity.x * dt;
    const targetZ = prevZ + this.velocity.z * dt;

    this.playerPos.x = targetX;
    this.playerPos.z = targetZ;

    // Iterative capsule sliding collision resolution (early exits when clear)
    this.resolveCollisions(trainEvent);

    // Cancel velocity pushing into resolved walls for butter-smooth sliding
    const pushX = this.playerPos.x - targetX;
    const pushZ = this.playerPos.z - targetZ;
    const pushLenSq = pushX * pushX + pushZ * pushZ;
    if (pushLenSq > 1e-8) {
      const invLen = 1 / Math.sqrt(pushLenSq);
      const nx = pushX * invLen;
      const nz = pushZ * invLen;
      const vn = this.velocity.x * nx + this.velocity.z * nz;
      if (vn < 0) {
        this.velocity.x -= vn * nx;
        this.velocity.z -= vn * nz;
      }
    }

    // Check auto-boarding when stepping directly into the carriage floor while slow/stopped
    // Broadphase distance check avoids 4x4 matrix inversion when away from carriage
    if (
      this.alightCooldown <= 0 &&
      this.train.getCurrentSpeed() < TRAIN_AUTO_BOARD_MAX_SPEED &&
      this.train.isNearCarriage(this.playerPos, TRAIN_AUTO_BOARD_CHECK_RADIUS)
    ) {
      this.tmpCarriageInvMatrix.copy(carriageMatrix).invert();
      this.tmpLocalPos
        .copy(this.playerPos)
        .applyMatrix4(this.tmpCarriageInvMatrix);
      if (
        Math.abs(this.tmpLocalPos.x) <= AUTO_BOARD_FOOTPRINT_X &&
        Math.abs(this.tmpLocalPos.z) <= AUTO_BOARD_FOOTPRINT_Z
      ) {
        this.boardTrain(this.tmpLocalPos);
        return;
      }
    }

    // Smoothly follow cached sampled ground height & detect step-downs for landing weight cushion
    this.sampleGroundCached(this.playerPos.x, this.playerPos.z);
    if (!Number.isNaN(this.prevSampledGroundY)) {
      const groundDelta = this.cachedGroundHeight - this.prevSampledGroundY;
      if (groundDelta < -0.025 && this.headBobEnabled) {
        // Inject gentle proportional knee-cushion velocity when stepping down drifts/curbs
        this.landingVel = Math.max(
          -0.42,
          this.landingVel + Math.max(-0.22, groundDelta * 2.2),
        );
      }
    }
    this.prevSampledGroundY = this.cachedGroundHeight;

    const groundAlpha = 1 - Math.exp(-GROUND_FOLLOW_RATE * dt);
    this.playerPos.y += (this.cachedGroundHeight - this.playerPos.y) * groundAlpha;

    // Integrate critically-damped landing weight cushion spring
    if (
      this.headBobEnabled &&
      (Math.abs(this.landingDip) > 1e-5 || Math.abs(this.landingVel) > 1e-5)
    ) {
      const accel =
        -LANDING_SPRING_K * this.landingDip - LANDING_SPRING_DAMP * this.landingVel;
      this.landingVel += accel * dt;
      this.landingDip = THREE.MathUtils.clamp(
        this.landingDip + this.landingVel * dt,
        -0.058,
        0.014,
      );
      if (Math.abs(this.landingDip) < 1e-4 && Math.abs(this.landingVel) < 1e-4) {
        this.landingDip = 0;
        this.landingVel = 0;
      }
    } else {
      this.landingDip = 0;
      this.landingVel = 0;
    }

    // Measure actual horizontal travel for footsteps & organic figure-8 head-bob
    const stepDx = this.playerPos.x - prevX;
    const stepDz = this.playerPos.z - prevZ;
    const actualDistSq = stepDx * stepDx + stepDz * stepDz;
    const actualDist = actualDistSq > 1e-10 ? Math.sqrt(actualDistSq) : 0;
    const actualSpeed = dt > 1e-5 ? actualDist / dt : 0;
    this.currentSpeed = actualSpeed;

    // Surface-aware footsteps every ~1.45m stride synchronized with figure-8 heel-strike valley
    if (actualDist > 1e-5) {
      this.stridePhase += (actualDist / STRIDE_LENGTH) * Math.PI;
      this.strideAccum += actualDist;
      if (this.strideAccum >= STRIDE_LENGTH) {
        this.strideAccum %= STRIDE_LENGTH;
        if (this.callbacks.onFootstep) {
          this.footstepEvent.surface = this.cachedGroundSurface;
          this.footstepEvent.position.copy(this.playerPos);
          this.footstepEvent.speed = actualSpeed;
          this.callbacks.onFootstep(this.footstepEvent);
        }
      }
    }

    // Smoothly crossfade between organic figure-8 walking gait and gentle idle breathing sway
    this.breathTime += dt;
    const targetBobWeight = this.headBobEnabled
      ? THREE.MathUtils.clamp(actualSpeed / WALK_SPEED, 0, 1.32)
      : 0;
    const bobAlpha = 1 - Math.exp(-8.5 * dt);
    this.bobWeight += (targetBobWeight - this.bobWeight) * bobAlpha;

    const sprintBlend = THREE.MathUtils.clamp(
      (actualSpeed - WALK_SPEED) / Math.max(JOG_SPEED - WALK_SPEED, 0.1),
      0,
      1,
    );
    const bobAmpY = THREE.MathUtils.lerp(
      HEAD_BOB_VERTICAL_WALK,
      HEAD_BOB_VERTICAL_JOG,
      sprintBlend,
    );
    const bobAmpX = THREE.MathUtils.lerp(
      HEAD_BOB_LATERAL_WALK,
      HEAD_BOB_LATERAL_JOG,
      sprintBlend,
    );
    const bobAmpRoll = THREE.MathUtils.lerp(
      HEAD_BOB_ROLL_WALK,
      HEAD_BOB_ROLL_JOG,
      sprintBlend,
    );
    const bobAmpPitch = THREE.MathUtils.lerp(
      HEAD_BOB_PITCH_WALK,
      HEAD_BOB_PITCH_JOG,
      sprintBlend,
    );

    // Natural asymmetric vertical gait (cushioned heel-strike trough + smooth mid-stance rise)
    const verticalWave =
      Math.sin(this.stridePhase * 2 - Math.PI * 0.5) +
      0.14 * Math.sin(this.stridePhase * 4 - Math.PI * 0.5);
    const walkBobY = verticalWave * bobAmpY * this.bobWeight;
    const walkBobX = Math.sin(this.stridePhase) * bobAmpX * this.bobWeight;
    const walkRoll = -Math.cos(this.stridePhase) * bobAmpRoll * this.bobWeight;
    const walkPitch = Math.sin(this.stridePhase * 2) * bobAmpPitch * this.bobWeight;

    // Gentle calm breathing sway fading smoothly in when idle (disabled when headBobEnabled is false)
    const idleWeight = this.headBobEnabled
      ? Math.max(0, 1 - this.bobWeight * 1.45)
      : 0;
    const breathRad = this.breathTime * IDLE_BREATH_RATE;
    const breathY = Math.sin(breathRad) * 0.0042 * idleWeight;
    const breathX = Math.sin(breathRad * 0.5 + 0.7) * 0.0018 * idleWeight;
    const breathPitch = Math.sin(breathRad - 0.35) * 0.0009 * idleWeight;
    const breathRoll = Math.cos(breathRad * 0.5) * 0.0007 * idleWeight;

    const totalBobX = walkBobX + breathX;
    const totalBobY = walkBobY + breathY + this.landingDip;
    const totalPitchOffset = walkPitch + breathPitch + this.landingDip * 0.35;
    const totalRoll = walkRoll + breathRoll;

    this.applyPlayerCameraPose(totalBobX, totalBobY, totalPitchOffset, totalRoll);
  }

  private updateRidingTrain(
    dt: number,
    carriageMatrix: THREE.Matrix4,
    carriageDeltaYaw: number,
  ): void {
    // Rotate look yaw with carriage curvature around the market loop
    this.playerYaw += carriageDeltaYaw;

    // Allow small steps within the wooden carriage deck rails
    let moveForward = 0;
    let moveRight = 0;
    if (this.keys.size > 0) {
      moveForward =
        (this.keys.has('KeyW') || this.keys.has('ArrowUp') ? 1 : 0) -
        (this.keys.has('KeyS') || this.keys.has('ArrowDown') ? 1 : 0);
      moveRight =
        (this.keys.has('KeyD') || this.keys.has('ArrowRight') ? 1 : 0) -
        (this.keys.has('KeyA') || this.keys.has('ArrowLeft') ? 1 : 0);
    }

    let localStepDist = 0;
    if (moveForward !== 0 || moveRight !== 0) {
      const sinYaw = Math.sin(this.playerYaw);
      const cosYaw = Math.cos(this.playerYaw);
      this.tmpForward.set(-sinYaw, 0, -cosYaw);
      this.tmpRight.set(cosYaw, 0, -sinYaw);

      this.tmpWish
        .set(0, 0, 0)
        .addScaledVector(this.tmpForward, moveForward)
        .addScaledVector(this.tmpRight, moveRight)
        .normalize()
        .multiplyScalar(CARRIAGE_WALK_SPEED * dt);

      // Rotate desired world-horizontal step into carriage local XZ frame
      carriageMatrix.decompose(
        this.tmpCarriagePos,
        this.tmpCarriageQuat,
        this.tmpDecomposeScale,
      );
      this.tmpCarriageInvQuat.copy(this.tmpCarriageQuat).invert();
      this.tmpLocalMove
        .copy(this.tmpWish)
        .applyQuaternion(this.tmpCarriageInvQuat);

      const prevLocalX = this.carriageLocalOffset.x;
      const prevLocalZ = this.carriageLocalOffset.z;

      this.carriageLocalOffset.x = THREE.MathUtils.clamp(
        prevLocalX + this.tmpLocalMove.x,
        -CARRIAGE_DECK_HALF_X,
        CARRIAGE_DECK_HALF_X,
      );
      this.carriageLocalOffset.z = THREE.MathUtils.clamp(
        prevLocalZ + this.tmpLocalMove.z,
        -CARRIAGE_DECK_HALF_Z,
        CARRIAGE_DECK_HALF_Z,
      );

      localStepDist = Math.hypot(
        this.carriageLocalOffset.x - prevLocalX,
        this.carriageLocalOffset.z - prevLocalZ,
      );
    }

    // Transform local carriage coordinates cleanly through carriageMatrixWorld
    this.syncPlayerOnCarriage(carriageMatrix);

    const localSpeed = dt > 1e-5 ? localStepDist / dt : 0;
    this.currentSpeed = this.train.getCurrentSpeed();

    // Wooden plank footsteps when pacing inside the carriage (zero allocations)
    if (localStepDist > 1e-5) {
      this.stridePhase += (localStepDist / STRIDE_LENGTH) * Math.PI;
      this.strideAccum += localStepDist;
      if (this.strideAccum >= STRIDE_LENGTH) {
        this.strideAccum %= STRIDE_LENGTH;
        if (this.callbacks.onFootstep) {
          this.footstepEvent.surface = 'wood';
          this.footstepEvent.position.copy(this.playerPos);
          this.footstepEvent.speed = localSpeed;
          this.callbacks.onFootstep(this.footstepEvent);
        }
      }
    }

    // Subtle figure-8 head-bob from pacing inside the carriage + gentle idle breath
    this.breathTime += dt;
    const targetBob = this.headBobEnabled
      ? THREE.MathUtils.clamp(localSpeed / WALK_SPEED, 0, 0.7)
      : 0;
    const bobAlpha = 1 - Math.exp(-9.0 * dt);
    this.bobWeight += (targetBob - this.bobWeight) * bobAlpha;

    const idleWeight = this.headBobEnabled
      ? Math.max(0, 1 - this.bobWeight * 1.6)
      : 0;
    const breathY = Math.sin(this.breathTime * IDLE_BREATH_RATE) * 0.0032 * idleWeight;
    const bobY =
      Math.sin(this.stridePhase * 2 - Math.PI * 0.5) *
        HEAD_BOB_VERTICAL_WALK *
        0.65 *
        this.bobWeight +
      breathY;
    const bobX =
      Math.sin(this.stridePhase) * HEAD_BOB_LATERAL_WALK * 0.65 * this.bobWeight;

    this.applyCarriageCameraPose(carriageMatrix, bobX, bobY);
  }

  private updatePhotoDrone(dt: number): void {
    let moveForward = 0;
    let moveRight = 0;
    let moveUp = 0;
    let fast = false;
    if (this.keys.size > 0) {
      moveForward =
        (this.keys.has('KeyW') || this.keys.has('ArrowUp') ? 1 : 0) -
        (this.keys.has('KeyS') || this.keys.has('ArrowDown') ? 1 : 0);
      moveRight =
        (this.keys.has('KeyD') || this.keys.has('ArrowRight') ? 1 : 0) -
        (this.keys.has('KeyA') || this.keys.has('ArrowLeft') ? 1 : 0);
      moveUp =
        (this.keys.has('Space') || this.keys.has('KeyE') ? 1 : 0) -
        (this.keys.has('KeyQ') ||
        this.keys.has('ControlLeft') ||
        this.keys.has('ControlRight')
          ? 1
          : 0);
      fast = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    }

    const hasInput = moveForward !== 0 || moveRight !== 0 || moveUp !== 0;
    if (hasInput) {
      // Full 6-DOF drone forward from (dronePitch, droneYaw), horizontal right, and world vertical
      const cosPitch = Math.cos(this.dronePitch);
      const sinPitch = Math.sin(this.dronePitch);
      const sinYaw = Math.sin(this.droneYaw);
      const cosYaw = Math.cos(this.droneYaw);

      this.tmpForward.set(-sinYaw * cosPitch, sinPitch, -cosYaw * cosPitch);
      this.tmpRight.set(cosYaw, 0, -sinYaw);

      this.tmpWish
        .set(0, moveUp, 0)
        .addScaledVector(this.tmpForward, moveForward)
        .addScaledVector(this.tmpRight, moveRight);

      const maxSpeed = fast ? DRONE_FAST_SPEED : DRONE_NORMAL_SPEED;
      if (this.tmpWish.lengthSq() > 1) {
        this.tmpWish.normalize();
      }
      this.tmpWish.multiplyScalar(maxSpeed);
    } else {
      this.tmpWish.set(0, 0, 0);
    }

    const rate = hasInput ? DRONE_ACCEL_RATE : DRONE_DAMP_RATE;
    const alpha = 1 - Math.exp(-rate * dt);
    this.droneVel.lerp(this.tmpWish, alpha);

    if (!hasInput && this.droneVel.lengthSq() < 1e-5) {
      this.droneVel.set(0, 0, 0);
    }

    this.dronePos.addScaledVector(this.droneVel, dt);

    // Clamp to market airspace: x,z in [-28, 28], y in [0.6, 26] (and above snow ground)
    const clampedX = THREE.MathUtils.clamp(
      this.dronePos.x,
      -DRONE_BOUND_XZ,
      DRONE_BOUND_XZ,
    );
    const clampedZ = THREE.MathUtils.clamp(
      this.dronePos.z,
      -DRONE_BOUND_XZ,
      DRONE_BOUND_XZ,
    );
    if (clampedX !== this.dronePos.x) {
      this.dronePos.x = clampedX;
      this.droneVel.x = 0;
    }
    if (clampedZ !== this.dronePos.z) {
      this.dronePos.z = clampedZ;
      this.droneVel.z = 0;
    }

    const groundMinY = Math.max(
      DRONE_MIN_Y,
      this.sampleDroneGroundCached(this.dronePos.x, this.dronePos.z) + 0.55,
    );
    const clampedY = THREE.MathUtils.clamp(
      this.dronePos.y,
      groundMinY,
      DRONE_MAX_Y,
    );
    if (clampedY !== this.dronePos.y) {
      this.dronePos.y = clampedY;
      this.droneVel.y = 0;
    }

    this.currentSpeed = this.droneVel.length();
    this.camera.position.copy(this.dronePos);
    this.camera.rotation.set(this.dronePitch, this.droneYaw, 0);
  }

  private resolveCollisions(trainEvent: TrainFrameEvent | undefined): void {
    const staticColliders = this.world.colliders;
    const staticCount = staticColliders.length;
    const movingColliders = trainEvent?.movingColliders;
    const movingCount = movingColliders ? movingColliders.length : 0;
    const skipCarriageCollider =
      this.ridingTrain ||
      (this.alightCooldown <= 0 &&
        this.train.getCurrentSpeed() < TRAIN_AUTO_BOARD_MAX_SPEED);

    for (let pass = 0; pass < COLLISION_PASSES; pass++) {
      let resolvedAny = false;

      for (let i = 0; i < staticCount; i++) {
        if (this.resolveSingleCollider(staticColliders[i])) {
          resolvedAny = true;
        }
      }

      for (let i = 0; i < movingCount; i++) {
        const col = movingColliders![i];
        if (
          skipCarriageCollider &&
          (col.id === 'train-carriage' || col.id.includes('carriage'))
        ) {
          continue;
        }
        if (this.resolveSingleCollider(col)) {
          resolvedAny = true;
        }
      }

      // Enforce outer perimeter plaza bounds [-27.5, 27.5]
      const x = this.playerPos.x;
      if (x < -PLAZA_BOUND) {
        this.playerPos.x = -PLAZA_BOUND;
        resolvedAny = true;
      } else if (x > PLAZA_BOUND) {
        this.playerPos.x = PLAZA_BOUND;
        resolvedAny = true;
      }

      const z = this.playerPos.z;
      if (z < -PLAZA_BOUND) {
        this.playerPos.z = -PLAZA_BOUND;
        resolvedAny = true;
      } else if (z > PLAZA_BOUND) {
        this.playerPos.z = PLAZA_BOUND;
        resolvedAny = true;
      }

      // Early exit: if nothing moved on this pass, subsequent passes are guaranteed no-ops
      if (!resolvedAny) break;
    }
  }

  private resolveSingleCollider(collider: StaticCollider): boolean {
    const px = this.playerPos.x;
    const py = this.playerPos.y;
    const pz = this.playerPos.z;
    const playerTop = py + PLAYER_HEIGHT;

    if (collider.kind === 'box') {
      const min = collider.min;
      const max = collider.max;
      if (!min || !max) return false;

      // Fast expanded-AABB early reject in X, Z, and Y before any clamping or Math.sqrt
      if (
        px < min.x - PLAYER_RADIUS ||
        px > max.x + PLAYER_RADIUS ||
        pz < min.z - PLAYER_RADIUS ||
        pz > max.z + PLAYER_RADIUS ||
        max.y < py + 0.1 ||
        min.y > playerTop
      ) {
        return false;
      }

      const closestX = px < min.x ? min.x : px > max.x ? max.x : px;
      const closestZ = pz < min.z ? min.z : pz > max.z ? max.z : pz;
      const dx = px - closestX;
      const dz = pz - closestZ;
      const distSq = dx * dx + dz * dz;

      if (distSq >= PLAYER_RADIUS_SQ) return false;

      if (distSq > 1e-10) {
        const dist = Math.sqrt(distSq);
        const scale = (PLAYER_RADIUS - dist) / dist;
        this.playerPos.x = px + dx * scale;
        this.playerPos.z = pz + dz * scale;
        return true;
      }

      // Capsule center is inside AABB: eject along shallowest face
      const penLeft = px - min.x;
      const penRight = max.x - px;
      const penBack = pz - min.z;
      const penFront = max.z - pz;
      const minPen = Math.min(penLeft, penRight, penBack, penFront);

      if (minPen === penLeft) {
        this.playerPos.x = min.x - PLAYER_RADIUS;
      } else if (minPen === penRight) {
        this.playerPos.x = max.x + PLAYER_RADIUS;
      } else if (minPen === penBack) {
        this.playerPos.z = min.z - PLAYER_RADIUS;
      } else {
        this.playerPos.z = max.z + PLAYER_RADIUS;
      }
      return true;
    }

    if (collider.kind === 'cylinder') {
      const center = collider.center;
      const radius = collider.radius;
      if (!center || radius === undefined || radius <= 0) return false;

      // Fast 1D axis distance early reject before Y check or Math.sqrt
      const minDist = PLAYER_RADIUS + radius;
      const dx = px - center.x;
      if (dx > minDist || dx < -minDist) return false;
      const dz = pz - center.z;
      if (dz > minDist || dz < -minDist) return false;

      if (collider.halfHeight !== undefined) {
        const cylBottom = center.y - collider.halfHeight;
        const cylTop = center.y + collider.halfHeight;
        if (cylTop < py + 0.1 || cylBottom > playerTop) return false;
      }

      const distSq = dx * dx + dz * dz;
      if (distSq >= minDist * minDist) return false;

      if (distSq > 1e-10) {
        const dist = Math.sqrt(distSq);
        const scale = (minDist - dist) / dist;
        this.playerPos.x = px + dx * scale;
        this.playerPos.z = pz + dz * scale;
      } else {
        this.playerPos.x = px + minDist;
      }
      return true;
    }

    return false;
  }

  private updateInteractableFocus(): void {
    if (this.photoMode.enabled) {
      this.setFocusedInteractable(null);
      return;
    }

    if (this.ridingTrain) {
      this.train.getCarriageWorldTransform(
        this.tmpCarriagePos,
        this.tmpCarriageQuat,
      );
      this.trainAlightTarget.position.set(
        this.tmpCarriagePos.x,
        this.tmpCarriagePos.y + 1.1,
        this.tmpCarriagePos.z,
      );
      this.setFocusedInteractable(this.trainAlightTarget);
      return;
    }

    this.tmpCamPos.copy(this.camera.position);
    if (!this.camera.parent) {
      // Analytical YXZ camera forward avoids per-frame camera.updateMatrixWorld() + getWorldDirection()
      const cosPitch = Math.cos(this.playerPitch);
      this.tmpCamForward.set(
        -Math.sin(this.playerYaw) * cosPitch,
        Math.sin(this.playerPitch),
        -Math.cos(this.playerYaw) * cosPitch,
      );
    } else {
      this.camera.getWorldDirection(this.tmpCamForward);
    }

    this.tmpPlayerCenter.set(
      this.playerPos.x,
      this.playerPos.y + 1.1,
      this.playerPos.z,
    );

    let bestTarget: InteractableTarget | null = null;
    let bestScore = -Infinity;

    // Single zero-alloc pass over all static market interactables
    const interactables = this.world.interactables;
    for (let i = 0; i < interactables.length; i++) {
      const candidate = interactables[i];
      const score = this.scoreInteractable(candidate);
      if (score > bestScore) {
        bestScore = score;
        bestTarget = candidate;
      }
    }

    // Update dynamic train-board target in place whenever within 4.2m of carriage
    if (this.train.isNearCarriage(this.playerPos, TRAIN_INTERACT_RADIUS)) {
      this.train.getCarriageWorldTransform(
        this.tmpCarriagePos,
        this.tmpCarriageQuat,
      );
      this.trainBoardTarget.position.set(
        this.tmpCarriagePos.x,
        this.tmpCarriagePos.y + 1.1,
        this.tmpCarriagePos.z,
      );
      this.trainBoardTarget.prompt =
        this.train.getCurrentSpeed() < 1.5
          ? 'Press E to board the Winterbahn'
          : 'Press E to hop aboard the Winterbahn';

      const score = this.scoreInteractable(this.trainBoardTarget);
      if (score > bestScore) {
        bestScore = score;
        bestTarget = this.trainBoardTarget;
      }
    }

    this.setFocusedInteractable(bestTarget);
  }

  private scoreInteractable(target: InteractableTarget): number {
    const pos = target.position;
    const maxRadius = target.radius > 0.1 ? target.radius : 0.1;
    const maxRadiusSq = maxRadius * maxRadius;

    // Squared-distance early reject before any Math.sqrt
    const cdx = pos.x - this.tmpPlayerCenter.x;
    const cdy = pos.y - this.tmpPlayerCenter.y;
    const cdz = pos.z - this.tmpPlayerCenter.z;
    const centerDistSq = cdx * cdx + cdy * cdy + cdz * cdz;

    const edx = pos.x - this.tmpCamPos.x;
    const edy = pos.y - this.tmpCamPos.y;
    const edz = pos.z - this.tmpCamPos.z;
    const eyeDistSq = edx * edx + edy * edy + edz * edz;

    const minDistSq = centerDistSq < eyeDistSq ? centerDistSq : eyeDistSq;
    if (minDistSq > maxRadiusSq) return -Infinity;

    const minAimY = this.playerPos.y + 0.9;
    const aimY = pos.y > minAimY ? pos.y : minAimY;
    const ty = aimY - this.tmpCamPos.y;
    const lenSq = edx * edx + ty * ty + edz * edz;

    let dot: number;
    if (lenSq > 1e-6) {
      const rawDot =
        edx * this.tmpCamForward.x +
        ty * this.tmpCamForward.y +
        edz * this.tmpCamForward.z;
      if (rawDot <= 0 || rawDot * rawDot <= INTERACT_VIEW_CONE_DOT_SQ * lenSq) {
        return -Infinity;
      }
      dot = rawDot / Math.sqrt(lenSq);
    } else {
      dot = 1.0;
    }

    // Prefer targets centered in view cone and closer to the player
    const distNorm = Math.sqrt(minDistSq) / maxRadius;
    return dot * 1.4 - distNorm * 0.6;
  }

  private setFocusedInteractable(next: InteractableTarget | null): void {
    const prev = this.focusedInteractable;
    const nextPrompt = next ? next.prompt : '';
    if (prev === next && this.focusedPrompt === nextPrompt) return;
    if (prev && next && prev.id === next.id && this.focusedPrompt === nextPrompt) {
      this.focusedInteractable = next;
      return;
    }
    this.focusedInteractable = next;
    this.focusedPrompt = nextPrompt;
    this.callbacks.onFocusChange?.(next);
  }

  private syncPlayerOnCarriage(carriageMatrix: THREE.Matrix4): void {
    this.playerPos
      .set(
        this.carriageLocalOffset.x,
        this.carriageFloorLocalY,
        this.carriageLocalOffset.z,
      )
      .applyMatrix4(carriageMatrix);
  }

  private applyPlayerCameraPose(
    bobRight: number,
    bobUp: number,
    pitchOffset = 0,
    rollOffset = 0,
  ): void {
    const cosYaw = Math.cos(this.playerYaw);
    const sinYaw = Math.sin(this.playerYaw);
    this.camera.position.set(
      this.playerPos.x + cosYaw * bobRight,
      this.playerPos.y + EYE_HEIGHT + bobUp,
      this.playerPos.z - sinYaw * bobRight,
    );
    const pitch = THREE.MathUtils.clamp(
      this.playerPitch + pitchOffset,
      -MAX_PITCH_RAD,
      MAX_PITCH_RAD,
    );
    this.camera.rotation.set(pitch, this.playerYaw, rollOffset);
  }

  private applyCarriageCameraPose(
    carriageMatrix: THREE.Matrix4,
    bobRight: number,
    bobUp: number,
  ): void {
    this.tmpEyePos
      .set(
        this.carriageLocalOffset.x,
        this.carriageEyeLocalY,
        this.carriageLocalOffset.z,
      )
      .applyMatrix4(carriageMatrix);

    const cosYaw = Math.cos(this.playerYaw);
    const sinYaw = Math.sin(this.playerYaw);
    this.camera.position.set(
      this.tmpEyePos.x + cosYaw * bobRight,
      this.tmpEyePos.y + bobUp,
      this.tmpEyePos.z - sinYaw * bobRight,
    );
    this.camera.rotation.set(this.playerPitch, this.playerYaw, 0);
  }

  private resolveCarriageMatrix(
    trainEvent: TrainFrameEvent | undefined,
  ): THREE.Matrix4 {
    if (trainEvent) {
      return trainEvent.carriageMatrixWorld;
    }
    this.train.getCarriageWorldTransform(
      this.tmpCarriagePos,
      this.tmpCarriageQuat,
    );
    this.tmpCarriageMatrix.compose(
      this.tmpCarriagePos,
      this.tmpCarriageQuat,
      this.tmpUnitScale,
    );
    return this.tmpCarriageMatrix;
  }

  private resolveCarriageDeltaYaw(
    trainEvent: TrainFrameEvent | undefined,
  ): number {
    if (trainEvent) {
      this.hasFallbackCarriageYaw = false;
      return trainEvent.carriageDeltaYaw;
    }
    this.train.getCarriageWorldTransform(
      this.tmpCarriagePos,
      this.tmpCarriageQuat,
    );
    this.tmpForward
      .set(0, 0, 1)
      .applyQuaternion(this.tmpCarriageQuat)
      .normalize();
    const yaw = Math.atan2(this.tmpForward.x, this.tmpForward.z);
    if (!this.hasFallbackCarriageYaw) {
      this.fallbackCarriageYaw = yaw;
      this.hasFallbackCarriageYaw = true;
      return 0;
    }
    const delta = wrapAnglePi(yaw - this.fallbackCarriageYaw);
    this.fallbackCarriageYaw = yaw;
    return delta;
  }

  private applyLookDelta(deltaX: number, deltaY: number, sensitivity: number): void {
    const clampedX = THREE.MathUtils.clamp(
      deltaX,
      -MAX_POINTER_DELTA,
      MAX_POINTER_DELTA,
    );
    const clampedY = THREE.MathUtils.clamp(
      deltaY,
      -MAX_POINTER_DELTA,
      MAX_POINTER_DELTA,
    );

    if (this.photoMode.enabled) {
      this.droneYaw -= clampedX * sensitivity;
      this.dronePitch = THREE.MathUtils.clamp(
        this.dronePitch - clampedY * sensitivity,
        -MAX_PITCH_RAD,
        MAX_PITCH_RAD,
      );
    } else {
      this.playerYaw -= clampedX * sensitivity;
      this.playerPitch = THREE.MathUtils.clamp(
        this.playerPitch - clampedY * sensitivity,
        -MAX_PITCH_RAD,
        MAX_PITCH_RAD,
      );
    }
  }

  // Bound event listeners
  private readonly handleKeyDown = (e: KeyboardEvent): void => {
    if (this.disposed || this.cinemaMode || isEditableElement(e.target)) return;

    this.keys.add(e.code);

    // Prevent viewport scrolling when using navigation arrows or Space in drone mode
    if (
      e.code === 'ArrowUp' ||
      e.code === 'ArrowDown' ||
      e.code === 'ArrowLeft' ||
      e.code === 'ArrowRight' ||
      (e.code === 'Space' && this.photoMode.enabled)
    ) {
      if (
        this.pointerLocked ||
        this.photoMode.enabled ||
        document.activeElement === document.body ||
        document.activeElement === this.domElement
      ) {
        e.preventDefault();
      }
    }

    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;

    if (e.code === 'KeyP') {
      e.preventDefault();
      this.togglePhotoMode();
      return;
    }

    if (e.code === 'KeyE' && !this.photoMode.enabled) {
      this.triggerInteract();
    }
  };

  private readonly handleKeyUp = (e: KeyboardEvent): void => {
    this.keys.delete(e.code);
  };

  private readonly handleMouseMove = (e: MouseEvent): void => {
    if (this.disposed || this.cinemaMode || !this.pointerLocked) return;
    this.applyLookDelta(e.movementX, e.movementY, POINTER_LOCK_SENSITIVITY);
  };

  private readonly handlePointerDown = (e: PointerEvent): void => {
    if (this.disposed || this.cinemaMode || this.pointerLocked) return;
    if (e.button !== 0) return;
    this.isDragging = true;
    this.activePointerId = e.pointerId;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
  };

  private readonly handlePointerMove = (e: PointerEvent): void => {
    if (
      this.disposed ||
      this.cinemaMode ||
      this.pointerLocked ||
      !this.isDragging ||
      e.pointerId !== this.activePointerId
    ) {
      return;
    }
    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
    this.applyLookDelta(dx, dy, DRAG_LOOK_SENSITIVITY);
  };

  private readonly handlePointerUp = (e: PointerEvent): void => {
    if (e.pointerId !== this.activePointerId) return;
    this.isDragging = false;
    this.activePointerId = null;
  };

  private readonly handlePointerLockChange = (): void => {
    const locked = document.pointerLockElement === this.domElement;
    if (locked) {
      this.isDragging = false;
      this.activePointerId = null;
    }
    if (this.pointerLocked !== locked) {
      this.pointerLocked = locked;
      this.callbacks.onLockChange?.(locked);
    }
  };

  private readonly handlePointerLockError = (): void => {
    if (this.pointerLocked) {
      this.pointerLocked = false;
      this.callbacks.onLockChange?.(false);
    }
  };

  private readonly handleWindowBlur = (): void => {
    this.keys.clear();
    this.isDragging = false;
    this.activePointerId = null;
  };

  private bindEvents(): void {
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('pointermove', this.handlePointerMove);
    window.addEventListener('pointerup', this.handlePointerUp);
    window.addEventListener('pointercancel', this.handlePointerUp);
    window.addEventListener('blur', this.handleWindowBlur);

    document.addEventListener('mousemove', this.handleMouseMove);
    document.addEventListener(
      'pointerlockchange',
      this.handlePointerLockChange,
    );
    document.addEventListener(
      'pointerlockerror',
      this.handlePointerLockError,
    );

    this.domElement.addEventListener('pointerdown', this.handlePointerDown);
  }

  private unbindEvents(): void {
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('pointermove', this.handlePointerMove);
    window.removeEventListener('pointerup', this.handlePointerUp);
    window.removeEventListener('pointercancel', this.handlePointerUp);
    window.removeEventListener('blur', this.handleWindowBlur);

    document.removeEventListener('mousemove', this.handleMouseMove);
    document.removeEventListener(
      'pointerlockchange',
      this.handlePointerLockChange,
    );
    document.removeEventListener(
      'pointerlockerror',
      this.handlePointerLockError,
    );

    this.domElement.removeEventListener('pointerdown', this.handlePointerDown);
  }
}
