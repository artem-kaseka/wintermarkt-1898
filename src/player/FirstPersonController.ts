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
const MOVE_ACCEL_RATE = 11.0; // exponential acceleration factor
const SNOW_DAMP_RATE = 7.5; // crisp snowy deceleration damping
const GROUND_FOLLOW_RATE = 16.0;

const PLAYER_RADIUS = 0.42; // m capsule radius
const PLAYER_HEIGHT = 1.85; // m collision span height
const EYE_HEIGHT = 1.68; // m eye level above feet
const PLAZA_BOUND = 27.5; // m half-extent [-27.5, 27.5]
const COLLISION_PASSES = 3;

// Stride, head-bob, and footsteps
const STRIDE_LENGTH = 1.45; // m per footstep
const HEAD_BOB_VERTICAL_WALK = 0.032; // m
const HEAD_BOB_VERTICAL_JOG = 0.052; // m
const HEAD_BOB_LATERAL = 0.015; // m

// Look controls
const MAX_PITCH_RAD = THREE.MathUtils.degToRad(82);
const POINTER_LOCK_SENSITIVITY = 0.0022;
const DRAG_LOOK_SENSITIVITY = 0.0032;
const MAX_POINTER_DELTA = 250;

// Train interaction & carriage deck bounds
const TRAIN_INTERACT_RADIUS = 4.2; // m
const TRAIN_AUTO_BOARD_MAX_SPEED = 1.2; // m/s
const CARRIAGE_DECK_HALF_X = 0.6; // m local x in [-0.6, 0.6]
const CARRIAGE_DECK_HALF_Z = 1.4; // m local z in [-1.4, 1.4]
const AUTO_BOARD_FOOTPRINT_X = 0.78;
const AUTO_BOARD_FOOTPRINT_Z = 1.55;
const ALIGHT_REBOARD_COOLDOWN = 1.25; // seconds before auto-boarding can re-trigger

// Interaction raycaster cone threshold
const INTERACT_VIEW_CONE_DOT = 0.55;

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

  // Head-bob & footstep state
  private headBobEnabled = true;
  private stridePhase = 0;
  private strideAccum = 0;
  private bobWeight = 0;

  // Rideable train state
  private ridingTrain = false;
  private alightCooldown = 0;
  private readonly carriageLocalOffset = new THREE.Vector3(0, 0.5, 0);
  private carriageFloorLocalY = 0.5;
  private carriageEyeLocalY = 2.05;
  private fallbackCarriageYaw = 0;
  private hasFallbackCarriageYaw = false;

  // Dynamic train interactable targets
  private readonly trainBoardTarget: InteractableTarget;
  private readonly trainAlightTarget: InteractableTarget;
  private focusedInteractable: InteractableTarget | null = null;

  // Photo / Cinematic Drone Mode state
  private readonly photoMode: PhotoModeState = {
    enabled: false,
    focalLength: 35,
    aperture: 2.8,
  };
  private readonly dronePos = new THREE.Vector3();
  private readonly droneVel = new THREE.Vector3();
  private droneYaw = 0;
  private dronePitch = 0;

  // Reusable scratch math objects
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpWish = new THREE.Vector3();
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpCamForward = new THREE.Vector3();
  private readonly tmpPlayerCenter = new THREE.Vector3();
  private readonly tmpToTarget = new THREE.Vector3();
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

    if (!this.photoMode.enabled) {
      this.applyPlayerCameraPose(0, 0);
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

    const snapshot = this.getPhotoModeState();
    this.callbacks.onPhotoModeChange?.(snapshot);
    return snapshot;
  }

  public getPhotoModeState(): PhotoModeState {
    return { ...this.photoMode };
  }

  public setFocalLength(mm: FocalLengthMm): void {
    this.photoMode.focalLength = mm;
    this.applyFocalLengthToCamera(mm);
    this.callbacks.onPhotoModeChange?.(this.getPhotoModeState());
  }

  public setAperture(fStop: ApertureFStop): void {
    this.photoMode.aperture = fStop;
    this.callbacks.onPhotoModeChange?.(this.getPhotoModeState());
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
    const moveForward =
      (this.isKeyDown('KeyW') || this.isKeyDown('ArrowUp') ? 1 : 0) -
      (this.isKeyDown('KeyS') || this.isKeyDown('ArrowDown') ? 1 : 0);
    const moveRight =
      (this.isKeyDown('KeyD') || this.isKeyDown('ArrowRight') ? 1 : 0) -
      (this.isKeyDown('KeyA') || this.isKeyDown('ArrowLeft') ? 1 : 0);
    const sprinting =
      this.isKeyDown('ShiftLeft') || this.isKeyDown('ShiftRight');

    // Horizontal forward and right unit vectors from playerYaw
    const sinYaw = Math.sin(this.playerYaw);
    const cosYaw = Math.cos(this.playerYaw);
    this.tmpForward.set(-sinYaw, 0, -cosYaw);
    this.tmpRight.set(cosYaw, 0, -sinYaw);

    this.tmpWish
      .set(0, 0, 0)
      .addScaledVector(this.tmpForward, moveForward)
      .addScaledVector(this.tmpRight, moveRight);

    const hasInput = this.tmpWish.lengthSq() > 1e-6;
    const targetSpeed = sprinting ? JOG_SPEED : WALK_SPEED;
    if (hasInput) {
      this.tmpWish.normalize().multiplyScalar(targetSpeed);
    }

    // Smooth exponential acceleration & snowy damping
    const rate = hasInput ? MOVE_ACCEL_RATE : SNOW_DAMP_RATE;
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

    // 3-pass iterative capsule sliding collision resolution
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
    if (
      this.alightCooldown <= 0 &&
      this.train.getCurrentSpeed() < TRAIN_AUTO_BOARD_MAX_SPEED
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

    // Smoothly follow sampled ground height
    const groundSample = this.world.groundSampler(
      this.playerPos.x,
      this.playerPos.z,
    );
    const groundAlpha = 1 - Math.exp(-GROUND_FOLLOW_RATE * dt);
    this.playerPos.y += (groundSample.height - this.playerPos.y) * groundAlpha;

    // Measure actual horizontal travel for footsteps & sinusoidal head-bob
    const actualDist = Math.hypot(
      this.playerPos.x - prevX,
      this.playerPos.z - prevZ,
    );
    const actualSpeed = dt > 1e-5 ? actualDist / dt : 0;
    this.currentSpeed = actualSpeed;

    // Surface-aware footsteps every ~1.45m stride
    if (actualDist > 1e-5) {
      this.stridePhase += (actualDist / STRIDE_LENGTH) * Math.PI;
      this.strideAccum += actualDist;
      if (this.strideAccum >= STRIDE_LENGTH) {
        this.strideAccum %= STRIDE_LENGTH;
        this.callbacks.onFootstep?.({
          surface: groundSample.surface,
          position: this.playerPos.clone(),
          speed: actualSpeed,
        });
      }
    }

    // Smoothly blend sinusoidal head-bobbing
    const targetBobWeight = this.headBobEnabled
      ? THREE.MathUtils.clamp(actualSpeed / WALK_SPEED, 0, 1.35)
      : 0;
    const bobAlpha = 1 - Math.exp(-10 * dt);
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
    const bobY =
      Math.sin(this.stridePhase * 2 - Math.PI * 0.5) * bobAmpY * this.bobWeight;
    const bobX =
      Math.sin(this.stridePhase) * HEAD_BOB_LATERAL * this.bobWeight;

    this.applyPlayerCameraPose(bobX, bobY);
  }

  private updateRidingTrain(
    dt: number,
    carriageMatrix: THREE.Matrix4,
    carriageDeltaYaw: number,
  ): void {
    // Rotate look yaw with carriage curvature around the market loop
    this.playerYaw += carriageDeltaYaw;

    // Allow small steps within the wooden carriage deck rails
    const moveForward =
      (this.isKeyDown('KeyW') || this.isKeyDown('ArrowUp') ? 1 : 0) -
      (this.isKeyDown('KeyS') || this.isKeyDown('ArrowDown') ? 1 : 0);
    const moveRight =
      (this.isKeyDown('KeyD') || this.isKeyDown('ArrowRight') ? 1 : 0) -
      (this.isKeyDown('KeyA') || this.isKeyDown('ArrowLeft') ? 1 : 0);

    const sinYaw = Math.sin(this.playerYaw);
    const cosYaw = Math.cos(this.playerYaw);
    this.tmpForward.set(-sinYaw, 0, -cosYaw);
    this.tmpRight.set(cosYaw, 0, -sinYaw);

    this.tmpWish
      .set(0, 0, 0)
      .addScaledVector(this.tmpForward, moveForward)
      .addScaledVector(this.tmpRight, moveRight);

    let localStepDist = 0;
    if (this.tmpWish.lengthSq() > 1e-6) {
      this.tmpWish.normalize().multiplyScalar(CARRIAGE_WALK_SPEED * dt);

      // Rotate desired world-horizontal step into carriage local XZ frame
      carriageMatrix.decompose(
        this.tmpCarriagePos,
        this.tmpCarriageQuat,
        this.tmpUnitScale,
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

    // Wooden plank footsteps when pacing inside the carriage
    if (localStepDist > 1e-5) {
      this.stridePhase += (localStepDist / STRIDE_LENGTH) * Math.PI;
      this.strideAccum += localStepDist;
      if (this.strideAccum >= STRIDE_LENGTH) {
        this.strideAccum %= STRIDE_LENGTH;
        this.callbacks.onFootstep?.({
          surface: 'wood',
          position: this.playerPos.clone(),
          speed: localSpeed,
        });
      }
    }

    // Subtle head-bob from pacing inside the carriage
    const targetBob = this.headBobEnabled
      ? THREE.MathUtils.clamp(localSpeed / WALK_SPEED, 0, 0.7)
      : 0;
    const bobAlpha = 1 - Math.exp(-10 * dt);
    this.bobWeight += (targetBob - this.bobWeight) * bobAlpha;

    const bobY =
      Math.sin(this.stridePhase * 2 - Math.PI * 0.5) *
      HEAD_BOB_VERTICAL_WALK *
      0.65 *
      this.bobWeight;
    const bobX =
      Math.sin(this.stridePhase) * HEAD_BOB_LATERAL * 0.65 * this.bobWeight;

    this.applyCarriageCameraPose(carriageMatrix, bobX, bobY);
  }

  private updatePhotoDrone(dt: number): void {
    const moveForward =
      (this.isKeyDown('KeyW') || this.isKeyDown('ArrowUp') ? 1 : 0) -
      (this.isKeyDown('KeyS') || this.isKeyDown('ArrowDown') ? 1 : 0);
    const moveRight =
      (this.isKeyDown('KeyD') || this.isKeyDown('ArrowRight') ? 1 : 0) -
      (this.isKeyDown('KeyA') || this.isKeyDown('ArrowLeft') ? 1 : 0);
    const moveUp =
      (this.isKeyDown('Space') || this.isKeyDown('KeyE') ? 1 : 0) -
      (this.isKeyDown('KeyQ') ||
      this.isKeyDown('ControlLeft') ||
      this.isKeyDown('ControlRight')
        ? 1
        : 0);
    const fast = this.isKeyDown('ShiftLeft') || this.isKeyDown('ShiftRight');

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

    const hasInput = this.tmpWish.lengthSq() > 1e-6;
    const maxSpeed = fast ? DRONE_FAST_SPEED : DRONE_NORMAL_SPEED;
    if (hasInput) {
      if (this.tmpWish.lengthSq() > 1) {
        this.tmpWish.normalize();
      }
      this.tmpWish.multiplyScalar(maxSpeed);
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
      this.world.groundSampler(this.dronePos.x, this.dronePos.z).height + 0.55,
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
    const movingColliders = trainEvent?.movingColliders;
    const skipCarriageCollider =
      this.ridingTrain ||
      (this.alightCooldown <= 0 &&
        this.train.getCurrentSpeed() < TRAIN_AUTO_BOARD_MAX_SPEED);

    for (let pass = 0; pass < COLLISION_PASSES; pass++) {
      for (let i = 0; i < staticColliders.length; i++) {
        this.resolveSingleCollider(staticColliders[i]);
      }

      if (movingColliders) {
        for (let i = 0; i < movingColliders.length; i++) {
          const col = movingColliders[i];
          if (
            skipCarriageCollider &&
            (col.id === 'train-carriage' || col.id.includes('carriage'))
          ) {
            continue;
          }
          this.resolveSingleCollider(col);
        }
      }

      // Enforce outer perimeter plaza bounds [-27.5, 27.5]
      this.playerPos.x = THREE.MathUtils.clamp(
        this.playerPos.x,
        -PLAZA_BOUND,
        PLAZA_BOUND,
      );
      this.playerPos.z = THREE.MathUtils.clamp(
        this.playerPos.z,
        -PLAZA_BOUND,
        PLAZA_BOUND,
      );
    }
  }

  private resolveSingleCollider(collider: StaticCollider): void {
    const px = this.playerPos.x;
    const py = this.playerPos.y;
    const pz = this.playerPos.z;
    const playerTop = py + PLAYER_HEIGHT;

    if (collider.kind === 'box') {
      const min = collider.min;
      const max = collider.max;
      if (!min || !max) return;

      // Skip colliders completely above head or below feet
      if (max.y < py + 0.1 || min.y > playerTop) return;

      const closestX = THREE.MathUtils.clamp(px, min.x, max.x);
      const closestZ = THREE.MathUtils.clamp(pz, min.z, max.z);
      const dx = px - closestX;
      const dz = pz - closestZ;
      const distSq = dx * dx + dz * dz;

      if (distSq > 1e-10) {
        if (distSq < PLAYER_RADIUS * PLAYER_RADIUS) {
          const dist = Math.sqrt(distSq);
          const push = PLAYER_RADIUS - dist;
          this.playerPos.x += (dx / dist) * push;
          this.playerPos.z += (dz / dist) * push;
        }
      } else {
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
      }
      return;
    }

    if (collider.kind === 'cylinder') {
      const center = collider.center;
      const radius = collider.radius;
      if (!center || radius === undefined || radius <= 0) return;

      if (collider.halfHeight !== undefined) {
        const cylBottom = center.y - collider.halfHeight;
        const cylTop = center.y + collider.halfHeight;
        if (cylTop < py + 0.1 || cylBottom > playerTop) return;
      }

      const dx = px - center.x;
      const dz = pz - center.z;
      const minDist = PLAYER_RADIUS + radius;
      const distSq = dx * dx + dz * dz;

      if (distSq < minDist * minDist) {
        if (distSq > 1e-10) {
          const dist = Math.sqrt(distSq);
          const push = minDist - dist;
          this.playerPos.x += (dx / dist) * push;
          this.playerPos.z += (dz / dist) * push;
        } else {
          this.playerPos.x += minDist;
        }
      }
    }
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

    this.camera.updateMatrixWorld();
    this.tmpCamPos.copy(this.camera.position);
    this.camera.getWorldDirection(this.tmpCamForward);
    this.tmpPlayerCenter.set(
      this.playerPos.x,
      this.playerPos.y + 1.1,
      this.playerPos.z,
    );

    let bestTarget: InteractableTarget | null = null;
    let bestScore = -Infinity;

    // Evaluate all static market interactables
    const interactables = this.world.interactables;
    for (let i = 0; i < interactables.length; i++) {
      const candidate = interactables[i];
      const score = this.scoreInteractable(candidate);
      if (score > bestScore) {
        bestScore = score;
        bestTarget = candidate;
      }
    }

    // Dynamically synthesize train-board interactable whenever within 4.2m of carriage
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
    const maxRadius = Math.max(target.radius, 0.1);
    const centerDist = this.tmpPlayerCenter.distanceTo(target.position);
    const eyeDist = this.tmpCamPos.distanceTo(target.position);
    const dist = Math.min(centerDist, eyeDist);

    if (dist > maxRadius) return -Infinity;

    const aimY = Math.max(target.position.y, this.playerPos.y + 0.9);
    this.tmpToTarget.set(
      target.position.x - this.tmpCamPos.x,
      aimY - this.tmpCamPos.y,
      target.position.z - this.tmpCamPos.z,
    );
    const lenSq = this.tmpToTarget.lengthSq();
    const dot =
      lenSq > 1e-6
        ? this.tmpToTarget.multiplyScalar(1 / Math.sqrt(lenSq)).dot(this.tmpCamForward)
        : 1.0;

    if (dot <= INTERACT_VIEW_CONE_DOT) return -Infinity;

    // Prefer targets centered in view cone and closer to the player
    const distNorm = dist / maxRadius;
    return dot * 1.4 - distNorm * 0.6;
  }

  private setFocusedInteractable(next: InteractableTarget | null): void {
    const prev = this.focusedInteractable;
    if (prev === next) return;
    if (prev && next && prev.id === next.id && prev.prompt === next.prompt) {
      this.focusedInteractable = next;
      return;
    }
    this.focusedInteractable = next;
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

  private applyPlayerCameraPose(bobRight: number, bobUp: number): void {
    const cosYaw = Math.cos(this.playerYaw);
    const sinYaw = Math.sin(this.playerYaw);
    this.camera.position.set(
      this.playerPos.x + cosYaw * bobRight,
      this.playerPos.y + EYE_HEIGHT + bobUp,
      this.playerPos.z - sinYaw * bobRight,
    );
    this.camera.rotation.set(this.playerPitch, this.playerYaw, 0);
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

  private isKeyDown(code: string): boolean {
    return this.keys.has(code);
  }

  // Bound event listeners
  private readonly handleKeyDown = (e: KeyboardEvent): void => {
    if (this.disposed || isEditableElement(e.target)) return;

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
    if (this.disposed || !this.pointerLocked) return;
    this.applyLookDelta(e.movementX, e.movementY, POINTER_LOCK_SENSITIVITY);
  };

  private readonly handlePointerDown = (e: PointerEvent): void => {
    if (this.disposed || this.pointerLocked) return;
    if (e.button !== 0) return;
    this.isDragging = true;
    this.activePointerId = e.pointerId;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
  };

  private readonly handlePointerMove = (e: PointerEvent): void => {
    if (
      this.disposed ||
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
