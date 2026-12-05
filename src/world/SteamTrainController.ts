import * as THREE from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  clamp,
  dot,
  float,
  max,
  mix,
  normalWorld,
  normalize,
  positionLocal,
  positionWorld,
  sin,
  smoothstep,
  uniform,
  uv,
  varying,
  vec3,
  vertexColor,
} from 'three/tsl';
import type {
  StaticCollider,
  TrackSplineData,
  TrainFrameEvent,
  TrainSockets,
  TrainState,
} from '../types/MarketTypes';

const SAMPLE_COUNT = 1200;
const CRUISE_SPEED = 3.5; // m/s
const BRAKE_DISTANCE = 14.0; // m ahead of station stop
const STATION_HOLD_DURATION = 12.0; // seconds stopped at Winterbahn platform
const DEPARTURE_WHISTLE_TIME = 1.5; // seconds before departure
const ACCEL_DURATION = 6.5; // seconds to ramp from 0 to cruise speed
const BRAKE_STEAM_SPEED_THRESHOLD = 1.6; // m/s
const TAKEOFF_STEAM_SPEED_THRESHOLD = 1.95; // m/s
const STOP_CONDENSATE_STEAM_DURATION = 1.35; // seconds of cylinder-cock purge hiss upon halting
const RAIL_JOINT_SPACING = 6.0; // m between rail click joints

// Default car arc-length offsets behind locomotive center (meters),
// overridden automatically if the train sockets encode authored rest spacing (e.g. GLB drawbar couplers)
const DEFAULT_TENDER_OFFSET = 3.85;
const DEFAULT_CARRIAGE_OFFSET = 7.55;

// Bogie half-wheelbases for realistic curve alignment (meters)
const LOCO_HALF_WHEELBASE = 1.1;
const TENDER_HALF_WHEELBASE = 0.85;
const CARRIAGE_HALF_WHEELBASE = 1.1;

// Safe lateral alight distance toward inward plaza side (meters)
const ALIGHT_INWARD_OFFSET = 2.2;

// Suspension natural frequencies (rad/s) & damping ratios for weighty heritage leaf-springs
const LOCO_HEAVE_WN = 14.0;
const LOCO_HEAVE_ZETA = 0.56;
const LOCO_PITCH_WN = 9.2;
const LOCO_PITCH_ZETA = 0.46;
const LOCO_ROLL_WN = 7.8;
const LOCO_ROLL_ZETA = 0.42;

const TENDER_HEAVE_WN = 13.0;
const TENDER_HEAVE_ZETA = 0.58;
const TENDER_PITCH_WN = 8.8;
const TENDER_PITCH_ZETA = 0.50;
const TENDER_ROLL_WN = 7.4;
const TENDER_ROLL_ZETA = 0.45;

const CARRIAGE_HEAVE_WN = 11.5;
const CARRIAGE_HEAVE_ZETA = 0.68;
const CARRIAGE_PITCH_WN = 8.2;
const CARRIAGE_PITCH_ZETA = 0.64;
const CARRIAGE_ROLL_WN = 6.8;
const CARRIAGE_ROLL_ZETA = 0.60;

const SUSPENSION_SETTLE_EPS = 1e-4;

const WORLD_UP = new THREE.Vector3(0, 1, 0);
const MAX_DT = 0.1;

interface CarSuspensionState {
  heave: number;
  heaveVel: number;
  pitch: number;
  pitchVel: number;
  roll: number;
  rollVel: number;
  railAccum: number;
  railSide: number;
}

interface AuxWheelBinding {
  node: THREE.Object3D;
  radiusRatio: number;
}

function createSuspensionState(initialRailAccum: number, initialSide: number): CarSuspensionState {
  return {
    heave: 0,
    heaveVel: 0,
    pitch: 0,
    pitchVel: 0,
    roll: 0,
    rollVel: 0,
    railAccum: ((initialRailAccum % RAIL_JOINT_SPACING) + RAIL_JOINT_SPACING) % RAIL_JOINT_SPACING,
    railSide: initialSide,
  };
}

function clampValue(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export interface SplineSample {
  position: THREE.Vector3;
  tangent: THREE.Vector3;
}

function wrapAnglePi(angle: number): number {
  let wrapped = angle;
  while (wrapped > Math.PI) wrapped -= Math.PI * 2;
  while (wrapped < -Math.PI) wrapped += Math.PI * 2;
  return wrapped;
}

export class SteamTrainController {
  private readonly sockets: TrainSockets;
  private readonly trackData: TrackSplineData;
  private readonly curve: THREE.CatmullRomCurve3;

  private readonly samplePositions: Float64Array;
  private readonly sampleTangents: Float64Array;
  private readonly cumulativeLengths: Float64Array;
  private readonly totalLength: number;
  private readonly trackCentroid = new THREE.Vector3();
  private readonly trackIsFlat: boolean;
  private readonly trackMinY: number;

  /** Arc distance where the PassengerCarriage aligns with Stall 6 Winterbahn platform. */
  private readonly platformArcDistance: number;
  /** Target locomotive arc distance so PassengerCarriage stops squarely beside the platform. */
  private readonly stationArcDistance: number;

  private readonly tenderOffset: number;
  private readonly carriageOffset: number;
  private readonly wheelRadius: number;
  private readonly crankRadius: number;
  private readonly crankPinSignY: number;
  private readonly connectingRodLength: number;
  private readonly rodLeftBasePos: THREE.Vector3;
  private readonly rodRightBasePos: THREE.Vector3;

  // Optional mechanical sub-nodes (safely discovered if authored in GLB/procedural hierarchy)
  private readonly pistonLeft: THREE.Object3D | null;
  private readonly pistonRight: THREE.Object3D | null;
  private readonly pistonLeftBaseZ: number;
  private readonly pistonRightBaseZ: number;
  private readonly mainRodLeft: THREE.Object3D | null;
  private readonly mainRodRight: THREE.Object3D | null;
  private readonly mainRodLeftBasePos = new THREE.Vector3();
  private readonly mainRodRightBasePos = new THREE.Vector3();
  private readonly auxWheels: AuxWheelBinding[] = [];

  // Kinematic & schedule state
  private state: TrainState = 'cruising';
  private distance = 0;
  private speed = CRUISE_SPEED;
  private wheelPhase = 0;
  private stationStopRemaining = 0;
  private departureWhistleFired = false;
  private railClickAccum = 0;
  private stopSteamTimer = 0;
  private stoppedPoseSettled = false;
  private chuffSideSign = 1;
  private chuffDraftBoost = 0;

  // Owned GPU resources created by SteamTrainController (firebox ember hearth + merged hardware)
  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly ownedMaterials: THREE.Material[] = [];
  private fireboxEmberMesh: THREE.Mesh | null = null;
  private readonly uFireboxTime = uniform(0.0);
  private readonly uFireboxHeat = uniform(0.75);

  // Organic leaf-spring suspension state per train car (mutated in-place, zero allocations)
  private readonly locoSusp: CarSuspensionState;
  private readonly tenderSusp: CarSuspensionState;
  private readonly carriageSusp: CarSuspensionState;
  private locoCurveKappa = 0;
  private tenderCurveKappa = 0;
  private carriageCurveKappa = 0;

  // Braking state (cubic smoothstep velocity profile)
  private brakeStartDistance = 0;
  private brakeTotalDistance = BRAKE_DISTANCE;
  private brakeEntrySpeed = CRUISE_SPEED;
  private brakeElapsed = 0;
  private brakeDuration = (2 * BRAKE_DISTANCE) / CRUISE_SPEED;
  private brakePrevOffset = 0;

  // Acceleration state
  private accelElapsed = 0;

  // Live world transforms & carriage delta tracking
  private readonly locoWorldPos = new THREE.Vector3();
  private readonly locoWorldForward = new THREE.Vector3(0, 0, 1);
  private readonly locoWorldQuat = new THREE.Quaternion();

  private readonly tenderWorldPos = new THREE.Vector3();
  private readonly tenderWorldForward = new THREE.Vector3(0, 0, 1);
  private readonly tenderWorldQuat = new THREE.Quaternion();

  private readonly carriageWorldPos = new THREE.Vector3();
  private readonly carriageWorldForward = new THREE.Vector3(0, 0, 1);
  private readonly carriageWorldQuat = new THREE.Quaternion();
  private readonly carriageMatrixWorld = new THREE.Matrix4();

  // Cached socket world poses updated once per moving frame (avoids repeated parent matrix walks)
  private readonly headlampWorldPos = new THREE.Vector3();
  private readonly headlampWorldDir = new THREE.Vector3(0, 0, 1);
  private readonly chimneyWorldPos = new THREE.Vector3();
  private readonly cylinderLWorldPos = new THREE.Vector3();
  private readonly cylinderRWorldPos = new THREE.Vector3();
  private readonly fireboxWorldPos = new THREE.Vector3();

  private readonly prevCarriagePos = new THREE.Vector3();
  private prevCarriageYaw = 0;
  private readonly carriageDeltaPos = new THREE.Vector3();
  private carriageDeltaYaw = 0;

  // Moving colliders (pre-allocated, updated in-place every frame)
  private readonly movingColliders: StaticCollider[];

  // Reusable scratch objects (zero per-frame allocations)
  private readonly tmpFront = new THREE.Vector3();
  private readonly tmpRear = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpBasis = new THREE.Matrix4();
  private readonly tmpParentInv = new THREE.Matrix4();
  private readonly tmpParentQuat = new THREE.Quaternion();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpInward = new THREE.Vector3();
  private readonly tmpSuspEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpSuspQuat = new THREE.Quaternion();
  private readonly tmpTanFront = new THREE.Vector3();
  private readonly tmpTanRear = new THREE.Vector3();

  // Reusable frame event payload
  private readonly frameEvent: TrainFrameEvent;

  private disposed = false;

  constructor(sockets: TrainSockets, trackData: TrackSplineData) {
    this.sockets = sockets;
    this.trackData = trackData;

    this.wheelRadius = sockets.wheelRadius > 0.01 ? sockets.wheelRadius : 0.42;
    this.crankRadius = sockets.crankRadius > 0 ? sockets.crankRadius : 0.22;
    this.crankPinSignY = this.detectCrankPinSignY(sockets.wheels.fl, sockets.wheels.rl);
    this.connectingRodLength = Math.max(this.crankRadius * 4.2, 0.88);
    this.rodLeftBasePos = sockets.rods.left.position.clone();
    this.rodRightBasePos = sockets.rods.right.position.clone();

    // Safely discover optional reciprocating piston/crosshead, main-rod, and unbatched car wheel nodes
    this.pistonLeft = this.findOptionalNode(
      sockets.locomotive,
      ['Piston_L', 'PistonRod_L', 'Crosshead_L'],
      sockets.rods.left,
      sockets.rods.right,
    );
    this.pistonRight = this.findOptionalNode(
      sockets.locomotive,
      ['Piston_R', 'PistonRod_R', 'Crosshead_R'],
      sockets.rods.left,
      sockets.rods.right,
    );
    this.pistonLeftBaseZ = this.pistonLeft ? this.pistonLeft.position.z : 0;
    this.pistonRightBaseZ = this.pistonRight ? this.pistonRight.position.z : 0;
    if (this.pistonLeft) this.pistonLeft.matrixAutoUpdate = true;
    if (this.pistonRight) this.pistonRight.matrixAutoUpdate = true;

    this.mainRodLeft = this.findOptionalNode(
      sockets.locomotive,
      ['MainRod_L', 'DriveRod_L', 'ConnectingRod_L'],
      sockets.rods.left,
      sockets.rods.right,
    );
    this.mainRodRight = this.findOptionalNode(
      sockets.locomotive,
      ['MainRod_R', 'DriveRod_R', 'ConnectingRod_R'],
      sockets.rods.left,
      sockets.rods.right,
    );
    if (this.mainRodLeft) {
      this.mainRodLeftBasePos.copy(this.mainRodLeft.position);
      this.mainRodLeft.matrixAutoUpdate = true;
    }
    if (this.mainRodRight) {
      this.mainRodRightBasePos.copy(this.mainRodRight.position);
      this.mainRodRight.matrixAutoUpdate = true;
    }
    this.collectOptionalAuxWheels(sockets.tender, ['TenderWheel_FL', 'TenderWheel_FR', 'TenderWheel_RL', 'TenderWheel_RR'], 0.29);
    this.collectOptionalAuxWheels(sockets.carriage, ['CarriageWheel_FL', 'CarriageWheel_FR', 'CarriageWheel_RL', 'CarriageWheel_RR'], 0.30);

    // Consolidate multi-material driving wheel & coupling rod sub-meshes (18 moving meshes -> 6!)
    // plus any unbatched identical-material static car sub-meshes, and add cab firebox ember glow
    this.consolidateTrainHardwareMeshes();
    this.installCabFireboxGlow();

    // 1. Build closed centripetal Catmull-Rom perimeter spline
    const controlPoints = this.buildControlPoints(trackData.points);
    const closed = trackData.closed !== false;
    this.curve = new THREE.CatmullRomCurve3(
      controlPoints,
      closed,
      'centripetal',
      0.5,
    );

    // Inspect vertical profile of track points
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < controlPoints.length; i++) {
      const py = controlPoints[i].y;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    this.trackMinY = Number.isFinite(minY) ? minY : 0;
    this.trackIsFlat = maxY - minY <= 0.05;

    // 2. Precompute high-precision 1200-sample flat Float64 arc-length lookup table
    const sampleVerts = SAMPLE_COUNT + 1;
    this.samplePositions = new Float64Array(sampleVerts * 3);
    this.sampleTangents = new Float64Array(sampleVerts * 3);
    this.cumulativeLengths = new Float64Array(sampleVerts);
    let accumLen = 0;
    this.trackCentroid.set(0, 0, 0);

    let prevX = 0;
    let prevY = 0;
    let prevZ = 0;

    for (let i = 0; i <= SAMPLE_COUNT; i++) {
      const u = i / SAMPLE_COUNT;
      this.curve.getPoint(u, this.tmpVecA);
      this.curve.getTangent(u, this.tmpVecB);
      if (this.tmpVecB.lengthSq() > 1e-10) {
        this.tmpVecB.normalize();
      } else {
        this.tmpVecB.set(0, 0, 1);
      }

      if (i > 0) {
        const dx = this.tmpVecA.x - prevX;
        const dy = this.tmpVecA.y - prevY;
        const dz = this.tmpVecA.z - prevZ;
        accumLen += Math.sqrt(dx * dx + dy * dy + dz * dz);
      }

      const o = i * 3;
      this.samplePositions[o] = this.tmpVecA.x;
      this.samplePositions[o + 1] = this.tmpVecA.y;
      this.samplePositions[o + 2] = this.tmpVecA.z;

      this.sampleTangents[o] = this.tmpVecB.x;
      this.sampleTangents[o + 1] = this.tmpVecB.y;
      this.sampleTangents[o + 2] = this.tmpVecB.z;

      this.cumulativeLengths[i] = accumLen;

      prevX = this.tmpVecA.x;
      prevY = this.tmpVecA.y;
      prevZ = this.tmpVecA.z;

      if (i < SAMPLE_COUNT) {
        this.trackCentroid.add(this.tmpVecA);
      }
    }

    this.totalLength = Math.max(accumLen, 1e-3);
    this.trackCentroid.multiplyScalar(1 / SAMPLE_COUNT);

    // Detect authored rest coupler spacing (e.g. GLB or procedural drawbars) with 3.85 / 7.55 fallback
    const rawTenderGap =
      sockets.locomotive.position.z - sockets.tender.position.z;
    this.tenderOffset =
      rawTenderGap > 2.0 && rawTenderGap < 6.0
        ? rawTenderGap
        : DEFAULT_TENDER_OFFSET;

    const rawCarriageGap =
      sockets.locomotive.position.z - sockets.carriage.position.z;
    this.carriageOffset =
      rawCarriageGap > this.tenderOffset + 2.0 && rawCarriageGap < 12.0
        ? rawCarriageGap
        : DEFAULT_CARRIAGE_OFFSET;

    // Initialize rail-joint staggered suspension states offset by each car's coupler spacing
    this.locoSusp = createSuspensionState(0, 1);
    this.tenderSusp = createSuspensionState(-this.tenderOffset, -1);
    this.carriageSusp = createSuspensionState(-this.carriageOffset, 1);

    // 3. Find exact platform arc distance from stationPosition (verified against stationT)
    this.platformArcDistance = this.resolvePlatformArcDistance();
    // Locomotive stops carriageOffset ahead of platform so PassengerCarriage aligns with platform!
    this.stationArcDistance = this.wrapDistance(
      this.platformArcDistance + this.carriageOffset,
    );

    // 4. Initialize train approaching the market so it arrives at the station in ~19 seconds
    //    (38m cruise at 3.5 m/s ≈ 10.9s + 14m smoothstep brake = 8.0s -> ~18.9s)
    const initialApproachOffset = Math.min(
      52.0,
      Math.max(BRAKE_DISTANCE + 4.0, this.totalLength * 0.35),
    );
    this.distance = this.wrapDistance(
      this.stationArcDistance - initialApproachOffset,
    );
    this.speed = CRUISE_SPEED;
    this.state = 'cruising';

    // 5. Initialize 3 moving cylinder colliders
    this.movingColliders = [
      {
        id: 'train-locomotive',
        kind: 'cylinder',
        center: new THREE.Vector3(),
        radius: 1.55,
        halfHeight: 1.8,
      },
      {
        id: 'train-tender',
        kind: 'cylinder',
        center: new THREE.Vector3(),
        radius: 1.35,
        halfHeight: 1.5,
      },
      {
        id: 'train-carriage',
        kind: 'cylinder',
        center: new THREE.Vector3(),
        radius: 1.5,
        halfHeight: 1.7,
      },
    ];

    // 6. Initialize reusable TrainFrameEvent
    this.frameEvent = {
      speed: this.speed,
      wheelPhase: this.wheelPhase,
      chuffPulse: false,
      cylinderSteam: false,
      railClick: false,
      whistleEvent: null,
      state: this.state,
      stationStopRemaining: 0,
      locoPosition: this.locoWorldPos,
      locoForward: this.locoWorldForward,
      carriageMatrixWorld: this.carriageMatrixWorld,
      carriageDeltaPos: this.carriageDeltaPos,
      carriageDeltaYaw: 0,
      movingColliders: this.movingColliders,
      isAtStation: false,
    };

    // 7. Place all three cars & linkages cleanly on the track right at startup
    this.applyCarTransforms();
    this.applyWheelAndRodKinematics();
    this.sockets.root.updateMatrixWorld(true);
    this.syncCarriageTracking(true);
    this.syncSocketWorldPoses();
    this.syncMovingColliders();
  }

  /**
   * Samples interpolated position and unit tangent along the perimeter spline at arc distance `s`.
   */
  public sampleAtDistance(
    s: number,
    posOut = new THREE.Vector3(),
    tanOut = new THREE.Vector3(),
    sampleOut?: SplineSample,
  ): SplineSample {
    this.sampleAtDistanceInto(s, posOut, tanOut);
    if (sampleOut) {
      sampleOut.position = posOut;
      sampleOut.tangent = tanOut;
      return sampleOut;
    }
    return { position: posOut, tangent: tanOut };
  }

  /**
   * Zero-allocation internal arc-length sampler writing directly into caller-provided vectors.
   */
  private sampleAtDistanceInto(
    s: number,
    posOut: THREE.Vector3,
    tanOut: THREE.Vector3 | null,
  ): void {
    const wrapped = this.wrapDistance(s);
    const lengths = this.cumulativeLengths;

    // Binary search in cumulativeLengths [0..SAMPLE_COUNT]
    let lo = 0;
    let hi = SAMPLE_COUNT;
    while (lo < hi - 1) {
      const mid = (lo + hi) >>> 1;
      if (lengths[mid] <= wrapped) {
        lo = mid;
      } else {
        hi = mid;
      }
    }

    const segStart = lengths[lo];
    const segLen = lengths[lo + 1] - segStart;
    const alpha = segLen > 1e-9 ? (wrapped - segStart) / segLen : 0;

    const i0 = lo * 3;
    const i1 = i0 + 3;
    const pos = this.samplePositions;
    posOut.set(
      pos[i0] + (pos[i1] - pos[i0]) * alpha,
      pos[i0 + 1] + (pos[i1 + 1] - pos[i0 + 1]) * alpha,
      pos[i0 + 2] + (pos[i1 + 2] - pos[i0 + 2]) * alpha,
    );

    if (tanOut !== null) {
      const tan = this.sampleTangents;
      const tx = tan[i0] + (tan[i1] - tan[i0]) * alpha;
      const ty = tan[i0 + 1] + (tan[i1 + 1] - tan[i0 + 1]) * alpha;
      const tz = tan[i0 + 2] + (tan[i1 + 2] - tan[i0 + 2]) * alpha;
      const lenSq = tx * tx + ty * ty + tz * tz;
      if (lenSq > 1e-10) {
        const invLen = 1 / Math.sqrt(lenSq);
        tanOut.set(tx * invLen, ty * invLen, tz * invLen);
      } else {
        tanOut.set(0, 0, 1);
      }
    }
  }

  public getTotalTrackLength(): number {
    return this.totalLength;
  }

  public update(dt: number): TrainFrameEvent {
    if (this.disposed) {
      this.frameEvent.chuffPulse = false;
      this.frameEvent.cylinderSteam = false;
      this.frameEvent.railClick = false;
      this.frameEvent.whistleEvent = null;
      this.frameEvent.carriageDeltaPos.set(0, 0, 0);
      this.frameEvent.carriageDeltaYaw = 0;
      return this.frameEvent;
    }

    const clampedDt = Math.min(Math.max(dt, 0), MAX_DT);

    let whistleEvent: 'arrival' | 'departure' | null = null;
    let deltaArc = 0;
    let longAccel = 0;
    let justStopped = false;
    let takeoffEffort = 0;

    // 1. Advance station schedule state machine
    switch (this.state) {
      case 'cruising': {
        this.speed = CRUISE_SPEED;
        deltaArc = this.speed * clampedDt;
        this.distance = this.wrapDistance(this.distance + deltaArc);
        this.stationStopRemaining = 0;

        const distToStation = this.forwardDistance(
          this.distance,
          this.stationArcDistance,
        );
        if (distToStation <= BRAKE_DISTANCE && distToStation > 0.01) {
          this.state = 'decelerating';
          this.brakeStartDistance = this.distance;
          this.brakeTotalDistance = distToStation;
          this.brakeEntrySpeed = this.speed;
          this.brakeElapsed = 0;
          this.brakePrevOffset = 0;
          // Exact duration for C2 smoothstep velocity decay v(u) = v0 * (1 - 3u^2 + 2u^3)
          this.brakeDuration =
            (2 * this.brakeTotalDistance) / Math.max(this.brakeEntrySpeed, 0.1);
          whistleEvent = 'arrival';
        }
        break;
      }

      case 'decelerating': {
        this.brakeElapsed += clampedDt;
        const u = Math.min(1, this.brakeElapsed / this.brakeDuration);
        const u2 = u * u;
        const u3 = u2 * u;
        const u4 = u2 * u2;

        // Exact integral of 2 * (1 - 3u^2 + 2u^3) over [0, u] is (2u - 2u^3 + u4)
        const offset = this.brakeTotalDistance * (2 * u - 2 * u3 + u4);
        deltaArc = Math.max(0, offset - this.brakePrevOffset);
        this.brakePrevOffset = offset;

        this.distance = this.wrapDistance(this.brakeStartDistance + offset);
        this.speed = this.brakeEntrySpeed * (1 - 3 * u2 + 2 * u3);
        // Exact analytical dv/dt of smoothstep deceleration curve
        longAccel =
          (this.brakeEntrySpeed / Math.max(this.brakeDuration, 0.1)) *
          (-6 * u + 6 * u2);
        this.stationStopRemaining = 0;

        if (u >= 1) {
          this.distance = this.stationArcDistance;
          this.speed = 0;
          this.state = 'stopped';
          this.stationStopRemaining = STATION_HOLD_DURATION;
          this.departureWhistleFired = false;
          justStopped = true;
        }
        break;
      }

      case 'stopped': {
        this.speed = 0;
        deltaArc = 0;
        this.stationStopRemaining = Math.max(
          0,
          this.stationStopRemaining - clampedDt,
        );

        if (
          !this.departureWhistleFired &&
          this.stationStopRemaining <= DEPARTURE_WHISTLE_TIME
        ) {
          this.departureWhistleFired = true;
          whistleEvent = 'departure';
        }

        if (this.stationStopRemaining <= 0) {
          this.stationStopRemaining = 0;
          this.state = 'accelerating';
          this.accelElapsed = 0;
        }
        break;
      }

      case 'accelerating': {
        this.accelElapsed += clampedDt;
        const u = Math.min(1, this.accelElapsed / ACCEL_DURATION);
        // Smoothstep ramp from 0 to CRUISE_SPEED
        const smooth = u * u * (3 - 2 * u);
        this.speed = CRUISE_SPEED * smooth;
        // Exact analytical dv/dt of smoothstep acceleration + initial boiler steam admission torque
        longAccel = (CRUISE_SPEED / ACCEL_DURATION) * (6 * u - 6 * u * u);
        takeoffEffort = Math.sin(u * Math.PI);
        deltaArc = this.speed * clampedDt;
        this.distance = this.wrapDistance(this.distance + deltaArc);
        this.stationStopRemaining = 0;

        if (u >= 1) {
          this.speed = CRUISE_SPEED;
          this.state = 'cruising';
        }
        break;
      }
    }

    // 2. Exact wheel rotation locked to track arc distance (0mm slip through acceleration & braking!)
    const prevPhase = this.wheelPhase;
    this.wheelPhase += deltaArc / this.wheelRadius;

    const quarterTurn = Math.PI * 0.5;
    const prevQuarter = Math.floor(prevPhase / quarterTurn);
    const currQuarter = Math.floor(this.wheelPhase / quarterTurn);
    const chuffPulse = currQuarter > prevQuarter && this.speed > 0.05;

    // 3. Rail joint click every 6.0m of travel
    this.railClickAccum += deltaArc;
    let railClick = false;
    if (this.railClickAccum >= RAIL_JOINT_SPACING) {
      this.railClickAccum %= RAIL_JOINT_SPACING;
      railClick = true;
    }

    // 4. Realistic cylinder-cock steam bursts during takeoff, final braking, and brief halt condensate purge
    if (justStopped) {
      this.stopSteamTimer = STOP_CONDENSATE_STEAM_DURATION;
    } else if (this.stopSteamTimer > 0) {
      this.stopSteamTimer = Math.max(0, this.stopSteamTimer - clampedDt);
    }

    // During slow departure, pulse cylinder-cock bleed rhythmically around piston dead-centers
    const takeoffBleedPulse =
      this.state === 'accelerating' &&
      this.speed < TAKEOFF_STEAM_SPEED_THRESHOLD &&
      (this.speed < 0.45 || Math.abs(Math.sin(this.wheelPhase * 2.0)) > 0.42);
    const cylinderSteam =
      this.stopSteamTimer > 0 ||
      (this.state === 'decelerating' &&
        this.speed > 0.02 &&
        this.speed < BRAKE_STEAM_SPEED_THRESHOLD) ||
      takeoffBleedPulse;

    // 5. Update animated cab firebox draft & ember flicker uniforms (zero heap allocations)
    this.uFireboxTime.value += clampedDt;
    if (chuffPulse) {
      this.chuffDraftBoost = Math.min(
        1.0,
        this.chuffDraftBoost + (this.state === 'accelerating' ? 0.55 : 0.24),
      );
    } else {
      this.chuffDraftBoost *= Math.exp(-3.8 * clampedDt);
    }
    const baseFireHeat =
      this.state === 'accelerating'
        ? 0.96 + takeoffEffort * 0.24
        : this.state === 'cruising'
          ? 0.84
          : this.state === 'decelerating'
            ? 0.68
            : 0.58; // cozy banked glowing coal bed while parked at Winterbahn station
    const targetFireHeat = Math.min(1.35, baseFireHeat + this.chuffDraftBoost * 0.28);
    this.uFireboxHeat.value +=
      (targetFireHeat - this.uFireboxHeat.value) * (1 - Math.exp(-6.5 * clampedDt));

    // 6. Step organic leaf-spring suspension (rail-joint bounce, curve lean, brake-dive, boiler-torque lift)
    if (this.state !== 'stopped' || !this.stoppedPoseSettled) {
      this.updateSuspension(
        clampedDt,
        deltaArc,
        longAccel,
        takeoffEffort,
        chuffPulse,
        railClick,
        justStopped,
      );
    }

    // 6. Update multi-car bogie alignment, wheels/rods, world matrices, and colliders
    //    (skip full hierarchy matrix rebuild while completely settled at station stop)
    if (this.state === 'stopped' && deltaArc === 0 && this.stoppedPoseSettled) {
      this.carriageDeltaPos.set(0, 0, 0);
      this.carriageDeltaYaw = 0;
    } else {
      this.applyCarTransforms();
      this.applyWheelAndRodKinematics();
      this.sockets.root.updateMatrixWorld(true);
      this.syncCarriageTracking(false);
      this.syncSocketWorldPoses();
      this.syncMovingColliders();
      if (this.state === 'stopped' && this.isSuspensionSettled()) {
        this.zeroSuspensionStates();
        this.applyCarTransforms();
        this.sockets.root.updateMatrixWorld(true);
        this.syncCarriageTracking(false);
        this.syncSocketWorldPoses();
        this.syncMovingColliders();
        this.stoppedPoseSettled = true;
      } else {
        this.stoppedPoseSettled = false;
      }
    }

    // 6. Populate reusable frame event
    this.frameEvent.speed = this.speed;
    this.frameEvent.wheelPhase = this.wheelPhase;
    this.frameEvent.chuffPulse = chuffPulse;
    this.frameEvent.cylinderSteam = cylinderSteam;
    this.frameEvent.railClick = railClick;
    this.frameEvent.whistleEvent = whistleEvent;
    this.frameEvent.state = this.state;
    this.frameEvent.stationStopRemaining = this.stationStopRemaining;
    this.frameEvent.carriageDeltaYaw = this.carriageDeltaYaw;
    this.frameEvent.isAtStation = this.state === 'stopped';

    return this.frameEvent;
  }

  public getState(): TrainState {
    return this.state;
  }

  public getStationStopRemaining(): number {
    return this.stationStopRemaining;
  }

  public isNearCarriage(worldPos: THREE.Vector3, maxDistance = 4.2): boolean {
    const dx = worldPos.x - this.carriageWorldPos.x;
    const dz = worldPos.z - this.carriageWorldPos.z;
    const dy = Math.abs(worldPos.y - this.carriageWorldPos.y);
    return dx * dx + dz * dz <= maxDistance * maxDistance && dy <= 4.5;
  }

  public getCarriageBoardingPosition(
    out = new THREE.Vector3(),
  ): THREE.Vector3 {
    this.sockets.root.updateMatrixWorld(true);
    if (this.sockets.passengerSeat) {
      out.setFromMatrixPosition(this.sockets.passengerSeat.matrixWorld);
      // Ensure seat position sits at least above the rail top
      if (out.y < this.carriageWorldPos.y + 0.15) {
        out.y = this.carriageWorldPos.y + 0.5;
      }
    } else {
      out.copy(this.carriageWorldPos);
      out.y += 0.5;
    }
    return out;
  }

  public getCarriageAlightPosition(out = new THREE.Vector3()): THREE.Vector3 {
    // Compute horizontal left normal perpendicular to carriage forward (+Z)
    const fx = this.carriageWorldForward.x;
    const fz = this.carriageWorldForward.z;
    const horizLen = Math.hypot(fx, fz);
    const nfx = horizLen > 1e-6 ? fx / horizLen : 0;
    const nfz = horizLen > 1e-6 ? fz / horizLen : 1;

    // WORLD_UP x forward = (nfz, 0, -nfx)
    this.tmpInward.set(nfz, 0, -nfx);

    // Choose the side pointing inward toward the central market plaza
    const toCenterX = this.trackCentroid.x - this.carriageWorldPos.x;
    const toCenterZ = this.trackCentroid.z - this.carriageWorldPos.z;
    if (this.tmpInward.x * toCenterX + this.tmpInward.z * toCenterZ < 0) {
      this.tmpInward.negate();
    }

    const groundY = Math.max(0, this.carriageWorldPos.y - this.trackData.railHeight);
    out.set(
      this.carriageWorldPos.x + this.tmpInward.x * ALIGHT_INWARD_OFFSET,
      groundY,
      this.carriageWorldPos.z + this.tmpInward.z * ALIGHT_INWARD_OFFSET,
    );
    return out;
  }

  public getCarriageWorldTransform(
    posOut: THREE.Vector3,
    quatOut: THREE.Quaternion,
  ): void {
    posOut.copy(this.carriageWorldPos);
    quatOut.copy(this.carriageWorldQuat);
  }

  public getHeadlampWorldPose(
    posOut: THREE.Vector3,
    dirOut: THREE.Vector3,
  ): void {
    posOut.copy(this.headlampWorldPos);
    dirOut.copy(this.headlampWorldDir);
  }

  public getChimneyWorldPosition(out = new THREE.Vector3()): THREE.Vector3 {
    return out.copy(this.chimneyWorldPos);
  }

  public getCylinderWorldPositions(
    leftOut: THREE.Vector3,
    rightOut: THREE.Vector3,
  ): void {
    leftOut.copy(this.cylinderLWorldPos);
    rightOut.copy(this.cylinderRWorldPos);
  }

  public getFireboxWorldPosition(out = new THREE.Vector3()): THREE.Vector3 {
    return out.copy(this.fireboxWorldPos);
  }

  public getCurrentSpeed(): number {
    return this.speed;
  }

  public dispose(): void {
    this.disposed = true;
    this.speed = 0;

    if (this.fireboxEmberMesh) {
      this.fireboxEmberMesh.parent?.remove(this.fireboxEmberMesh);
      this.fireboxEmberMesh = null;
    }

    for (let i = 0; i < this.ownedGeometries.length; i++) {
      this.ownedGeometries[i].dispose();
    }
    this.ownedGeometries.length = 0;

    for (let i = 0; i < this.ownedMaterials.length; i++) {
      this.ownedMaterials[i].dispose();
    }
    this.ownedMaterials.length = 0;
  }

  private buildControlPoints(
    rawPoints: [number, number, number][],
  ): THREE.Vector3[] {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < rawPoints.length; i++) {
      const p = rawPoints[i];
      pts.push(new THREE.Vector3(p[0], p[1], p[2]));
    }

    // Strip duplicate closing vertex if closed curve already wraps smoothly
    if (
      pts.length >= 2 &&
      pts[0].distanceToSquared(pts[pts.length - 1]) < 1e-6
    ) {
      pts.pop();
    }

    // Defensive fallback perimeter ellipse (~48m x 38m) if input spline is degenerate
    if (pts.length < 3) {
      pts.length = 0;
      const fallbackCount = 24;
      for (let i = 0; i < fallbackCount; i++) {
        const theta = (i / fallbackCount) * Math.PI * 2;
        pts.push(
          new THREE.Vector3(
            Math.cos(theta) * 24,
            this.trackData.railHeight,
            Math.sin(theta) * 19,
          ),
        );
      }
    }

    return pts;
  }

  private resolvePlatformArcDistance(): number {
    const rawStation = this.trackData.stationPosition;
    const hasValidStationPos =
      Array.isArray(rawStation) &&
      rawStation.length === 3 &&
      Number.isFinite(rawStation[0]) &&
      Number.isFinite(rawStation[1]) &&
      Number.isFinite(rawStation[2]);

    const pos = this.samplePositions;

    if (hasValidStationPos) {
      const sx = rawStation[0];
      const sz = rawStation[2];

      // Find nearest sample in XZ plane (platform sits right beside track laterally)
      let bestIndex = 0;
      let bestDistSq = Infinity;
      for (let i = 0; i < SAMPLE_COUNT; i++) {
        const o = i * 3;
        const dx = pos[o] - sx;
        const dz = pos[o + 2] - sz;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIndex = i;
        }
      }

      // Refine locally across the two adjacent segments for sub-millimeter precision
      if (bestDistSq < 25 * 25) {
        const baseS = this.cumulativeLengths[bestIndex];
        const step = this.totalLength / SAMPLE_COUNT;
        let refinedS = baseS;
        let refinedDistSq = bestDistSq;

        const subSteps = 24;
        for (let k = -subSteps; k <= subSteps; k++) {
          const candidateS = this.wrapDistance(
            baseS + (k / subSteps) * step,
          );
          this.sampleAtDistanceInto(candidateS, this.tmpVecA, null);
          const dx = this.tmpVecA.x - sx;
          const dz = this.tmpVecA.z - sz;
          const dSq = dx * dx + dz * dz;
          if (dSq < refinedDistSq) {
            refinedDistSq = dSq;
            refinedS = candidateS;
          }
        }

        return refinedS;
      }
    }

    // Fallback to curve parameter stationT mapped to arc length
    const t = Number.isFinite(this.trackData.stationT)
      ? ((this.trackData.stationT % 1) + 1) % 1
      : 0;
    this.curve.getPoint(t, this.tmpVecA);
    const tx = this.tmpVecA.x;
    const ty = this.tmpVecA.y;
    const tz = this.tmpVecA.z;
    let bestIdx = 0;
    let bestDistSq = Infinity;
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const o = i * 3;
      const dx = pos[o] - tx;
      const dy = pos[o + 1] - ty;
      const dz = pos[o + 2] - tz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestIdx = i;
      }
    }
    return this.cumulativeLengths[bestIdx];
  }

  private getRailY(curveY: number): number {
    if (this.trackIsFlat) {
      return this.trackData.railHeight;
    }
    // If sloped track spline points are authored at ground level, offset by railHeight
    if (this.trackMinY < this.trackData.railHeight * 0.5) {
      return curveY + this.trackData.railHeight;
    }
    return curveY;
  }

  private wrapDistance(s: number): number {
    const len = this.totalLength;
    return ((s % len) + len) % len;
  }

  private forwardDistance(from: number, to: number): number {
    const len = this.totalLength;
    return (((to - from) % len) + len) % len;
  }

  private detectCrankPinSignY(
    wheelA: THREE.Object3D,
    wheelB: THREE.Object3D,
  ): number {
    // Inspect wheel hub/crankpin sub-mesh local Y bounds to match GLB (-Y crankpin) vs procedural (+Y crankpin)
    const maxHubSpan = this.wheelRadius * 1.18;
    const candidates = [wheelA, wheelB];
    for (let c = 0; c < candidates.length; c++) {
      const root = candidates[c];
      let detected = 0;
      root.traverse((obj) => {
        if (detected !== 0 || !(obj instanceof THREE.Mesh)) return;
        const geo = obj.geometry;
        if (!geo) return;
        if (!geo.boundingBox) {
          geo.computeBoundingBox();
        }
        const bb = geo.boundingBox;
        if (!bb) return;
        const spanY = bb.max.y - bb.min.y;
        const midY = (bb.min.y + bb.max.y) * 0.5;
        if (spanY > 0.06 && spanY < maxHubSpan && Math.abs(midY) > 0.02) {
          detected = midY < 0 ? -1 : 1;
        }
      });
      if (detected !== 0) return detected;
    }
    // Fallback: GLB steam_train authors crankpin at -Y (bottom dead center); procedural at +Y
    return this.sockets.locomotive.getObjectByName('LocomotiveBody') ? -1 : 1;
  }

  private findOptionalNode(
    root: THREE.Object3D,
    candidateNames: readonly string[],
    excludeA: THREE.Object3D,
    excludeB: THREE.Object3D,
  ): THREE.Object3D | null {
    const lowered = candidateNames.map((n) => n.toLowerCase());
    let found: THREE.Object3D | null = null;
    root.traverse((obj) => {
      if (found || obj === excludeA || obj === excludeB) return;
      const name = (obj.name ?? '').toLowerCase();
      for (let i = 0; i < lowered.length; i++) {
        if (name === lowered[i] || name.startsWith(lowered[i])) {
          found = obj;
          return;
        }
      }
    });
    return found;
  }

  private collectOptionalAuxWheels(
    carRoot: THREE.Object3D,
    names: readonly string[],
    fallbackRadius: number,
  ): void {
    const lowered = names.map((n) => n.toLowerCase());
    carRoot.traverse((obj) => {
      const name = (obj.name ?? '').toLowerCase();
      for (let i = 0; i < lowered.length; i++) {
        if (name === lowered[i]) {
          const r =
            obj.position.y >= 0.16 && obj.position.y <= 0.6
              ? obj.position.y
              : fallbackRadius;
          obj.matrixAutoUpdate = true;
          this.auxWheels.push({
            node: obj,
            radiusRatio: this.wheelRadius / Math.max(0.15, r),
          });
          return;
        }
      }
    });
  }

  private stepSuspensionCar(
    s: CarSuspensionState,
    dt: number,
    targetHeave: number,
    targetPitch: number,
    targetRoll: number,
    heaveWn: number,
    heaveZeta: number,
    pitchWn: number,
    pitchZeta: number,
    rollWn: number,
    rollZeta: number,
    maxHeave: number,
    maxPitch: number,
    maxRoll: number,
  ): void {
    // Two sub-steps when dt > 0.04 for unconditional spring-damper stability
    const steps = dt > 0.04 ? 2 : 1;
    const h = dt / steps;
    const kh = heaveWn * heaveWn;
    const dh = 2 * heaveZeta * heaveWn;
    const kp = pitchWn * pitchWn;
    const dp = 2 * pitchZeta * pitchWn;
    const kr = rollWn * rollWn;
    const dr = 2 * rollZeta * rollWn;

    for (let i = 0; i < steps; i++) {
      s.heaveVel += (kh * (targetHeave - s.heave) - dh * s.heaveVel) * h;
      s.heave = clampValue(s.heave + s.heaveVel * h, -maxHeave, maxHeave);

      s.pitchVel += (kp * (targetPitch - s.pitch) - dp * s.pitchVel) * h;
      s.pitch = clampValue(s.pitch + s.pitchVel * h, -maxPitch, maxPitch);

      s.rollVel += (kr * (targetRoll - s.roll) - dr * s.rollVel) * h;
      s.roll = clampValue(s.roll + s.rollVel * h, -maxRoll, maxRoll);
    }
  }

  private updateSuspension(
    dt: number,
    deltaArc: number,
    longAccel: number,
    takeoffEffort: number,
    chuffPulse: boolean,
    railClick: boolean,
    justStopped: boolean,
  ): void {
    const speedRatio = clampValue(this.speed / CRUISE_SPEED, 0, 1);

    // 1. Rail-joint clack impulses on Locomotive (synced to railClick), Tender & Carriage (staggered by car spacing)
    if (railClick && speedRatio > 0.04) {
      const imp = 0.35 + 0.65 * speedRatio;
      this.locoSusp.heaveVel -= 0.052 * imp;
      this.locoSusp.pitchVel += 0.030 * imp; // front axle dips into rail joint first
      this.locoSusp.rollVel += this.locoSusp.railSide * 0.046 * imp;
      this.locoSusp.railSide = -this.locoSusp.railSide;
    }

    if (deltaArc > 0) {
      this.tenderSusp.railAccum += deltaArc;
      if (this.tenderSusp.railAccum >= RAIL_JOINT_SPACING) {
        this.tenderSusp.railAccum %= RAIL_JOINT_SPACING;
        const imp = 0.35 + 0.65 * speedRatio;
        this.tenderSusp.heaveVel -= 0.038 * imp;
        this.tenderSusp.pitchVel += 0.022 * imp;
        this.tenderSusp.rollVel += this.tenderSusp.railSide * 0.034 * imp;
        this.tenderSusp.railSide = -this.tenderSusp.railSide;
      }

      this.carriageSusp.railAccum += deltaArc;
      if (this.carriageSusp.railAccum >= RAIL_JOINT_SPACING) {
        this.carriageSusp.railAccum %= RAIL_JOINT_SPACING;
        const imp = 0.30 + 0.70 * speedRatio;
        this.carriageSusp.heaveVel -= 0.020 * imp;
        this.carriageSusp.pitchVel += 0.010 * imp;
        this.carriageSusp.rollVel += this.carriageSusp.railSide * 0.016 * imp;
        this.carriageSusp.railSide = -this.carriageSusp.railSide;
      }
    }

    // 2. Heavy brake-shoe grab settle nod right as train halts cleanly at Platform 1
    if (justStopped) {
      this.locoSusp.pitchVel += 0.068;
      this.tenderSusp.pitchVel += 0.042;
      this.carriageSusp.pitchVel += 0.018;
    }

    // 3. Rhythmic steam-admission boiler torque nudge on each power chuff during station departure
    if (chuffPulse) {
      this.chuffSideSign = -this.chuffSideSign;
      if (this.state === 'accelerating') {
        const power = 0.45 + 0.55 * takeoffEffort;
        this.locoSusp.pitchVel -= 0.024 * power; // nose lifts subtly on steam pulse
        this.locoSusp.rollVel += this.chuffSideSign * 0.016 * power;
        this.locoSusp.heaveVel += 0.010 * power;
      } else if (this.state === 'cruising') {
        this.locoSusp.rollVel += this.chuffSideSign * 0.008;
      }
    }

    // 4. Target pitch from longitudinal dynamics:
    //    In +Z-forward / +X-left local frame: +pitch tilts nose DOWN (brake dive), -pitch lifts nose UP (boiler torque!)
    const brakeDive = longAccel < 0 ? -longAccel * 0.025 : 0;
    const torqueLift =
      longAccel > 0
        ? -(longAccel * 0.021 + takeoffEffort * 0.005)
        : 0;
    const locoTargetPitch = clampValue(brakeDive + torqueLift, -0.022, 0.019);
    const tenderTargetPitch = locoTargetPitch * 0.58;
    const carriageTargetPitch = locoTargetPitch * 0.28;

    // Subtle harmonic piston/track cadence roll + realistic centrifugal curve body lean
    const pistonRoll =
      speedRatio > 0.02
        ? Math.sin(this.wheelPhase) * 0.0032 * speedRatio
        : 0;
    const vSq = this.speed * this.speed;
    const locoCurveRoll = clampValue(this.locoCurveKappa * vSq * 0.011, -0.018, 0.018);
    const tenderCurveRoll = clampValue(this.tenderCurveKappa * vSq * 0.0085, -0.014, 0.014);
    const carriageCurveRoll = clampValue(this.carriageCurveKappa * vSq * 0.006, -0.010, 0.010);

    // 5. Integrate leaf-spring damped oscillators
    this.stepSuspensionCar(
      this.locoSusp,
      dt,
      0,
      locoTargetPitch,
      pistonRoll + locoCurveRoll,
      LOCO_HEAVE_WN,
      LOCO_HEAVE_ZETA,
      LOCO_PITCH_WN,
      LOCO_PITCH_ZETA,
      LOCO_ROLL_WN,
      LOCO_ROLL_ZETA,
      0.009,
      0.026,
      0.028,
    );
    this.stepSuspensionCar(
      this.tenderSusp,
      dt,
      0,
      tenderTargetPitch,
      pistonRoll * 0.65 + tenderCurveRoll,
      TENDER_HEAVE_WN,
      TENDER_HEAVE_ZETA,
      TENDER_PITCH_WN,
      TENDER_PITCH_ZETA,
      TENDER_ROLL_WN,
      TENDER_ROLL_ZETA,
      0.0065,
      0.018,
      0.022,
    );
    this.stepSuspensionCar(
      this.carriageSusp,
      dt,
      0,
      carriageTargetPitch,
      pistonRoll * 0.3 + carriageCurveRoll,
      CARRIAGE_HEAVE_WN,
      CARRIAGE_HEAVE_ZETA,
      CARRIAGE_PITCH_WN,
      CARRIAGE_PITCH_ZETA,
      CARRIAGE_ROLL_WN,
      CARRIAGE_ROLL_ZETA,
      0.0045,
      0.010,
      0.014,
    );
  }

  private isCarSettled(s: CarSuspensionState): boolean {
    return (
      Math.abs(s.heave) < SUSPENSION_SETTLE_EPS &&
      Math.abs(s.heaveVel) < SUSPENSION_SETTLE_EPS &&
      Math.abs(s.pitch) < SUSPENSION_SETTLE_EPS &&
      Math.abs(s.pitchVel) < SUSPENSION_SETTLE_EPS &&
      Math.abs(s.roll) < SUSPENSION_SETTLE_EPS &&
      Math.abs(s.rollVel) < SUSPENSION_SETTLE_EPS
    );
  }

  private isSuspensionSettled(): boolean {
    return (
      this.isCarSettled(this.locoSusp) &&
      this.isCarSettled(this.tenderSusp) &&
      this.isCarSettled(this.carriageSusp)
    );
  }

  private zeroCarSuspension(s: CarSuspensionState): void {
    s.heave = 0;
    s.heaveVel = 0;
    s.pitch = 0;
    s.pitchVel = 0;
    s.roll = 0;
    s.rollVel = 0;
  }

  private zeroSuspensionStates(): void {
    this.zeroCarSuspension(this.locoSusp);
    this.zeroCarSuspension(this.tenderSusp);
    this.zeroCarSuspension(this.carriageSusp);
  }

  private applyCarTransforms(): void {
    const locoS = this.distance;
    const tenderS = this.wrapDistance(this.distance - this.tenderOffset);
    const carriageS = this.wrapDistance(this.distance - this.carriageOffset);

    this.locoCurveKappa = this.alignCarOnTrack(
      this.sockets.locomotive,
      locoS,
      LOCO_HALF_WHEELBASE,
      this.locoSusp,
      this.locoWorldPos,
      this.locoWorldForward,
      this.locoWorldQuat,
    );
    this.tenderCurveKappa = this.alignCarOnTrack(
      this.sockets.tender,
      tenderS,
      TENDER_HALF_WHEELBASE,
      this.tenderSusp,
      this.tenderWorldPos,
      this.tenderWorldForward,
      this.tenderWorldQuat,
    );
    this.carriageCurveKappa = this.alignCarOnTrack(
      this.sockets.carriage,
      carriageS,
      CARRIAGE_HALF_WHEELBASE,
      this.carriageSusp,
      this.carriageWorldPos,
      this.carriageWorldForward,
      this.carriageWorldQuat,
    );
  }

  private alignCarOnTrack(
    car: THREE.Object3D,
    centerArcS: number,
    halfWheelbase: number,
    susp: CarSuspensionState,
    posOut: THREE.Vector3,
    forwardOut: THREE.Vector3,
    quatOut: THREE.Quaternion,
  ): number {
    this.sampleAtDistanceInto(centerArcS + halfWheelbase, this.tmpFront, this.tmpTanFront);
    this.sampleAtDistanceInto(centerArcS - halfWheelbase, this.tmpRear, this.tmpTanRear);

    // Signed horizontal curvature kappa (+left turn -> outward lean to right)
    const crossY =
      this.tmpTanRear.z * this.tmpTanFront.x -
      this.tmpTanRear.x * this.tmpTanFront.z;
    const kappa = crossY / Math.max(0.5, 2 * halfWheelbase);

    this.tmpFront.y = this.getRailY(this.tmpFront.y);
    this.tmpRear.y = this.getRailY(this.tmpRear.y);

    // Midpoint between front and rear bogies sits squarely on the rails
    posOut.addVectors(this.tmpFront, this.tmpRear).multiplyScalar(0.5);

    // Forward direction (+Z local axis) along bogie chord
    forwardOut.subVectors(this.tmpFront, this.tmpRear);
    if (forwardOut.lengthSq() < 1e-8) {
      this.sampleAtDistanceInto(centerArcS, this.tmpVecA, forwardOut);
    }
    forwardOut.normalize();

    // Right-handed orthonormal basis: +X = left, +Y = up, +Z = forward
    this.tmpRight.crossVectors(WORLD_UP, forwardOut);
    if (this.tmpRight.lengthSq() < 1e-8) {
      this.tmpRight.set(1, 0, 0);
    } else {
      this.tmpRight.normalize();
    }
    this.tmpUp.crossVectors(forwardOut, this.tmpRight).normalize();

    this.tmpBasis.makeBasis(this.tmpRight, this.tmpUp, forwardOut);
    quatOut.setFromRotationMatrix(this.tmpBasis);

    // Apply organic leaf-spring heave, pitch (brake-dive / boiler-torque lift), and rail-joint / curve roll
    if (
      Math.abs(susp.heave) > 1e-6 ||
      Math.abs(susp.pitch) > 1e-6 ||
      Math.abs(susp.roll) > 1e-6
    ) {
      posOut.addScaledVector(this.tmpUp, susp.heave);
      this.tmpSuspEuler.set(susp.pitch, 0, susp.roll, 'YXZ');
      this.tmpSuspQuat.setFromEuler(this.tmpSuspEuler);
      quatOut.multiply(this.tmpSuspQuat);
    }

    // Apply directly when parent is at world origin (common case), or convert into parent space
    const parent = car.parent;
    if (parent && !this.isIdentityMatrix(parent.matrixWorld)) {
      parent.updateWorldMatrix(true, false);
      this.tmpParentInv.copy(parent.matrixWorld).invert();
      car.position.copy(posOut).applyMatrix4(this.tmpParentInv);
      parent.getWorldQuaternion(this.tmpParentQuat).invert();
      car.quaternion.copy(this.tmpParentQuat).multiply(quatOut);
    } else {
      car.position.copy(posOut);
      car.quaternion.copy(quatOut);
    }
    return kappa;
  }

  private applyWheelAndRodKinematics(): void {
    const leftPhase = this.wheelPhase;
    // Authentic 90-degree quartered steam locomotive: right crankpins lead left by pi/2
    // so one cylinder always has full torque while the opposite side passes dead center
    const rightPhase = leftPhase + Math.PI * 0.5;
    const { wheels, rods } = this.sockets;

    // Spin driving wheels around local +X matching exact forward rolling along +Z (v = omega * R)
    wheels.fl.rotation.x = leftPhase;
    wheels.rl.rotation.x = leftPhase;
    wheels.fr.rotation.x = rightPhase;
    wheels.rr.rotation.x = rightPhase;

    // Exact circular crankpin orbit for a crankpin resting at (0, crankPinSignY * crankRadius, 0):
    // Rx(theta) * (0, s*r, 0)^T = (0, s*r*cos(theta), s*r*sin(theta))^T
    const signedR = this.crankPinSignY * this.crankRadius;
    const cosL = Math.cos(leftPhase);
    const sinL = Math.sin(leftPhase);
    const leftDy = signedR * cosL;
    const leftDz = signedR * sinL;
    // cos(leftPhase + pi/2) = -sinL, sin(leftPhase + pi/2) = +cosL
    const rightDy = -signedR * sinL;
    const rightDz = signedR * cosL;

    rods.left.position.set(
      this.rodLeftBasePos.x,
      this.rodLeftBasePos.y + leftDy,
      this.rodLeftBasePos.z + leftDz,
    );
    rods.right.position.set(
      this.rodRightBasePos.x,
      this.rodRightBasePos.y + rightDy,
      this.rodRightBasePos.z + rightDz,
    );

    // True slider-crank reciprocating piston / crosshead motion (guarded for optional authored nodes)
    const L = this.connectingRodLength;
    const L2 = L * L;
    if (this.pistonLeft || this.mainRodLeft) {
      const horizL = Math.sqrt(Math.max(1e-4, L2 - leftDy * leftDy));
      if (this.pistonLeft) {
        this.pistonLeft.position.z = this.pistonLeftBaseZ + leftDz + (horizL - L);
      }
      if (this.mainRodLeft) {
        this.mainRodLeft.position.set(
          this.mainRodLeftBasePos.x,
          this.mainRodLeftBasePos.y + leftDy,
          this.mainRodLeftBasePos.z + leftDz,
        );
        this.mainRodLeft.rotation.x = Math.atan2(-leftDy, horizL);
      }
    }
    if (this.pistonRight || this.mainRodRight) {
      const horizR = Math.sqrt(Math.max(1e-4, L2 - rightDy * rightDy));
      if (this.pistonRight) {
        this.pistonRight.position.z = this.pistonRightBaseZ + rightDz + (horizR - L);
      }
      if (this.mainRodRight) {
        this.mainRodRight.position.set(
          this.mainRodRightBasePos.x,
          this.mainRodRightBasePos.y + rightDy,
          this.mainRodRightBasePos.z + rightDz,
        );
        this.mainRodRight.rotation.x = Math.atan2(-rightDy, horizR);
      }
    }

    // Spin any unbatched tender / carriage wheel nodes proportionally to their radius
    for (let i = 0; i < this.auxWheels.length; i++) {
      const aw = this.auxWheels[i];
      aw.node.rotation.x = leftPhase * aw.radiusRatio;
    }
  }

  private syncCarriageTracking(initial: boolean): void {
    this.carriageMatrixWorld.copy(this.sockets.carriage.matrixWorld);
    this.carriageMatrixWorld.decompose(
      this.carriageWorldPos,
      this.carriageWorldQuat,
      this.tmpScale,
    );
    this.carriageWorldForward
      .set(0, 0, 1)
      .applyQuaternion(this.carriageWorldQuat)
      .normalize();

    const currYaw = Math.atan2(
      this.carriageWorldForward.x,
      this.carriageWorldForward.z,
    );

    if (initial) {
      this.carriageDeltaPos.set(0, 0, 0);
      this.carriageDeltaYaw = 0;
    } else {
      this.carriageDeltaPos.subVectors(
        this.carriageWorldPos,
        this.prevCarriagePos,
      );
      this.carriageDeltaYaw = wrapAnglePi(currYaw - this.prevCarriageYaw);
    }

    this.prevCarriagePos.copy(this.carriageWorldPos);
    this.prevCarriageYaw = currYaw;
  }

  private syncSocketWorldPoses(): void {
    this.chimneyWorldPos.setFromMatrixPosition(this.sockets.chimney.matrixWorld);
    this.cylinderLWorldPos.setFromMatrixPosition(
      this.sockets.cylinderL.matrixWorld,
    );
    this.cylinderRWorldPos.setFromMatrixPosition(
      this.sockets.cylinderR.matrixWorld,
    );
    this.fireboxWorldPos.setFromMatrixPosition(this.sockets.firebox.matrixWorld);

    this.sockets.headlamp.matrixWorld.decompose(
      this.headlampWorldPos,
      this.tmpQuat,
      this.tmpScale,
    );
    this.headlampWorldDir
      .set(0, 0, 1)
      .applyQuaternion(this.tmpQuat)
      .normalize();
  }

  private syncMovingColliders(): void {
    const locoCol = this.movingColliders[0];
    if (locoCol.center) {
      locoCol.center.set(
        this.locoWorldPos.x,
        this.locoWorldPos.y + (locoCol.halfHeight ?? 1.8),
        this.locoWorldPos.z,
      );
    }

    const tenderCol = this.movingColliders[1];
    if (tenderCol.center) {
      tenderCol.center.set(
        this.tenderWorldPos.x,
        this.tenderWorldPos.y + (tenderCol.halfHeight ?? 1.5),
        this.tenderWorldPos.z,
      );
    }

    const carriageCol = this.movingColliders[2];
    if (carriageCol.center) {
      carriageCol.center.set(
        this.carriageWorldPos.x,
        this.carriageWorldPos.y + (carriageCol.halfHeight ?? 1.7),
        this.carriageWorldPos.z,
      );
    }
  }

  private isIdentityMatrix(m: THREE.Matrix4): boolean {
    const e = m.elements;
    return (
      Math.abs(e[0] - 1) < 1e-6 &&
      Math.abs(e[5] - 1) < 1e-6 &&
      Math.abs(e[10] - 1) < 1e-6 &&
      Math.abs(e[15] - 1) < 1e-6 &&
      Math.abs(e[1]) < 1e-6 &&
      Math.abs(e[2]) < 1e-6 &&
      Math.abs(e[3]) < 1e-6 &&
      Math.abs(e[4]) < 1e-6 &&
      Math.abs(e[6]) < 1e-6 &&
      Math.abs(e[7]) < 1e-6 &&
      Math.abs(e[8]) < 1e-6 &&
      Math.abs(e[9]) < 1e-6 &&
      Math.abs(e[11]) < 1e-6 &&
      Math.abs(e[12]) < 1e-6 &&
      Math.abs(e[13]) < 1e-6 &&
      Math.abs(e[14]) < 1e-6
    );
  }

  // -------------------------------------------------------------------------
  // Hardware Mesh Consolidation & Animated Cab Firebox Glow (WebGPU TSL)
  // -------------------------------------------------------------------------

  private createUnifiedTrainHardwareMaterial(): THREE.MeshStandardNodeMaterial {
    const mat = new THREE.MeshStandardNodeMaterial();
    mat.name = 'TrainHardwareUnifiedTSL';
    mat.roughness = 1.0;
    mat.metalness = 1.0;
    mat.envMapIntensity = 1.2;
    mat.side = THREE.FrontSide;

    const vPbr = varying(attribute('aTrainPbr', 'vec2'), 'vTrainPbr');
    const baseRough = vPbr.x;
    const baseMetal = vPbr.y;

    // Subtle oiled-machinery micro-sheen across wheel spokes, steel tires & antique brass crankpins
    const grain = sin(positionLocal.y.mul(48.0).add(positionLocal.z.mul(48.0)))
      .mul(0.035)
      .add(1.0);
    mat.colorNode = vertexColor().rgb.mul(grain);
    mat.roughnessNode = clamp(baseRough.add(float(1.0).sub(grain).mul(0.5)), 0.14, 0.82);
    mat.metalnessNode = baseMetal;

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const oneMinus = float(1.0).sub(max(dot(normalWorld, viewDir), 0.0));
    const rim = oneMinus.mul(oneMinus).mul(oneMinus);
    mat.emissiveNode = vec3(0.08, 0.065, 0.05).mul(rim).mul(baseMetal.mul(0.6).add(0.4));

    this.ownedMaterials.push(mat);
    return mat;
  }

  private resolveHardwarePartPbr(
    mat: THREE.Material | null,
    outColor: THREE.Color,
  ): [number, number] {
    const name = (mat?.name ?? '').toLowerCase();
    if (name.includes('brass')) {
      outColor.setHex(0xcda557);
      return [0.28, 0.90];
    }
    if (name.includes('steel') || name.includes('rail')) {
      outColor.setHex(0x9098a4);
      return [0.24, 0.90];
    }
    if (name.includes('iron') || name.includes('boiler')) {
      outColor.setHex(0x25282e);
      return [0.50, 0.68];
    }
    if (name.includes('crimson')) {
      outColor.setHex(0x7c1418);
      return [0.28, 0.22];
    }
    if (mat && 'color' in mat && (mat as THREE.MeshStandardMaterial).color) {
      outColor.copy((mat as THREE.MeshStandardMaterial).color);
    } else {
      outColor.setHex(0x7c1418);
    }
    const rough =
      mat && 'roughness' in mat && typeof (mat as THREE.MeshStandardMaterial).roughness === 'number'
        ? (mat as THREE.MeshStandardMaterial).roughness
        : 0.34;
    const metal =
      mat && 'metalness' in mat && typeof (mat as THREE.MeshStandardMaterial).metalness === 'number'
        ? (mat as THREE.MeshStandardMaterial).metalness
        : 0.25;
    return [rough, metal];
  }

  private consolidateTrainHardwareMeshes(): void {
    const { wheels, rods } = this.sockets;
    const assemblies: THREE.Object3D[] = [
      wheels.fl,
      wheels.fr,
      wheels.rl,
      wheels.rr,
      rods.left,
      rods.right,
    ];
    for (let i = 0; i < this.auxWheels.length; i++) {
      assemblies.push(this.auxWheels[i].node);
    }

    let hardwareMat: THREE.MeshStandardNodeMaterial | null = null;
    for (let i = 0; i < assemblies.length; i++) {
      const asm = assemblies[i];
      if (!asm) continue;
      hardwareMat = this.mergeHardwareAssembly(asm, hardwareMat);
    }

    // Also consolidate any unbatched identical-material static siblings on each car (e.g. procedural fallback)
    const excluded = new Set<THREE.Object3D>([
      wheels.fl,
      wheels.fr,
      wheels.rl,
      wheels.rr,
      rods.left,
      rods.right,
      this.sockets.chimney,
      this.sockets.firebox,
      this.sockets.headlamp,
      this.sockets.cylinderL,
      this.sockets.cylinderR,
    ]);
    if (this.sockets.passengerSeat) excluded.add(this.sockets.passengerSeat);
    if (this.pistonLeft) excluded.add(this.pistonLeft);
    if (this.pistonRight) excluded.add(this.pistonRight);
    if (this.mainRodLeft) excluded.add(this.mainRodLeft);
    if (this.mainRodRight) excluded.add(this.mainRodRight);
    for (let i = 0; i < this.auxWheels.length; i++) {
      excluded.add(this.auxWheels[i].node);
    }
    if (this.sockets.carriageLanterns) {
      for (let i = 0; i < this.sockets.carriageLanterns.length; i++) {
        excluded.add(this.sockets.carriageLanterns[i]);
      }
    }

    this.mergeDuplicateStaticSiblings(this.sockets.locomotive, excluded, 'LocoStatic');
    this.mergeDuplicateStaticSiblings(this.sockets.tender, excluded, 'TenderStatic');
    this.mergeDuplicateStaticSiblings(this.sockets.carriage, excluded, 'CarriageStatic');
  }

  private mergeHardwareAssembly(
    assembly: THREE.Object3D,
    sharedMat: THREE.MeshStandardNodeMaterial | null,
  ): THREE.MeshStandardNodeMaterial | null {
    const meshes: THREE.Mesh[] = [];
    assembly.traverse((obj) => {
      if (obj instanceof THREE.Mesh && !(obj instanceof THREE.SkinnedMesh)) {
        if (!Array.isArray(obj.material) && obj.geometry) {
          meshes.push(obj);
        }
      }
    });
    if (meshes.length < 2) return sharedMat;

    assembly.updateMatrixWorld(true);
    const invAsm = new THREE.Matrix4().copy(assembly.matrixWorld).invert();
    const relMat = new THREE.Matrix4();
    const normMat = new THREE.Matrix3();
    const vTmp = new THREE.Vector3();
    const colTmp = new THREE.Color();

    let totalVerts = 0;
    const prepared: Array<{
      geo: THREE.BufferGeometry;
      disposeTemp: boolean;
      matrix: THREE.Matrix4;
      r: number;
      g: number;
      b: number;
      rough: number;
      metal: number;
    }> = [];

    for (let i = 0; i < meshes.length; i++) {
      const m = meshes[i];
      const srcGeo = m.geometry;
      const nonIdx = srcGeo.index ? srcGeo.toNonIndexed() : srcGeo;
      const posAttr = nonIdx.getAttribute('position');
      if (!posAttr || posAttr.count === 0) {
        if (nonIdx !== srcGeo) nonIdx.dispose();
        continue;
      }
      relMat.multiplyMatrices(invAsm, m.matrixWorld);
      const [rough, metal] = this.resolveHardwarePartPbr(
        m.material as THREE.Material | null,
        colTmp,
      );
      prepared.push({
        geo: nonIdx,
        disposeTemp: nonIdx !== srcGeo,
        matrix: relMat.clone(),
        r: colTmp.r,
        g: colTmp.g,
        b: colTmp.b,
        rough,
        metal,
      });
      totalVerts += posAttr.count;
    }

    if (prepared.length < 2 || totalVerts === 0) {
      for (let i = 0; i < prepared.length; i++) {
        if (prepared[i].disposeTemp) prepared[i].geo.dispose();
      }
      return sharedMat;
    }

    const positions = new Float32Array(totalVerts * 3);
    const normals = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const colors = new Float32Array(totalVerts * 3);
    const pbrs = new Float32Array(totalVerts * 2);

    let cursor = 0;
    for (let pIdx = 0; pIdx < prepared.length; pIdx++) {
      const p = prepared[pIdx];
      const posAttr = p.geo.getAttribute('position');
      const normAttr = p.geo.getAttribute('normal');
      const uvAttr = p.geo.getAttribute('uv');
      const count = posAttr.count;
      normMat.getNormalMatrix(p.matrix);

      for (let i = 0; i < count; i++) {
        const o3 = (cursor + i) * 3;
        const o2 = (cursor + i) * 2;
        vTmp.set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)).applyMatrix4(p.matrix);
        positions[o3] = vTmp.x;
        positions[o3 + 1] = vTmp.y;
        positions[o3 + 2] = vTmp.z;

        if (normAttr) {
          vTmp.set(normAttr.getX(i), normAttr.getY(i), normAttr.getZ(i)).applyMatrix3(normMat);
          const lenSq = vTmp.lengthSq();
          if (lenSq > 1e-10) vTmp.divideScalar(Math.sqrt(lenSq));
          else vTmp.set(0, 1, 0);
        } else {
          vTmp.set(0, 1, 0);
        }
        normals[o3] = vTmp.x;
        normals[o3 + 1] = vTmp.y;
        normals[o3 + 2] = vTmp.z;

        if (uvAttr) {
          uvs[o2] = uvAttr.getX(i);
          uvs[o2 + 1] = uvAttr.getY(i);
        }

        colors[o3] = p.r;
        colors[o3 + 1] = p.g;
        colors[o3 + 2] = p.b;
        pbrs[o2] = p.rough;
        pbrs[o2 + 1] = p.metal;
      }

      cursor += count;
      if (p.disposeTemp) p.geo.dispose();
    }

    const mergedGeo = new THREE.BufferGeometry();
    mergedGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    mergedGeo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    mergedGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    mergedGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    mergedGeo.setAttribute('aTrainPbr', new THREE.BufferAttribute(pbrs, 2));
    mergedGeo.computeBoundingBox();
    mergedGeo.computeBoundingSphere();
    this.ownedGeometries.push(mergedGeo);

    const mat = sharedMat ?? this.createUnifiedTrainHardwareMaterial();
    const mergedMesh = new THREE.Mesh(mergedGeo, mat);
    mergedMesh.name = `${assembly.name || 'TrainHardware'}_Merged`;
    mergedMesh.castShadow = false;
    mergedMesh.receiveShadow = true;
    mergedMesh.frustumCulled = true;

    for (let i = 0; i < meshes.length; i++) {
      const oldMesh = meshes[i];
      if (oldMesh === assembly) {
        oldMesh.geometry.dispose();
        oldMesh.geometry = mergedGeo;
        oldMesh.material = mat;
      } else {
        oldMesh.parent?.remove(oldMesh);
        oldMesh.geometry.dispose();
      }
    }
    if (!(assembly instanceof THREE.Mesh)) {
      assembly.add(mergedMesh);
    }
    return mat;
  }

  private mergeDuplicateStaticSiblings(
    carRoot: THREE.Object3D,
    excluded: Set<THREE.Object3D>,
    prefix: string,
  ): void {
    const groups = new Map<
      string,
      { mat: THREE.Material; castShadow: boolean; receiveShadow: boolean; meshes: THREE.Mesh[] }
    >();

    const visit = (node: THREE.Object3D) => {
      if (excluded.has(node)) return;
      const lower = (node.name ?? '').toLowerCase();
      if (
        lower.startsWith('socket_') ||
        lower.startsWith('wheel_') ||
        lower.startsWith('rod_') ||
        lower.includes('engineer')
      ) {
        return;
      }
      if (node instanceof THREE.SkinnedMesh) return;
      if (node instanceof THREE.Mesh && !Array.isArray(node.material) && node.geometry) {
        const key = `${node.material.uuid}_${node.castShadow ? 1 : 0}_${node.receiveShadow ? 1 : 0}`;
        let entry = groups.get(key);
        if (!entry) {
          entry = {
            mat: node.material,
            castShadow: node.castShadow,
            receiveShadow: node.receiveShadow,
            meshes: [],
          };
          groups.set(key, entry);
        }
        entry.meshes.push(node);
      }
      for (let i = 0; i < node.children.length; i++) {
        visit(node.children[i]);
      }
    };
    visit(carRoot);

    carRoot.updateMatrixWorld(true);
    const invCar = new THREE.Matrix4().copy(carRoot.matrixWorld).invert();
    const relMat = new THREE.Matrix4();
    const normMat = new THREE.Matrix3();
    const vTmp = new THREE.Vector3();

    let batchIdx = 0;
    for (const entry of groups.values()) {
      if (entry.meshes.length < 2) continue;

      let totalVerts = 0;
      let allHaveColor = true;
      const parts: Array<{ geo: THREE.BufferGeometry; disposeTemp: boolean; matrix: THREE.Matrix4 }> = [];

      for (let i = 0; i < entry.meshes.length; i++) {
        const m = entry.meshes[i];
        const srcGeo = m.geometry;
        const nonIdx = srcGeo.index ? srcGeo.toNonIndexed() : srcGeo;
        const posAttr = nonIdx.getAttribute('position');
        if (!posAttr || posAttr.count === 0) {
          if (nonIdx !== srcGeo) nonIdx.dispose();
          continue;
        }
        if (!nonIdx.getAttribute('color')) allHaveColor = false;
        relMat.multiplyMatrices(invCar, m.matrixWorld);
        parts.push({ geo: nonIdx, disposeTemp: nonIdx !== srcGeo, matrix: relMat.clone() });
        totalVerts += posAttr.count;
      }

      if (parts.length < 2 || totalVerts === 0) {
        for (let i = 0; i < parts.length; i++) {
          if (parts[i].disposeTemp) parts[i].geo.dispose();
        }
        continue;
      }

      const positions = new Float32Array(totalVerts * 3);
      const normals = new Float32Array(totalVerts * 3);
      const uvs = new Float32Array(totalVerts * 2);
      const colors = allHaveColor ? new Float32Array(totalVerts * 3) : null;

      let cursor = 0;
      for (let pIdx = 0; pIdx < parts.length; pIdx++) {
        const p = parts[pIdx];
        const posAttr = p.geo.getAttribute('position');
        const normAttr = p.geo.getAttribute('normal');
        const uvAttr = p.geo.getAttribute('uv');
        const colAttr = colors ? p.geo.getAttribute('color') : null;
        const count = posAttr.count;
        normMat.getNormalMatrix(p.matrix);

        for (let i = 0; i < count; i++) {
          const o3 = (cursor + i) * 3;
          const o2 = (cursor + i) * 2;
          vTmp.set(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)).applyMatrix4(p.matrix);
          positions[o3] = vTmp.x;
          positions[o3 + 1] = vTmp.y;
          positions[o3 + 2] = vTmp.z;

          if (normAttr) {
            vTmp.set(normAttr.getX(i), normAttr.getY(i), normAttr.getZ(i)).applyMatrix3(normMat);
            const lenSq = vTmp.lengthSq();
            if (lenSq > 1e-10) vTmp.divideScalar(Math.sqrt(lenSq));
            else vTmp.set(0, 1, 0);
          } else {
            vTmp.set(0, 1, 0);
          }
          normals[o3] = vTmp.x;
          normals[o3 + 1] = vTmp.y;
          normals[o3 + 2] = vTmp.z;

          if (uvAttr) {
            uvs[o2] = uvAttr.getX(i);
            uvs[o2 + 1] = uvAttr.getY(i);
          }
          if (colors && colAttr) {
            colors[o3] = colAttr.getX(i);
            colors[o3 + 1] = colAttr.getY(i);
            colors[o3 + 2] = colAttr.getZ(i);
          }
        }

        cursor += count;
        if (p.disposeTemp) p.geo.dispose();
      }

      const mergedGeo = new THREE.BufferGeometry();
      mergedGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      mergedGeo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
      mergedGeo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      if (colors) {
        mergedGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      }
      mergedGeo.computeBoundingBox();
      mergedGeo.computeBoundingSphere();
      this.ownedGeometries.push(mergedGeo);

      const mergedMesh = new THREE.Mesh(mergedGeo, entry.mat);
      mergedMesh.name = `${prefix}_Merged_${batchIdx++}`;
      mergedMesh.castShadow = entry.castShadow;
      mergedMesh.receiveShadow = entry.receiveShadow;
      mergedMesh.updateMatrix();
      mergedMesh.matrixAutoUpdate = false;
      carRoot.add(mergedMesh);

      for (let i = 0; i < entry.meshes.length; i++) {
        const old = entry.meshes[i];
        old.parent?.remove(old);
        old.geometry.dispose();
      }
    }
  }

  /**
   * Mounts a compact flickering incandescent coal-ember firebox hearth inside `sockets.firebox`
   * (zero extra PointLights; pairs seamlessly with App.ts's dynamic firebox PointLight!).
   */
  private installCabFireboxGlow(): void {
    const firebox = this.sockets.firebox;
    if (!firebox) return;

    const geo = new THREE.SphereGeometry(0.18, 12, 8);
    geo.scale(1.18, 0.72, 0.56);
    this.ownedGeometries.push(geo);

    const mat = new THREE.MeshBasicNodeMaterial();
    mat.name = 'TrainFireboxGlowTSL';
    mat.fog = false;
    mat.lights = false;
    mat.side = THREE.FrontSide;

    const t = this.uFireboxTime;
    const p = uv();
    // Multi-frequency turbulent coal-bed flicker + forced-draft chuff flare
    const waveA = sin(p.x.mul(14.0).add(t.mul(5.8)))
      .mul(sin(p.y.mul(11.0).sub(t.mul(4.1))))
      .mul(0.5)
      .add(0.5);
    const waveB = sin(p.x.mul(23.0).sub(p.y.mul(19.0)).add(t.mul(9.2)))
      .mul(0.5)
      .add(0.5);
    const draftFlicker = sin(t.mul(7.4)).mul(0.09).add(sin(t.mul(16.2)).mul(0.05)).add(0.92);
    const emberMix = clamp(waveA.mul(0.62).add(waveB.mul(0.38)), 0.0, 1.0);
    const centerCore = smoothstep(0.08, 0.72, float(1.0).sub(p.y.sub(0.42).abs().mul(1.8)));

    const deepCoal = vec3(0.42, 0.045, 0.008);
    const brightOrange = vec3(1.25, 0.34, 0.045);
    const whiteGold = vec3(1.65, 0.92, 0.28);

    const baseGlow = mix(deepCoal, brightOrange, emberMix);
    const hotCore = mix(baseGlow, whiteGold, smoothstep(0.62, 0.96, emberMix).mul(centerCore));
    mat.colorNode = hotCore.mul(this.uFireboxHeat).mul(draftFlicker);
    this.ownedMaterials.push(mat);

    const hearth = new THREE.Mesh(geo, mat);
    hearth.name = 'Train_FireboxEmberHearth';
    hearth.position.set(0, -0.02, 0.02);
    hearth.castShadow = false;
    hearth.receiveShadow = false;
    hearth.frustumCulled = true;
    hearth.updateMatrix();
    hearth.matrixAutoUpdate = false;
    firebox.add(hearth);
    this.fireboxEmberMesh = hearth;
  }
}
