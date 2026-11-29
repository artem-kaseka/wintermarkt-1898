import * as THREE from 'three/webgpu';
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
const TAKEOFF_STEAM_SPEED_THRESHOLD = 1.8; // m/s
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

const WORLD_UP = new THREE.Vector3(0, 1, 0);
const MAX_DT = 0.1;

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

  private readonly samplePositions: THREE.Vector3[] = [];
  private readonly sampleTangents: THREE.Vector3[] = [];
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
  private readonly rodLeftBasePos: THREE.Vector3;
  private readonly rodRightBasePos: THREE.Vector3;

  // Kinematic & schedule state
  private state: TrainState = 'cruising';
  private distance = 0;
  private speed = CRUISE_SPEED;
  private wheelPhase = 0;
  private stationStopRemaining = 0;
  private departureWhistleFired = false;
  private railClickAccum = 0;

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

  private readonly prevCarriagePos = new THREE.Vector3();
  private prevCarriageYaw = 0;
  private readonly carriageDeltaPos = new THREE.Vector3();
  private carriageDeltaYaw = 0;

  // Moving colliders (pre-allocated, updated in-place every frame)
  private readonly movingColliders: StaticCollider[];

  // Reusable scratch objects (zero per-frame allocations)
  private readonly tmpFront = new THREE.Vector3();
  private readonly tmpRear = new THREE.Vector3();
  private readonly tmpTangent = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpBasis = new THREE.Matrix4();
  private readonly tmpParentInv = new THREE.Matrix4();
  private readonly tmpParentQuat = new THREE.Quaternion();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpInward = new THREE.Vector3();

  // Reusable frame event payload
  private readonly frameEvent: TrainFrameEvent;

  private disposed = false;

  constructor(sockets: TrainSockets, trackData: TrackSplineData) {
    this.sockets = sockets;
    this.trackData = trackData;

    this.wheelRadius = sockets.wheelRadius > 0.01 ? sockets.wheelRadius : 0.42;
    this.crankRadius = sockets.crankRadius > 0 ? sockets.crankRadius : 0.22;
    this.rodLeftBasePos = sockets.rods.left.position.clone();
    this.rodRightBasePos = sockets.rods.right.position.clone();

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
    for (const pt of controlPoints) {
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }
    this.trackMinY = Number.isFinite(minY) ? minY : 0;
    this.trackIsFlat = maxY - minY <= 0.05;

    // 2. Precompute high-precision 1200-sample arc-length lookup table
    this.cumulativeLengths = new Float64Array(SAMPLE_COUNT + 1);
    let accumLen = 0;
    this.trackCentroid.set(0, 0, 0);

    for (let i = 0; i <= SAMPLE_COUNT; i++) {
      const u = i / SAMPLE_COUNT;
      const pos = this.curve.getPoint(u);
      const tan = this.curve.getTangent(u);
      if (tan.lengthSq() > 1e-10) {
        tan.normalize();
      } else {
        tan.set(0, 0, 1);
      }

      if (i > 0) {
        accumLen += pos.distanceTo(this.samplePositions[i - 1]);
      }

      this.samplePositions.push(pos);
      this.sampleTangents.push(tan);
      this.cumulativeLengths[i] = accumLen;

      if (i < SAMPLE_COUNT) {
        this.trackCentroid.add(pos);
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
    this.syncMovingColliders();
  }

  /**
   * Samples interpolated position and unit tangent along the perimeter spline at arc distance `s`.
   */
  public sampleAtDistance(
    s: number,
    posOut = new THREE.Vector3(),
    tanOut = new THREE.Vector3(),
  ): SplineSample {
    const wrapped = this.wrapDistance(s);

    // Binary search in cumulativeLengths [0..SAMPLE_COUNT]
    let lo = 0;
    let hi = SAMPLE_COUNT;
    while (lo < hi - 1) {
      const mid = (lo + hi) >>> 1;
      if (this.cumulativeLengths[mid] <= wrapped) {
        lo = mid;
      } else {
        hi = mid;
      }
    }

    const segStart = this.cumulativeLengths[lo];
    const segEnd = this.cumulativeLengths[lo + 1];
    const segLen = segEnd - segStart;
    const alpha = segLen > 1e-9 ? (wrapped - segStart) / segLen : 0;

    posOut.lerpVectors(
      this.samplePositions[lo],
      this.samplePositions[lo + 1],
      alpha,
    );
    tanOut.lerpVectors(
      this.sampleTangents[lo],
      this.sampleTangents[lo + 1],
      alpha,
    );
    if (tanOut.lengthSq() > 1e-10) {
      tanOut.normalize();
    } else {
      tanOut.set(0, 0, 1);
    }

    return { position: posOut, tangent: tanOut };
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

        // Exact integral of 2 * (1 - 3u^2 + 2u^3) over [0, u] is (2u - 2u^3 + u^4)
        const offset = this.brakeTotalDistance * (2 * u - 2 * u3 + u4);
        deltaArc = Math.max(0, offset - this.brakePrevOffset);
        this.brakePrevOffset = offset;

        this.distance = this.wrapDistance(this.brakeStartDistance + offset);
        this.speed = this.brakeEntrySpeed * (1 - 3 * u2 + 2 * u3);
        this.stationStopRemaining = 0;

        if (u >= 1) {
          this.distance = this.stationArcDistance;
          this.speed = 0;
          this.state = 'stopped';
          this.stationStopRemaining = STATION_HOLD_DURATION;
          this.departureWhistleFired = false;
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

    // 2. Exact wheel rotation & piston exhaust chuff pulses (4 per revolution)
    const omega = this.speed / this.wheelRadius;
    const prevPhase = this.wheelPhase;
    this.wheelPhase += omega * clampedDt;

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

    // 4. Lateral cylinder steam bursts during final braking & initial takeoff
    const cylinderSteam =
      (this.state === 'decelerating' &&
        this.speed > 0.02 &&
        this.speed < BRAKE_STEAM_SPEED_THRESHOLD) ||
      (this.state === 'accelerating' &&
        this.speed < TAKEOFF_STEAM_SPEED_THRESHOLD);

    // 5. Update multi-car bogie alignment, wheels/rods, world matrices, and colliders
    this.applyCarTransforms();
    this.applyWheelAndRodKinematics();
    this.sockets.root.updateMatrixWorld(true);
    this.syncCarriageTracking(false);
    this.syncMovingColliders();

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
      this.sockets.passengerSeat.getWorldPosition(out);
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
    this.sockets.root.updateMatrixWorld(true);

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
    this.sockets.carriage.getWorldPosition(posOut);
    this.sockets.carriage.getWorldQuaternion(quatOut);
  }

  public getHeadlampWorldPose(
    posOut: THREE.Vector3,
    dirOut: THREE.Vector3,
  ): void {
    this.sockets.headlamp.getWorldPosition(posOut);
    this.sockets.headlamp.getWorldQuaternion(this.tmpQuat);
    dirOut.set(0, 0, 1).applyQuaternion(this.tmpQuat).normalize();
  }

  public getChimneyWorldPosition(out = new THREE.Vector3()): THREE.Vector3 {
    this.sockets.chimney.getWorldPosition(out);
    return out;
  }

  public getCylinderWorldPositions(
    leftOut: THREE.Vector3,
    rightOut: THREE.Vector3,
  ): void {
    this.sockets.cylinderL.getWorldPosition(leftOut);
    this.sockets.cylinderR.getWorldPosition(rightOut);
  }

  public getFireboxWorldPosition(out = new THREE.Vector3()): THREE.Vector3 {
    this.sockets.firebox.getWorldPosition(out);
    return out;
  }

  public getCurrentSpeed(): number {
    return this.speed;
  }

  public dispose(): void {
    this.disposed = true;
    this.speed = 0;
  }

  private buildControlPoints(
    rawPoints: [number, number, number][],
  ): THREE.Vector3[] {
    const pts: THREE.Vector3[] = [];
    for (const p of rawPoints) {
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

    if (hasValidStationPos) {
      const stationPos = new THREE.Vector3(
        rawStation[0],
        rawStation[1],
        rawStation[2],
      );

      // Find nearest sample in XZ plane (platform sits right beside track laterally)
      let bestIndex = 0;
      let bestDistSq = Infinity;
      for (let i = 0; i < SAMPLE_COUNT; i++) {
        const p = this.samplePositions[i];
        const dx = p.x - stationPos.x;
        const dz = p.z - stationPos.z;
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
          this.sampleAtDistance(candidateS, this.tmpVecA, this.tmpVecB);
          const dx = this.tmpVecA.x - stationPos.x;
          const dz = this.tmpVecA.z - stationPos.z;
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
    const targetPoint = this.curve.getPoint(t);
    let bestIdx = 0;
    let bestDistSq = Infinity;
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const dSq = this.samplePositions[i].distanceToSquared(targetPoint);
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

  private applyCarTransforms(): void {
    const locoS = this.distance;
    const tenderS = this.wrapDistance(this.distance - this.tenderOffset);
    const carriageS = this.wrapDistance(this.distance - this.carriageOffset);

    this.alignCarOnTrack(
      this.sockets.locomotive,
      locoS,
      LOCO_HALF_WHEELBASE,
      this.locoWorldPos,
      this.locoWorldForward,
      this.locoWorldQuat,
    );
    this.alignCarOnTrack(
      this.sockets.tender,
      tenderS,
      TENDER_HALF_WHEELBASE,
      this.tenderWorldPos,
      this.tenderWorldForward,
      this.tenderWorldQuat,
    );
    this.alignCarOnTrack(
      this.sockets.carriage,
      carriageS,
      CARRIAGE_HALF_WHEELBASE,
      this.carriageWorldPos,
      this.carriageWorldForward,
      this.carriageWorldQuat,
    );
  }

  private alignCarOnTrack(
    car: THREE.Object3D,
    centerArcS: number,
    halfWheelbase: number,
    posOut: THREE.Vector3,
    forwardOut: THREE.Vector3,
    quatOut: THREE.Quaternion,
  ): void {
    this.sampleAtDistance(
      centerArcS + halfWheelbase,
      this.tmpFront,
      this.tmpTangent,
    );
    this.sampleAtDistance(
      centerArcS - halfWheelbase,
      this.tmpRear,
      this.tmpTangent,
    );

    this.tmpFront.y = this.getRailY(this.tmpFront.y);
    this.tmpRear.y = this.getRailY(this.tmpRear.y);

    // Midpoint between front and rear bogies sits squarely on the rails
    posOut.addVectors(this.tmpFront, this.tmpRear).multiplyScalar(0.5);

    // Forward direction (+Z local axis) along bogie chord
    forwardOut.subVectors(this.tmpFront, this.tmpRear);
    if (forwardOut.lengthSq() < 1e-8) {
      this.sampleAtDistance(centerArcS, this.tmpVecA, forwardOut);
    }
    forwardOut.normalize();

    // Right-handed orthonormal basis: +X = right, +Y = up, +Z = forward
    this.tmpRight.crossVectors(WORLD_UP, forwardOut);
    if (this.tmpRight.lengthSq() < 1e-8) {
      this.tmpRight.set(1, 0, 0);
    } else {
      this.tmpRight.normalize();
    }
    this.tmpUp.crossVectors(forwardOut, this.tmpRight).normalize();

    this.tmpBasis.makeBasis(this.tmpRight, this.tmpUp, forwardOut);
    quatOut.setFromRotationMatrix(this.tmpBasis);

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
  }

  private applyWheelAndRodKinematics(): void {
    const phase = this.wheelPhase;
    const { wheels, rods } = this.sockets;

    // Spin driving wheels around local X axis matching forward rolling along +Z
    wheels.fl.rotation.x = phase;
    wheels.fr.rotation.x = phase;
    wheels.rl.rotation.x = phase;
    wheels.rr.rotation.x = phase;

    // Exact circular crankpin motion with 90-degree quarter-turn offset between left and right rods
    const rightPhase = phase + Math.PI * 0.5;
    rods.left.position.set(
      this.rodLeftBasePos.x,
      this.rodLeftBasePos.y + Math.sin(phase) * this.crankRadius,
      this.rodLeftBasePos.z + Math.cos(phase) * this.crankRadius,
    );
    rods.right.position.set(
      this.rodRightBasePos.x,
      this.rodRightBasePos.y + Math.sin(rightPhase) * this.crankRadius,
      this.rodRightBasePos.z + Math.cos(rightPhase) * this.crankRadius,
    );
  }

  private syncCarriageTracking(initial: boolean): void {
    this.carriageMatrixWorld.copy(this.sockets.carriage.matrixWorld);
    this.sockets.carriage.getWorldPosition(this.carriageWorldPos);
    this.sockets.carriage.getWorldQuaternion(this.carriageWorldQuat);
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
}
