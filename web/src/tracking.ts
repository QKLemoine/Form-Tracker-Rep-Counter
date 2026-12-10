// The whole motion pipeline, with no camera or page dependencies: pose landmarks and a timestamp
// go in, each body side's state comes out. Everything the page shows is derived from that state,
// and the tests drive this module directly with recorded landmarks.

import { DEFAULT_CALIBRATION_CONFIG, RangeCalibrator, type CalibrationConfig, type RepRejection } from "./calibration";
import { SIDES, angleToPercent, jointAngle, type AngleRange, type Exercise, type Point, type Side } from "./exercises";
import { HysteresisGate, OneEuroFilter } from "./filters";
import type { ModelVariant } from "./poseModels";
import { sideFrame, torsoLean, type Frame } from "./formScoring";
import { JOINTS, MEDIAPIPE_LANDMARK, frameFromPose, interpolateFrame, type PoseTrackFrame } from "./poseTrack";
import { DEFAULT_REP_CONFIG, RepTracker, type RepConfig, type RepPhase } from "./repTracker";
import { imageAngleFrame, repView, type RepView } from "./view";

/** One pose, indexable by MediaPipe landmark id. */
export interface PoseInput {
  /** Position in the image, normalized to 0-1 per axis, with visibility (not occluded) and presence (in the frame) scores. */
  image: ArrayLike<{ x: number; y: number; visibility?: number; presence?: number }>;
  /** Estimated 3D position in metres. */
  world: ArrayLike<{ x: number; y: number; z: number }>;
}

export interface TrackingConfig {
  /** A hidden side becomes visible once its least visible joint has been at or above this for `visibilityFrames` frames. */
  visibilityEnter: number;
  /** A visible side becomes hidden once that has been below this for `visibilityFrames` frames. Frames below it are never used. */
  visibilityExit: number;
  visibilityFrames: number;
  /** A frame whose least present joint scores below this is never used: the pose model thinks that joint is out of the picture. */
  presenceMin: number;
  /** A rep in progress is dropped once its side has gone this long without a usable frame. */
  hiddenGraceMs: number;
  /** After a gap this long the angle filter starts fresh instead of blending in stale values. */
  filterResetMs: number;
  /** Frames in a row, each within the exercise's maxAngularSpeed of the one before, that make a fast jump believable. */
  jumpConfirmFrames: number;
  /** One Euro filter settings for the joint angle, in degrees. */
  filterMinCutoff: number;
  filterBeta: number;
  rep: RepConfig;
  /** Learn each side's range from its first good reps, without being asked. */
  autoCalibrate: boolean;
  calibration: CalibrationConfig;
}

/**
 * Visibility is an uncalibrated score whose scale differs by pose model, so each has its own thresholds.
 * Measured on the audit's recorded curls (docs/audit, CV-3): a hidden arm's least visible joint stays
 * under 0.12 with full and 0.07 with heavy (0.42 with lite, which the enter threshold keeps out),
 * while heavy scores a clearly visible arm far lower than full does (side-on p5 0.61 vs 0.93).
 */
export const VISIBILITY_THRESHOLDS: Record<ModelVariant, { visibilityEnter: number; visibilityExit: number }> = {
  lite: { visibilityEnter: 0.6, visibilityExit: 0.4 },
  full: { visibilityEnter: 0.6, visibilityExit: 0.4 },
  heavy: { visibilityEnter: 0.4, visibilityExit: 0.2 },
};

export const DEFAULT_TRACKING_CONFIG: TrackingConfig = {
  ...VISIBILITY_THRESHOLDS.full,
  visibilityFrames: 3,
  // Above 0.5 on all but about 1% of a visible arm's frames in the same footage.
  presenceMin: 0.5,
  hiddenGraceMs: 1000,
  filterResetMs: 500,
  jumpConfirmFrames: 3,
  filterMinCutoff: 1,
  filterBeta: 0.01,
  rep: DEFAULT_REP_CONFIG,
  autoCalibrate: true,
  calibration: DEFAULT_CALIBRATION_CONFIG,
};

/** The default config with the visibility thresholds for `variant`, the pose model the landmarks come from. */
export function trackingConfigFor(variant: ModelVariant): TrackingConfig {
  return { ...DEFAULT_TRACKING_CONFIG, ...VISIBILITY_THRESHOLDS[variant] };
}

/** One frame of a rep, in the form each scorer reads: image positions (formScoring.ts) and the PoseTrack frame (angleScoring.ts). */
export interface RepSample {
  position: Frame;
  pose: PoseTrackFrame;
  /** `pose` with its angles measured in the flat image (view.ts): the side-on velocity signal. Absent on samples built by hand, which then use `pose`. */
  image?: PoseTrackFrame;
}

/** Something calibration did on this frame, for the page to tell the person about. */
export type CalibrationEvent =
  | { kind: "rep"; reps: number; needed: number }
  | { kind: "rejected"; reason: RepRejection }
  | { kind: "calibrated"; range: AngleRange };

export interface SideSnapshot {
  /** Whether the camera can see this side's joints well enough to trust them. When false, everything below is frozen. */
  visible: boolean;
  /** True if this frame was used to update the angle and rep state. */
  updated: boolean;
  /** True if this frame was confident but not used, because its angle jumped faster than the limb can move. */
  implausibleJump: boolean;
  /** Visibility of each tracked joint this frame, or null if no one is in view. */
  jointVisibility: number[] | null;
  /** This frame's 3D joint angle before smoothing, or null if no one is in view. */
  rawAngle: number | null;
  /** This frame's joint angle measured in the flat image, for comparison only. */
  angle2d: number | null;
  /** The smoothed 3D angle the bar and rep count are based on; holds its last value while hidden. */
  angle: number | null;
  range: AngleRange;
  calibrated: boolean;
  /** While this side is learning its range: good reps collected and needed. Null once it has one, or if not calibrating. */
  calibrationProgress: { reps: number; needed: number } | null;
  calibrationEvent: CalibrationEvent | null;
  /** 0-100 through the rep; holds its last value while hidden. */
  percent: number;
  phase: RepPhase;
  count: number;
  /** The frames of the rep completed on this frame, for form scoring, or null. */
  completedRep: RepSample[] | null;
  /** The camera view over the completed rep, which says whether its velocity counts; null with no completed rep. */
  completedRepView: RepView | null;
  /** True on the frame a rep that left rest fell back without reaching the top (repTracker.ts `failedPercent`): a failed rep. */
  failedRep: boolean;
  /** The frames at rest just before the completed rep, for velocity.ts to time its lift from; empty without a completed rep. */
  completedRepLeadIn: RepSample[];
}

class SideTracker {
  private readonly gate: HysteresisGate;
  private readonly filter: OneEuroFilter;
  private readonly reps: RepTracker<RepSample>;
  private calibratedRange: AngleRange | null = null;
  /** Set while this side is learning its range. */
  private calibrator: RangeCalibrator | null = null;
  private angle: number | null = null;
  private percent = 0;
  private lastUsedAt = -Infinity;
  /** The raw angle of the last used frame, for the speed limit. */
  private lastRaw: { angle: number; t: number } | null = null;
  /** Consecutive frames rejected as too fast, which may yet turn out to be a real fast move. */
  private jump: { angle: number; t: number }[] = [];
  /** The last used frame's sample, and the frames skipped since, to fill in if the side comes back within the grace period. */
  private lastSample: RepSample | null = null;
  private skipped: Required<Pick<RepSample, "pose" | "image">>[] = [];

  constructor(
    private readonly side: Side,
    private readonly exercise: Exercise,
    private readonly config: TrackingConfig,
  ) {
    this.gate = new HysteresisGate(config.visibilityEnter, config.visibilityExit, config.visibilityFrames);
    this.filter = new OneEuroFilter(config.filterMinCutoff, config.filterBeta);
    this.reps = new RepTracker<RepSample>(config.rep);
    if (config.autoCalibrate) this.startCalibrating();
  }

  startCalibrating(): void {
    this.calibrator = new RangeCalibrator(this.exercise.angleRange, this.config.calibration);
  }

  /** Stop learning a range; a side that never got one keeps learning if auto-calibration is on. */
  stopCalibrating(): void {
    this.calibrator = this.calibratedRange === null && this.config.autoCalibrate ? new RangeCalibrator(this.exercise.angleRange, this.config.calibration) : null;
  }

  get calibrating(): boolean {
    return this.calibrator !== null;
  }

  get range(): AngleRange {
    return this.calibratedRange ?? this.exercise.angleRange;
  }

  /** Use a fixed range (null for the exercise's default). Stops any calibration in progress on this side. */
  setRange(range: AngleRange | null): void {
    this.calibratedRange = range;
    this.calibrator = null;
    // Progress so far was measured against the old range.
    this.reps.abandonRep();
  }

  abandonRep(): void {
    this.reps.abandonRep();
  }

  /**
   * Whether a confident frame's raw angle could have followed the last used one. A frame that moves
   * faster than the exercise allows is a misread, unless `jumpConfirmFrames` such frames in a row
   * agree with each other: then the limb really is somewhere new (a fast move, or back in view).
   */
  private plausible(angle: number, t: number): boolean {
    const last = this.lastRaw;
    if (!last || t - last.t > this.config.filterResetMs) return true;
    const tooFast = (from: { angle: number; t: number }, to: { angle: number; t: number }) =>
      Math.abs(to.angle - from.angle) / Math.max((to.t - from.t) / 1000, 1e-3) > this.exercise.maxAngularSpeed;
    const frame = { angle, t };
    if (!tooFast(last, frame)) {
      this.jump = [];
      return true;
    }
    if (this.jump.length > 0 && tooFast(this.jump[this.jump.length - 1], frame)) this.jump = [];
    this.jump.push(frame);
    if (this.jump.length < this.config.jumpConfirmFrames) return false;
    this.jump = [];
    return true;
  }

  /** The skipped frames since the last used one, filled in between it and `next` for this side's joints. */
  private fillGap(next: RepSample): RepSample[] {
    const before = this.lastSample!;
    const ids = this.exercise.joints[this.side];
    const joints = JOINTS.filter((joint) => ids.includes(MEDIAPIPE_LANDMARK[joint]));
    return this.skipped.map((gap) => {
      const pose = interpolateFrame(before.pose, next.pose, gap.pose, joints);
      const image = interpolateFrame(before.image!, next.image!, gap.image, joints);
      const f = (gap.pose.t - before.pose.t) / (next.pose.t - before.pose.t);
      return { position: before.position.map((v, i) => v + (next.position[i] - v) * f), pose, image };
    });
  }

  /** `trackFrame` is this frame as PoseTrack, and `imageFrame` the same with image angles, both shared by both sides. */
  update(pose: PoseInput | null, trackFrame: PoseTrackFrame, imageFrame: PoseTrackFrame, timeMs: number, imageSize: { width: number; height: number }): SideSnapshot {
    const joints = this.exercise.joints[this.side];
    const jointVisibility = pose ? joints.map((id) => pose.image[id].visibility ?? 0) : null;
    const leastVisible = jointVisibility ? Math.min(...jointVisibility) : 0;
    const visible = this.gate.update(leastVisible);

    // Image landmarks are normalized 0-1 per axis; convert to pixels or a non-square frame skews angles and distances.
    const toPixels = (id: number): Point => ({ x: pose!.image[id].x * imageSize.width, y: pose!.image[id].y * imageSize.height });
    const [a, b, c] = joints;
    const rawAngle = pose ? jointAngle(pose.world[a], pose.world[b], pose.world[c]) : null;
    const angle2d = pose ? jointAngle(toPixels(a), toPixels(b), toPixels(c)) : null;

    // A frame is only used while the side is visible and this frame itself is confident: the pose
    // model still reports a guessed position for a hidden limb, and that guess moves like a real rep.
    // Nor is a frame whose angle jumps faster than the limb can move: a misread, even when confident.
    // A non-finite coordinate is a missing pose: it would pass the jump check and stick in the filter.
    const finite = pose !== null && rawAngle !== null && Number.isFinite(rawAngle) && joints.every((id) => Number.isFinite(pose.image[id].x) && Number.isFinite(pose.image[id].y));
    const present = pose !== null && joints.every((id) => (pose.image[id].presence ?? 1) >= this.config.presenceMin);
    const confident = finite && present && visible && leastVisible >= this.config.visibilityExit;
    const usable = confident && this.plausible(rawAngle!, timeMs);
    let completedRep: RepSample[] | null = null;
    let calibrationEvent: CalibrationEvent | null = null;
    const failedBefore = this.reps.failed;
    if (usable) {
      if (timeMs - this.lastUsedAt > this.config.filterResetMs) this.filter.reset();
      this.angle = this.filter.filter(rawAngle, timeMs);
      this.percent = angleToPercent(this.angle, this.range);
      const frame = sideFrame(toPixels, this.exercise, this.side);
      const sample = { position: frame, pose: trackFrame, image: imageFrame };
      // Frames skipped within the grace period are filled in, so the rep's record has no hole.
      if (this.lastSample && this.skipped.length > 0) this.reps.appendFrames(this.fillGap(sample));
      completedRep = this.reps.update(this.percent, sample, timeMs);
      this.lastUsedAt = timeMs;
      this.lastRaw = { angle: rawAngle!, t: timeMs };
      this.lastSample = sample;
      this.skipped = [];

      const calibrationRep = this.calibrator?.add(this.angle, timeMs, torsoLean(frame));
      if (this.calibrator && calibrationRep) {
        const range = this.calibrator.result();
        if (range) {
          // The limb is back near rest, so the rep that just finished calibrating completes on the new range
          // within a frame or two; abandoning it would drop that rep from the count.
          this.calibratedRange = range;
          this.calibrator = null;
          calibrationEvent = { kind: "calibrated", range };
        } else if (calibrationRep.accepted) {
          calibrationEvent = { kind: "rep", reps: this.calibrator.repsCollected, needed: this.calibrator.repsNeeded };
        } else {
          calibrationEvent = { kind: "rejected", reason: calibrationRep.reason! };
        }
      }
    } else if (timeMs - this.lastUsedAt > this.config.hiddenGraceMs) {
      this.reps.abandonRep();
      this.calibrator?.restart();
      this.lastSample = null;
      this.skipped = [];
    } else if (this.lastSample) {
      this.skipped.push({ pose: trackFrame, image: imageFrame });
    }

    return {
      visible,
      updated: usable,
      implausibleJump: confident && !usable,
      jointVisibility,
      rawAngle,
      angle2d,
      angle: this.angle,
      range: this.range,
      calibrated: this.calibratedRange !== null,
      calibrationProgress: this.calibrator ? { reps: this.calibrator.repsCollected, needed: this.calibrator.repsNeeded } : null,
      calibrationEvent,
      percent: this.percent,
      phase: this.reps.phase,
      count: this.reps.count,
      completedRep,
      completedRepView: completedRep ? repView(completedRep) : null,
      failedRep: this.reps.failed > failedBefore,
      completedRepLeadIn: completedRep ? this.reps.lastLeadIn : [],
    };
  }
}

/** Tracks both sides of the body through one exercise. Each side has its own filter, visibility gate, range and rep count. */
export class MotionTracker {
  private readonly sides: Record<Side, SideTracker>;

  constructor(exercise: Exercise, config: TrackingConfig = DEFAULT_TRACKING_CONFIG) {
    this.sides = { left: new SideTracker("left", exercise, config), right: new SideTracker("right", exercise, config) };
  }

  /** Advance by one camera frame. `pose` is null when no one is in view. */
  update(pose: PoseInput | null, timeMs: number, imageSize: { width: number; height: number }): Record<Side, SideSnapshot> {
    const trackFrame = frameFromPose(pose, timeMs);
    const imageFrame = imageAngleFrame(trackFrame, pose, imageSize);
    return {
      left: this.sides.left.update(pose, trackFrame, imageFrame, timeMs, imageSize),
      right: this.sides.right.update(pose, trackFrame, imageFrame, timeMs, imageSize),
    };
  }

  /** Use a fixed range for one side, or null to go back to the exercise's default. */
  setRange(side: Side, range: AngleRange | null): void {
    this.sides[side].setRange(range);
  }

  /** Relearn both sides' ranges from the next good reps. Each side keeps its current range until then. */
  recalibrate(): void {
    for (const side of SIDES) this.sides[side].startCalibrating();
  }

  /** Stop relearning. A side that still has no range keeps learning if auto-calibration is on. */
  stopCalibrating(): void {
    for (const side of SIDES) this.sides[side].stopCalibrating();
  }

  /** Drop both sides' ranges, back to the exercise's default, and relearn them if auto-calibration is on. */
  resetCalibration(): void {
    for (const side of SIDES) {
      this.sides[side].setRange(null);
      this.sides[side].stopCalibrating();
    }
  }

  isCalibrating(side: Side): boolean {
    return this.sides[side].calibrating;
  }

  /** Forget any rep in progress on both sides; the next rep must start from rest. */
  abandonReps(): void {
    for (const side of SIDES) this.sides[side].abandonRep();
  }
}
