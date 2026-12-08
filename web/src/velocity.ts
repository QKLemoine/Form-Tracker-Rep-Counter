// How fast a rep moved. Velocity is the standard objective sign of fatigue: within a set, reps slow
// down as the muscle approaches failure, and on a later day the speed of the first rep at a given
// weight shows how recovered the person is. sets.ts turns these per-rep numbers into velocity loss.
//
// The primary measure is the tracked joint's angular velocity in degrees per second. It doesn't
// depend on how far the person stands from the camera, unlike a linear speed: MediaPipe's world
// positions are in metres, but the scale is the model's estimate, so the distal joint's speed in m/s
// is kept only as a secondary figure for the debug panel.
//
// Live rep counting (repTracker.ts) runs on a smoothed angle that lags the limb, so where it says
// a rep started is a different point of the movement at different speeds. Once a rep is complete,
// it is segmented again here, on its raw samples plus the rest just before it: single-frame
// misreads are replaced by their neighbours' median, the angle is smoothed with a centred moving
// average (which adds no lag), and each phase is timed between two fixed points of the side's
// range, PHASE_LOW and PHASE_HIGH, interpolating between frames for when each was crossed. For an
// exercise that lifts toward the peak (a curl), "concentric" means rising from PHASE_LOW to
// PHASE_HIGH, and "eccentric" falling back from PHASE_HIGH to PHASE_LOW; for one that lowers to the
// peak first (a squat), the two are the other way round. Every rep is timed over the same part of
// the range, so reps stay comparable with each other, whatever the frame rate, a pause at the top,
// or how far past PHASE_HIGH a rep went. The metric is a mid-range mean angular velocity, not a
// literature mean concentric velocity.

import { repProgress, type AngleRange, type Exercise, type Side } from "./exercises";
import { ANGLES, JOINTS, MEDIAPIPE_LANDMARK, angleConfidence, type AngleName, type JointName } from "./poseTrack";
import type { RepSample } from "./tracking";

export interface RepVelocity {
  /** Time spent lifting, between PHASE_LOW and PHASE_HIGH of the range: rising for a curl, rising back from the bottom for a squat. */
  concentricMs: number;
  /** Time spent past PHASE_HIGH of the range, at the top (or bottom) of the rep. */
  topHoldMs: number;
  /** Time spent lowering: the other pass between PHASE_HIGH and PHASE_LOW. */
  eccentricMs: number;
  /** Degrees the rep covered, from its lowest to its furthest point through the range, on the smoothed angle. */
  romDegrees: number;
  /** The degrees from PHASE_LOW to PHASE_HIGH of the range over the concentric time, in degrees per second: the main velocity figure. */
  meanConcentricVelocity: number;
  /** Fastest moment of the concentric phase, in degrees per second, from the lightly smoothed angle. Noisier than the mean. */
  peakConcentricVelocity: number;
  /** Mean speed of the distal joint (the wrist in a curl) over the concentric phase, in m/s on MediaPipe's estimated scale; null without positions. */
  distalSpeed: number | null;
  /** Frames of the rep where the tracked angle was measured. */
  observedFrames: number;
  /** Frames of the rep where the tracked angle was filled in across a short gap. */
  interpolatedFrames: number;
  /** Mean confidence of the tracked angle over the rep's frames with a pose (poseTrack.ts angleConfidence), 0-1; null if none had one. */
  meanConfidence: number | null;
  /** Frames per second the rep was tracked at, from its first to its last frame. */
  fps: number;
  /** Camera frames the page never processed during the rep, seen as gaps of two or more frame intervals between capture times. */
  droppedFrames: number;
}

/** How well a rep was sampled: measured and filled-in frames of its angle, their mean confidence, the frame rate, and frames dropped. */
export function repSampling(
  rep: readonly RepSample[],
  angleName: AngleName,
): Pick<RepVelocity, "observedFrames" | "interpolatedFrames" | "meanConfidence" | "fps" | "droppedFrames"> {
  const origins = rep.map((sample) => (sample.pose.angles[angleName] === null ? null : sample.pose.origin[angleName]));
  const times = rep.map((sample) => sample.pose.t);
  const intervals = times.slice(1).map((t, i) => t - times[i]).filter((dt) => dt > 0);
  const sorted = [...intervals].sort((a, b) => a - b);
  // The usual interval stands for the camera's frame rate: a gap of k intervals hides k - 1 frames.
  const usual = sorted[Math.floor(sorted.length / 2)];
  const duration = times.at(-1)! - times[0];
  const confidences = rep.map((sample) => angleConfidence(sample.pose, angleName)).filter((c): c is number => c !== null && Number.isFinite(c));
  return {
    observedFrames: origins.filter((origin) => origin === "observed").length,
    interpolatedFrames: origins.filter((origin) => origin === "interpolated").length,
    meanConfidence: confidences.length ? confidences.reduce((sum, c) => sum + c, 0) / confidences.length : null,
    fps: duration > 0 ? ((times.length - 1) * 1000) / duration : 0,
    droppedFrames: usual ? intervals.reduce((sum, dt) => sum + Math.max(0, Math.round(dt / usual) - 1), 0) : 0,
  };
}

/** Where the timed part of a rep starts and ends, as fractions of the side's range: rest is below 25% (repTracker.ts) and the top above 85%. */
export const PHASE_LOW = 0.25;
export const PHASE_HIGH = 0.8;

/** Half-width of the centred moving average applied to the angle. */
const SMOOTH_HALF_WIDTH_MS = 60;

/** Samples either side of each one that its outlier check compares it with. */
const OUTLIER_HALF_WINDOW = 3;
/** A sample this many robust standard deviations from its neighbours' median, and at least OUTLIER_MIN_DEGREES away, is a misread. */
const OUTLIER_SIGMAS = 3;
const OUTLIER_MIN_DEGREES = 5;

const jointOfLandmark = (id: number): JointName => {
  const joint = JOINTS.find((name) => MEDIAPIPE_LANDMARK[name] === id);
  if (!joint) throw new Error(`landmark ${id} is not a PoseTrack joint`);
  return joint;
};

/** The PoseTrack angle an exercise tracks on one side: the one measured at its vertex joint. */
export function trackedAngle(exercise: Exercise, side: Side): AngleName {
  const vertex = jointOfLandmark(exercise.joints[side][1]);
  if (!(ANGLES as readonly string[]).includes(vertex)) throw new Error(`${vertex} is not a PoseTrack angle`);
  return vertex as AngleName;
}

/** Each value replaced by the mean of the values within `halfWidthMs` of it. */
function movingAverage(times: number[], values: number[], halfWidthMs: number): number[] {
  return values.map((_, i) => {
    let sum = 0;
    let n = 0;
    for (let j = i; j >= 0 && times[i] - times[j] <= halfWidthMs; j--, n++) sum += values[j];
    for (let j = i + 1; j < values.length && times[j] - times[i] <= halfWidthMs; j++, n++) sum += values[j];
    return sum / n;
  });
}

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

/** Each value that sits far from the median of its neighbours (a Hampel filter) replaced by that median. */
export function rejectOutliers(values: number[]): number[] {
  return values.map((value, i) => {
    const window = [...values.slice(Math.max(0, i - OUTLIER_HALF_WINDOW), i), ...values.slice(i + 1, i + OUTLIER_HALF_WINDOW + 1)];
    if (window.length === 0) return value;
    const m = median(window);
    const spread = 1.4826 * median(window.map((v) => Math.abs(v - m)));
    return Math.abs(value - m) > Math.max(OUTLIER_SIGMAS * spread, OUTLIER_MIN_DEGREES) ? m : value;
  });
}

/** When `progress` crossed `level` between samples i and i + 1, interpolated linearly. */
function crossingTime(times: number[], progress: number[], i: number, level: number): number {
  const f = (level - progress[i]) / (progress[i + 1] - progress[i]);
  return times[i] + f * (times[i + 1] - times[i]);
}

/**
 * Velocity figures for one completed rep, or null if it has too few measured frames to say, or its
 * lift was not seen crossing both PHASE_LOW and PHASE_HIGH. `range` is the side's active range
 * (calibrated or default), which says which way the concentric phase runs and where the phases
 * start and end. `leadIn` is the rest just before the rep (SideSnapshot.completedRepLeadIn), where
 * its lift started.
 */
export function repVelocity(
  rep: readonly RepSample[],
  exercise: Exercise,
  side: Side,
  range: AngleRange,
  leadIn: readonly RepSample[] = [],
): RepVelocity | null {
  const angleName = trackedAngle(exercise, side);
  const frames = [...leadIn, ...rep].map((sample) => sample.image ?? sample.pose).filter((frame) => frame.angles[angleName] !== null);
  if (frames.length < 3) return null;

  const times = frames.map((frame) => frame.t);
  const smoothed = movingAverage(times, rejectOutliers(frames.map((frame) => frame.angles[angleName]!)), SMOOTH_HALF_WIDTH_MS);
  const progress = smoothed.map((angle) => repProgress(angle, range));

  // The rep is past PHASE_HIGH from frame `up` to frame `down`; before `up` it rose from below
  // PHASE_LOW at frame `start`, and after `down` it fell below PHASE_LOW at frame `end`. Times are
  // interpolated between each crossing's two frames. A pause or a wobble at the top stays inside
  // the hold, however far through the range the rep went.
  const up = progress.findIndex((p) => p >= PHASE_HIGH);
  if (up <= 0) return null;
  const down = progress.length - 1 - [...progress].reverse().findIndex((p) => p >= PHASE_HIGH);
  let start = up - 1;
  while (start >= 0 && progress[start] >= PHASE_LOW) start--;
  let end = down + 1;
  while (end < progress.length && progress[end] >= PHASE_LOW) end++;
  // The lift can only be timed if both its ends were seen; a missed end of the other phase is
  // taken as the first or last frame.
  const towardPeak = exercise.concentric === "towardPeak";
  if (towardPeak ? start < 0 : end >= progress.length) return null;
  const leftRest = start < 0 ? times[0] : crossingTime(times, progress, start, PHASE_LOW);
  const reachedTop = crossingTime(times, progress, up - 1, PHASE_HIGH);
  const leftTop = down === progress.length - 1 ? times[down] : crossingTime(times, progress, down, PHASE_HIGH);
  const backAtRest = end >= progress.length ? times.at(-1)! : crossingTime(times, progress, end - 1, PHASE_LOW);

  // The concentric phase runs from time c0 to c1: up to the top for a curl, back from it for a squat.
  const [c0, c1] = towardPeak ? [leftRest, reachedTop] : [leftTop, backAtRest];
  const concentricMs = c1 - c0;
  const eccentricMs = towardPeak ? backAtRest - leftTop : reachedTop - leftRest;
  if (!(concentricMs > 0)) return null;
  const bandDegrees = (PHASE_HIGH - PHASE_LOW) * Math.abs(range[1] - range[0]);
  const meanVelocity = bandDegrees / (concentricMs / 1000);
  const romDegrees = (Math.max(...progress) - Math.min(...progress)) * Math.abs(range[1] - range[0]);
  // Frames within the concentric phase.
  const i0 = times.findIndex((t) => t >= c0);
  const i1 = times.length - 1 - [...times].reverse().findIndex((t) => t <= c1);

  // Peak velocity: central differences over the smoothed angle, skipping filled-in frames, whose
  // straight-line interpolation says nothing about how fast the limb really moved.
  let peakVelocity = 0;
  for (let i = Math.max(i0, 1); i <= Math.min(i1, frames.length - 2); i++) {
    if (frames[i].origin[angleName] !== "observed") continue;
    const dt = (times[i + 1] - times[i - 1]) / 1000;
    if (dt > 0) peakVelocity = Math.max(peakVelocity, Math.abs(smoothed[i + 1] - smoothed[i - 1]) / dt);
  }

  const distal = JOINTS.indexOf(jointOfLandmark(exercise.joints[side][2]));
  let path = 0;
  let measured = i1 > i0;
  for (let i = i0 + 1; i <= i1 && measured; i++) {
    const a = frames[i - 1].positions?.[distal];
    const b = frames[i].positions?.[distal];
    if (!a || !b) measured = false;
    else path += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }

  return {
    concentricMs,
    topHoldMs: leftTop - reachedTop,
    eccentricMs,
    romDegrees,
    meanConcentricVelocity: meanVelocity,
    peakConcentricVelocity: Math.max(peakVelocity, meanVelocity),
    distalSpeed: measured ? path / ((times[i1] - times[i0]) / 1000) : null,
    ...repSampling(rep, angleName),
  };
}
