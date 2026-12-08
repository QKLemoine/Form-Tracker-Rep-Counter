// How fast a rep moved. Velocity is the standard objective sign of fatigue: within a set, reps slow
// down as the muscle approaches failure, and on a later day the speed of the first rep at a given
// weight shows how recovered the person is. sets.ts turns these per-rep numbers into velocity loss.
//
// The primary measure is the tracked joint's angular velocity in degrees per second. It doesn't
// depend on how far the person stands from the camera, unlike a linear speed: MediaPipe's world
// positions are in metres, but the scale is the model's estimate, so the distal joint's speed in m/s
// is kept only as a secondary figure for the debug panel.
//
// A completed rep (repTracker.ts) runs from the frame the limb leaves the rest band (25% of the
// range) to its return there. For an exercise that lifts toward the peak (a curl), "concentric"
// here means from that frame to the peak of the rep, and "eccentric" from the peak back; for one
// that lowers to the peak first (a squat), the two are the other way round. Every rep is measured
// over the same part of its range, so reps stay comparable with each other even though the first
// and last quarter of the movement are left out.

import { repProgress, type AngleRange, type Exercise, type Side } from "./exercises";
import { ANGLES, JOINTS, MEDIAPIPE_LANDMARK, type AngleName, type JointName } from "./poseTrack";
import type { RepSample } from "./tracking";

export interface RepVelocity {
  /** Time spent lifting: from leaving rest to reaching the top of the rep, or for a squat, from leaving the bottom back to rest. */
  concentricMs: number;
  /** Time spent at the top before lowering. */
  topHoldMs: number;
  /** Time spent lowering: the other part of the rep. */
  eccentricMs: number;
  /** Degrees travelled over the concentric phase. */
  romDegrees: number;
  /** romDegrees over the concentric time, in degrees per second: the main velocity figure. */
  meanConcentricVelocity: number;
  /** Fastest moment of the concentric phase, in degrees per second, from the lightly smoothed angle. Noisier than the mean. */
  peakConcentricVelocity: number;
  /** Mean speed of the distal joint (the wrist in a curl) over the concentric phase, in m/s on MediaPipe's estimated scale; null without positions. */
  distalSpeed: number | null;
  /** Frames of the rep where the tracked angle was measured. */
  observedFrames: number;
  /** Frames of the rep where the tracked angle was filled in across a short gap. */
  interpolatedFrames: number;
  /** Frames per second the rep was tracked at, from its first to its last frame. */
  fps: number;
  /** Camera frames the page never processed during the rep, seen as gaps of two or more frame intervals between capture times. */
  droppedFrames: number;
}

/** How well a rep was sampled: measured and filled-in frames of its angle, the frame rate, and frames dropped. */
export function repSampling(
  rep: readonly RepSample[],
  angleName: AngleName,
): Pick<RepVelocity, "observedFrames" | "interpolatedFrames" | "fps" | "droppedFrames"> {
  const origins = rep.map((sample) => (sample.pose.angles[angleName] === null ? null : sample.pose.origin[angleName]));
  const times = rep.map((sample) => sample.pose.t);
  const intervals = times.slice(1).map((t, i) => t - times[i]).filter((dt) => dt > 0);
  const sorted = [...intervals].sort((a, b) => a - b);
  // The usual interval stands for the camera's frame rate: a gap of k intervals hides k - 1 frames.
  const usual = sorted[Math.floor(sorted.length / 2)];
  const duration = times.at(-1)! - times[0];
  return {
    observedFrames: origins.filter((origin) => origin === "observed").length,
    interpolatedFrames: origins.filter((origin) => origin === "interpolated").length,
    fps: duration > 0 ? ((times.length - 1) * 1000) / duration : 0,
    droppedFrames: usual ? intervals.reduce((sum, dt) => sum + Math.max(0, Math.round(dt / usual) - 1), 0) : 0,
  };
}

/** How close to the furthest point of the rep counts as having reached the top, as a fraction of the way there from leaving rest. */
const TOP_FRACTION = 0.9;

/** Half-width of the moving average applied to the angle before taking the peak velocity. */
const SMOOTH_HALF_WIDTH_MS = 60;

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

/**
 * Velocity figures for one completed rep, or null if it has too few measured frames to say. `range`
 * is the side's active range (calibrated or default), which says which way the concentric phase runs.
 */
export function repVelocity(rep: readonly RepSample[], exercise: Exercise, side: Side, range: AngleRange): RepVelocity | null {
  const angleName = trackedAngle(exercise, side);
  const frames = rep.map((sample) => sample.pose).filter((frame) => frame.angles[angleName] !== null);
  if (frames.length < 3) return null;

  const times = frames.map((frame) => frame.t);
  const smoothed = movingAverage(times, frames.map((frame) => frame.angles[angleName]!), SMOOTH_HALF_WIDTH_MS);
  // The top of the rep is where the smoothed angle is furthest through the range. The concentric
  // phase ends at the first frame within TOP_FRACTION of that, and the eccentric phase starts at the
  // last: a pause at the top would otherwise be counted as lifting or lowering, depending on where
  // in the pause the angle happened to read furthest.
  const progress = smoothed.map((angle) => repProgress(angle, range));
  const furthest = Math.max(...progress);
  const top = progress[0] + TOP_FRACTION * (furthest - progress[0]);
  const peak = progress.findIndex((p) => p >= top);
  const lastAtTop = progress.length - 1 - [...progress].reverse().findIndex((p) => p >= top);

  // The concentric phase runs from frame c0 to c1: up to the top for a curl, back from it for a squat.
  const towardPeak = exercise.concentric === "towardPeak";
  const [c0, c1] = towardPeak ? [0, peak] : [lastAtTop, frames.length - 1];
  const concentricMs = times[c1] - times[c0];
  const eccentricMs = towardPeak ? times.at(-1)! - times[lastAtTop] : times[peak] - times[0];
  if (concentricMs <= 0) return null;
  const romDegrees = Math.abs(smoothed[c1] - smoothed[c0]);

  // Peak velocity: central differences over the smoothed angle, skipping filled-in frames, whose
  // straight-line interpolation says nothing about how fast the limb really moved.
  let peakVelocity = 0;
  for (let i = c0 + 1; i < c1; i++) {
    if (frames[i].origin[angleName] !== "observed") continue;
    const dt = (times[i + 1] - times[i - 1]) / 1000;
    if (dt > 0) peakVelocity = Math.max(peakVelocity, Math.abs(smoothed[i + 1] - smoothed[i - 1]) / dt);
  }

  const distal = JOINTS.indexOf(jointOfLandmark(exercise.joints[side][2]));
  let path = 0;
  let measured = true;
  for (let i = c0 + 1; i <= c1 && measured; i++) {
    const a = frames[i - 1].positions?.[distal];
    const b = frames[i].positions?.[distal];
    if (!a || !b) measured = false;
    else path += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }

  return {
    concentricMs,
    topHoldMs: times[lastAtTop] - times[peak],
    eccentricMs,
    romDegrees,
    meanConcentricVelocity: romDegrees / (concentricMs / 1000),
    peakConcentricVelocity: Math.max(peakVelocity, romDegrees / (concentricMs / 1000)),
    distalSpeed: measured ? path / (concentricMs / 1000) : null,
    ...repSampling(rep, angleName),
  };
}
