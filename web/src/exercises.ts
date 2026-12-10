// Port of src/exercises.py and joint_angle() from src/core/PoseEstimationModule.py, with two
// differences: both body sides are tracked, and rep angles are measured in 3D (Python measures the
// right side in the 2D image), so angle ranges here are tuned for 3D and can differ from Python's.

export interface Point {
  x: number;
  y: number;
  /** Depth, when measuring in 3D. */
  z?: number;
}

export type Side = "left" | "right";
export const SIDES: readonly Side[] = ["left", "right"];

/** MediaPipe Pose landmark ids of each side's shoulder and hip. */
export const SHOULDER: Record<Side, number> = { left: 11, right: 12 };
export const HIP: Record<Side, number> = { left: 23, right: 24 };

/** A joint angle measured on one body side (or, for trunk_lean, across both), named without its side. */
export type BodyAngle = "elbow" | "shoulder" | "hip" | "knee" | "trunk_lean";

export interface Exercise {
  name: string;
  label: string;
  /** Per side, the MediaPipe Pose landmark ids forming the tracked joint angle (the middle one is the vertex). */
  joints: Record<Side, readonly [number, number, number]>;
  /** Default interior degrees (0-180), measured in 3D: [angle at rest = 0% of the rep, angle at the peak = 100%]. */
  angleRange: AngleRange;
  /**
   * Fastest believable change of the tracked angle, in degrees per second. A frame that moves it
   * faster than this is taken as a misread; a few frames in a row that agree with each other are
   * taken as a real fast move after all.
   */
  maxAngularSpeed: number;
  /**
   * Which part of the rep is the lift (concentric): "towardPeak" when it runs from rest to the peak of
   * the range and the lowering comes after (a curl), "fromPeak" when the rep lowers to the peak first
   * and lifts back to rest (a squat, whose rest is standing and whose peak is the bottom).
   */
  concentric: "towardPeak" | "fromPeak";
  /** The angles the angle-based form scorer compares, for the side doing the rep. */
  scoredAngles: readonly BodyAngle[];
  /** True while the range is an uncalibrated placeholder. */
  experimental?: boolean;
}

/**
 * Interior angle in degrees (0-180) at p2, in 2D or 3D. Unsigned, so a limb reads the same whichever
 * side faces the camera. Given 3D points it is also unaffected by foreshortening: a forearm swinging
 * toward the camera looks shorter in the image, which makes the 2D angle close too early.
 */
export function jointAngle(p1: Point, p2: Point, p3: Point): number {
  const u = [p1.x - p2.x, p1.y - p2.y, (p1.z ?? 0) - (p2.z ?? 0)];
  const v = [p3.x - p2.x, p3.y - p2.y, (p3.z ?? 0) - (p2.z ?? 0)];
  const lengths = Math.hypot(...u) * Math.hypot(...v);
  if (lengths === 0) return 180;
  const cosine = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / lengths;
  return (Math.acos(Math.min(1, Math.max(-1, cosine))) * 180) / Math.PI;
}

export type AngleRange = readonly [number, number];

/** How far through the rep an angle is, as an unclipped fraction: 0 at rest, 1 at the peak, more beyond it. */
export function repProgress(angle: number, [start, end]: AngleRange): number {
  return (angle - start) / (end - start);
}

/** Map a joint angle onto 0-100% of the rep, clipped at both ends. The range may run in either direction. */
export function angleToPercent(angle: number, range: AngleRange): number {
  return Math.min(1, Math.max(0, repProgress(angle, range))) * 100;
}

export const EXERCISES: Record<string, Exercise> = {
  bicep_curl: {
    name: "bicep_curl",
    label: "Bicep Curl",
    joints: { left: [11, 13, 15], right: [12, 14, 16] }, // shoulder, elbow, wrist
    // Used until each side has learnt its own range (see calibration.ts). The 3D estimate under-reads
    // depth: a full curl bottoms out around 50-60 degrees filmed side-on but only about 82 filmed from
    // the front, so the default peak is a loose 90.
    angleRange: [150, 90],
    // Provisional, to be tuned on recorded fast reps (videos/curl-*-fast). On the recorded curls the
    // visible elbow's real speed stayed under about 550 degrees/s, while misreads jumped 770-3000.
    maxAngularSpeed: 650,
    concentric: "towardPeak",
    // The shoulder angle catches the elbow drifting forward; trunk lean catches a swing.
    scoredAngles: ["elbow", "shoulder", "trunk_lean"],
  },
  squat: {
    name: "squat",
    label: "Squat",
    joints: { left: [23, 25, 27], right: [24, 26, 28] }, // hip, knee, ankle
    angleRange: [170, 90],
    // Placeholder: no squat footage yet. A controlled squat's knee moves well under this.
    maxAngularSpeed: 500,
    // Down to the bottom, then the lift back up to standing.
    concentric: "fromPeak",
    scoredAngles: ["knee", "hip", "trunk_lean"],
    experimental: true,
  },
};

export const DEFAULT_EXERCISE = "bicep_curl";
