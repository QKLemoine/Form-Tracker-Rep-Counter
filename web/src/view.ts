// Which way the camera sees the person, and the angle signal velocity is measured from.
//
// Velocity is only trustworthy from the side. From the front or at a slant the tracked joint moves
// partly in depth, which the pose model's 3D world landmarks only guess at: the same front-on rep
// read 95, 168 and 261 °/s on the three model variants, against about ±7% side-on. Side-on, the
// angle measured in the flat image is also about half as noisy as the 3D one, so it is the velocity
// signal; the 3D angle still drives the bar and the rep count, which need to work from any view.
//
// The view is read from the world shoulder axis (left shoulder to right shoulder) seen from above,
// on the x-z plane: it points along the camera's line of sight side-on and across the picture
// front-on. Its depth comes from the same 3D guess, but only coarsely: the recorded side-on curls
// read a median of 4° and 10°, the front-on one 86°. Off side-on, a 2D angle's speed reads high by
// a factor that grows with yaw: 1.03 at 15°, 1.11 at 30°, 1.27 at 45°, 1.56 at 60° (audit CV-2, a
// simulated sagittal curl), so reps more than 30° off side-on get no velocity.

import { ANGLES, JOINTS, MEDIAPIPE_LANDMARK, computeAngles, MEDIAPIPE_IMAGE_UP, type AngleName, type PoseTrackFrame, type Vec3 } from "./poseTrack";
import { round } from "./recording";
import type { PoseInput, RepSample } from "./tracking";

/** The furthest a rep's camera view may be from side-on, in degrees, for its velocity to count. Provisional until a ground-truth study (audit R1). */
export const SIDE_ON_MAX_YAW = 30;

export interface RepView {
  /** How far the camera was from side-on over the rep, in degrees: 0 side-on, 90 front-on or from behind. Null if no frame had a pose. */
  yawDegrees: number | null;
  /** Whether the rep was filmed close enough to side-on for its velocity to count. */
  sideOn: boolean;
}

const L_SHOULDER = JOINTS.indexOf("l_shoulder");
const R_SHOULDER = JOINTS.indexOf("r_shoulder");

/** One frame's camera view, in degrees from side-on (0-90), from its world positions; null without a pose. */
export function frameYaw(frame: PoseTrackFrame): number | null {
  if (!frame.positions) return null;
  const [lx, , lz] = frame.positions[L_SHOULDER];
  const [rx, , rz] = frame.positions[R_SHOULDER];
  const across = Math.abs(lx - rx);
  const depth = Math.abs(lz - rz);
  if (!Number.isFinite(across) || !Number.isFinite(depth) || across + depth === 0) return null;
  return (Math.atan2(across, depth) * 180) / Math.PI;
}

/** A rep's camera view: the median of its frames' yaw, so a few misread frames don't decide it. */
export function repView(rep: readonly RepSample[], maxYaw = SIDE_ON_MAX_YAW): RepView {
  const yaws = rep.map((sample) => frameYaw(sample.pose)).filter((yaw): yaw is number => yaw !== null).sort((a, b) => a - b);
  if (yaws.length === 0) return { yawDegrees: null, sideOn: false };
  const mid = yaws.length >> 1;
  const yaw = yaws.length % 2 ? yaws[mid] : (yaws[mid - 1] + yaws[mid]) / 2;
  return { yawDegrees: round(yaw, 1), sideOn: yaw <= maxYaw };
}

/**
 * `frame` (this pose's PoseTrack frame) with every angle measured in the flat image, in pixels,
 * instead of from the world landmarks: the side-on velocity signal. Positions and confidence stay
 * the world frame's. A frame with no pose is returned as it is.
 */
export function imageAngleFrame(frame: PoseTrackFrame, pose: PoseInput | null, imageSize: { width: number; height: number }): PoseTrackFrame {
  if (!pose || !frame.positions) return frame;
  const pixels = JOINTS.map((joint) => {
    const p = pose.image[MEDIAPIPE_LANDMARK[joint]];
    return [p.x * imageSize.width, p.y * imageSize.height, 0] as Vec3;
  });
  // Image y points down, as world y does, so the image's up is the same vector.
  const raw = computeAngles(pixels, MEDIAPIPE_IMAGE_UP);
  const angles = Object.fromEntries(ANGLES.map((name) => [name, Number.isFinite(raw[name]) ? round(raw[name], 2) : null])) as Record<AngleName, number | null>;
  const origin = Object.fromEntries(ANGLES.map((name) => [name, angles[name] === null ? null : frame.origin[name]])) as PoseTrackFrame["origin"];
  return { ...frame, angles, origin };
}
