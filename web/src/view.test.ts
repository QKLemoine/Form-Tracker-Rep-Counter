import { describe, expect, it } from "vitest";
import { EXERCISES, SIDES, type Side } from "./exercises";
import frontFixture from "./fixtures/curl-front-screenrec.json";
import leftFixture from "./fixtures/curl-side-left-mirrored.json";
import rightFixture from "./fixtures/curl-side-right.json";
import { ANGLES, JOINTS, type AngleName, type PoseTrackFrame, type Vec3 } from "./poseTrack";
import { playback, type LandmarkRecording } from "./recording";
import { MotionTracker, type RepSample, type SideSnapshot } from "./tracking";
import { repVelocity } from "./velocity";
import { SIDE_ON_MAX_YAW, frameYaw, repView } from "./view";

const curl = EXERCISES.bicep_curl;

/** Every completed rep's snapshot, per side, from replaying a recording. */
function completedReps(recording: LandmarkRecording): Record<Side, SideSnapshot[]> {
  const tracker = new MotionTracker(curl);
  const out: Record<Side, SideSnapshot[]> = { left: [], right: [] };
  for (const { t, pose } of playback(recording)) {
    const snaps = tracker.update(pose, t, recording);
    for (const side of SIDES) if (snaps[side].completedRep) out[side].push(snaps[side]);
  }
  return out;
}

/** A frame whose shoulders lie along a line turned `yaw` degrees from the camera's line of sight. */
function turned(yaw: number): PoseTrackFrame {
  const r = (yaw * Math.PI) / 180;
  const positions = JOINTS.map(() => [0, 0, 0] as Vec3);
  positions[JOINTS.indexOf("l_shoulder")] = [0.2 * Math.sin(r), 0, 0.2 * Math.cos(r)];
  positions[JOINTS.indexOf("r_shoulder")] = [-0.2 * Math.sin(r), 0, -0.2 * Math.cos(r)];
  const none = Object.fromEntries(ANGLES.map((name) => [name, null])) as Record<AngleName, null>;
  return { t: 0, positions, confidence: JOINTS.map(() => 1), angles: none, origin: none };
}

describe("camera view", () => {
  it("reads the shoulder axis as degrees from side-on", () => {
    for (const yaw of [0, 15, 30, 45, 90]) expect(frameYaw(turned(yaw))).toBeCloseTo(yaw, 6);
    // Facing away from the camera, or the other side to it, is the same view.
    expect(frameYaw(turned(180 - 20))).toBeCloseTo(20, 6);
  });

  it("takes a rep's view from the median frame, so a few misread frames don't decide it", () => {
    const rep: RepSample[] = [10, 12, 80, 11, 85].map((yaw) => ({ position: [], pose: turned(yaw) }));
    expect(repView(rep)).toEqual({ yawDegrees: 12, sideOn: true });
    expect(repView(rep.map((s, i) => (i < 3 ? { position: [], pose: turned(40) } : s)))).toEqual({ yawDegrees: 40, sideOn: false });
    expect(repView([])).toEqual({ yawDegrees: null, sideOn: false });
  });

  it.each([
    ["right", rightFixture],
    ["left", leftFixture],
  ] as const)("counts the recorded side-on curl's velocity (%s arm)", (side, recording) => {
    const reps = completedReps(recording)[side];
    expect(reps).toHaveLength(1);
    const view = reps[0].completedRepView!;
    expect(view.yawDegrees).toBeLessThan(15);
    expect(view.sideOn).toBe(true);
  });

  it("flags every rep of the recorded front-on curl, on both arms", () => {
    const reps = completedReps(frontFixture as LandmarkRecording);
    for (const side of SIDES) {
      expect(reps[side]).toHaveLength(10);
      for (const snap of reps[side]) {
        expect(snap.completedRepView!.yawDegrees).toBeGreaterThan(60);
        expect(snap.completedRepView!.sideOn).toBe(false);
      }
    }
    expect(SIDE_ON_MAX_YAW).toBe(30);
  });
});

describe("side-on velocity signal", () => {
  it("is the flat-image angle, not the 3D one", () => {
    const [snap] = completedReps(rightFixture).right;
    const rep = snap.completedRep!;
    // Each sample carries this frame's image angle, the one the debug panel shows as 2D.
    const tracker = new MotionTracker(curl);
    const angle2d = new Map<number, number>();
    for (const { t, pose } of playback(rightFixture)) {
      const s = tracker.update(pose, t, rightFixture).right;
      if (s.angle2d !== null) angle2d.set(t, s.angle2d);
    }
    const observed = rep.filter((s) => s.image!.origin.r_elbow === "observed");
    expect(observed.length).toBeGreaterThan(30);
    for (const s of observed) expect(s.image!.angles.r_elbow).toBeCloseTo(angle2d.get(s.pose.t)!, 1);
    // Velocity follows the image angle: with image angles stripped, it reads the 3D ones instead and differs.
    const fromImage = repVelocity(rep, curl, "right", snap.range, snap.completedRepLeadIn)!;
    const from3d = repVelocity(rep.map(({ position, pose }) => ({ position, pose })), curl, "right", snap.range, snap.completedRepLeadIn.map(({ position, pose }) => ({ position, pose })))!;
    // romDegrees spans the lead-in too (velocity.ts re-segments from the rest before the rep).
    const spanned = [...snap.completedRepLeadIn, ...rep].flatMap((s) => (s.image && s.image.angles.r_elbow !== null ? [s.image.angles.r_elbow] : []));
    const imageRom = Math.max(...spanned) - Math.min(...spanned);
    expect(fromImage.romDegrees).toBeLessThanOrEqual(imageRom + 1);
    expect(fromImage.meanConcentricVelocity).not.toBeCloseTo(from3d.meanConcentricVelocity, 0);
  });
});
