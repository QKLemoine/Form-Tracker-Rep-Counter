import { describe, expect, it } from "vitest";
import { EXERCISES, SIDES, type AngleRange } from "./exercises";
import frontFixture from "./fixtures/curl-front-screenrec.json";
import rightFixture from "./fixtures/curl-side-right.json";
import { ANGLES, type AngleName, type Origin, type PoseTrackFrame } from "./poseTrack";
import { playback, type LandmarkRecording } from "./recording";
import { MotionTracker, type RepSample } from "./tracking";
import { repVelocity, trackedAngle } from "./velocity";

const curl = EXERCISES.bicep_curl;
const RANGE: AngleRange = [150, 90];

/** A frame where only the right elbow angle is known. */
function frame(t: number, elbow: number, origin: Origin = "observed"): RepSample {
  const angles = Object.fromEntries(ANGLES.map((name) => [name, null])) as Record<AngleName, number | null>;
  const origins = Object.fromEntries(ANGLES.map((name) => [name, null])) as Record<AngleName, Origin | null>;
  angles.r_elbow = elbow;
  origins.r_elbow = origin;
  const pose: PoseTrackFrame = { t, positions: null, confidence: null, angles, origin: origins };
  return { position: [], pose };
}

/** A rep that closes the elbow from `from` to `to` at a steady speed, then opens it again more slowly. */
function steadyRep(from: number, to: number, concentricMs: number, eccentricMs: number, frameMs = 33): RepSample[] {
  const rep: RepSample[] = [];
  for (let t = 0; t <= concentricMs; t += frameMs) rep.push(frame(t, from + ((to - from) * t) / concentricMs));
  for (let t = frameMs; t <= eccentricMs; t += frameMs) rep.push(frame(concentricMs + t, to + ((from - to) * t) / eccentricMs));
  return rep;
}

describe("trackedAngle", () => {
  it("is the angle at each exercise's vertex joint", () => {
    expect(trackedAngle(curl, "right")).toBe("r_elbow");
    expect(trackedAngle(curl, "left")).toBe("l_elbow");
    expect(trackedAngle(EXERCISES.squat, "right")).toBe("r_knee");
  });
});

describe("repVelocity on a synthetic rep", () => {
  it("recovers a known steady speed within 5%", () => {
    // 90 degrees in 0.99 s on a 33 ms grid: about 91 degrees per second.
    const v = repVelocity(steadyRep(145, 55, 990, 1485), curl, "right", RANGE)!;
    expect(v.meanConcentricVelocity).toBeGreaterThan(91 * 0.95);
    expect(v.meanConcentricVelocity).toBeLessThan(91 * 1.05);
    expect(v.peakConcentricVelocity).toBeGreaterThan(91 * 0.95);
    expect(v.peakConcentricVelocity).toBeLessThan(91 * 1.1);
    // The phases are measured to and from 90% of the way to the top.
    expect(Math.abs(v.concentricMs - 0.9 * 990)).toBeLessThanOrEqual(66);
    expect(Math.abs(v.eccentricMs - 0.9 * 1485)).toBeLessThanOrEqual(66);
    expect(v.topHoldMs).toBeLessThanOrEqual(0.1 * (990 + 1485) + 66);
    expect(v.distalSpeed).toBeNull();
  });

  it("reads a slower rep as slower", () => {
    const fast = repVelocity(steadyRep(145, 55, 700, 1200), curl, "right", RANGE)!;
    const slow = repVelocity(steadyRep(145, 55, 1400, 1200), curl, "right", RANGE)!;
    expect(slow.meanConcentricVelocity).toBeLessThan(fast.meanConcentricVelocity * 0.6);
  });

  it("does not count a pause at the top as lifting or lowering", () => {
    const rep = steadyRep(145, 55, 990, 990);
    const top = rep.findIndex((s) => s.pose.angles.r_elbow === 55);
    // Hold the top for a second, drifting a degree or two either way.
    const hold = Array.from({ length: 30 }, (_, i) => frame(990 + (i + 1) * 33, 55 + Math.sin(i) * 1.5));
    const after = rep.slice(top + 1).map((s) => frame(s.pose.t + 990, s.pose.angles.r_elbow!));
    const v = repVelocity([...rep.slice(0, top + 1), ...hold, ...after], curl, "right", RANGE)!;
    expect(Math.abs(v.concentricMs - 0.9 * 990)).toBeLessThanOrEqual(100);
    expect(v.topHoldMs).toBeGreaterThan(900);
    expect(Math.abs(v.eccentricMs - 0.9 * 990)).toBeLessThanOrEqual(100);
  });

  it("is not thrown by a single jittery frame at the top", () => {
    const rep = steadyRep(145, 55, 990, 990);
    const top = rep.findIndex((s) => s.pose.angles.r_elbow === 55);
    rep[top - 5] = frame(rep[top - 5].pose.t, 40);
    const v = repVelocity(rep, curl, "right", RANGE)!;
    expect(Math.abs(v.concentricMs - 990)).toBeLessThanOrEqual(200);
    expect(v.meanConcentricVelocity).toBeLessThan(130);
  });

  it("ignores filled-in frames for the peak velocity", () => {
    const rep = steadyRep(145, 55, 990, 990);
    // A steep step disguised as interpolation would show as a very high peak if it were used.
    for (let i = 10; i < 14; i++) rep[i] = frame(rep[i].pose.t, rep[i].pose.angles.r_elbow!, "interpolated");
    const v = repVelocity(rep, curl, "right", RANGE)!;
    expect(v.peakConcentricVelocity).toBeLessThan(91 * 1.1);
  });

  it("needs a few measured frames", () => {
    expect(repVelocity([frame(0, 140), frame(33, 100)], curl, "right", RANGE)).toBeNull();
  });
});

describe("repVelocity on recorded curls", () => {
  const velocities = (recording: LandmarkRecording) => {
    const tracker = new MotionTracker(curl);
    const out = { left: [] as number[], right: [] as number[], distal: [] as (number | null)[] };
    for (const { t, pose } of playback(recording)) {
      const snaps = tracker.update(pose, t, recording);
      for (const side of SIDES) {
        const rep = snaps[side].completedRep;
        if (!rep) continue;
        const v = repVelocity(rep, curl, side, snaps[side].range);
        expect(v).not.toBeNull();
        expect(v!.concentricMs).toBeGreaterThan(0);
        out[side].push(v!.meanConcentricVelocity);
        out.distal.push(v!.distalSpeed);
      }
    }
    return out;
  };

  it("gives one plausible velocity per counted rep on the side-on curl", () => {
    const { right, distal } = velocities(rightFixture);
    expect(right).toHaveLength(1);
    expect(right[0]).toBeGreaterThan(30);
    expect(right[0]).toBeLessThan(400);
    expect(distal[0]).toBeGreaterThan(0.05);
    expect(distal[0]).toBeLessThan(3);
  });

  it("gives a velocity for every front-view curl, though one too noisy to judge fatigue by", () => {
    // Both arms curl together here, yet on the last six reps the left arm reads 2-4 times slower
    // than the right, and the right arm's own reps scatter by about 20%: from the front, the joint
    // moves mostly in depth, the axis the 3D estimate reads worst. Velocity loss needs a side-on
    // camera; this test only checks that front-view reps still get a sane number.
    const { left, right } = velocities(frontFixture as LandmarkRecording);
    expect(left).toHaveLength(10);
    expect(right).toHaveLength(10);
    for (const v of [...left, ...right]) {
      expect(v).toBeGreaterThan(5);
      expect(v).toBeLessThan(400);
    }
  });
});
