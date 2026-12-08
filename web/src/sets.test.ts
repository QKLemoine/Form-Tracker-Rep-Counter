import { describe, expect, it } from "vitest";
import { SetTracker, baselineVelocity, setDoses, velocityLosses, type RepRecord } from "./sets";
import type { RepVelocity } from "./velocity";

const rep = (velocity: number): RepVelocity => ({
  concentricMs: 60000 / velocity,
  topHoldMs: 0,
  eccentricMs: 1000,
  romDegrees: 60,
  meanConcentricVelocity: velocity,
  peakConcentricVelocity: velocity * 1.3,
  distalSpeed: null,
  observedFrames: 30,
  interpolatedFrames: 0,
  fps: 30,
  droppedFrames: 0,
});
const record = (velocity: number): RepRecord => ({ t: 0, velocity, concentricMs: 1, romDegrees: 60 });

describe("velocity loss", () => {
  it("compares each rep with the faster of the first two", () => {
    const reps = [90, 100, 95, 80, 70].map(record);
    expect(baselineVelocity(reps)).toBe(100);
    const losses = velocityLosses(reps);
    expect(losses[0]).toBeCloseTo(0.1);
    expect(losses[1]).toBe(0);
    expect(losses.at(-1)).toBeCloseTo(0.3);
  });

  it("never goes negative when a later rep is faster", () => {
    expect(velocityLosses([100, 100, 110].map(record))).toEqual([0, 0, 0]);
  });
});

describe("SetTracker", () => {
  it("rises through a slowing set and cues a stop only after two reps at the cutoff", () => {
    const tracker = new SetTracker("right");
    const updates = [100, 98, 90, 80, 74, 76, 70].map((v, i) => tracker.addRep(rep(v), i * 3000, 12));
    expect(updates.map((u) => Math.round(u.velocityLoss * 100))).toEqual([0, 2, 10, 20, 26, 24, 30]);
    // 26% alone isn't enough: one slow rep may be a misread.
    expect(updates.map((u) => u.stop)).toEqual([false, false, false, false, false, false, false]);
    expect(tracker.addRep(rep(72), 21000, 12).stop).toBe(true);
  });

  it("uses the cutoff it is given", () => {
    const tracker = new SetTracker("left");
    tracker.cutoff = 0.1;
    const updates = [100, 100, 88, 87].map((v, i) => tracker.addRep(rep(v), i * 3000, null));
    expect(updates.at(-1)!.stop).toBe(true);
  });

  it("ends a set after a long enough gap, keeping its weight and reps", () => {
    const tracker = new SetTracker("right");
    tracker.addRep(rep(100), 0, 10);
    tracker.addRep(rep(90), 3000, 10);
    expect(tracker.tick(3000 + 25000)).toBeNull();
    const done = tracker.tick(3000 + 25001)!;
    expect(done.reps).toHaveLength(2);
    expect(done.load).toBe(10);
    expect(done.startedAt).toBe(0);
    expect(done.endedAt).toBe(3000);
    expect(done.velocityLoss).toBeCloseTo(0.1);
    expect(tracker.set).toBeNull();
  });

  it("hands back the previous set if a rep arrives after the gap before tick ended it", () => {
    const tracker = new SetTracker("right");
    tracker.addRep(rep(100), 0, 10);
    const update = tracker.addRep(rep(95), 60000, 12);
    expect(update.ended?.reps).toHaveLength(1);
    expect(tracker.set?.reps).toHaveLength(1);
    expect(tracker.set?.load).toBe(12);
  });

  it("ends a set on request", () => {
    const tracker = new SetTracker("right");
    expect(tracker.end()).toBeNull();
    tracker.addRep(rep(100), 0, null);
    expect(tracker.end()?.reps).toHaveLength(1);
    expect(tracker.end()).toBeNull();
  });

  it("leaves out a rep with a non-finite figure, so the set stays storable", () => {
    const tracker = new SetTracker("right");
    tracker.addRep(rep(100), 0, 10);
    expect(tracker.addRep({ ...rep(90), meanConcentricVelocity: NaN }, 3000, 10)).toEqual({ velocityLoss: 0, stop: false, ended: null });
    tracker.addRep(rep(90), 6000, 10);
    const set = tracker.end()!;
    expect(set.reps.map((r) => r.velocity)).toEqual([100, 90]);
    expect(Number.isFinite(set.velocityLoss)).toBe(true);
  });
});

describe("setDoses", () => {
  it("weights stimulus up to 20% velocity loss and fatigue up to 40%", () => {
    const easy = setDoses({ reps: [100, 100, 98].map(record), load: 10 }, 10);
    expect(easy.stimulus).toBeCloseTo(1.5 + 0.5 * (0.02 / 0.2));
    expect(easy.fatigue).toBeCloseTo(1.2 + 1.2 * (0.02 / 0.4));
    const slow = setDoses({ reps: [100, 100, 55].map(record), load: 10 }, 10);
    expect(slow.stimulus).toBeCloseTo(2);
    expect(slow.fatigue).toBeCloseTo(2.4);
  });

  it("makes long sets cost more fatigue per unit of stimulus", () => {
    const ratio = (velocities: number[]) => {
      const d = setDoses({ reps: velocities.map(record), load: 10 }, 10);
      return d.fatigue / d.stimulus;
    };
    const short = ratio([100, 100, 97, 94, 91, 90]);
    const long = ratio([100, 100, 97, 94, 91, 88, 84, 80, 75, 70, 65, 60]);
    expect(long).toBeGreaterThan(short * 1.2);
  });

  it("scales both doses with load", () => {
    const light = setDoses({ reps: [100, 100, 98].map(record), load: 10 }, 10);
    const heavy = setDoses({ reps: [100, 100, 98].map(record), load: 15 }, 10);
    expect(heavy.stimulus).toBeCloseTo(light.stimulus * 1.5);
    expect(heavy.fatigue).toBeCloseTo(light.fatigue * 1.5);
  });

  it("treats a missing load as the reference load", () => {
    const reps = [100, 90].map(record);
    expect(setDoses({ reps, load: null }, 10)).toEqual(setDoses({ reps, load: 10 }, 10));
    expect(setDoses({ reps, load: 20 }, null)).toEqual(setDoses({ reps, load: 10 }, 10));
  });
});
