import { describe, expect, it } from "vitest";
import { SetTracker, baselineVelocity, setDoses, velocityFit, velocityLosses, velocitySigma, type RepRecord } from "./sets";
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
  meanConfidence: 0.95,
  fps: 30,
  droppedFrames: 0,
});
const record = (velocity: number): RepRecord => ({ t: 0, velocity, concentricMs: 1, romDegrees: 60 });

/** A seeded uniform random number generator, so noisy sets are the same on every run. */
function random(seed: number): () => number {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 2 ** 32;
    return seed / 2 ** 32;
  };
}

describe("velocity loss", () => {
  it("reads each rep's loss from a robust line through the set, which one misread rep doesn't move", () => {
    // Losing 2 degrees per second a rep from 100, with the fourth rep misread far too slow.
    const reps = [100, 98, 96, 60, 92, 90].map(record);
    expect(velocityFit(reps)).toEqual({ intercept: 100, slope: -2 });
    expect(baselineVelocity(reps)).toBe(100);
    const losses = velocityLosses(reps);
    expect(losses.map((loss) => Math.round(loss * 100))).toEqual([0, 2, 4, 6, 8, 10]);
  });

  it("takes a lone rep as its own baseline, and a pair's line through both", () => {
    expect(baselineVelocity([record(80)])).toBe(80);
    expect(velocityLosses([record(80)])).toEqual([0]);
    expect(baselineVelocity([100, 90].map(record))).toBe(100);
    expect(velocityLosses([100, 90].map(record))[1]).toBeCloseTo(0.1);
  });

  it("never goes negative when later reps are faster", () => {
    expect(velocityLosses([100, 100, 110].map(record))).toEqual([0, 0, 0]);
  });

  it("is not biased upward by noise, as the faster of the first two reps was", () => {
    // Sets of 8 reps losing 2% a rep, true loss 14% at the last, each rep read with 8% noise.
    const next = random(7);
    const noise = () => (next() + next() + next() - 1.5) * 2 * 0.08; // about 8% standard deviation
    let fitted = 0;
    let maxOfTwo = 0;
    const sets = 400;
    for (let n = 0; n < sets; n++) {
      const v = Array.from({ length: 8 }, (_, i) => 100 * (1 - 0.02 * i) * (1 + noise()));
      fitted += velocityLosses(v.map(record)).at(-1)!;
      const best = Math.max(v[0], v[1]);
      maxOfTwo += Math.max(0, (best - v[7]) / best);
    }
    expect(Math.abs(fitted / sets - 0.14)).toBeLessThan(0.015);
    expect(maxOfTwo / sets - 0.14).toBeGreaterThan(0.03);
  });
});

describe("SetTracker", () => {
  it("rises through a slowing set and cues a stop only after two reps at the cutoff", () => {
    const tracker = new SetTracker("right");
    tracker.calibrated = true;
    const updates = [100, 98, 90, 80, 74, 76, 70].map((v, i) => tracker.addRep(rep(v), i * 3000, 12));
    expect(updates.map((u) => Math.round(u.velocityLoss * 100))).toEqual([0, 2, 10, 21, 28, 30, 33]);
    // The fitted line has passed 25% at the last rep from the fifth on, but at the one before only from the seventh.
    expect(updates.map((u) => u.stop)).toEqual([false, false, false, false, false, false, true]);
  });

  it("does not cue a stop on one slow misread rep", () => {
    const tracker = new SetTracker("right");
    tracker.calibrated = true;
    const updates = [100, 99, 98, 60, 97, 96].map((v, i) => tracker.addRep(rep(v), i * 3000, 12));
    expect(updates.some((u) => u.stop)).toBe(false);
    expect(updates.at(-1)!.velocityLoss).toBeLessThan(0.06);
  });

  it("cues no stop until the side is calibrated", () => {
    const tracker = new SetTracker("right");
    const updates = [100, 90, 80, 70, 60].map((v, i) => tracker.addRep(rep(v), i * 3000, 12));
    expect(updates.at(-1)!.velocityLoss).toBeCloseTo(0.4);
    expect(updates.some((u) => u.stop)).toBe(false);
    tracker.calibrated = true;
    expect(tracker.addRep(rep(50), 15000, 12).stop).toBe(true);
  });

  it("ends the set at a failed rep, at full velocity loss, once calibrated", () => {
    const tracker = new SetTracker("right");
    tracker.addRep(rep(100), 0, 12);
    tracker.addRep(rep(90), 3000, 12);
    // Uncalibrated: the top may be beyond the person's real range.
    expect(tracker.addFailedRep(6000)).toBeNull();
    expect(tracker.set?.reps).toHaveLength(2);
    tracker.calibrated = true;
    const set = tracker.addFailedRep(6000)!;
    expect(set).toMatchObject({ failed: true, velocityLoss: 1, endedAt: 6000 });
    expect(set.reps).toHaveLength(2);
    expect(tracker.set).toBeNull();
    // With no set open, a failed rep is only a stray movement.
    expect(tracker.addFailedRep(9000)).toBeNull();
  });

  it("keeps each rep's measurement quality and the set's velocity spread", () => {
    const tracker = new SetTracker("right");
    const context = { yaw: 12.5, delegate: "GPU", modelSource: "mediapipe-pose-full@4eaa5eb7a983" };
    tracker.addRep({ ...rep(100), interpolatedFrames: 2, droppedFrames: 1, fps: 29.5 }, 0, 12, context);
    expect(tracker.set!.reps[0].quality).toEqual({ observedFrames: 30, interpolatedFrames: 2, meanConfidence: 0.95, fps: 29.5, droppedFrames: 1, ...context });
    expect(tracker.set!.velocitySigma).toBeNull();
    tracker.addRep(rep(96), 3000, 12, context);
    tracker.addRep(rep(95), 6000, 12, context);
    expect(tracker.set!.velocitySigma).toBeCloseTo(velocitySigma([{ velocity: 100 }, { velocity: 96 }, { velocity: 95 }])!);
    expect(tracker.end()!.failed).toBe(false);
    // Without a context, the view and model are not known.
    tracker.addRep(rep(100), 9000, 12);
    expect(tracker.set!.reps[0].quality).toMatchObject({ yaw: null, delegate: null, modelSource: null });
  });

  it("measures velocity spread as the scatter about the fitted line", () => {
    expect(velocitySigma([{ velocity: 100 }, { velocity: 90 }])).toBeNull();
    // On a straight line there is no scatter.
    expect(velocitySigma([100, 98, 96, 94].map((velocity) => ({ velocity })))).toBeCloseTo(0);
    const quiet = velocitySigma([100, 99, 97, 96, 94].map((velocity) => ({ velocity })))!;
    const noisy = velocitySigma([100, 94, 99, 90, 95].map((velocity) => ({ velocity })))!;
    expect(quiet).toBeGreaterThan(0);
    expect(noisy).toBeGreaterThan(quiet * 3);
  });

  it("keeps the cutoff its stop cue was set to, only while a cue could show", () => {
    const tracker = new SetTracker("left");
    tracker.addRep(rep(100), 0, null);
    expect(tracker.set).not.toHaveProperty("cutoff");
    tracker.calibrated = true;
    tracker.cutoff = 0.3;
    tracker.addRep(rep(95), 3000, null);
    expect(tracker.end()!.cutoff).toBe(0.3);
  });

  it("uses the cutoff it is given", () => {
    const tracker = new SetTracker("left");
    tracker.calibrated = true;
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
  it("gives each rep 0.85 stimulus up to 20% velocity loss, decaying past it, and a fatigue that grows with the square of the loss", () => {
    // The fitted line loses 1% a rep: losses 0, 1% and 2%.
    const easy = setDoses({ reps: [100, 100, 98].map(record), load: 10 }, 10);
    expect(easy.stimulus).toBeCloseTo(3 * 0.85);
    expect(easy.fatigue).toBeCloseTo(3 * 0.6 + 1.2 * ((0.01 / 0.4) ** 2 + (0.02 / 0.4) ** 2));
    // Losses 0, 22.5% and 45%.
    const slow = setDoses({ reps: [100, 100, 55].map(record), load: 10 }, 10);
    expect(slow.stimulus).toBeCloseTo(0.85 * (1 + Math.exp(-0.025 / 0.1) + Math.exp(-0.25 / 0.1)));
    expect(slow.fatigue).toBeCloseTo(3 * 0.6 + 1.2 * ((0.225 / 0.4) ** 2 + (0.45 / 0.4) ** 2));
  });

  it("counts a failed rep at full loss: almost no stimulus, a large fatigue cost", () => {
    const reps = [100, 98, 96].map(record);
    const done = setDoses({ reps, load: 10 }, 10);
    const failed = setDoses({ reps, load: 10, failed: true }, 10);
    expect(failed.stimulus - done.stimulus).toBeLessThan(0.01);
    expect(failed.fatigue - done.fatigue).toBeCloseTo(0.6 + 1.2 * (1 / 0.4) ** 2);
  });

  // A set whose speed falls evenly from the first rep to `loss` at the last, as the planner assumes.
  const evenSet = (loss: number, n: number) => ({ reps: Array.from({ length: n }, (_, i) => record(100 * (1 - (loss * i) / (n - 1)))), load: null });

  it("gives a set stopped at 40% velocity loss about the stimulus of one stopped at 20%, but far more fatigue", () => {
    // Pareja-Blanco et al. 2017: VL40 sets were about 40-70% more reps than VL20 for the same strength gain.
    const vl20 = setDoses(evenSet(0.2, 8), null);
    const vl40 = setDoses(evenSet(0.4, 12), null);
    expect(vl40.stimulus / vl20.stimulus).toBeGreaterThan(0.95);
    expect(vl40.stimulus / vl20.stimulus).toBeLessThan(1.1);
    expect(vl40.fatigue / vl20.fatigue).toBeGreaterThan(1.8);
  });

  it("makes stimulus concave in reps and fatigue convex", () => {
    // The same set, one rep longer each time, losing 4% a rep.
    const doses = [2, 4, 6, 8, 10, 12, 14].map((n) => setDoses(evenSet(0.04 * (n - 1), n), null));
    const steps = (values: number[]) => values.slice(1).map((v, i) => v - values[i]);
    const stimulusSteps = steps(doses.map((d) => d.stimulus));
    const fatigueSteps = steps(doses.map((d) => d.fatigue));
    for (let i = 1; i < stimulusSteps.length; i++) {
      expect(stimulusSteps[i]).toBeLessThanOrEqual(stimulusSteps[i - 1] + 1e-9);
      expect(fatigueSteps[i]).toBeGreaterThan(fatigueSteps[i - 1]);
    }
    // Past 20% loss the stimulus has nearly levelled off.
    expect(stimulusSteps.at(-1)!).toBeLessThan(0.1 * stimulusSteps[0]);
  });

  it("makes long sets cost more fatigue per unit of stimulus", () => {
    const ratio = (velocities: number[]) => {
      const d = setDoses({ reps: velocities.map(record), load: 10 }, 10);
      return d.fatigue / d.stimulus;
    };
    const short = ratio([100, 100, 97, 94, 91, 90]);
    const long = ratio([100, 100, 97, 94, 91, 88, 84, 80, 75, 70, 65, 60]);
    expect(long).toBeGreaterThan(short * 2);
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
