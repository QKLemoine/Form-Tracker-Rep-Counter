import { describe, expect, it } from "vitest";
import { Rng, makeSchedule, mulberry32, sampleTrueParams, simulateUser } from "./simulate";

describe("mulberry32 / Rng", () => {
  it("is deterministic per seed and differs across seeds", () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    const c = mulberry32(43);
    const seqA = Array.from({ length: 5 }, a);
    expect(Array.from({ length: 5 }, b)).toEqual(seqA);
    expect(Array.from({ length: 5 }, c)).not.toEqual(seqA);
    seqA.forEach((v) => expect(v >= 0 && v < 1).toBe(true));
  });

  it("produces roughly standard normal draws", () => {
    const rng = new Rng(7);
    const xs = Array.from({ length: 20000 }, () => rng.normal());
    const mean = xs.reduce((s, v) => s + v, 0) / xs.length;
    const variance = xs.reduce((s, v) => s + (v - mean) ** 2, 0) / xs.length;
    expect(Math.abs(mean)).toBeLessThan(0.03);
    expect(variance).toBeGreaterThan(0.95);
    expect(variance).toBeLessThan(1.05);
    expect(xs.every(Number.isFinite)).toBe(true);
  });
});

describe("makeSchedule", () => {
  it("trains the requested number of days each week", () => {
    const doses = makeSchedule(new Rng(1), { weeks: 8, sessionsPerWeek: 3 });
    expect(doses).toHaveLength(56);
    for (let w = 0; w < 8; w++) {
      expect(doses.slice(w * 7, w * 7 + 7).filter((d) => d > 0)).toHaveLength(3);
    }
  });

  it("keeps doses within the jitter band and halves deload weeks", () => {
    const doses = makeSchedule(new Rng(2), { baseDose: 10, doseJitter: 0.3, deloadWeeks: [3] });
    doses.forEach((d, i) => {
      if (d === 0) return;
      const deload = Math.floor(i / 7) === 3;
      expect(d).toBeGreaterThanOrEqual(deload ? 3.5 : 7);
      expect(d).toBeLessThanOrEqual(deload ? 6.5 : 13);
    });
  });
});

describe("simulateUser", () => {
  it("follows the Banister recursion and observes only on training days", () => {
    const truth = sampleTrueParams(new Rng(3), { noiseSd: 0 });
    const doses = [10, 0, 0, 5, 0];
    const days = simulateUser(truth, doses, new Rng(4));
    const a = Math.exp(-1 / truth.tauA);
    const d = Math.exp(-1 / truth.tauD);
    expect(days[0].trueA).toBe(0);
    expect(days[1].trueA).toBeCloseTo(10);
    expect(days[2].trueA).toBeCloseTo(10 * a);
    expect(days[4].trueD).toBeCloseTo(10 * d ** 3 + 5);
    days.forEach((day) => {
      expect(day.trueReadiness).toBeCloseTo(
        truth.p0 + truth.kA * day.trueA - truth.kD * day.trueD,
      );
      if (day.dose > 0) expect(day.observed).toBeCloseTo(day.trueReadiness);
      else expect(day.observed).toBeNull();
    });
  });

  it("is reproducible for a seed", () => {
    const run = () => {
      const rng = new Rng(11);
      return simulateUser(sampleTrueParams(rng), makeSchedule(rng), rng);
    };
    expect(run()).toEqual(run());
  });

  it("draws positive gains", () => {
    const rng = new Rng(5);
    for (let i = 0; i < 200; i++) {
      const t = sampleTrueParams(rng);
      expect(t.kA).toBeGreaterThan(0);
      expect(t.kD).toBeGreaterThan(0);
    }
  });
});
