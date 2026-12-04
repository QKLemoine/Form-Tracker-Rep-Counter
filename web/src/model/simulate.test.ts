import { describe, expect, it } from "vitest";
import { BanisterTrainee, MismatchedTrainee, Rng, makeSchedule, mulberry32, sampleMismatchParams, sampleTrueParams, simulateUser } from "./simulate";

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

describe("BanisterTrainee", () => {
  it("matches simulateUser when stimulus and fatigue doses are equal", () => {
    const truth = sampleTrueParams(new Rng(3), { noiseSd: 0 });
    const doses = [10, 0, 0, 5, 0, 8];
    const days = simulateUser(truth, doses, new Rng(4));
    const user = new BanisterTrainee(truth, new Rng(4));
    doses.forEach((dose, i) => {
      expect(user.readiness).toBeCloseTo(days[i].trueReadiness);
      expect(user.measure()).toBeCloseTo(days[i].trueReadiness);
      user.step({ stimulus: dose, fatigue: dose });
    });
  });
});

describe("MismatchedTrainee", () => {
  const quiet = (overrides = {}) => sampleMismatchParams(new Rng(8), { offsetSd: 0, noiseSd: 0, ...overrides });

  it("loses fast fatigue within days and slow fatigue over a week or more", () => {
    const t = quiet({ busso: 0 });
    const user = new MismatchedTrainee(t, new Rng(1));
    user.step({ stimulus: 10, fatigue: 10 });
    const afterOne = user.fatigueEffect;
    for (let i = 0; i < 4; i++) user.step({ stimulus: 0, fatigue: 0 });
    const slowOnly = t.kD * 10 * Math.exp(-4 / t.tauD);
    expect(user.fatigueEffect).toBeCloseTo(slowOnly + t.kF * 10 * Math.exp(-4 / t.tauF));
    expect(afterOne - user.fatigueEffect).toBeGreaterThan(t.kF * 10 * 0.8);
  });

  it("tires more from the same session after a heavy block when the dose-response varies", () => {
    const run = (busso: number) => {
      const user = new MismatchedTrainee(quiet({ busso }), new Rng(1));
      for (let i = 0; i < 5; i++) user.step({ stimulus: 15, fatigue: 15 });
      return user.fatigueEffect;
    };
    expect(run(1)).toBeGreaterThan(run(0) * 1.3);
  });

  it("swings from day to day and has heavy-tailed measurement noise", () => {
    const user = new MismatchedTrainee(sampleMismatchParams(new Rng(9), { offsetSd: 0 }), new Rng(2));
    const errors = Array.from({ length: 4000 }, () => user.measure() - user.readiness);
    const sd = Math.sqrt(errors.reduce((s, e) => s + e * e, 0) / errors.length);
    const kurtosis = errors.reduce((s, e) => s + e ** 4, 0) / errors.length / sd ** 4;
    expect(sd).toBeGreaterThan(4.5);
    expect(sd).toBeLessThan(7.5);
    expect(kurtosis).toBeGreaterThan(4);
    const swinging = new MismatchedTrainee(quiet({ offsetSd: 3 }), new Rng(3));
    const readiness = Array.from({ length: 50 }, () => {
      swinging.step({ stimulus: 0, fatigue: 0 });
      return swinging.readiness;
    });
    expect(Math.max(...readiness) - Math.min(...readiness)).toBeGreaterThan(5);
  });

  it("is reproducible for a seed", () => {
    const run = () => {
      const user = new MismatchedTrainee(sampleMismatchParams(new Rng(4)), new Rng(5));
      return Array.from({ length: 20 }, (_, i) => {
        const m = user.measure();
        user.step({ stimulus: i % 2 ? 10 : 0, fatigue: i % 2 ? 12 : 0 });
        return m;
      });
    };
    expect(run()).toEqual(run());
  });
});

