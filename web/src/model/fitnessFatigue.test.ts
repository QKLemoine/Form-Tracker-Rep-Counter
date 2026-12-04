import { describe, expect, it } from "vitest";
import { FitnessFatigueModel } from "./fitnessFatigue";
import { Rng, makeSchedule, sampleTrueParams, simulateUser, type TrueParams } from "./simulate";

const PARAMS = ["p0", "kA", "kD"] as const;

interface RunResult {
  truth: TrueParams;
  covered: number;
  observedDays: number;
  nis: number[];
  priorError: Record<(typeof PARAMS)[number], number>;
  finalError: Record<(typeof PARAMS)[number], number>;
  priorSd: Record<(typeof PARAMS)[number], number>;
  finalSd: Record<(typeof PARAMS)[number], number>;
}

/** 8 weeks of ~3 sessions a week for one seeded synthetic user. */
function runSeed(seed: number, overrides: Partial<TrueParams> = {}): RunResult {
  const rng = new Rng(seed);
  const truth = sampleTrueParams(rng, overrides);
  const days = simulateUser(truth, makeSchedule(rng, { weeks: 8, sessionsPerWeek: 3 }), rng);
  const model = new FitnessFatigueModel();
  const prior = model.parameters();
  let covered = 0;
  let observedDays = 0;
  const nis: number[] = [];
  for (const day of days) {
    if (day.observed !== null) {
      // Judge the interval before the day's own measurement is folded in.
      const r = model.readiness();
      if (day.trueReadiness >= r.lower && day.trueReadiness <= r.upper) covered++;
      observedDays++;
      nis.push(model.observe(day.observed, truth.noiseSd ** 2).nis);
    }
    model.stepDay(day.dose);
  }
  const final = model.parameters();
  const by = <T>(fn: (k: (typeof PARAMS)[number]) => T) =>
    Object.fromEntries(PARAMS.map((k) => [k, fn(k)])) as Record<(typeof PARAMS)[number], T>;
  return {
    truth,
    covered,
    observedDays,
    nis,
    priorError: by((k) => Math.abs(prior[k].mean - truth[k])),
    finalError: by((k) => Math.abs(final[k].mean - truth[k])),
    priorSd: by((k) => prior[k].sd),
    finalSd: by((k) => final[k].sd),
  };
}

describe("FitnessFatigueModel basics", () => {
  it("applies the Banister recursion to its mean", () => {
    const m = new FitnessFatigueModel();
    m.stepDay(10);
    m.stepDay(0);
    const { A, D } = m.parameters();
    expect(A.mean).toBeCloseTo(10 * Math.exp(-1 / 42));
    expect(D.mean).toBeCloseTo(10 * Math.exp(-1 / 7));
    expect(m.day).toBe(2);
  });

  it("adds the stimulus dose to adaptation and the fatigue dose to fatigue", () => {
    const m = new FitnessFatigueModel();
    m.stepDay({ stimulus: 6, fatigue: 9 });
    const { A, D } = m.parameters();
    expect(A.mean).toBeCloseTo(6);
    expect(D.mean).toBeCloseTo(9);
    expect(() => m.stepDay({ stimulus: 1, fatigue: -1 })).toThrow(RangeError);
  });

  it("treats a dose error as shared by adaptation and fatigue", () => {
    const correlation = (m: FitnessFatigueModel) => {
      const P = m.snapshot().P;
      return P[0][1] / Math.sqrt(P[0][0] * P[1][1]);
    };
    const trained = new FitnessFatigueModel({ prior: { A: { mean: 0, sd: 0.01 }, D: { mean: 0, sd: 0.01 } } });
    trained.stepDay(10);
    // Dose noise (0.1·10)² = 1 against a floor of 0.01: almost entirely shared.
    expect(correlation(trained)).toBeGreaterThan(0.95);
    const rested = new FitnessFatigueModel({ prior: { A: { mean: 0, sd: 0.01 }, D: { mean: 0, sd: 0.01 } } });
    rested.stepDay(0);
    expect(Math.abs(correlation(rested))).toBeLessThan(1e-9);
    const vague = new FitnessFatigueModel();
    vague.stepDay(10, 0.5);
    const usual = new FitnessFatigueModel();
    usual.stepDay(10);
    expect(vague.parameters().A.sd).toBeGreaterThan(usual.parameters().A.sd);
  });

  it("reports readiness and effects consistent with each other", () => {
    const m = new FitnessFatigueModel();
    for (let i = 0; i < 10; i++) m.stepDay(i % 2 ? 0 : 10);
    const r = m.readiness();
    const p = m.parameters();
    expect(r.mean).toBeCloseTo(
      p.p0.mean + m.adaptationEffect().mean - m.fatigueEffect().mean,
    );
    expect(r.lower).toBeLessThan(r.mean);
    expect(r.upper).toBeGreaterThan(r.mean);
    expect(r.upper - r.mean).toBeCloseTo(1.959964 * r.sd);
    expect(m.readiness(36).sd).toBeGreaterThan(r.sd);
  });

  it("allows one observation per day", () => {
    const m = new FitnessFatigueModel();
    m.observe(200, 36);
    expect(() => m.observe(200, 36)).toThrow();
    m.stepDay(0);
    expect(() => m.observe(200, 36)).not.toThrow();
  });

  it("rejects bad doses and observation variances", () => {
    const m = new FitnessFatigueModel();
    expect(() => m.stepDay(-1)).toThrow(RangeError);
    expect(() => m.stepDay(NaN)).toThrow(RangeError);
    expect(() => m.observe(200, 0)).toThrow(RangeError);
  });

  it("gives an absurd observation a large NIS, not NaN, and keeps the state finite", () => {
    const rng = new Rng(99);
    const truth = sampleTrueParams(rng);
    const days = simulateUser(truth, makeSchedule(rng, { weeks: 4 }), rng);
    const m = new FitnessFatigueModel();
    for (const day of days) {
      if (day.observed !== null) m.observe(day.observed, truth.noiseSd ** 2);
      m.stepDay(day.dose);
    }
    const before = m.readiness();
    const result = m.observe(50_000, truth.noiseSd ** 2);
    expect(result.nis).toBeGreaterThan(1000);
    expect(Number.isNaN(result.nis)).toBe(false);
    const after = m.readiness();
    expect(Number.isFinite(after.mean) && Number.isFinite(after.sd)).toBe(true);
    // Down-weighted: the estimate moves by a few standard deviations at most, not to 50 000.
    expect(Math.abs(after.mean - before.mean)).toBeLessThan(5 * before.sd);

    const nan = m.clone();
    nan.stepDay(0);
    expect(nan.observe(NaN, 36).applied).toBe(false);
  });

  it("round-trips through JSON snapshots and clones independently", () => {
    const m = new FitnessFatigueModel({ tauA: 40 });
    m.observe(210, 36);
    m.stepDay(10);
    const json = JSON.parse(JSON.stringify(m.snapshot()));
    const restored = FitnessFatigueModel.fromSnapshot(json);
    expect(restored.snapshot()).toEqual(m.snapshot());
    expect(restored.config.tauA).toBe(40);

    const copy = m.clone();
    copy.stepDay(20);
    expect(copy.day).toBe(2);
    expect(m.day).toBe(1);
    expect(m.parameters().A.mean).not.toBe(copy.parameters().A.mean);

    m.restore(json);
    expect(m.snapshot()).toEqual(json);
    expect(() => new FitnessFatigueModel().restore(json)).toThrow();
  });
});

describe("FitnessFatigueModel on 20 synthetic users (8 weeks, 3 sessions/week)", () => {
  const runs = Array.from({ length: 20 }, (_, i) => runSeed(i + 1));
  const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;

  it("keeps 95% readiness intervals around the truth on ≥ 90% of observed days", () => {
    const covered = runs.reduce((s, r) => s + r.covered, 0);
    const total = runs.reduce((s, r) => s + r.observedDays, 0);
    expect(covered / total).toBeGreaterThanOrEqual(0.9);
  });

  it("has a mean NIS near 1", () => {
    const allNis = runs.flatMap((r) => r.nis);
    expect(allNis.every(Number.isFinite)).toBe(true);
    const m = mean(allNis);
    expect(m).toBeGreaterThan(0.5);
    expect(m).toBeLessThan(2);
  });

  it("narrows every parameter's interval and does not drift away from the truth", () => {
    // These users are drawn around the prior means, so the prior is already close for kA and the
    // gain shows mostly as narrower intervals. The off-prior test below checks real learning.
    for (const k of PARAMS) {
      expect(mean(runs.map((r) => r.finalError[k]))).toBeLessThan(
        mean(runs.map((r) => r.priorError[k])),
      );
      runs.forEach((r) => expect(r.finalSd[k]).toBeLessThan(r.priorSd[k]));
    }
  });

  it("learns gains that sit far from the prior", () => {
    const extremes: Partial<TrueParams>[] = [
      { kA: 0.28, kD: 1.4 },
      { kA: 0.05, kD: 0.35 },
      { kA: 0.28, kD: 0.35 },
      { kA: 0.05, kD: 1.4 },
    ];
    for (const overrides of extremes) {
      const rs = Array.from({ length: 20 }, (_, i) => runSeed(i + 1, overrides));
      for (const k of PARAMS) {
        // Error at least halves on average, and improves for nearly every user.
        expect(mean(rs.map((r) => r.finalError[k]))).toBeLessThan(
          0.5 * mean(rs.map((r) => r.priorError[k])),
        );
        expect(rs.filter((r) => r.finalError[k] < r.priorError[k]).length).toBeGreaterThanOrEqual(18);
      }
      const covered = rs.reduce((s, r) => s + r.covered, 0);
      const total = rs.reduce((s, r) => s + r.observedDays, 0);
      expect(covered / total).toBeGreaterThanOrEqual(0.9);
    }
  });

  it("is deterministic per seed", () => {
    expect(runSeed(3)).toEqual(runs[2]);
  });
});
