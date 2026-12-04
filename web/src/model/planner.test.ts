import { describe, expect, it } from "vitest";
import { FitnessFatigueModel } from "./fitnessFatigue";
import {
  DEFAULT_PLANNER_CONFIG,
  LEARNING_PRESCRIPTION,
  candidateSchedules,
  frontier,
  plan,
  prescriptionDose,
  spreadWeekdays,
  type PlannerConfig,
  type Prescription,
} from "./planner";
import { Rng, sampleTrueParams, type TrueParams } from "./simulate";

describe("prescriptionDose", () => {
  it("puts a default session near the 10 units the model's priors assume", () => {
    const dose = prescriptionDose(LEARNING_PRESCRIPTION);
    expect(dose).toBeGreaterThan(7);
    expect(dose).toBeLessThan(13);
  });

  it("rises with sets and with the cutoff, and is zero for no sets", () => {
    expect(prescriptionDose({ sets: 4, cutoff: 0.2 })).toBeGreaterThan(prescriptionDose({ sets: 3, cutoff: 0.2 }));
    expect(prescriptionDose({ sets: 3, cutoff: 0.4 })).toBeGreaterThan(prescriptionDose({ sets: 3, cutoff: 0.2 }));
    expect(prescriptionDose({ sets: 0, cutoff: 0.2 })).toBe(0);
  });
});

describe("spreadWeekdays", () => {
  it("spreads sessions through the week", () => {
    const pick = spreadWeekdays([1, 2, 3, 4, 5], 2);
    expect(pick).toHaveLength(2);
    expect(pick[1] - pick[0]).toBeGreaterThanOrEqual(3);
    expect(spreadWeekdays([1, 3, 5], 3)).toEqual([1, 3, 5]);
    expect(spreadWeekdays([1, 3, 5], 5)).toEqual([1, 3, 5]);
    expect(spreadWeekdays([1, 3, 5], 0)).toEqual([]);
  });
});

describe("candidateSchedules", () => {
  it("builds over a hundred schedules, all on available days, including all-rest", () => {
    const config = { ...DEFAULT_PLANNER_CONFIG, trainingWeekdays: [1, 2, 4, 6] };
    const candidates = candidateSchedules(config, 0);
    expect(candidates.length).toBeGreaterThan(100);
    expect(candidates[0].days.every((d) => d === null)).toBe(true);
    for (const c of candidates) {
      expect(c.days).toHaveLength(14);
      c.days.forEach((d, i) => {
        if (d) expect(config.trainingWeekdays).toContain(i % 7);
      });
    }
  });
});

const withDefaults = (overrides: Partial<PlannerConfig>): PlannerConfig => ({ ...DEFAULT_PLANNER_CONFIG, ...overrides });

/** A model that has seen a few weeks of steady training from a known user, so plans are about that user. */
function trainedModel(truth: TrueParams, weeks = 6): FitnessFatigueModel {
  const model = new FitnessFatigueModel();
  const rng = new Rng(7);
  let A = 0;
  let D = 0;
  const dose = prescriptionDose(LEARNING_PRESCRIPTION);
  for (let day = 0; day < weeks * 7; day++) {
    const train = [1, 3, 5].includes(day % 7);
    if (train) model.observe(truth.p0 + truth.kA * A - truth.kD * D + rng.normal(0, truth.noiseSd), truth.noiseSd ** 2);
    const u = train ? dose : 0;
    model.stepDay(u);
    A = A * Math.exp(-1 / truth.tauA) + u;
    D = D * Math.exp(-1 / truth.tauD) + u;
  }
  return model;
}

describe("plan", () => {
  const truth = sampleTrueParams(new Rng(1), { p0: 200, kA: 0.15, kD: 0.8 });
  const model = trainedModel(truth);
  const input = { model, startWeekday: 0, recentWeeklyDose: 3 * prescriptionDose(LEARNING_PRESCRIPTION), learning: false };

  it("keeps the fatigue bound under the threshold and acts on the first session only", () => {
    const result = plan(input, withDefaults({ fatigueThreshold: 0.25 }));
    expect(result.overThreshold).toBe(false);
    expect(result.best.candidate.sessionsPerWeek).toBeGreaterThan(0);
    expect(result.best.peakFatigueBound).toBeLessThanOrEqual(result.fatigueLimit);
    expect(result.next).not.toBeNull();
    expect(result.best.candidate.days[result.next!.dayOffset]).toEqual(result.next!.prescription);
    expect(result.evaluated).toBeGreaterThan(100);
  });

  it("does not change the model it plans from", () => {
    const before = JSON.stringify(model.snapshot());
    plan(input);
    expect(JSON.stringify(model.snapshot())).toBe(before);
  });

  it("prescribes the learning default while learning, whatever the model says", () => {
    for (const fatigueThreshold of [0.001, 0.15, 0.3]) {
      expect(plan({ ...input, learning: true }, withDefaults({ fatigueThreshold })).next?.prescription).toEqual(LEARNING_PRESCRIPTION);
    }
  });

  it("waits for leftover fatigue to clear before adding more", () => {
    // Just after six weeks of training, this user's fatigue bound is over a 15% limit for a day or two.
    const result = plan(input, withDefaults({ fatigueThreshold: 0.15 }));
    expect(result.overThreshold).toBe(true);
    const firstTraining = result.best.candidate.days.findIndex((d) => d !== null);
    const restBounds = plan(input, withDefaults({ fatigueThreshold: 0.001 })).best.forecast.map((f) => f.fatigue.mean + 1.645 * f.fatigue.sd);
    // Nothing is planned on a day whose session would land while the bound is still over the limit.
    if (firstTraining >= 0) expect(restBounds[firstTraining]).toBeLessThanOrEqual(result.fatigueLimit);
  });

  it("caps how fast weekly volume can rise", () => {
    const result = plan({ ...input, recentWeeklyDose: 10 });
    expect(result.best.firstWeekDose).toBeLessThanOrEqual(Math.max(12, 3 * prescriptionDose(LEARNING_PRESCRIPTION)) + 1e-9);
  });

  it("rests when even resting can't bring fatigue under a tiny threshold", () => {
    const result = plan(input, withDefaults({ fatigueThreshold: 0.001 }));
    expect(result.overThreshold).toBe(true);
    expect(result.next).toBeNull();
  });

  it("trades more adaptation for more fatigue as the threshold rises, choosing different plans", () => {
    const points = frontier(input, [0.04, 0.08, 0.12, 0.16, 0.2, 0.3]);
    const objectives = points.map((p) => p.objective ?? -Infinity);
    for (let i = 1; i < objectives.length; i++) expect(objectives[i]).toBeGreaterThanOrEqual(objectives[i - 1]);
    expect(new Set(points.map((p) => p.label)).size).toBeGreaterThan(2);
    // The frontier agrees with plan() at the same threshold.
    const at = plan(input, withDefaults({ fatigueThreshold: 0.16 }));
    expect(points[3].objective).toBeCloseTo(at.best.objective, 6);
  });
});

/** Train a simulated user for `weeks`, choosing each day's session with `choose`. Returns the true daily state. */
function closedLoop(truth: TrueParams, seed: number, weeks: number, choose: (model: FitnessFatigueModel, day: number, sessions: number, recentDose: number) => Prescription | null) {
  const rng = new Rng(seed);
  const model = new FitnessFatigueModel();
  let A = 0;
  let D = 0;
  let sessions = 0;
  const doses: number[] = [];
  const days: { dose: number; fatigue: number; adaptation: number }[] = [];
  for (let day = 0; day < weeks * 7; day++) {
    const recentDose = doses.slice(-7).reduce((s, d) => s + d, 0);
    const p = choose(model, day, sessions, recentDose);
    const dose = p ? prescriptionDose(p) : 0;
    if (dose > 0) {
      model.observe(truth.p0 + truth.kA * A - truth.kD * D + rng.normal(0, truth.noiseSd), truth.noiseSd ** 2);
      sessions += 1;
    }
    model.stepDay(dose);
    doses.push(dose);
    A = A * Math.exp(-1 / truth.tauA) + dose;
    D = D * Math.exp(-1 / truth.tauD) + dose;
    days.push({ dose, fatigue: truth.kD * D, adaptation: truth.kA * A });
  }
  return days;
}

/** The same schedule every week: 3 sets at a 25% cutoff on Monday, Wednesday and Friday. */
const fixedPlan = (_m: FitnessFatigueModel, day: number): Prescription | null => ([1, 3, 5].includes(day % 7) ? LEARNING_PRESCRIPTION : null);
const LEARNING_SESSIONS = 6;
const seeds = [11, 12, 13, 14, 15, 16];

/** An MPC policy: the learning schedule for the first sessions, then each day's first planned session if it is today. */
function mpcPolicy(threshold: number) {
  const config = withDefaults({ fatigueThreshold: threshold, trainingWeekdays: [1, 2, 3, 4, 5] });
  return (model: FitnessFatigueModel, day: number, sessions: number, recentDose: number): Prescription | null => {
    const learning = sessions < LEARNING_SESSIONS;
    const result = plan({ model, startWeekday: day % 7, recentWeeklyDose: recentDose, learning }, config);
    return result.next?.dayOffset === 0 ? result.next.prescription : null;
  };
}

// PLAN_REPORT=1 npx vitest run src/model/planner.test.ts -t moderate --silent=false prints MPC against the fixed plan per user.
const report = Boolean((globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env.PLAN_REPORT);
const share = (days: { fatigue: number }[], limit: number) => days.filter((d) => d.fatigue <= limit).length / days.length;
const weeklyDose = (days: { dose: number }[]) => (days.reduce((s, d) => s + d.dose, 0) / days.length) * 7;

// With readiness as its only measurement, the model can't tell this user's fatigue gain kD apart
// from their adaptation gain very well: after 12 weeks kD is still known only to about ±50%. A 95%
// bound on fatigue therefore keeps MPC well inside the limit, so it is the safer plan rather than
// the one with the most volume when the limit is tight. These tests check what it does promise.
describe("closed loop against simulated users", () => {
  it("keeps true fatigue under a moderate threshold on at least 95% of days", () => {
    const threshold = 0.2;
    for (const seed of seeds) {
      const truth = sampleTrueParams(new Rng(seed));
      const mpc = closedLoop(truth, seed, 12, mpcPolicy(threshold));
      if (report) {
        const fixed = closedLoop(truth, seed, 12, fixedPlan);
        const limit = threshold * truth.p0;
        console.log(`PLAN_REPORT 20% seed ${seed} kD ${truth.kD.toFixed(2)}: mpc dose/wk ${weeklyDose(mpc.slice(21)).toFixed(1)} adapt ${mpc.at(-1)!.adaptation.toFixed(1)} under ${(share(mpc, limit) * 100).toFixed(0)}% | fixed dose/wk ${weeklyDose(fixed.slice(21)).toFixed(1)} adapt ${fixed.at(-1)!.adaptation.toFixed(1)} under ${(share(fixed, limit) * 100).toFixed(0)}%`);
      }
      expect(share(mpc, threshold * truth.p0)).toBeGreaterThanOrEqual(0.95);
    }
  });

  it("stays under a tight threshold that a fixed plan breaks for a user who tires easily", () => {
    const threshold = 0.12;
    const truth = sampleTrueParams(new Rng(3), { kD: 1.3 });
    const limit = threshold * truth.p0;
    const fixed = closedLoop(truth, 3, 12, fixedPlan);
    const mpc = closedLoop(truth, 3, 12, mpcPolicy(threshold));
    expect(share(fixed, limit)).toBeLessThan(0.8);
    // Training days in the learning weeks follow the fixed plan; after that MPC keeps under the limit.
    expect(share(mpc.slice(21), limit)).toBeGreaterThanOrEqual(0.95);
  });

  it("raises volume above the fixed plan, and ends with more adaptation, when the threshold is generous", () => {
    const threshold = 0.35;
    let better = 0;
    for (const seed of seeds) {
      const truth = sampleTrueParams(new Rng(seed));
      const fixed = closedLoop(truth, seed, 12, fixedPlan);
      const mpc = closedLoop(truth, seed, 12, mpcPolicy(threshold));
      expect(share(mpc, threshold * truth.p0)).toBeGreaterThanOrEqual(0.95);
      if (weeklyDose(mpc.slice(21)) > weeklyDose(fixed.slice(21)) && mpc.at(-1)!.adaptation > fixed.at(-1)!.adaptation) better += 1;
    }
    expect(better).toBeGreaterThanOrEqual(seeds.length - 1);
  });
}, 120000);
