import { describe, expect, it } from "vitest";
import { FitnessFatigueModel, type TrainingDose } from "./fitnessFatigue";
import {
  DEFAULT_PLANNER_CONFIG,
  LEARNING_PRESCRIPTION,
  breachRisk,
  candidateSchedules,
  frontier,
  plan,
  planAndFrontier,
  prescriptionDose,
  spreadWeekdays,
  type PlannerConfig,
  type Prescription,
} from "./planner";
import { BanisterTrainee, MismatchedTrainee, Rng, sampleMismatchParams, sampleTrueParams, type SimulatedTrainee, type TrueParams } from "./simulate";

describe("prescriptionDose", () => {
  it("puts a default session near the 10 units the model's priors assume", () => {
    const dose = prescriptionDose(LEARNING_PRESCRIPTION);
    for (const value of [dose.stimulus, dose.fatigue]) {
      expect(value).toBeGreaterThan(7);
      expect(value).toBeLessThan(15);
    }
  });

  it("rises with sets and with the cutoff, and is zero for no sets", () => {
    for (const part of ["stimulus", "fatigue"] as const) {
      expect(prescriptionDose({ sets: 4, cutoff: 0.2 })[part]).toBeGreaterThan(prescriptionDose({ sets: 3, cutoff: 0.2 })[part]);
      expect(prescriptionDose({ sets: 3, cutoff: 0.2 })[part]).toBeGreaterThan(prescriptionDose({ sets: 3, cutoff: 0.1 })[part]);
    }
    expect(prescriptionDose({ sets: 3, cutoff: 0.4 }).fatigue).toBeGreaterThan(prescriptionDose({ sets: 3, cutoff: 0.2 }).fatigue);
    expect(prescriptionDose({ sets: 0, cutoff: 0.2 })).toEqual({ stimulus: 0, fatigue: 0 });
  });

  // Audit A-14: stimulus (for strength) is near-flat past 20% velocity loss (Pareja-Blanco et al.
  // 2017, 2020), so stopping later buys fatigue, not stimulus. Before, stimulus rose linearly with
  // reps and a 40% set got 1.7 times the stimulus of a 20% one.
  it("gives a set stopped at 40% about the stimulus of one stopped at 20%", () => {
    const vl20 = prescriptionDose({ sets: 3, cutoff: 0.2 });
    const vl40 = prescriptionDose({ sets: 3, cutoff: 0.4 });
    expect(Math.abs(vl40.stimulus / vl20.stimulus - 1)).toBeLessThan(0.1);
    expect(vl40.fatigue / vl20.fatigue).toBeGreaterThan(1.8);
  });

  it("costs more fatigue per unit of stimulus the later a set stops", () => {
    const ratio = (cutoff: number) => {
      const d = prescriptionDose({ sets: 1, cutoff });
      return d.fatigue / d.stimulus;
    };
    expect(ratio(0.2)).toBeGreaterThan(ratio(0.1));
    // Fatigue is convex and stimulus near-flat past 20% (A-14), so the ratio about doubles from 20% to 40%; the old linear weights moved it 25%.
    expect(ratio(0.4)).toBeGreaterThan(ratio(0.2) * 1.8);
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
  it("never trains on two days in a row", () => {
    for (const trainingWeekdays of [[1, 3, 5], [1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 6], [1, 2], [0, 6], [2, 3, 5, 6]]) {
      for (let start = 0; start < 7; start++) {
        const candidates = candidateSchedules(withDefaults({ trainingWeekdays }), start);
        expect(candidates.some((c) => c.sessionsPerWeek > 0)).toBe(true);
        for (const c of candidates) c.days.forEach((d, i) => expect(d !== null && c.days[i + 1] != null).toBe(false));
      }
    }
  });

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

const NO_DOSE: TrainingDose = { stimulus: 0, fatigue: 0 };
const withDefaults = (overrides: Partial<PlannerConfig>): PlannerConfig => ({ ...DEFAULT_PLANNER_CONFIG, ...overrides });

/** A model that has seen a few weeks of steady training from a known user, so plans are about that user. */
function trainedModel(truth: TrueParams, weeks = 6): FitnessFatigueModel {
  const model = new FitnessFatigueModel();
  const user = new BanisterTrainee(truth, new Rng(7));
  const dose = prescriptionDose(LEARNING_PRESCRIPTION);
  for (let day = 0; day < weeks * 7; day++) {
    const train = [1, 3, 5].includes(day % 7);
    if (train) model.observe(user.measure(), truth.noiseSd ** 2);
    const u = train ? dose : NO_DOSE;
    model.stepDay(u);
    user.step(u);
  }
  return model;
}

describe("plan", () => {
  const truth = sampleTrueParams(new Rng(1), { p0: 200, kA: 0.15, kD: 0.8 });
  const model = trainedModel(truth);
  const input = { model, startWeekday: 0, recentWeeklyDose: 3 * prescriptionDose(LEARNING_PRESCRIPTION).fatigue, learning: false };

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
    expect(result.best.firstWeekDose).toBeLessThanOrEqual(Math.max(12, 3 * prescriptionDose(LEARNING_PRESCRIPTION).fatigue) + 1e-9);
  });

  it("waits out leftover fatigue for a few days instead of resting the whole horizon", () => {
    const result = plan(input, withDefaults({ fatigueThreshold: 0.15 }));
    expect(result.overThreshold).toBe(true);
    expect(result.next).not.toBeNull();
    expect(result.best.candidate.startDelay).toBeGreaterThan(0);
  });

  it("reports the joint risk of going over the limit, which grows with the plan's volume", () => {
    const limit = 0.25 * model.parameters().p0.mean;
    const config = withDefaults({ fatigueThreshold: 0.25 });
    const candidates = candidateSchedules(config, 0);
    const light = candidates.find((c) => c.sessionsPerWeek === 1 && c.sets === 2 && c.cutoff === 0.1 && c.startDelay === 0)!;
    const heavy = candidates.find((c) => c.sessionsPerWeek === 3 && c.sets === 6 && c.cutoff === 0.4 && c.startDelay === 0 && !c.lighterFirstWeek)!;
    expect(breachRisk(model, candidates[0], config, limit)).toBe(0);
    expect(breachRisk(model, heavy, config, limit)).toBeGreaterThan(breachRisk(model, light, config, limit));
    expect(breachRisk(model, heavy, config, limit)).toBeGreaterThan(0.5);
    // Seeded: the same model and plan give the same number.
    expect(breachRisk(model, heavy, config, limit)).toBe(breachRisk(model, heavy, config, limit));
    const result = plan(input, config);
    expect(result.risk).toBeGreaterThanOrEqual(0);
    expect(result.risk).toBeLessThan(0.5);
  });

  it("rests when even resting can't bring fatigue under a tiny threshold", () => {
    const result = plan(input, withDefaults({ fatigueThreshold: 0.001 }));
    expect(result.overThreshold).toBe(true);
    expect(result.next).toBeNull();
  });

  it("still trains when the model's adaptation gain is estimated at or below zero", () => {
    for (const kA of [0, -0.05]) {
      const unsure = new FitnessFatigueModel({ prior: { p0: { mean: 200, sd: 50 }, kA: { mean: kA, sd: 0.15 } } });
      const result = plan({ model: unsure, startWeekday: 1, recentWeeklyDose: 3 * prescriptionDose(LEARNING_PRESCRIPTION).fatigue, learning: false }, withDefaults({ fatigueThreshold: 0.2 }));
      expect(result.next).not.toBeNull();
      expect(result.best.objective).toBeGreaterThan(0);
    }
  });

  it("plans the lightest session, rather than resting, when nothing that trains is within the limits but fatigue is under them", () => {
    // Fatigue gain so uncertain that every training schedule's bound is over a 5% limit.
    const unsure = new FitnessFatigueModel({ prior: { p0: { mean: 200, sd: 50 }, kD: { mean: 0.8, sd: 3 } } });
    const result = plan({ model: unsure, startWeekday: 1, recentWeeklyDose: 0, learning: false }, withDefaults({ fatigueThreshold: 0.05 }));
    expect(result.overThreshold).toBe(false);
    expect(result.feasible).toBe(1);
    expect(result.exploring).toBe(true);
    expect(result.next).toEqual({ dayOffset: 0, prescription: { sets: 2, cutoff: 0.1 } });
    expect(result.best.candidate.sessionsPerWeek).toBe(1);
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

describe("planAndFrontier", () => {
  const truth = sampleTrueParams(new Rng(1), { p0: 200, kA: 0.15, kD: 0.8 });
  const model = trainedModel(truth);
  const input = { model, startWeekday: 0, recentWeeklyDose: 3 * prescriptionDose(LEARNING_PRESCRIPTION).fatigue, learning: false };
  const thresholds = [0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3];

  it("gives what plan and frontier give separately, while learning too", () => {
    for (const learning of [false, true]) {
      const both = planAndFrontier({ ...input, learning }, thresholds);
      expect(both.plan).toEqual(plan({ ...input, learning }));
      expect(both.frontier).toEqual(frontier({ ...input, learning }, thresholds));
    }
  });

  // The audit (A-13) measured plan and frontier at 60-85 ms together, each rolling every candidate
  // forward. Sharing the rollouts brings both under 40 ms on a desktop at the default weekdays.
  // Shared CI runners are several times slower and noisier, so CI only checks for a gross regression.
  const budgetMs = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env.CI ? 250 : 40;
  it(`plans and draws the trade-off curve within ${budgetMs} ms`, () => {
    planAndFrontier(input, thresholds);
    const times = [0, 1, 2].map(() => {
      const start = performance.now();
      planAndFrontier(input, thresholds);
      return performance.now() - start;
    });
    expect(Math.min(...times)).toBeLessThanOrEqual(budgetMs);
  });
});

/** One simulated day of closed-loop training. */
interface LoopDay {
  /** Fatigue dose given that day. */
  dose: number;
  fatigue: number;
  adaptation: number;
  /** Whether the filter's 90% interval for true readiness covered it, on measured days. */
  covered: boolean | null;
  nis: number | null;
}

/**
 * Train a simulated user for `weeks`, choosing each day's session with `choose`. The filter sees
 * only the user's measurements, with the measurement noise the app would assume (`R`).
 */
function closedLoop(user: SimulatedTrainee, R: number, weeks: number, choose: (model: FitnessFatigueModel, day: number, sessions: number, recentDose: number) => Prescription | null): LoopDay[] {
  const model = new FitnessFatigueModel({ prior: { p0: { mean: user.baseline, sd: 0.25 * user.baseline } } });
  let sessions = 0;
  const days: LoopDay[] = [];
  for (let day = 0; day < weeks * 7; day++) {
    const recentDose = days.slice(-7).reduce((s, d) => s + d.dose, 0);
    const p = choose(model, day, sessions, recentDose);
    const dose = p ? prescriptionDose(p) : NO_DOSE;
    let covered: boolean | null = null;
    let nis: number | null = null;
    if (p) {
      const r = model.readiness();
      covered = Math.abs(user.readiness - r.mean) <= 1.645 * r.sd;
      nis = model.observe(user.measure(), R).nis;
      sessions += 1;
    }
    days.push({ dose: dose.fatigue, fatigue: user.fatigueEffect, adaptation: user.adaptationEffect, covered, nis });
    model.stepDay(dose);
    user.step(dose);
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
    // A plan can only start today on a day the user can train.
    if (!config.trainingWeekdays.includes(day % 7)) return null;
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
      const mpc = closedLoop(new BanisterTrainee(truth, new Rng(seed)), truth.noiseSd ** 2, 12, mpcPolicy(threshold));
      if (report) {
        const fixed = closedLoop(new BanisterTrainee(truth, new Rng(seed)), truth.noiseSd ** 2, 12, fixedPlan);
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
    const fixed = closedLoop(new BanisterTrainee(truth, new Rng(3)), truth.noiseSd ** 2, 12, fixedPlan);
    const mpc = closedLoop(new BanisterTrainee(truth, new Rng(3)), truth.noiseSd ** 2, 12, mpcPolicy(threshold));
    expect(share(fixed, limit)).toBeLessThan(0.8);
    // Training days in the learning weeks follow the fixed plan; after that MPC keeps under the limit.
    expect(share(mpc.slice(21), limit)).toBeGreaterThanOrEqual(0.95);
  });

  it("raises volume above the fixed plan, and ends with more adaptation, when the threshold is generous", () => {
    const threshold = 0.35;
    let better = 0;
    for (const seed of seeds) {
      const truth = sampleTrueParams(new Rng(seed));
      const fixed = closedLoop(new BanisterTrainee(truth, new Rng(seed)), truth.noiseSd ** 2, 12, fixedPlan);
      const mpc = closedLoop(new BanisterTrainee(truth, new Rng(seed)), truth.noiseSd ** 2, 12, mpcPolicy(threshold));
      expect(share(mpc, threshold * truth.p0)).toBeGreaterThanOrEqual(0.95);
      if (weeklyDose(mpc.slice(21)) > weeklyDose(fixed.slice(21)) && mpc.at(-1)!.adaptation > fixed.at(-1)!.adaptation) better += 1;
    }
    expect(better).toBeGreaterThanOrEqual(seeds.length - 1);
  });
}, 120000);

// The audit's e5 setup (docs/audit, A-06): 8% readiness noise, Mon-Fri, a 20% limit. When the
// objective was the adaptation effect kA·A, these users' kA estimate dipped to zero or below and
// the planner then rested for 26 and 40 days in a row here (47-50 in the audit's own run), learning
// nothing. A small sample of the users
// that locked out; the objective on A, and the lightest session when nothing else is safe, keep
// them training.
describe("closed loop: no lock-out when the adaptation gain looks non-positive", () => {
  const longestRest = (days: LoopDay[]) => {
    let longest = 0;
    let run = 0;
    for (const d of days.slice(21)) {
      run = d.dose > 0 ? 0 : run + 1;
      longest = Math.max(longest, run);
    }
    return longest;
  };

  it.each([
    ["typical", undefined],
    ["low responder", 0.04],
  ])("never rests 21 days or more after the learning weeks (%s user)", (_name, kA) => {
    const truth = sampleTrueParams(new Rng(300), kA === undefined ? {} : { kA });
    truth.noiseSd = 0.08 * truth.p0;
    const days = closedLoop(new BanisterTrainee(truth, new Rng(700)), truth.noiseSd ** 2, 12, mpcPolicy(0.2));
    expect(longestRest(days)).toBeLessThan(21);
  });
}, 60000);

// The users above follow the filter's own model, the best case. These do not: two fatigue
// timescales, a fatigue response that grows with recent load, an adaptation time constant other
// than 42 days, day-to-day readiness swings and heavy-tailed noise (MismatchedTrainee). The filter
// is given the measurement noise the app assumes, (0.08 × speed)², which is wider than the
// simulated noise and so partly covers for the model being wrong. Measured on 10 users at a 20%
// limit: MPC kept fatigue under the limit on at least 93% of days for every one, against 51% for
// the fixed plan's worst; readiness intervals covered the truth on a median 91% of sessions. With
// the true noise variance instead, coverage falls to a median 60%: the filter is overconfident
// when its model is wrong, and the app's R is what hides that.
describe("closed loop against users the model does not describe", () => {
  const mismatchSeeds = [21, 22, 23, 24, 25, 26];
  const user = (seed: number) => new MismatchedTrainee(sampleMismatchParams(new Rng(seed)), new Rng(seed + 100));
  const appR = (u: SimulatedTrainee) => (0.08 * u.baseline) ** 2;

  it("keeps fatigue under a 20% limit on at least 90% of days, where the fixed plan does not", () => {
    const threshold = 0.2;
    let fixedWorst = 1;
    for (const seed of mismatchSeeds) {
      const u = user(seed);
      const limit = threshold * u.baseline;
      const mpc = closedLoop(u, appR(u), 12, mpcPolicy(threshold));
      const fixed = closedLoop(user(seed), appR(u), 12, fixedPlan);
      expect(share(mpc, limit)).toBeGreaterThanOrEqual(0.9);
      fixedWorst = Math.min(fixedWorst, share(fixed, limit));
    }
    expect(fixedWorst).toBeLessThan(0.8);
  });

  it("keeps readiness intervals roughly calibrated with the app's measurement noise", () => {
    const coverage: number[] = [];
    for (const seed of mismatchSeeds) {
      const u = user(seed);
      const measured = closedLoop(u, appR(u), 12, mpcPolicy(0.2)).filter((d) => d.covered !== null);
      coverage.push(measured.filter((d) => d.covered).length / measured.length);
    }
    coverage.sort((a, b) => a - b);
    expect(coverage[0]).toBeGreaterThanOrEqual(0.75);
    expect(coverage[Math.floor(coverage.length / 2)]).toBeGreaterThanOrEqual(0.85);
  });
}, 300000);

