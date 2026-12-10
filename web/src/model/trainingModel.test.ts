import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_SET_CONFIG, SetTracker, velocitySigma, type RepQuality, type SetRecord } from "../sets";
import { EXERCISES } from "../exercises";
import type { RepVelocity } from "../velocity";
import { FitnessFatigueModel } from "./fitnessFatigue";
import { DEFAULT_PLANNER_CONFIG, plan, type Plan } from "./planner";
import {
  DEFAULT_PLAN_SETTINGS,
  LEARNING_SESSIONS,
  buildSideModel,
  loadPlanSettings,
  loadTodaySession,
  loadVelocitySlope,
  modelDays,
  modelFit,
  readinessNoise,
  readinessVariance,
  plansExercise,
  savePlanSettings,
  saveTodaySession,
  sessionCutoff,
  todaysSession,
  type TodaySession,
} from "./trainingModel";

/** A set on a given local date and hour, with reps slowing from `speed` by `drop` deg/s per rep. */
function set(date: Date, speed: number, load: number | null, reps = 8, drop = 3, side: "left" | "right" = "right"): SetRecord {
  const t = date.getTime();
  return {
    side,
    startedAt: t,
    endedAt: t + reps * 3000,
    load,
    reps: Array.from({ length: reps }, (_, i) => ({ t: t + i * 3000, velocity: speed - drop * i, concentricMs: 800, romDegrees: 60 })),
    velocityLoss: (drop * (reps - 1)) / speed,
    failed: false,
    velocitySigma: 0,
  };
}
const day = (n: number, hour = 18) => new Date(2026, 10, 2 + n, hour);

describe("loadVelocitySlope", () => {
  it("fits slower speed at heavier weights", () => {
    const slope = loadVelocitySlope([set(day(0), 120, 10), set(day(1), 100, 14), set(day(2), 80, 18)]);
    expect(slope).toBeCloseTo(-5);
  });

  it("uses the spread of weights within days, so getting stronger does not flatten it", () => {
    // Both days: warm-up 4 kg lighter and 20 deg/s faster. The later day is fitter at every weight.
    const sets = [set(day(0, 18), 130, 8), set(day(0, 19), 110, 12), set(day(20, 18), 140, 12), set(day(20, 19), 120, 16)];
    expect(loadVelocitySlope(sets)).toBeCloseTo(-5);
    // Pooled across days, the same points would give a slope of -1.25.
  });

  it("needs two different weights and a falling fit", () => {
    expect(loadVelocitySlope([set(day(0), 120, 10), set(day(1), 110, 10)])).toBeNull();
    expect(loadVelocitySlope([set(day(0), 100, 10), set(day(1), 120, 14)])).toBeNull();
    expect(loadVelocitySlope([set(day(0), 100, null)])).toBeNull();
  });
});

describe("modelDays", () => {
  it("makes one day per training day for the side, measured by its first set", () => {
    const sets = [set(day(0), 110, 12), set(day(0, 19), 90, 12), set(day(2), 105, 12), set(day(2), 300, 12, 8, 3, "left")];
    const days = modelDays(sets, "right");
    expect(days.map((d) => d.day)).toEqual(["2026-11-02", "2026-11-04"]);
    expect(days[0].readiness).toBe(110);
    // Two sets count for more than one.
    expect(days[0].dose.fatigue).toBeGreaterThan(days[1].dose.fatigue * 1.5);
    expect(days[0].dose.stimulus).toBeGreaterThan(days[1].dose.stimulus * 1.5);
  });

  it("corrects a heavier day's speed to the reference weight", () => {
    // The median weight is 12; a 16 kg day reads 20 deg/s slower at a slope of -5 per kg.
    const sets = [set(day(0), 110, 12), set(day(1), 110, 12), set(day(2), 90, 16), set(day(3), 120, 10)];
    const days = modelDays(sets, "right");
    expect(days[2].readiness).toBeCloseTo(90 + 5 * 4, 0);
  });

  it("measures readiness on the first working set, not a warm-up", () => {
    const days = modelDays([set(day(0, 18), 160, 6, 3), set(day(0, 19), 110, 12), set(day(1), 108, 12)], "right");
    expect(days[0].readiness).toBe(110);
    // The warm-up still adds to the day's doses.
    expect(days[0].dose.fatigue).toBeGreaterThan(days[1].dose.fatigue);
  });

  it("trusts an uncorrected off-weight day less", () => {
    const days = modelDays([set(day(0), 110, 12), set(day(1), 110, 12), set(day(2), 110, 14)], "right");
    // Two weights but no falling slope: the 14 kg day can't be corrected.
    expect(days[2].noise ** 2).toBeGreaterThan(days[0].noise ** 2 * 3);
  });
});

describe("modelDays slope window", () => {
  it("forgets weights older than 8 weeks when correcting a day", () => {
    const sets = [set(day(0), 110, 12), set(day(1), 90, 16), set(day(2), 110, 12), set(day(80), 90, 16)];
    const days = modelDays(sets, "right");
    // Day 1 is corrected with the slope from days 0-1; day 80 has no other weight within 8 weeks.
    expect(days[1].readiness).toBeCloseTo(90 + 5 * 2);
    expect(days[3].readiness).toBe(90);
    expect(days[3].noise ** 2).toBeCloseTo(days[1].noise ** 2 * 4);
  });
});

const CLEAN: RepQuality = { observedFrames: 30, interpolatedFrames: 0, meanConfidence: 0.95, fps: 30, droppedFrames: 0, yaw: 5, delegate: "GPU", modelSource: "mediapipe-pose-full@4eaa5eb7a983" };

/** A history v2 set: reps at the given speeds, each with a quality record. */
function measured(date: Date, velocities: number[], quality: Partial<RepQuality> = {}, load: number | null = 12): SetRecord {
  const t = date.getTime();
  const reps = velocities.map((velocity, i) => ({ t: t + i * 3000, velocity, concentricMs: 800, romDegrees: 60, quality: { ...CLEAN, ...quality } }));
  return { side: "right", startedAt: t, endedAt: t + 3000 * (reps.length - 1), load, reps, velocityLoss: 0.1, failed: false, velocitySigma: velocitySigma(reps) };
}

describe("readiness noise", () => {
  const steady = [100, 99, 97, 96, 95, 93];
  const scattered = [100, 84, 99, 82, 97, 80];

  it("gives a noisier day a larger R", () => {
    const days = modelDays([measured(day(0), steady), measured(day(1), scattered)], "right");
    expect(days[1].noise).toBeGreaterThan(days[0].noise * 1.5);
    expect(readinessVariance(days[1], 100)).toBeGreaterThan(readinessVariance(days[0], 100) * 2);
  });

  it("widens with filled-in frames, low confidence, an angled view and a slow frame rate", () => {
    const clean = readinessNoise([measured(day(0), steady)], measured(day(0), steady));
    for (const worse of [{ interpolatedFrames: 10 }, { meanConfidence: 0.5 }, { yaw: 28 }, { fps: 15 }, { yaw: null }]) {
      const set = measured(day(0), steady, worse);
      expect(readinessNoise([set], set)).toBeGreaterThan(clean * 1.1);
    }
  });

  it("is smaller than the old fixed 8% for a clean side-on day, but never below its floor", () => {
    const days = modelDays([measured(day(0), steady)], "right");
    expect(days[0].noise).toBeLessThan(0.08);
    const flat = measured(day(0), [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]);
    expect(readinessNoise([flat, flat, flat, flat], flat)).toBeGreaterThanOrEqual(0.03);
  });

  it("keeps the old fixed 8% for days logged before history v2", () => {
    const days = modelDays([set(day(0), 110, 12), set(day(1), 110, 12)], "right");
    expect(days.map((d) => d.noise)).toEqual([0.08, 0.08]);
  });

  it("scales R with the predicted speed, not the measured one", () => {
    const [d] = modelDays([measured(day(0), steady)], "right");
    expect(readinessVariance(d, 200)).toBeCloseTo((d.noise * 200) ** 2);
    expect(readinessVariance(d, 200)).toBeCloseTo(readinessVariance(d, 100) * 4);
    // Without a usable prediction, the reading stands in for it.
    expect(readinessVariance(d, NaN)).toBeCloseTo((d.noise * d.readiness) ** 2);
  });
});

describe("modelFit", () => {
  it("flags a run of readings well outside what the model expects, and nothing else", () => {
    expect(modelFit([])).toEqual({ meanNis: null, readings: 0, notFitting: false });
    expect(modelFit([0.5, 1.4, 0.2, 2.1, 0.9, 1.1]).notFitting).toBe(false);
    // One surprise among ordinary readings is chance.
    expect(modelFit([0.5, 1.4, 0.2, 6, 0.9, 1.1, 0.3, 0.8]).notFitting).toBe(false);
    expect(modelFit([4, 5, 3, 6]).notFitting).toBe(true);
    // Too few readings to judge.
    expect(modelFit([9, 9, 9]).notFitting).toBe(false);
    // Only the last eight count.
    expect(modelFit([9, 9, 9, 9, 1, 1, 1, 1, 1, 1, 1, 1]).meanNis).toBe(1);
  });

  it("says the model fits a steady user, and not one whose readings fall away from it", () => {
    const sessions = [0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25];
    const wobble = [0, 1.5, -1, 2, -1.5, 0.5, -0.5, 1, -2, 1.5, 0, -1];
    const steadyUser = sessions.map((n, i) => measured(day(n), [100, 98, 96, 95, 93].map((v) => v + wobble[i])));
    expect(buildSideModel(steadyUser, "right", day(27, 9)).fit.notFitting).toBe(false);
    // From the seventh session on, every reading is 30% slower than before: something the model can't explain.
    const fallen = sessions.map((n, i) => measured(day(n), [100, 98, 96, 95, 93].map((v) => (v + wobble[i]) * (i >= 6 ? 0.7 : 1))));
    const fit = buildSideModel(fallen, "right", day(27, 9)).fit;
    expect(fit.readings).toBe(8);
    expect(fit.notFitting).toBe(true);
  });
});

describe("buildSideModel", () => {
  it("starts from priors, learning, with no log", () => {
    const result = buildSideModel([], "right", day(0));
    expect(result.learning).toBe(true);
    expect(result.sessions).toBe(0);
    expect(result.model.day).toBe(0);
  });

  it("replays every calendar day up to today and scales its priors to the user's speed", () => {
    const sets = [0, 2, 4, 7, 9, 11, 14].map((n) => set(day(n), 100, 10));
    const result = buildSideModel(sets, "right", day(16, 9));
    expect(result.model.day).toBe(16);
    expect(result.startDate.getDate()).toBe(day(16).getDate());
    expect(result.sessions).toBe(7);
    expect(result.learning).toBe(7 < LEARNING_SESSIONS);
    expect(result.recentWeeklyDose).toBeGreaterThan(0);
    const p0 = result.model.parameters().p0;
    expect(p0.lower).toBeLessThan(100);
    expect(p0.upper).toBeGreaterThan(90);
  });

  it("starts a user who already trained with adaptation and fatigue, and more doubt about them", () => {
    const sets = [0, 2, 4].map((n) => set(day(n), 100, 10));
    const fresh = buildSideModel(sets, "right", day(5, 9));
    const trained = buildSideModel(sets, "right", day(5, 9), 3);
    expect(trained.model.parameters().A.mean).toBeGreaterThan(fresh.model.parameters().A.mean + 50);
    expect(trained.model.parameters().D.mean).toBeGreaterThan(fresh.model.parameters().D.mean);
    expect(trained.model.parameters().A.sd).toBeGreaterThan(fresh.model.parameters().A.sd);
    expect(buildSideModel(sets, "right", day(5, 9), 0).model.snapshot()).toEqual(fresh.model.snapshot());
  });

  it("counts the first reading once, as the centre of the baseline prior, net of earlier training", () => {
    const sets = [0, 2, 4].map((n) => set(day(n), 100, 10));
    for (const priorSessionsPerWeek of [0, 3]) {
      // The model's predicted readiness at the start of each day it steps through, preload included.
      const predicted: number[] = [];
      const stepDay = FitnessFatigueModel.prototype.stepDay;
      vi.spyOn(FitnessFatigueModel.prototype, "stepDay").mockImplementation(function (this: FitnessFatigueModel, ...args) {
        predicted.push(this.readiness().mean);
        return stepDay.apply(this, args);
      });
      const observe = vi.spyOn(FitnessFatigueModel.prototype, "observe");
      const result = buildSideModel(sets, "right", day(5, 9), priorSessionsPerWeek);
      // Five days replayed; the first is predicted at its own reading, adaptation and fatigue from before the log included.
      expect(predicted.at(-5)).toBeCloseTo(100, 9);
      // Only days 2 and 4 are observed.
      expect(observe.mock.calls.map(([readiness]) => readiness)).toHaveLength(2);
      expect(result.fit.readings).toBe(2);
      vi.restoreAllMocks();
    }
    // With the first reading not observed, the baseline keeps its prior doubt until the second.
    const one = buildSideModel([set(day(0), 100, 10)], "right", day(0, 21));
    expect(one.model.parameters().p0.mean).toBeCloseTo(100, 9);
    expect(one.model.parameters().p0.sd).toBeGreaterThan(24);
  });

  it("scales the priors from the median of the first three days, so a noisy first day doesn't skew them", () => {
    const clean = buildSideModel([0, 2, 4, 7].map((n) => set(day(n), 100, 10)), "right", day(8, 9));
    // The first day reads 40% fast.
    const noisy = buildSideModel([0, 2, 4, 7].map((n) => set(day(n), n === 0 ? 140 : 100, 10)), "right", day(8, 9));
    const { prior, processNoise } = clean.model.config;
    expect(noisy.model.config.prior.kA).toEqual(prior.kA);
    expect(noisy.model.config.prior.kD).toEqual(prior.kD);
    expect(noisy.model.config.prior.p0.sd).toBe(prior.p0.sd);
    expect(noisy.model.config.processNoise).toEqual(processNoise);
    // Its reading enters once, with the baseline's wide prior doubt, so the later readings outweigh it.
    expect(noisy.model.parameters().p0.mean).toBeLessThan(110);
  });

  it("plans from tomorrow once today's training is in", () => {
    const result = buildSideModel([set(day(0), 100, 10), set(day(3), 100, 10)], "right", day(3, 21));
    expect(result.model.day).toBe(4);
    expect(result.startDate.getDate()).toBe(day(4).getDate());
  });
});

describe("plan settings", () => {
  beforeEach(() => {
    const items = new Map<string, string>();
    vi.stubGlobal("localStorage", { getItem: (k: string) => items.get(k) ?? null, setItem: (k: string, v: string) => void items.set(k, v) });
  });
  afterEach(() => vi.unstubAllGlobals());

  it("round-trips and falls back to defaults", () => {
    expect(loadPlanSettings()).toEqual(DEFAULT_PLAN_SETTINGS);
    const saved = { threshold: 0.2, weekdays: [2, 4, 6], priorSessionsPerWeek: { bicep_curl: 3 } };
    savePlanSettings(saved);
    expect(loadPlanSettings()).toEqual(saved);
    // Settings saved before the preload existed still load.
    localStorage.setItem("form-trainer:plan:v1", JSON.stringify({ threshold: 0.2, weekdays: [2], priorSessionsPerWeek: { squat: 9 } }));
    expect(loadPlanSettings()).toEqual({ threshold: 0.2, weekdays: [2], priorSessionsPerWeek: {} });
    localStorage.setItem("form-trainer:plan:v1", JSON.stringify({ threshold: 3, weekdays: [1] }));
    expect(loadPlanSettings()).toEqual(DEFAULT_PLAN_SETTINGS);
  });
});

const repAt = (velocity: number): RepVelocity => ({
  concentricMs: 800,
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

describe("today's session", () => {
  // Eight past sessions, so the model is past learning, then today (day 18, a Friday).
  const past = [0, 2, 4, 7, 9, 11, 14, 16].map((n) => set(day(n), 100, 10));
  const sixAtTen = { next: { dayOffset: 0, prescription: { sets: 6, cutoff: 0.1 } } } as Plan;

  it("cues every set of a 6 × 10% plan at 10%, though the plan moves on to tomorrow after set 1", () => {
    let stored: TodaySession | null = null;
    const log = [...past];
    const tracker = new SetTracker("right");
    tracker.calibrated = true;
    for (let k = 0; k < 7; k++) {
      const now = day(18, 9 + k);
      const model = buildSideModel(log, "right", now);
      // Before the first set, the plan for today is 6 × 10%; after it, the real re-plan starts from tomorrow.
      const sidePlan = k === 0 ? sixAtTen : plan({ model: model.model, startWeekday: model.startDate.getDay(), recentWeeklyDose: model.recentWeeklyDose, learning: model.learning }, DEFAULT_PLANNER_CONFIG);
      if (k > 0) expect(model.startDate.getDate()).toBe(day(19).getDate());
      const today = todaysSession(stored, model, sidePlan, k, now);
      if (k === 0) stored = today;
      expect(today).toEqual({ day: "2026-11-20", sets: 6, cutoff: 0.1 });
      tracker.cutoff = sessionCutoff(today, k, DEFAULT_SET_CONFIG.defaultCutoff);
      // Past the planned six, sets are off-plan and stop at the default.
      expect(tracker.cutoff).toBe(k < 6 ? 0.1 : DEFAULT_SET_CONFIG.defaultCutoff);
      // Reps slow 2% each: the stop cue comes at 10% loss, not 25%.
      const t = now.getTime();
      const stops = Array.from({ length: 16 }, (_, i) => tracker.addRep(repAt(100 - 2 * i), t + i * 3000, 10).stop);
      expect(stops.indexOf(true)).toBe(k < 6 ? 6 : 14);
      log.push(tracker.end()!);
    }
  });

  it("follows the plan until the first set, and forgets another day's session", () => {
    const model = buildSideModel(past, "right", day(18, 9));
    const yesterday: TodaySession = { day: "2026-11-19", sets: 6, cutoff: 0.1 };
    expect(todaysSession(yesterday, model, null, 0, day(18, 9))).toBeNull();
    expect(todaysSession(yesterday, model, sixAtTen, 2, day(18, 9))).toBeNull();
    const later = { next: { dayOffset: 2, prescription: { sets: 6, cutoff: 0.1 } } } as Plan;
    expect(todaysSession(null, model, later, 0, day(18, 9))).toBeNull();
    expect(sessionCutoff(null, 0, 0.25)).toBe(0.25);
  });

  describe("storage", () => {
    beforeEach(() => {
      const items = new Map<string, string>();
      vi.stubGlobal("localStorage", { getItem: (k: string) => items.get(k) ?? null, setItem: (k: string, v: string) => void items.set(k, v) });
    });
    afterEach(() => vi.unstubAllGlobals());

    it("round-trips per exercise and side, and rejects malformed entries", () => {
      const session: TodaySession = { day: "2026-11-20", sets: 6, cutoff: 0.1 };
      saveTodaySession("bicep_curl", "right", session);
      expect(loadTodaySession("bicep_curl", "right")).toEqual(session);
      expect(loadTodaySession("bicep_curl", "left")).toBeNull();
      saveTodaySession("bicep_curl", "right", null);
      expect(loadTodaySession("bicep_curl", "right")).toBeNull();
      localStorage.setItem("form-trainer:today:v1:bicep_curl:left", JSON.stringify({ ...session, cutoff: 25 }));
      expect(loadTodaySession("bicep_curl", "left")).toBeNull();
    });
  });
});

describe("plansExercise", () => {
  it("keeps experimental exercises (squat) out of planning", () => {
    expect(plansExercise(EXERCISES.squat)).toBe(false);
    expect(plansExercise(EXERCISES.bicep_curl)).toBe(true);
    for (const exercise of Object.values(EXERCISES)) expect(plansExercise(exercise)).toBe(!exercise.experimental);
  });
});
