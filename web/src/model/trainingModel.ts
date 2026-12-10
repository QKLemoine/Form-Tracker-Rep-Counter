/**
 * The bridge from the training log (history.ts) to the fitness-fatigue model and the planner.
 *
 * For one exercise and one side, each training day becomes:
 * - stimulus and fatigue doses: the day's sets through `setDoses` (sets.ts), against the user's
 *   reference load, times DOSE_SCALE so a typical session is about the 10 units the model's
 *   priors assume;
 * - a readiness measurement: the speed of the day's first working set, as the faster of its first
 *   two reps, corrected to the reference load with the user's own load-velocity slope. A set at a
 *   heavier weight is slower without the user being any less ready, and the slope accounts for
 *   that. Lighter warm-up sets before it are not readiness measurements, but they are fresh, so
 *   they help measure the slope.
 *
 * The reading's noise is set per day (readinessNoise), as a fraction of speed: from how much the
 * day's reps scatter about their sets' fitted lines, for as many reps as the reading is read
 * from, times factors for how well those reps were seen (filled-in frames, confidence, camera
 * angle) and the frame rate. The variance R is that fraction times the speed the model predicted
 * for the day, not the speed measured, which would bias the fit toward slow readings. Days logged
 * before history v2 have no quality records and keep the old fixed 8%.
 *
 * Whether the model still fits is watched with the normalised innovation squared (NIS) of each
 * reading: about 1 on average when the model and R are right. A run of readings that average
 * well above what chance allows means the forecasts are off (modelFit).
 *
 * The slope is fitted on fresh sets only (warm-ups and each day's first working set), over the
 * 8 weeks up to each day, and from the spread of weights within a day where the log has it.
 * Pooling every set ever logged would mix in sets slowed by earlier sets the same day, and
 * months in which the user was weaker or stronger, and both bias the slope.
 *
 * The model is then replayed day by day from the first logged day, so it is always rebuilt from
 * the log and never needs storing. Readiness is measured in deg/s, so the priors are scaled to the
 * median of the user's first three measurements; the model's defaults assume about 200 deg/s,
 * which is a fast curl. The baseline p0 is centred so the model predicts the first measurement,
 * net of the effect of any training before the log (the preload), and that measurement is not
 * observed again: it enters the filter once, as the prior.
 */

import { dayKey, referenceLoad } from "../history";
import { baselineVelocity, setDoses, type RepQuality, type SetRecord } from "../sets";
import { load, save } from "../storage";
import { FitnessFatigueModel, type TrainingDose } from "./fitnessFatigue";
import { DOSE_SCALE, LEARNING_PRESCRIPTION, prescriptionDose, spreadWeekdays, type Plan, type Prescription } from "./planner";

/** Readiness noise as a fraction of speed for a day without quality records (logged before history v2). */
const READINESS_NOISE = 0.08;
/**
 * Rep-to-rep speed noise, as a fraction of speed, that a day's own scatter is pooled with, and the
 * degrees of freedom it counts for: a few reps alone could read implausibly quiet. Provisional
 * until a ground-truth study (audit R1).
 */
const REP_NOISE_PRIOR = 0.04;
const REP_NOISE_PRIOR_DOF = 2;
/** The least readiness noise, as a fraction of speed, a day's scatter is read as, however clean its reps, before quality factors. */
const MIN_READINESS_NOISE = 0.03;
/** Confidence (0-1) at and above which a rep's joints count as clearly seen, and the least it is read as. */
const GOOD_CONFIDENCE = 0.9;
const MIN_CONFIDENCE = 0.3;
/** Frame rate reps are timed well at; slower ones are noisier, up to MAX_FPS_FACTOR. */
const REFERENCE_FPS = 30;
const MAX_FPS_FACTOR = 2;
/** Camera angle assumed for a rep that recorded none: the most the view gate lets through (view.ts SIDE_ON_MAX_YAW). */
const UNKNOWN_YAW = 30;
/** Readings the NIS check averages over, the fewest it judges, and the chance of a false alarm it allows. */
const NIS_WINDOW = 8;
const NIS_MIN_READINGS = 4;
/** One-sided 95% standard normal quantile, for the chi-square bound. */
const Z_95 = 1.645;
/** R is multiplied by this when the weight differs from the reference and the slope is not known yet. */
const UNCORRECTED_LOAD_INFLATION = 4;
/** Sessions on one side before the planner's prescriptions are used instead of the learning default. */
export const LEARNING_SESSIONS = 6;
/** A set lighter than this fraction of the day's heaviest is a warm-up. */
const WARM_UP_FRACTION = 0.9;
/** Days of fresh sets the load-velocity slope is fitted on. */
const SLOPE_WINDOW_DAYS = 56;
/** Days of training before the first logged one that a preload stands for. */
const PRELOAD_DAYS = 42;
/** Dose uncertainty, as a fraction of the dose, of training the user only described. */
const PRELOAD_DOSE_FRACTION = 0.5;
/** First readings whose median sets the scale of the model's priors. */
const PRIOR_SCALE_DAYS = 3;

export interface ModelDay {
  day: string;
  dose: TrainingDose;
  /** Readiness at the reference load, deg/s. */
  readiness: number;
  /** Measurement noise of `readiness`, as a fraction of speed: R is its square times the predicted speed squared (readinessVariance). */
  noise: number;
}

/** R, the measurement variance of a day's reading, in (deg/s)²: its noise times the speed the model predicted, or the reading if no prediction is usable. */
export function readinessVariance(day: Pick<ModelDay, "noise" | "readiness">, predicted: number): number {
  const speed = Number.isFinite(predicted) && predicted > 0 ? predicted : day.readiness;
  return (day.noise * speed) ** 2;
}

/** How much a rep's measurement quality widens its noise: filled-in frames, low confidence, an angled view, a slow frame rate. */
function qualityFactor(quality: RepQuality): number {
  const frames = quality.observedFrames + quality.interpolatedFrames;
  const interpolated = frames > 0 ? Math.min(0.75, quality.interpolatedFrames / frames) : 0;
  const confidence = quality.meanConfidence === null ? 1 : Math.max(1, GOOD_CONFIDENCE / Math.max(MIN_CONFIDENCE, quality.meanConfidence));
  const yaw = ((quality.yaw ?? UNKNOWN_YAW) * Math.PI) / 180;
  const view = 1 / Math.cos(Math.min(yaw, Math.PI / 3));
  const fps = quality.fps > 0 ? Math.min(MAX_FPS_FACTOR, Math.max(1, Math.sqrt(REFERENCE_FPS / quality.fps))) : MAX_FPS_FACTOR;
  return (confidence * view * fps) / Math.sqrt(1 - interpolated);
}

/**
 * Sampling factor of the readiness reading: a set's baseline is its fitted line at the first rep,
 * whose standard error is the rep noise times sqrt(1/n + x̄²/Σ(x - x̄)²) for reps 0..n-1.
 */
function baselineFactor(n: number): number {
  if (n < 3) return 1;
  const mean = (n - 1) / 2;
  const sxx = (n * (n * n - 1)) / 12;
  return Math.sqrt(1 / n + (mean * mean) / sxx);
}

/**
 * A day's readiness noise, as a fraction of speed, from the scatter of its reps (each set's
 * velocitySigma over its baseline, pooled over the day's sets and with REP_NOISE_PRIOR), the
 * readiness set's rep count, floored at MIN_READINESS_NOISE, then times its reps' quality and frame-rate factors. A day with no quality records,
 * logged before history v2, keeps READINESS_NOISE.
 */
export function readinessNoise(daySets: readonly SetRecord[], first: SetRecord): number {
  const qualities = first.reps.map((rep) => rep.quality).filter((q): q is RepQuality => q !== undefined);
  if (qualities.length === 0) return READINESS_NOISE;
  let squares = REP_NOISE_PRIOR ** 2 * REP_NOISE_PRIOR_DOF;
  let dof = REP_NOISE_PRIOR_DOF;
  for (const set of daySets) {
    const baseline = baselineVelocity(set.reps);
    if (set.velocitySigma === null || set.reps.length < 3 || !(baseline! > 0)) continue;
    squares += (set.velocitySigma / baseline!) ** 2 * (set.reps.length - 2);
    dof += set.reps.length - 2;
  }
  const quality = qualities.reduce((sum, q) => sum + qualityFactor(q), 0) / qualities.length;
  return Math.max(MIN_READINESS_NOISE, Math.sqrt(squares / dof) * baselineFactor(first.reps.length)) * quality;
}

/** Whether the model fits the readings: the mean NIS of the last few, against what chance allows. */
export interface ModelFit {
  /** Mean NIS of the last NIS_WINDOW readings (about 1 when the model fits), or null before any. */
  meanNis: number | null;
  /** Readings averaged. */
  readings: number;
  /** True once at least NIS_MIN_READINGS readings average above the 95% chi-square bound: the forecasts are off. */
  notFitting: boolean;
}

/** The 95% point of a chi-square with k degrees of freedom, divided by k (Wilson-Hilferty). */
function chiSquareMean95(k: number): number {
  const a = 2 / (9 * k);
  return (1 - a + Z_95 * Math.sqrt(a)) ** 3;
}

/** The running NIS check over a side's readings, oldest first. */
export function modelFit(nis: readonly number[]): ModelFit {
  const recent = nis.filter(Number.isFinite).slice(-NIS_WINDOW);
  if (recent.length === 0) return { meanNis: null, readings: 0, notFitting: false };
  const meanNis = recent.reduce((sum, v) => sum + v, 0) / recent.length;
  return { meanNis, readings: recent.length, notFitting: recent.length >= NIS_MIN_READINGS && meanNis > chiSquareMean95(recent.length) };
}

/** Index of a day's first working set: the first not lighter than a warm-up. Sets are in time order. */
function firstWorkingIndex(daySets: readonly SetRecord[]): number {
  const loads = daySets.map((s) => s.load).filter((l): l is number => l !== null);
  if (loads.length === 0) return 0;
  const top = Math.max(...loads);
  const index = daySets.findIndex((s) => s.load === null || s.load >= WARM_UP_FRACTION * top);
  return Math.max(0, index);
}

/**
 * The user's load-velocity slope (deg/s per kg, negative): least squares of each set's opening
 * speed against its weight. Where some day has sets at two or more weights, only the spread
 * within days is used (each day gets its own intercept), so a stronger week does not pass for a
 * flatter slope. Otherwise the fit pools across days. Null without two distinct weights, or if
 * the fit is not negative, which with only a few noisy sets says more about the noise than about
 * the user.
 */
export function loadVelocitySlope(sets: readonly SetRecord[]): number | null {
  const points = sets.filter((s) => s.load !== null).map((s) => ({ day: dayKey(s.startedAt), x: s.load!, y: baselineVelocity(s.reps)! }));
  if (new Set(points.map((p) => p.x)).size < 2) return null;
  const fit = (groups: (typeof points)[]) => {
    let sxy = 0;
    let sxx = 0;
    for (const group of groups) {
      const mx = group.reduce((s, p) => s + p.x, 0) / group.length;
      const my = group.reduce((s, p) => s + p.y, 0) / group.length;
      for (const p of group) {
        sxy += (p.x - mx) * (p.y - my);
        sxx += (p.x - mx) ** 2;
      }
    }
    return sxx > 0 ? sxy / sxx : null;
  };
  const byDay = new Map<string, typeof points>();
  for (const p of points) byDay.set(p.day, [...(byDay.get(p.day) ?? []), p]);
  const slope = fit([...byDay.values()]) ?? fit([points]);
  return slope !== null && slope < 0 ? slope : null;
}

const parseDay = (day: string) => {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d);
};
/** Days since 1970 of a local calendar day, so two days' difference is the days between them. */
const dayNumber = (day: string) => {
  const [y, m, d] = day.split("-").map(Number);
  return Date.UTC(y, m - 1, d) / 864e5;
};

/** One side's log as training days, oldest first. */
export function modelDays(sets: readonly SetRecord[], side: SetRecord["side"]): ModelDay[] {
  const own = sets.filter((s) => s.side === side).sort((a, b) => a.startedAt - b.startedAt);
  const reference = referenceLoad(own);
  const byDay = new Map<string, SetRecord[]>();
  for (const set of own) byDay.set(dayKey(set.startedAt), [...(byDay.get(dayKey(set.startedAt)) ?? []), set]);
  const days = [...byDay].map(([day, daySets]) => {
    const working = firstWorkingIndex(daySets);
    return { day, dayNumber: dayNumber(day), daySets, first: daySets[working], fresh: daySets.slice(0, working + 1) };
  });
  // Days are oldest first, so each day's slope window starts at or after the previous day's.
  let windowStart = 0;
  return days.map(({ day, dayNumber: today, daySets, first }, i) => {
    while (today - days[windowStart].dayNumber >= SLOPE_WINDOW_DAYS) windowStart += 1;
    const window = days.slice(windowStart, i + 1).flatMap((d) => d.fresh);
    const slope = loadVelocitySlope(window);
    const speed = baselineVelocity(first.reps)!;
    const offRef = first.load !== null && reference !== null && first.load !== reference;
    const readiness = offRef && slope !== null ? speed + slope * (reference! - first.load!) : speed;
    const noise = readinessNoise(daySets, first) * (offRef && slope === null ? Math.sqrt(UNCORRECTED_LOAD_INFLATION) : 1);
    const doses = daySets.map((set) => setDoses(set, reference));
    const dose = {
      stimulus: doses.reduce((sum, d) => sum + d.stimulus, 0) * DOSE_SCALE,
      fatigue: doses.reduce((sum, d) => sum + d.fatigue, 0) * DOSE_SCALE,
    };
    return { day, dose, readiness, noise };
  });
}

export interface SideModel {
  model: FitnessFatigueModel;
  /** The calendar day the model has reached: today, or tomorrow if today's training is already in. */
  startDate: Date;
  sessions: number;
  /** Model fatigue dose of the 7 days before startDate. */
  recentWeeklyDose: number;
  learning: boolean;
  /** Whether the model fits the side's readings. */
  fit: ModelFit;
}

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const addDays = (date: Date, days: number) => new Date(date.getFullYear(), date.getMonth(), date.getDate() + days);

/**
 * Training before the first logged day, as the user described it: `sessionsPerWeek` sessions of
 * the learning prescription for the 6 weeks before, spread over the week. Its doses are only
 * roughly known, so they carry five times the usual dose uncertainty. Without it the model would
 * start from no adaptation and no fatigue, which is wrong for anyone already training: their
 * first readings would be explained by a low baseline instead (Ludwig et al. 2019,
 * doi:10.2478/ijcss-2019-0007, call this a preload).
 */
function preload(model: FitnessFatigueModel, sessionsPerWeek: number): void {
  if (sessionsPerWeek <= 0) return;
  const weekdays = new Set(spreadWeekdays([0, 1, 2, 3, 4, 5, 6], Math.min(7, sessionsPerWeek)));
  const dose = prescriptionDose(LEARNING_PRESCRIPTION);
  for (let day = 0; day < PRELOAD_DAYS; day++) model.stepDay(weekdays.has(day % 7) ? dose : 0, PRELOAD_DOSE_FRACTION);
}

/**
 * Replay one side's log into a model at the start of the first day still to plan.
 * `priorSessionsPerWeek` is how often the user trained this exercise before the log starts.
 */
export function buildSideModel(sets: readonly SetRecord[], side: SetRecord["side"], now: Date, priorSessionsPerWeek = 0): SideModel {
  const days = modelDays(sets, side);
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  if (days.length === 0) return { model: new FitnessFatigueModel(), startDate: today, sessions: 0, recentWeeklyDose: 0, learning: true, fit: modelFit([]) };

  // The priors' scale is the median of the first few readings, so one noisy first day can't
  // mis-scale every gain prior and the fatigue limit.
  const typical = median(days.slice(0, PRIOR_SCALE_DAYS).map((d) => d.readiness));
  const scale = typical / 200;
  const model = new FitnessFatigueModel({
    prior: {
      p0: { mean: days[0].readiness, sd: 0.25 * typical },
      kA: { mean: 0.15 * scale, sd: 0.15 * scale },
      kD: { mean: 0.8 * scale, sd: 0.6 * scale },
    },
    processNoise: { p0: 0.3 * scale, kA: 0.001 * scale, kD: 0.005 * scale },
  });
  preload(model, priorSessionsPerWeek);
  // Centre p0 so the model predicts the first reading: y0 minus the effect kA·A − kD·D of the
  // preloaded training. Nothing has been observed, so p0 is uncorrelated with the rest and moving
  // its mean is exact. The first reading is then not observed again below.
  const snapshot = model.snapshot();
  snapshot.x[2] += days[0].readiness - model.readiness().mean;
  model.restore(snapshot);
  const byDay = new Map(days.map((d) => [d.day, d]));
  const trainedToday = byDay.has(dayKey(today.getTime()));
  const startDate = trainedToday ? addDays(today, 1) : today;
  const fatigueDoses: number[] = [];
  const nis: number[] = [];
  for (let date = parseDay(days[0].day); date < startDate; date = addDays(date, 1)) {
    const record = byDay.get(dayKey(date.getTime()));
    if (record && record !== days[0]) nis.push(model.observe(record.readiness, readinessVariance(record, model.readiness().mean)).nis);
    model.stepDay(record?.dose ?? 0);
    fatigueDoses.push(record?.dose.fatigue ?? 0);
  }
  return {
    model,
    startDate,
    sessions: days.length,
    recentWeeklyDose: fatigueDoses.slice(-7).reduce((sum, d) => sum + d, 0),
    learning: days.length < LEARNING_SESSIONS,
    fit: modelFit(nis),
  };
}

/**
 * Whether the planner plans this exercise. An experimental one is not: its velocity is not yet
 * measured on the right phase or view (squat, audit A-09), so a model of it would learn from
 * wrong readings.
 */
export const plansExercise = (exercise: { experimental?: boolean }): boolean => !exercise.experimental;

export interface PlanSettings {
  /** Highest fatigue effect allowed, as a fraction of baseline readiness. */
  threshold: number;
  /** Days of the week the user can train, 0 = Sunday. */
  weekdays: number[];
  /** Per exercise name: sessions a week the user trained it before they started logging. */
  priorSessionsPerWeek: Record<string, number>;
}

export const DEFAULT_PLAN_SETTINGS: PlanSettings = { threshold: 0.15, weekdays: [1, 3, 5], priorSessionsPerWeek: {} };
const settingsKey = "form-trainer:plan:v1";

function parseSettings(json: string | null): PlanSettings | null {
  if (!json) return null;
  try {
    const { threshold, weekdays, priorSessionsPerWeek } = JSON.parse(json) as Record<string, unknown>;
    if (typeof threshold !== "number" || !(threshold > 0 && threshold < 1)) return null;
    if (!Array.isArray(weekdays) || !weekdays.every((d) => Number.isInteger(d) && d >= 0 && d <= 6)) return null;
    // Settings saved before this field existed have none; a malformed entry is dropped, not fatal.
    const prior: Record<string, number> = {};
    if (priorSessionsPerWeek && typeof priorSessionsPerWeek === "object") {
      for (const [name, n] of Object.entries(priorSessionsPerWeek)) if (Number.isInteger(n) && (n as number) >= 0 && (n as number) <= 7) prior[name] = n as number;
    }
    return { threshold, weekdays: [...new Set(weekdays as number[])].sort(), priorSessionsPerWeek: prior };
  } catch {
    return null;
  }
}

export const loadPlanSettings = (): PlanSettings => load(settingsKey, parseSettings) ?? DEFAULT_PLAN_SETTINGS;
export const savePlanSettings = (settings: PlanSettings): boolean => save(settingsKey, settings);

/** Today's planned session for one side, as the plan stood before its first set. */
export interface TodaySession extends Prescription {
  /** The day it is for (dayKey). */
  day: string;
}

/**
 * Today's session, which every set of it is cued against. Before the day's first set it is
 * whatever the plan has for today, or null if the plan is not to train today. Once a set is in,
 * the model has moved on to tomorrow and so has the plan, but today's session stays what it was
 * (`stored`): re-planning only changes the days to come. A stored session from another day is
 * ignored.
 */
export function todaysSession(stored: TodaySession | null, model: SideModel, sidePlan: Plan | null, setsToday: number, now: Date): TodaySession | null {
  const today = dayKey(now.getTime());
  if (setsToday > 0) return stored?.day === today ? stored : null;
  const next = sidePlan?.next;
  if (!next || dayKey(addDays(model.startDate, next.dayOffset).getTime()) !== today) return null;
  return { day: today, sets: next.prescription.sets, cutoff: next.prescription.cutoff };
}

/** The cutoff the next set stops at: today's session's until all its sets are done, otherwise `fallback`. */
export const sessionCutoff = (session: TodaySession | null, setsToday: number, fallback: number): number =>
  session && setsToday < session.sets ? session.cutoff : fallback;

const todayKey = (exerciseName: string, side: SetRecord["side"]) => `form-trainer:today:v1:${exerciseName}:${side}`;

function parseTodaySession(json: string | null): TodaySession | null {
  if (!json) return null;
  try {
    const { day, sets, cutoff } = JSON.parse(json) as Record<string, unknown>;
    if (typeof day !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(day)) return null;
    if (!Number.isInteger(sets) || (sets as number) <= 0 || typeof cutoff !== "number" || !(cutoff > 0 && cutoff < 1)) return null;
    return { day, sets: sets as number, cutoff };
  } catch {
    return null;
  }
}

export const loadTodaySession = (exerciseName: string, side: SetRecord["side"]): TodaySession | null => load(todayKey(exerciseName, side), parseTodaySession);
export const saveTodaySession = (exerciseName: string, side: SetRecord["side"], session: TodaySession | null): boolean => save(todayKey(exerciseName, side), session);
