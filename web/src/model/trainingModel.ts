/**
 * The bridge from the training log (history.ts) to the fitness-fatigue model and the planner.
 *
 * For one exercise and one side, each training day becomes:
 * - a dose: the day's sets through `setDose` (sets.ts), against the user's reference load, times
 *   DOSE_SCALE so a typical session is about the 10 units the model's priors assume;
 * - a readiness measurement: the speed of the day's first set, as the faster of its first two
 *   reps, corrected to the reference load with the user's own load-velocity slope. A set at a
 *   heavier weight is slower without the user being any less ready, and the slope accounts for that.
 *
 * The model is then replayed day by day from the first logged day, so it is always rebuilt from
 * the log and never needs storing. Readiness is measured in deg/s, so the priors are scaled to the
 * user's first measurement. The model's defaults assume about 200 deg/s, which is a fast curl.
 */

import { dayKey, referenceLoad } from "../history";
import { baselineVelocity, setDose, type SetRecord } from "../sets";
import { load, save } from "../storage";
import { FitnessFatigueModel } from "./fitnessFatigue";
import { DOSE_SCALE } from "./planner";

/** Rep-to-rep speed noise as a fraction of speed, for a side-on camera; R is this squared times speed squared. */
const READINESS_NOISE = 0.08;
/** R is multiplied by this when the weight differs from the reference and the slope is not known yet. */
const UNCORRECTED_LOAD_INFLATION = 4;
/** Sessions on one side before the planner's prescriptions are used instead of the learning default. */
export const LEARNING_SESSIONS = 6;

export interface ModelDay {
  day: string;
  dose: number;
  /** Readiness at the reference load, deg/s. */
  readiness: number;
  /** Measurement variance of `readiness`. */
  R: number;
}

/**
 * The user's load-velocity slope (deg/s per kg, negative): least squares of each set's opening
 * speed against its weight. Null without at least two distinct weights, or if the fit is not
 * negative, which with only a few noisy sets says more about the noise than about the user.
 */
export function loadVelocitySlope(sets: readonly SetRecord[]): number | null {
  const points = sets.filter((s) => s.load !== null).map((s) => ({ x: s.load!, y: baselineVelocity(s.reps)! }));
  if (new Set(points.map((p) => p.x)).size < 2) return null;
  const mx = points.reduce((s, p) => s + p.x, 0) / points.length;
  const my = points.reduce((s, p) => s + p.y, 0) / points.length;
  const sxy = points.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0);
  const sxx = points.reduce((s, p) => s + (p.x - mx) ** 2, 0);
  const slope = sxy / sxx;
  return slope < 0 ? slope : null;
}

/** One side's log as training days, oldest first. */
export function modelDays(sets: readonly SetRecord[], side: SetRecord["side"]): ModelDay[] {
  const own = sets.filter((s) => s.side === side).sort((a, b) => a.startedAt - b.startedAt);
  const reference = referenceLoad(own);
  const slope = loadVelocitySlope(own);
  const byDay = new Map<string, SetRecord[]>();
  for (const set of own) byDay.set(dayKey(set.startedAt), [...(byDay.get(dayKey(set.startedAt)) ?? []), set]);
  return [...byDay].map(([day, daySets]) => {
    const first = daySets[0];
    const speed = baselineVelocity(first.reps)!;
    const offRef = first.load !== null && reference !== null && first.load !== reference;
    const readiness = offRef && slope !== null ? speed + slope * (reference! - first.load!) : speed;
    const R = (READINESS_NOISE * speed) ** 2 * (offRef && slope === null ? UNCORRECTED_LOAD_INFLATION : 1);
    const dose = daySets.reduce((sum, set) => sum + setDose(set, reference), 0) * DOSE_SCALE;
    return { day, dose, readiness, R };
  });
}

export interface SideModel {
  model: FitnessFatigueModel;
  /** The calendar day the model has reached: today, or tomorrow if today's training is already in. */
  startDate: Date;
  sessions: number;
  /** Model dose of the 7 days before startDate. */
  recentWeeklyDose: number;
  learning: boolean;
}

const addDays = (date: Date, days: number) => new Date(date.getFullYear(), date.getMonth(), date.getDate() + days);
const parseDay = (day: string) => {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d);
};

/** Replay one side's log into a model at the start of the first day still to plan. */
export function buildSideModel(sets: readonly SetRecord[], side: SetRecord["side"], now: Date): SideModel {
  const days = modelDays(sets, side);
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  if (days.length === 0) return { model: new FitnessFatigueModel(), startDate: today, sessions: 0, recentWeeklyDose: 0, learning: true };

  const scale = days[0].readiness / 200;
  const model = new FitnessFatigueModel({
    prior: {
      p0: { mean: days[0].readiness, sd: 0.25 * days[0].readiness },
      kA: { mean: 0.15 * scale, sd: 0.15 * scale },
      kD: { mean: 0.8 * scale, sd: 0.6 * scale },
    },
    processNoise: { p0: 0.3 * scale, kA: 0.001 * scale, kD: 0.005 * scale },
  });
  const byDay = new Map(days.map((d) => [d.day, d]));
  const trainedToday = byDay.has(dayKey(today.getTime()));
  const startDate = trainedToday ? addDays(today, 1) : today;
  const doses: number[] = [];
  for (let date = parseDay(days[0].day); date < startDate; date = addDays(date, 1)) {
    const record = byDay.get(dayKey(date.getTime()));
    if (record) model.observe(record.readiness, record.R);
    model.stepDay(record?.dose ?? 0);
    doses.push(record?.dose ?? 0);
  }
  return {
    model,
    startDate,
    sessions: days.length,
    recentWeeklyDose: doses.slice(-7).reduce((sum, d) => sum + d, 0),
    learning: days.length < LEARNING_SESSIONS,
  };
}

export interface PlanSettings {
  /** Highest fatigue effect allowed, as a fraction of baseline readiness. */
  threshold: number;
  /** Days of the week the user can train, 0 = Sunday. */
  weekdays: number[];
}

export const DEFAULT_PLAN_SETTINGS: PlanSettings = { threshold: 0.15, weekdays: [1, 3, 5] };
const settingsKey = "form-trainer:plan:v1";

function parseSettings(json: string | null): PlanSettings | null {
  if (!json) return null;
  try {
    const { threshold, weekdays } = JSON.parse(json) as Record<string, unknown>;
    if (typeof threshold !== "number" || !(threshold > 0 && threshold < 1)) return null;
    if (!Array.isArray(weekdays) || !weekdays.every((d) => Number.isInteger(d) && d >= 0 && d <= 6)) return null;
    return { threshold, weekdays: [...new Set(weekdays as number[])].sort() };
  } catch {
    return null;
  }
}

export const loadPlanSettings = (): PlanSettings => load(settingsKey, parseSettings) ?? DEFAULT_PLAN_SETTINGS;
export const savePlanSettings = (settings: PlanSettings): boolean => save(settingsKey, settings);
