/**
 * Model predictive control for training: choose the next session from simulated futures.
 *
 * How it works
 * ------------
 * 1. Build a few hundred candidate two-week schedules from weekly templates: sessions per week,
 *    sets per session, the velocity-loss cutoff each set stops at, and whether the first week
 *    starts lighter. Sessions only go on the weekdays the user said they can train.
 * 2. Roll a copy of the user's fitness-fatigue filter forward through each schedule, using
 *    prediction only (no observations), so the uncertainty grows the further ahead it looks.
 * 3. Reject any schedule whose fatigue effect, as an upper confidence bound (mean + 1.645 sd),
 *    rises above the chosen threshold on any day. Fatigue is therefore kept under the
 *    threshold with about 95% confidence, and less certainty about the user makes plans more
 *    cautious.
 * 4. Of the rest, pick the one with the most predicted adaptation effect, averaged over the
 *    horizon so that training sooner counts for more, with less fatigue breaking ties.
 * 5. Act only on its first session. After that session is logged, the filter updates and the
 *    plan is computed again from scratch: a receding horizon.
 *
 * Adaptation is a performance proxy (see fitnessFatigue.ts), not measured muscle growth, and a
 * plan is a suggestion: weekly dose can rise by at most `maxWeeklyIncrease` over what the user
 * has been doing, and sets per session are capped.
 *
 * Dose: the planner needs the dose a prescription will produce before it happens.
 * `prescriptionDose` uses `setDose` from sets.ts on an idealised set whose speed falls linearly
 * from 0 to the cutoff over `repsAtCutoff(cutoff)` reps, times the same scale the app applies
 * to logged sets (DOSE_SCALE), so planned and logged doses are measured alike.
 */

import { setDose } from "../sets";
import type { Estimate, FitnessFatigueModel } from "./fitnessFatigue";

/** Logged set doses are multiplied by this before they reach the model, so a typical 3-set session is about 10 dose units, the scale the model's priors assume. */
export const DOSE_SCALE = 0.5;

export interface Prescription {
  sets: number;
  /** Velocity loss, 0-1, at which each set stops. */
  cutoff: number;
}

/** Reps a set lasts before reaching a velocity-loss cutoff. An assumption, to be replaced by the user's own history when there is enough (see trainingModel.ts). */
export const defaultRepsAtCutoff = (cutoff: number): number => Math.max(3, Math.round(4 + 20 * cutoff));

/** The model dose of one session done as prescribed. */
export function prescriptionDose(p: Prescription, repsAtCutoff: (cutoff: number) => number = defaultRepsAtCutoff): number {
  if (p.sets <= 0) return 0;
  const n = repsAtCutoff(p.cutoff);
  // Speed falls linearly from the first rep to the cutoff at the last.
  const reps = Array.from({ length: n }, (_, i) => ({ velocity: 1 - (p.cutoff * i) / Math.max(1, n - 1) }));
  return p.sets * setDose({ reps, load: null }, null) * DOSE_SCALE;
}

export interface Candidate {
  /** Short description, e.g. "3×/wk · 4 sets · stop at 20%". */
  label: string;
  sessionsPerWeek: number;
  sets: number;
  cutoff: number;
  lighterFirstWeek: boolean;
  /** The prescription on each day of the horizon (index 0 is the first planned day), or null for rest. */
  days: (Prescription | null)[];
}

export interface PlannerConfig {
  horizonDays: number;
  /** Days of the week the user can train, 0 = Sunday. */
  trainingWeekdays: number[];
  /** Highest fatigue effect allowed, as a fraction of baseline readiness. */
  fatigueThreshold: number;
  /** One-sided z for the fatigue bound; 1.645 is about 95% confidence. */
  z: number;
  setOptions: number[];
  cutoffOptions: number[];
  maxSessionsPerWeek: number;
  /** Highest first-week dose allowed, as a multiple of the dose of the last 7 days. Ignored when the user has not trained recently. */
  maxWeeklyIncrease: number;
  /** Starting volume for a user with no recent training: the first week's dose may not exceed this many default sessions. */
  coldStartWeeklySessions: number;
  repsAtCutoff: (cutoff: number) => number;
}

export const DEFAULT_PLANNER_CONFIG: PlannerConfig = {
  horizonDays: 14,
  trainingWeekdays: [1, 3, 5],
  fatigueThreshold: 0.15,
  z: 1.645,
  setOptions: [2, 3, 4, 5, 6],
  cutoffOptions: [0.1, 0.2, 0.3, 0.4],
  maxSessionsPerWeek: 4,
  maxWeeklyIncrease: 1.2,
  coldStartWeeklySessions: 3,
  repsAtCutoff: defaultRepsAtCutoff,
};

/** What a user does while the model is still learning about them. */
export const LEARNING_PRESCRIPTION: Prescription = { sets: 3, cutoff: 0.25 };

/**
 * Pick `count` of the available weekdays, as evenly spread through the week as possible, so a
 * 2×/week plan on Mon-Fri trains Monday and Thursday rather than Monday and Tuesday.
 */
export function spreadWeekdays(available: readonly number[], count: number): number[] {
  const days = [...new Set(available)].filter((d) => d >= 0 && d <= 6).sort((a, b) => a - b);
  if (count >= days.length) return days;
  if (count <= 0) return [];
  let best: number[] = [];
  let bestScore = -Infinity;
  // Few enough weekdays that every subset can be tried; the score is the smallest gap, wrapping round the week.
  for (let mask = 0; mask < 1 << days.length; mask++) {
    const pick = days.filter((_, i) => mask & (1 << i));
    if (pick.length !== count) continue;
    const gaps = pick.map((d, i) => (i + 1 < pick.length ? pick[i + 1] - d : pick[0] + 7 - d));
    const score = Math.min(...gaps) * 10 - Math.max(...gaps);
    if (score > bestScore) {
      bestScore = score;
      best = pick;
    }
  }
  return best;
}

/** Every candidate schedule, starting on a day whose weekday is `startWeekday`. Always includes all-rest. */
export function candidateSchedules(config: PlannerConfig, startWeekday: number): Candidate[] {
  const rest: Candidate = { label: "rest", sessionsPerWeek: 0, sets: 0, cutoff: 0, lighterFirstWeek: false, days: Array(config.horizonDays).fill(null) };
  const out: Candidate[] = [rest];
  const available = [...new Set(config.trainingWeekdays)];
  for (let perWeek = 1; perWeek <= Math.min(config.maxSessionsPerWeek, available.length); perWeek++) {
    const weekdays = new Set(spreadWeekdays(available, perWeek));
    for (const sets of config.setOptions) {
      for (const cutoff of config.cutoffOptions) {
        for (const lighterFirstWeek of [false, true]) {
          if (lighterFirstWeek && sets <= Math.min(...config.setOptions)) continue;
          const days = Array.from({ length: config.horizonDays }, (_, i): Prescription | null => {
            if (!weekdays.has((startWeekday + i) % 7)) return null;
            return { sets: lighterFirstWeek && i < 7 ? sets - 1 : sets, cutoff };
          });
          const label = `${perWeek}×/wk · ${sets} sets · stop at ${Math.round(cutoff * 100)}%${lighterFirstWeek ? " · lighter first week" : ""}`;
          out.push({ label, sessionsPerWeek: perWeek, sets, cutoff, lighterFirstWeek, days });
        }
      }
    }
  }
  return out;
}

export interface DayForecast {
  /** Days from the first planned day; the forecast is for the start of that day. */
  day: number;
  readiness: Estimate;
  fatigue: Estimate;
  adaptation: Estimate;
}

export interface Evaluation {
  candidate: Candidate;
  feasible: boolean;
  /** Predicted adaptation effect averaged over the horizon (deg/s): more, and sooner, is better. */
  objective: number;
  /** Highest fatigue upper bound over the horizon (deg/s). */
  peakFatigueBound: number;
  firstWeekDose: number;
  forecast: DayForecast[];
}

/**
 * Roll a copy of the model through a candidate, without changing the model. The model should be
 * at the start of the first planned day.
 *
 * `restBounds` is the all-rest schedule's fatigue bound on each day. Fatigue left over from past
 * training is not something a plan can change, so a day counts against the limit only by what
 * the plan adds: the bound must stay under the larger of the limit and the rest bound. While
 * leftover fatigue is over the limit, that means training nothing until it has come down.
 */
export function evaluate(
  model: FitnessFatigueModel,
  candidate: Candidate,
  config: PlannerConfig,
  fatigueLimit: number,
  weeklyDoseLimit: number,
  restBounds: readonly number[] = [],
): Evaluation {
  const sim = model.clone();
  const forecast: DayForecast[] = [];
  let peak = -Infinity;
  let withinLimit = true;
  const weekDoses: number[] = [];
  for (let day = 0; day < candidate.days.length; day++) {
    const p = candidate.days[day];
    const dose = p ? prescriptionDose(p, config.repsAtCutoff) : 0;
    const week = Math.floor(day / 7);
    weekDoses[week] = (weekDoses[week] ?? 0) + dose;
    sim.stepDay(dose);
    const fatigue = sim.fatigueEffect();
    const bound = fatigue.mean + config.z * fatigue.sd;
    peak = Math.max(peak, bound);
    if (bound > Math.max(fatigueLimit, restBounds[day] ?? -Infinity) + 1e-9) withinLimit = false;
    forecast.push({ day: day + 1, readiness: sim.readiness(), fatigue, adaptation: sim.adaptationEffect() });
  }
  // Each week may rise by at most maxWeeklyIncrease over the one before, starting from the limit
  // for the first. Capping only the first week would let a plan pile its volume into week two,
  // which a receding horizon never reaches: it re-plans before then and defers again.
  const withinVolume = weekDoses.every((dose, week) => dose <= weeklyDoseLimit * config.maxWeeklyIncrease ** week + 1e-9);
  return {
    candidate,
    feasible: withinLimit && withinVolume,
    // The mean over the horizon rather than the last day, so training sooner beats the same
    // training later: an end-of-horizon score is indifferent to when a session happens, and
    // deferring then wins on lower fatigue, every day, for ever.
    objective: forecast.reduce((sum, f) => sum + f.adaptation.mean, 0) / Math.max(1, forecast.length),
    peakFatigueBound: peak,
    firstWeekDose: weekDoses[0] ?? 0,
    forecast,
  };
}

export interface PlanInput {
  model: FitnessFatigueModel;
  /** Weekday (0 = Sunday) of the first planned day: the day the model has reached. */
  startWeekday: number;
  /** Model dose of the last 7 days, for the cap on increases. */
  recentWeeklyDose: number;
  /** True while the model has too few sessions to plan from; the next session is then LEARNING_PRESCRIPTION. */
  learning: boolean;
}

export interface Plan {
  /** The chosen schedule; all-rest when nothing that trains is safe. */
  best: Evaluation;
  /** The next training day: days from the first planned day, and what to do. Null if the plan is to rest. */
  next: { dayOffset: number; prescription: Prescription } | null;
  /** True if leftover fatigue is over the threshold now, so the plan starts with rest. */
  overThreshold: boolean;
  learning: boolean;
  /** Fatigue limit in deg/s that the threshold came to. */
  fatigueLimit: number;
  evaluated: number;
  feasible: number;
}

/** The weekly dose a schedule may start at. */
function weeklyDoseLimit(input: PlanInput, config: PlannerConfig): number {
  const coldStart = config.coldStartWeeklySessions * prescriptionDose(LEARNING_PRESCRIPTION, config.repsAtCutoff);
  return Math.max(coldStart, input.recentWeeklyDose * config.maxWeeklyIncrease);
}

/** The fatigue limit in deg/s: the threshold fraction of the user's estimated baseline readiness. */
export function fatigueLimit(model: FitnessFatigueModel, threshold: number): number {
  return threshold * model.parameters().p0.mean;
}

function choose(evaluations: Evaluation[]): Evaluation | null {
  let best: Evaluation | null = null;
  for (const e of evaluations) {
    if (!e.feasible) continue;
    if (!best || e.objective > best.objective + 1e-9 || (Math.abs(e.objective - best.objective) <= 1e-9 && e.peakFatigueBound < best.peakFatigueBound)) best = e;
  }
  return best;
}

/** Every candidate, evaluated against one fatigue limit. The first is all-rest. */
function evaluateAll(input: PlanInput, config: PlannerConfig, limit: number): Evaluation[] {
  const doseLimit = weeklyDoseLimit(input, config);
  const [rest, ...others] = candidateSchedules(config, input.startWeekday);
  const restEvaluation = evaluate(input.model, rest, config, limit, doseLimit);
  const restBounds = restEvaluation.forecast.map((f) => f.fatigue.mean + config.z * f.fatigue.sd);
  return [{ ...restEvaluation, feasible: true }, ...others.map((c) => evaluate(input.model, c, config, limit, doseLimit, restBounds))];
}

/**
 * The learning schedule: LEARNING_PRESCRIPTION on up to three spread-out available days, the same
 * every week, whatever the model says. Until the model has seen enough sessions its estimates
 * are mostly prior, and a steady start gives it clean data to learn from.
 */
function learningSchedule(config: PlannerConfig, startWeekday: number): Candidate {
  const weekdays = new Set(spreadWeekdays(config.trainingWeekdays, Math.min(3, config.maxSessionsPerWeek)));
  const days = Array.from({ length: config.horizonDays }, (_, i) => (weekdays.has((startWeekday + i) % 7) ? LEARNING_PRESCRIPTION : null));
  return { label: `learning: ${weekdays.size}×/wk · 3 sets · stop at 25%`, sessionsPerWeek: weekdays.size, sets: 3, cutoff: 0.25, lighterFirstWeek: false, days };
}

/** Evaluate every candidate and choose. Pure: the model is not changed. */
export function plan(input: PlanInput, config: PlannerConfig = DEFAULT_PLANNER_CONFIG): Plan {
  const limit = fatigueLimit(input.model, config.fatigueThreshold);
  const evaluations = evaluateAll(input, config, limit);
  const rest = evaluations[0];
  const best = input.learning ? evaluate(input.model, learningSchedule(config, input.startWeekday), config, Infinity, Infinity) : (choose(evaluations) ?? rest);
  const nextDay = best.candidate.days.findIndex((p) => p !== null);
  const next = nextDay < 0 ? null : { dayOffset: nextDay, prescription: best.candidate.days[nextDay]! };
  const restBound = rest.forecast[0] ? rest.forecast[0].fatigue.mean + config.z * rest.forecast[0].fatigue.sd : -Infinity;
  return {
    best,
    next,
    overThreshold: restBound > limit,
    learning: input.learning,
    fatigueLimit: limit,
    evaluated: evaluations.length,
    feasible: evaluations.filter((e) => e.feasible).length,
  };
}

export interface FrontierPoint {
  threshold: number;
  /** Predicted adaptation effect at the horizon of the best safe plan, or null if none trains. */
  objective: number | null;
  label: string | null;
}

/**
 * The best achievable adaptation at each fatigue threshold: the trade-off curve behind the
 * slider. Candidates are simulated once and re-checked against each threshold.
 */
export function frontier(input: PlanInput, thresholds: readonly number[], config: PlannerConfig = DEFAULT_PLANNER_CONFIG): FrontierPoint[] {
  return thresholds.map((threshold) => {
    const best = choose(evaluateAll(input, config, fatigueLimit(input.model, threshold)).filter((e) => e.candidate.sessionsPerWeek > 0));
    return { threshold, objective: best?.objective ?? null, label: best?.candidate.label ?? null };
  });
}
