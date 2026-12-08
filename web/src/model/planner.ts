/**
 * Model predictive control for training: choose the next session from simulated futures.
 *
 * How it works
 * ------------
 * 1. Build a few hundred candidate two-week schedules from weekly templates: sessions per week,
 *    sets per session, the velocity-loss cutoff each set stops at, whether the first week
 *    starts lighter, and whether the first few days are skipped to let leftover fatigue clear.
 *    Sessions only go on the weekdays the user said they can train.
 * 2. Roll a copy of the user's fitness-fatigue filter forward through each schedule, using
 *    prediction only (no observations), so the uncertainty grows the further ahead it looks.
 * 3. Reject any schedule whose fatigue effect, as an upper confidence bound (mean + 1.645 sd),
 *    rises above the chosen threshold on any day. Fatigue is therefore kept under the
 *    threshold with about 95% confidence, and less certainty about the user makes plans more
 *    cautious.
 * 4. Of the rest, pick the one that builds up the most adaptation trace A (the stimulus the
 *    model carries forward), averaged over the horizon so that training sooner counts for more,
 *    with less fatigue breaking ties. The objective is A, not the adaptation effect kA·A: kA is
 *    a positive gain the model knows poorly, and while its estimate is at or below zero, kA·A
 *    would rank resting best, and with no session there is nothing to learn from, so the plan
 *    would rest for good. If no schedule that trains is within the limits although fatigue is
 *    under the limit now, the plan is the lightest schedule instead, so the model keeps seeing
 *    sessions to learn from.
 * 5. Report the chance that the chosen schedule goes over the limit on any day of the horizon
 *    (`breachRisk`). The per-day bound in step 3 does not cover that, and it is higher.
 * 6. Act only on its first session. After that session is logged, the filter updates and the
 *    plan is computed again from scratch: a receding horizon.
 *
 * Adaptation is a performance proxy (see fitnessFatigue.ts), not measured muscle growth, and a
 * plan is a suggestion: weekly dose can rise by at most `maxWeeklyIncrease` over what the user
 * has been doing, and sets per session are capped.
 *
 * Dose: the planner needs the doses a prescription will produce before it happens.
 * `prescriptionDose` uses `setDoses` from sets.ts on an idealised set whose speed falls linearly
 * from 0 to `lossAtCutoff(cutoff)` over `repsAtCutoff(cutoff)` reps, times the same scale the app
 * applies to logged sets (DOSE_SCALE), so planned and logged doses are measured alike. Both
 * default to assumptions (the set ends at the cutoff, after `defaultRepsAtCutoff` reps); once the
 * log has enough sets, repsFit.ts fits them to the user, overshoot of the stop cue included. The
 * stimulus is for strength and is near-flat past about 20% velocity loss, while fatigue keeps
 * growing faster (see setDoses), so a cutoff past 20% buys fatigue rather than stimulus and more,
 * shorter sets are the cheaper way to add stimulus. The
 * weekly volume cap counts the fatigue dose: it is the brake on doing too much too soon.
 */

import { setDoses } from "../sets";
import type { Estimate, FitnessFatigueModel, TrainingDose } from "./fitnessFatigue";
import { cholesky } from "./linalg";
import { Rng } from "./simulate";

/** Logged set doses are multiplied by this before they reach the model, so a typical 3-set session is about 10 dose units, the scale the model's priors assume. */
export const DOSE_SCALE = 0.5;

export interface Prescription {
  sets: number;
  /** Velocity loss, 0-1, at which each set stops. */
  cutoff: number;
}

/** Reps a set lasts before reaching a velocity-loss cutoff. An assumption, replaced by the user's own when their log has enough sets (repsFit.ts). */
export const defaultRepsAtCutoff = (cutoff: number): number => Math.max(3, Math.round(4 + 20 * cutoff));

/**
 * The model doses of one session done as prescribed. `lossAtCutoff` is the velocity loss a set
 * stopped at that cutoff really ends at (the stop cue needs reps past it); by default the cutoff.
 */
export function prescriptionDose(
  p: Prescription,
  repsAtCutoff: (cutoff: number) => number = defaultRepsAtCutoff,
  lossAtCutoff: (cutoff: number) => number = (cutoff) => cutoff,
): TrainingDose {
  if (p.sets <= 0) return { stimulus: 0, fatigue: 0 };
  const n = repsAtCutoff(p.cutoff);
  const loss = lossAtCutoff(p.cutoff);
  // Speed falls linearly from the first rep to the set's final loss at the last.
  const reps = Array.from({ length: n }, (_, i) => ({ velocity: 1 - (loss * i) / Math.max(1, n - 1) }));
  const set = setDoses({ reps, load: null }, null);
  return { stimulus: p.sets * set.stimulus * DOSE_SCALE, fatigue: p.sets * set.fatigue * DOSE_SCALE };
}

export interface Candidate {
  /** Short description, e.g. "3×/wk · 4 sets · stop at 20%". */
  label: string;
  sessionsPerWeek: number;
  sets: number;
  cutoff: number;
  lighterFirstWeek: boolean;
  /** Days skipped before the first session, so leftover fatigue can clear. */
  startDelay: number;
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
  /** Velocity loss a set stopped at a cutoff ends at; the cutoff itself if absent. */
  lossAtCutoff?: (cutoff: number) => number;
}

/** The model doses of one session done as prescribed, as the config predicts them. */
export const plannedDose = (p: Prescription, config: Pick<PlannerConfig, "repsAtCutoff" | "lossAtCutoff">): TrainingDose =>
  prescriptionDose(p, config.repsAtCutoff, config.lossAtCutoff);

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

/** Longest wait, in days, before a schedule's first session. */
const MAX_START_DELAY = 7;

/**
 * Every candidate schedule, starting on a day whose weekday is `startWeekday`. Always includes
 * all-rest. No schedule trains on two days in a row: the model's fatigue fades over a week and
 * has no faster part, so it would underrate how tired the day after a session leaves the user
 * (audit A-08), and a weekly template that can only fit on adjacent days is left out. Each weekly template also comes in versions that skip its sessions in the first 1 to 7
 * days, so a user carrying leftover fatigue can wait a few days instead of resting two weeks. The
 * set does not depend on the fatigue limit, so a looser limit can only add choices.
 */
export function candidateSchedules(config: PlannerConfig, startWeekday: number): Candidate[] {
  const rest: Candidate = { label: "rest", sessionsPerWeek: 0, sets: 0, cutoff: 0, lighterFirstWeek: false, startDelay: 0, days: Array(config.horizonDays).fill(null) };
  const out: Candidate[] = [rest];
  const available = [...new Set(config.trainingWeekdays)];
  for (let perWeek = 1; perWeek <= Math.min(config.maxSessionsPerWeek, available.length); perWeek++) {
    const picked = spreadWeekdays(available, perWeek);
    // spreadWeekdays maximises the smallest gap, so if its pick has adjacent days, every pick does.
    if (picked.some((d, i) => (picked[(i + 1) % picked.length] - d + 7) % 7 === 1)) continue;
    const weekdays = new Set(picked);
    const trainingDays = Array.from({ length: config.horizonDays }, (_, i) => i).filter((i) => weekdays.has((startWeekday + i) % 7));
    // Only delays that skip a different number of sessions give different schedules.
    const delays: number[] = [];
    const skipped = new Set<number>();
    for (let delay = 0; delay <= MAX_START_DELAY; delay++) {
      const count = trainingDays.filter((i) => i < delay).length;
      if (!skipped.has(count)) delays.push(delay);
      skipped.add(count);
    }
    for (const startDelay of delays) {
      for (const sets of config.setOptions) {
        for (const cutoff of config.cutoffOptions) {
          for (const lighterFirstWeek of [false, true]) {
            if (lighterFirstWeek && sets <= Math.min(...config.setOptions)) continue;
            const days = Array.from({ length: config.horizonDays }, (_, i): Prescription | null => {
              if (i < startDelay || !weekdays.has((startWeekday + i) % 7)) return null;
              return { sets: lighterFirstWeek && i < 7 ? sets - 1 : sets, cutoff };
            });
            const label = `${perWeek}×/wk · ${sets} sets · stop at ${Math.round(cutoff * 100)}%${lighterFirstWeek ? " · lighter first week" : ""}`;
            out.push({ label, sessionsPerWeek: perWeek, sets, cutoff, lighterFirstWeek, startDelay, days });
          }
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
  /** Predicted adaptation trace A averaged over the horizon (dose units): more, and sooner, is better. */
  objective: number;
  /** Highest fatigue upper bound over the horizon (deg/s). */
  peakFatigueBound: number;
  firstWeekDose: number;
  forecast: DayForecast[];
}

/** A candidate rolled forward through the model, before any limit is applied. */
interface Rollout {
  candidate: Candidate;
  forecast: DayForecast[];
  /** Fatigue upper bound (mean + z·sd) on each day, deg/s. */
  bounds: number[];
  /** Fatigue dose of each week. */
  weekDoses: number[];
  objective: number;
}

/** Roll a copy of the model through a candidate, without changing the model. */
function rollout(model: FitnessFatigueModel, candidate: Candidate, config: PlannerConfig): Rollout {
  const sim = model.clone();
  const forecast: DayForecast[] = [];
  const bounds: number[] = [];
  const weekDoses: number[] = [];
  let adaptation = 0;
  for (let day = 0; day < candidate.days.length; day++) {
    const p = candidate.days[day];
    const dose = p ? plannedDose(p, config) : { stimulus: 0, fatigue: 0 };
    const week = Math.floor(day / 7);
    weekDoses[week] = (weekDoses[week] ?? 0) + dose.fatigue;
    sim.stepDay(dose);
    const fatigue = sim.fatigueEffect();
    bounds.push(fatigue.mean + config.z * fatigue.sd);
    forecast.push({ day: day + 1, readiness: sim.readiness(), fatigue, adaptation: sim.adaptationEffect() });
    adaptation += sim.parameters().A.mean;
  }
  // Averaging over the horizon instead of taking the last day stops "train later" from looking
  // as good as "train now", which would let the plan put off work it never does (it is re-planned
  // before it gets there).
  const objective = adaptation / Math.max(1, forecast.length);
  return { candidate, forecast, bounds, weekDoses, objective };
}

/**
 * Judge a rolled-forward candidate against a fatigue limit and the weekly volume cap.
 *
 * `restBounds` is the all-rest schedule's fatigue bound on each day. Fatigue left over from past
 * training is not something a plan can change, so a day counts against the limit only by what
 * the plan adds: the bound must stay under the larger of the limit and the rest bound. While
 * leftover fatigue is over the limit, that means training nothing until it has come down.
 */
function judge(r: Rollout, config: PlannerConfig, fatigueLimit: number, weeklyDoseLimit: number, restBounds: readonly number[]): Evaluation {
  const withinLimit = r.bounds.every((bound, day) => bound <= Math.max(fatigueLimit, restBounds[day] ?? -Infinity) + 1e-9);
  // The cap compounds by week, so a plan cannot save up volume in week 1 and spend it in week 2.
  const withinVolume = r.weekDoses.every((dose, week) => dose <= weeklyDoseLimit * config.maxWeeklyIncrease ** week + 1e-9);
  return {
    candidate: r.candidate,
    feasible: withinLimit && withinVolume,
    objective: r.objective,
    peakFatigueBound: Math.max(...r.bounds),
    firstWeekDose: r.weekDoses[0] ?? 0,
    forecast: r.forecast,
  };
}

/** Roll a copy of the model through a candidate and judge it. The model should be at the start of the first planned day. */
export function evaluate(
  model: FitnessFatigueModel,
  candidate: Candidate,
  config: PlannerConfig,
  fatigueLimit: number,
  weeklyDoseLimit: number,
  restBounds: readonly number[] = [],
): Evaluation {
  return judge(rollout(model, candidate, config), config, fatigueLimit, weeklyDoseLimit, restBounds);
}

/** Posterior draws behind `breachRisk`. */
const RISK_SAMPLES = 400;

/**
 * The chance that following `candidate` pushes the fatigue effect over `limit` on at least one
 * day of the horizon where resting would not have. The planner's per-day 95% bound says nothing
 * about this joint risk, which is higher: 14 chances to go over instead of one.
 *
 * Monte Carlo: draw users from the filter's posterior (its mean and covariance of A, D, p0, kA,
 * kD) and run each through the plan and through rest, with the same daily dose and drift noise
 * the filter assumes. Seeded, so the same model and plan always give the same answer. It inherits
 * the filter's assumptions: if the model is wrong, so is this number.
 */
export function breachRisk(model: FitnessFatigueModel, candidate: Candidate, config: PlannerConfig, limit: number, samples = RISK_SAMPLES): number {
  if (candidate.days.every((p) => p === null)) return 0;
  const { x, P, config: mc } = model.snapshot();
  const L = cholesky(P) ?? cholesky(P.map((row, i) => row.map((v, j) => (i === j ? v + 1e-9 * (1 + Math.abs(v)) : v))));
  if (!L) return NaN;
  const decay = Math.exp(-1 / mc.tauD);
  const q = mc.processNoise;
  const doses = candidate.days.map((p) => (p ? plannedDose(p, config).fatigue : 0));
  const rng = new Rng(1);
  let breaches = 0;
  for (let s = 0; s < samples; s++) {
    const n = x.map(() => rng.normal());
    const z = x.map((mean, i) => mean + L[i].reduce((sum, l, j) => sum + l * n[j], 0));
    let D = z[1];
    let rested = z[1];
    let kD = z[4];
    let breached = false;
    for (const dose of doses) {
      const drift = q.traceFloor * rng.normal();
      D = D * decay + dose * (1 + q.doseFraction * rng.normal()) + drift;
      rested = rested * decay + drift;
      kD += q.kD * rng.normal();
      if (kD * D > Math.max(limit, kD * rested) + 1e-9) breached = true;
    }
    if (breached) breaches += 1;
  }
  return breaches / samples;
}

export interface PlanInput {
  model: FitnessFatigueModel;
  /** Weekday (0 = Sunday) of the first planned day: the day the model has reached. */
  startWeekday: number;
  /** Model fatigue dose of the last 7 days, for the cap on increases. */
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
  /** True if nothing that trains was within the limits, so the plan is the lightest schedule, to keep learning (see step 4 above). */
  exploring: boolean;
  learning: boolean;
  /** Fatigue limit in deg/s that the threshold came to. */
  fatigueLimit: number;
  /** Chance, 0-1, that the chosen schedule takes fatigue over the limit on some day of the horizon (see breachRisk). */
  risk: number;
  /** Candidates considered (only all-rest while learning) and how many were within the limits. */
  evaluated: number;
  feasible: number;
}

/** The weekly dose a schedule may start at. */
function weeklyDoseLimit(input: PlanInput, config: PlannerConfig): number {
  const coldStart = config.coldStartWeeklySessions * plannedDose(LEARNING_PRESCRIPTION, config).fatigue;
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

/** Every candidate rolled forward once. The first is all-rest. */
const rolloutAll = (input: PlanInput, config: PlannerConfig): Rollout[] => candidateSchedules(config, input.startWeekday).map((c) => rollout(input.model, c, config));

/** Every rollout judged against one fatigue limit. All-rest, first, is always allowed. */
function judgeAll(rollouts: readonly Rollout[], input: PlanInput, config: PlannerConfig, limit: number): Evaluation[] {
  const doseLimit = weeklyDoseLimit(input, config);
  const [rest, ...others] = rollouts;
  return [{ ...judge(rest, config, limit, doseLimit, []), feasible: true }, ...others.map((r) => judge(r, config, limit, doseLimit, rest.bounds))];
}

/** The lightest schedule that trains: once a week, the fewest sets, the lowest cutoff, starting now. */
function lightest(evaluations: readonly Evaluation[]): Evaluation | null {
  let best: Evaluation | null = null;
  for (const e of evaluations) {
    const c = e.candidate;
    if (c.sessionsPerWeek !== 1 || c.startDelay !== 0 || c.lighterFirstWeek) continue;
    if (!best || c.sets < best.candidate.sets || (c.sets === best.candidate.sets && c.cutoff < best.candidate.cutoff)) best = e;
  }
  return best;
}

/**
 * The learning schedule: LEARNING_PRESCRIPTION on up to three spread-out available days, the same
 * every week, whatever the model says. Until the model has seen enough sessions its estimates
 * are mostly prior, and a steady start gives it clean data to learn from.
 */
function learningSchedule(config: PlannerConfig, startWeekday: number): Candidate {
  const weekdays = new Set(spreadWeekdays(config.trainingWeekdays, Math.min(3, config.maxSessionsPerWeek)));
  const days = Array.from({ length: config.horizonDays }, (_, i) => (weekdays.has((startWeekday + i) % 7) ? LEARNING_PRESCRIPTION : null));
  return { label: `learning: ${weekdays.size}×/wk · 3 sets · stop at 25%`, sessionsPerWeek: weekdays.size, sets: 3, cutoff: 0.25, lighterFirstWeek: false, startDelay: 0, days };
}

/** Evaluate every candidate and choose. Pure: the model is not changed. */
export function plan(input: PlanInput, config: PlannerConfig = DEFAULT_PLANNER_CONFIG): Plan {
  // While learning, the plan is fixed, so only all-rest (for the leftover-fatigue check) is needed.
  return planFrom(input.learning ? [rollout(input.model, candidateSchedules(config, input.startWeekday)[0], config)] : rolloutAll(input, config), input, config);
}

/** `plan` from candidates already rolled forward (all-rest first). */
function planFrom(rollouts: readonly Rollout[], input: PlanInput, config: PlannerConfig): Plan {
  const limit = fatigueLimit(input.model, config.fatigueThreshold);
  const evaluations = judgeAll(rollouts, input, config, limit);
  const rest = evaluations[0];
  const restBound = rest.forecast[0] ? rest.forecast[0].fatigue.mean + config.z * rest.forecast[0].fatigue.sd : -Infinity;
  const overThreshold = restBound > limit;
  const chosen = input.learning ? evaluate(input.model, learningSchedule(config, input.startWeekday), config, Infinity, Infinity) : (choose(evaluations) ?? rest);
  // Resting under the limit only because the model is unsure would leave it unsure for good.
  const explore = !input.learning && !overThreshold && chosen.candidate.sessionsPerWeek === 0 ? lightest(evaluations) : null;
  const best = explore ? { ...explore, candidate: { ...explore.candidate, label: `${explore.candidate.label} · lightest, to keep learning` } } : chosen;
  const nextDay = best.candidate.days.findIndex((p) => p !== null);
  const next = nextDay < 0 ? null : { dayOffset: nextDay, prescription: best.candidate.days[nextDay]! };
  return {
    best,
    next,
    overThreshold,
    exploring: explore !== null,
    learning: input.learning,
    fatigueLimit: limit,
    risk: breachRisk(input.model, best.candidate, config, limit),
    evaluated: evaluations.length,
    feasible: evaluations.filter((e) => e.feasible).length,
  };
}

export interface FrontierPoint {
  threshold: number;
  /** The best safe plan's objective (adaptation trace A, averaged over the horizon), or null if none trains. */
  objective: number | null;
  label: string | null;
}

/**
 * The most adaptation trace the best safe plan builds up at each fatigue threshold: the trade-off curve behind the
 * slider. Candidates are simulated once and re-checked against each threshold.
 */
export function frontier(input: PlanInput, thresholds: readonly number[], config: PlannerConfig = DEFAULT_PLANNER_CONFIG): FrontierPoint[] {
  return frontierFrom(rolloutAll(input, config), input, thresholds, config);
}

function frontierFrom(rollouts: readonly Rollout[], input: PlanInput, thresholds: readonly number[], config: PlannerConfig): FrontierPoint[] {
  return thresholds.map((threshold) => {
    const best = choose(judgeAll(rollouts, input, config, fatigueLimit(input.model, threshold)).filter((e) => e.candidate.sessionsPerWeek > 0));
    return { threshold, objective: best?.objective ?? null, label: best?.candidate.label ?? null };
  });
}

/**
 * `plan` and `frontier` together, rolling every candidate forward once for both: the rollouts are
 * most of the work, and neither depends on the fatigue limit.
 */
export function planAndFrontier(input: PlanInput, thresholds: readonly number[], config: PlannerConfig = DEFAULT_PLANNER_CONFIG): { plan: Plan; frontier: FrontierPoint[] } {
  const rollouts = rolloutAll(input, config);
  return { plan: planFrom(input.learning ? rollouts.slice(0, 1) : rollouts, input, config), frontier: frontierFrom(rollouts, input, thresholds, config) };
}
