/**
 * Slow closed-loop test of the whole training loop (audit A-22, the E3 experiment): simulated
 * people train for weeks on what the app plans, through the same code the app runs, and the test
 * checks that the plan keeps them safe and that what it plans is what they do.
 *
 * The other planner tests close the loop on the model alone: the planned dose is the dose done,
 * readiness is read with the model's own noise, and the prior starts at the true baseline. Here
 * nothing is shared with the app's assumptions that a real user would not share:
 *
 * - each simulated person's body turns reps into stimulus and fatigue with a dose map of their
 *   own, drawn per person and differently shaped from sets.ts `setDoses`, which the app logs
 *   with; their physiology is either the filter's own model or the mismatched one (simulate.ts);
 * - they do their reps with their own speed loss per rep, varying from set to set, later sets
 *   start slower, they stop a rep or two after the stop cue (or on their own, under some
 *   policies), and a rep past their own failure point fails;
 * - every rep's speed is read with multiplicative camera noise, and the real `SetTracker` builds
 *   the sets, cues the stop and records the cutoff;
 * - each training day runs what the app's `updatePlans` runs: `doseHooks` (the fitted
 *   reps-to-cutoff), `buildSideModel` (priors scaled from the first readings, not the truth),
 *   `plan`, `todaysSession` and `sessionCutoff` for each set's cue, and `plannedSession` /
 *   `compareSession` for the adherence record.
 *
 * Adherence policies: follow the plan; miss 30% of planned sessions; overshoot (5 sets to 40% on
 * every planned session, whatever the cue says); fixed (3 sets to 25% on every training weekday,
 * whatever the plan says).
 *
 * What it checks: no lock-outs, fatigue within a multiple of the limit under each policy, the
 * fitted reps-to-cutoff matching what people do, planned and logged doses agreeing once it is in
 * use, and an overshooter's adherence line showing it. It prints a table of the numbers. Two
 * gaps it shows but does not check, as they are later phases' work: the learning sessions are
 * prescribed even when the model already puts fatigue over the limit (the "learning over limit"
 * column; audit A-23, phase 3.4), and the mismatched physiology is under the limit on fewer days
 * than the 95% bound promises (A-08, phase 3.1).
 *
 * It takes about 25 seconds of CPU, so it is skipped unless SLOW_TESTS is set: `npm run test:slow`
 * runs it, and CI runs it on pull requests. Sizes are the smallest that show the result: 8 weeks,
 * 3 seeds, 12 cases.
 */

import { beforeAll, describe, expect, it } from "vitest";
import { dayKey } from "../history";
import { compareSession, plannedSession, type PlannedSession } from "../plannedSessions";
import { DEFAULT_SET_CONFIG, SetTracker, type SetRecord } from "../sets";
import type { RepVelocity } from "../velocity";
import type { TrainingDose } from "./fitnessFatigue";
import { DEFAULT_PLANNER_CONFIG, LEARNING_PRESCRIPTION, plan, prescriptionDose, type Plan, type PlannerConfig } from "./planner";
import { doseHooks, fitRepsAtCutoff, fittedRepsAtCutoff } from "./repsFit";
import { BanisterTrainee, MismatchedTrainee, Rng, sampleMismatchParams, sampleTrueParams, type SimulatedTrainee } from "./simulate";
import { buildSideModel, modelDays, sessionCutoff, todaysSession, type TodaySession } from "./trainingModel";

const SLOW = Boolean(import.meta.env.SLOW_TESTS);

type Policy = "follow" | "miss30" | "overshoot" | "fixed";
type Physiology = "banister" | "mismatch";

/** How a person's body turns a set's reps into doses: their own, not the app's setDoses. Per rep, by its true velocity loss. */
interface DoseMap {
  /** Stimulus of a rep up to `stimulusFlat` loss; past it, decaying by e every `stimulusDecay` of loss. */
  stimulusPerRep: number;
  stimulusFlat: number;
  stimulusDecay: number;
  /** Fatigue of a rep: fresh + gain × (loss / 0.4)^power. */
  fatigueFresh: number;
  fatigueGain: number;
  fatiguePower: number;
}

/** How a person does their sets. */
interface Execution {
  /** Mean fraction of the set's opening speed lost each rep, and its sd from set to set, as a fraction of it. */
  lossPerRep: number;
  lossJitter: number;
  /** Each later set of a session starts this fraction slower than the one before. */
  setDrop: number;
  /** Chance of doing one more rep after the stop cue, and of a second one after that. */
  pastCue: number;
  /** True velocity loss at which a rep fails. */
  failureLoss: number;
}

interface Person {
  body: SimulatedTrainee;
  dose: DoseMap;
  execution: Execution;
}

function drawPerson(physiology: Physiology, seed: number): Person {
  const rng = new Rng(1000 + seed);
  const body = physiology === "banister" ? new BanisterTrainee(sampleTrueParams(new Rng(seed)), new Rng(seed + 50)) : new MismatchedTrainee(sampleMismatchParams(new Rng(seed)), new Rng(seed + 50));
  return {
    body,
    // In units close to the app's logged doses (setDoses × DOSE_SCALE), but each a different shape.
    dose: {
      stimulusPerRep: rng.between(0.3, 0.55),
      stimulusFlat: rng.between(0.12, 0.3),
      stimulusDecay: rng.between(0.06, 0.2),
      fatigueFresh: rng.between(0.2, 0.4),
      fatigueGain: rng.between(0.4, 0.9),
      fatiguePower: rng.between(1.3, 3),
    },
    execution: {
      lossPerRep: rng.between(0.018, 0.045),
      lossJitter: 0.15,
      setDrop: rng.between(0.01, 0.05),
      pastCue: rng.between(0.2, 0.7),
      failureLoss: rng.between(0.45, 0.6),
    },
  };
}

function bodyDose(map: DoseMap, losses: readonly number[], failed: boolean): TrainingDose {
  let stimulus = 0;
  let fatigue = 0;
  for (const loss of [...losses, ...(failed ? [1] : [])]) {
    stimulus += map.stimulusPerRep * Math.exp(-Math.max(0, loss - map.stimulusFlat) / map.stimulusDecay);
    fatigue += map.fatigueFresh + map.fatigueGain * (loss / 0.4) ** map.fatiguePower;
  }
  return { stimulus, fatigue };
}

const LOAD = 12;

const rep = (velocity: number): RepVelocity => ({
  concentricMs: 60000 / velocity,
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

/** How the person decides to end a set: a rep or two after the app's stop cue, or on their own at a true velocity loss. */
type Stop = { kind: "cue" } | { kind: "own"; loss: number };

/** One set through the real SetTracker, cued at `cutoff`; returns the logged set and the body's dose. */
function performSet(person: Person, opening: number, cutoff: number, stop: Stop, sigma: number, start: number, rng: Rng): { logged: SetRecord; dose: TrainingDose } {
  const ex = person.execution;
  const tracker = new SetTracker("left");
  tracker.calibrated = true;
  tracker.cutoff = cutoff;
  const lossPerRep = Math.max(0.008, ex.lossPerRep * (1 + ex.lossJitter * rng.normal()));
  const losses: number[] = [];
  let extra: number | null = null;
  for (let i = 0; i < 60; i++) {
    const loss = lossPerRep * i;
    const t = start + i * 3000;
    if (loss >= ex.failureLoss) {
      const logged = tracker.addFailedRep(t)!;
      return { logged, dose: bodyDose(person.dose, losses, true) };
    }
    losses.push(loss);
    const measured = opening * (1 - loss) * (1 + sigma * rng.normal());
    const { stop: cued } = tracker.addRep(rep(Math.max(1, measured)), t, LOAD);
    if (stop.kind === "own") {
      if (loss >= stop.loss) break;
      continue;
    }
    if (extra === null && cued) extra = rng.uniform() < ex.pastCue ? (rng.uniform() < ex.pastCue ? 2 : 1) : 0;
    else if (extra !== null) extra -= 1;
    if (extra === 0) break;
  }
  return { logged: tracker.end()!, dose: bodyDose(person.dose, losses, false) };
}

interface RunOptions {
  physiology: Physiology;
  seed: number;
  policy: Policy;
  /** Per-rep camera noise, as a fraction of speed. */
  sigma: number;
  weeks: number;
}

/** A session the app planned for the day, and how it went. */
interface PlannedRow {
  day: number;
  cutoff: number;
  /** Whether the reps-to-cutoff fit was in use when it was planned. */
  fitted: boolean;
  /** Whether the plan was still in its learning phase, and whether it had found fatigue over the limit. */
  learning: boolean;
  overThreshold: boolean;
  /** Whether it was done, and done by stopping at the app's cue (not the person's own stopping point). */
  done: boolean;
  followed: boolean;
  /** Logged fatigue dose over planned, as the app's adherence line shows it (compareSession); null if not done. */
  doseRatio: number | null;
  /** The same against the planner's default reps-to-cutoff, as the plan was before the fit (audit A-05). */
  defaultRatio: number | null;
}

interface RunResult {
  /** Share of days from day 15 on with the true fatigue effect at or under the limit. */
  under: number;
  /** Highest true fatigue effect from day 15 on, over the limit. */
  peakOverLimit: number;
  /**
   * Longest run of days with no session planned while the person's true fatigue was at or under
   * the limit, so nothing called for rest: a lock-out.
   */
  lockOut: number;
  planned: PlannedRow[];
  /** Fitted reps at each cutoff the last three weeks' sets were cued at, over the mean reps logged there. */
  repsRatio: number | null;
  /** Fitted loss per rep over the person's true mean. */
  lossPerRepRatio: number | null;
}

const THRESHOLD = 0.15;
const WEEKDAYS = [1, 3, 5];
/** Monday 4 January 2027. */
const START = new Date(2027, 0, 4);
const dayAt = (d: number, hour: number) => new Date(START.getFullYear(), START.getMonth(), START.getDate() + d, hour);

/** One person, one policy, `weeks` weeks of the app's loop. */
function run(o: RunOptions): RunResult {
  const person = drawPerson(o.physiology, o.seed);
  const rng = new Rng(7 * o.seed + 3 + Math.round(1000 * o.sigma));
  const sets: SetRecord[] = [];
  const planned: PlannedRow[] = [];
  const fatigue: number[] = [];
  const plannedDays = new Set<number>();
  const limit = THRESHOLD * person.body.baseline;
  const days = o.weeks * 7;
  for (let d = 0; d < days; d++) {
    const now = dayAt(d, 8);
    const day = dayKey(now.getTime());
    const trainingDay = WEEKDAYS.includes(now.getDay());
    fatigue.push(person.body.fatigueEffect);

    // What updatePlans does before the day's first set.
    const hooks = doseHooks(sets, "left");
    const config: PlannerConfig = { ...DEFAULT_PLANNER_CONFIG, fatigueThreshold: THRESHOLD, trainingWeekdays: WEEKDAYS, ...hooks };
    const fitted = hooks.lossAtCutoff !== undefined;
    const firstEver = sets.length === 0;
    let today: TodaySession | null = null;
    let record: PlannedSession | null = null;
    let sidePlan: Plan | null = null;
    if (trainingDay && !firstEver) {
      const model = buildSideModel(sets, "left", now);
      sidePlan = plan({ model: model.model, startWeekday: model.startDate.getDay(), recentWeeklyDose: model.recentWeeklyDose, learning: model.learning }, config);
      today = todaysSession(null, model, sidePlan, 0, now);
      record = today ? plannedSession(today, "left", model, config.repsAtCutoff, config.lossAtCutoff) : null;
    }

    // What the person does. On the very first training day there is no plan yet, and everyone
    // trains as usual: 3 sets at the default cue.
    let sessionSets = 0;
    let stop: Stop = { kind: "cue" };
    if (firstEver && trainingDay) sessionSets = LEARNING_PRESCRIPTION.sets;
    else if (o.policy === "follow" && today) sessionSets = today.sets;
    else if (o.policy === "miss30" && today && rng.uniform() >= 0.3) sessionSets = today.sets;
    else if (o.policy === "overshoot" && today) [sessionSets, stop] = [5, { kind: "own", loss: 0.4 }];
    else if (o.policy === "fixed" && trainingDay) [sessionSets, stop] = [3, { kind: "own", loss: 0.25 }];

    const dose = { stimulus: 0, fatigue: 0 };
    const start = dayAt(d, 18).getTime();
    const opening = sessionSets > 0 ? person.body.measure() : 0;
    for (let k = 0; k < sessionSets; k++) {
      const set = performSet(person, opening * (1 - person.execution.setDrop * k), sessionCutoff(today, k, DEFAULT_SET_CONFIG.defaultCutoff), stop, o.sigma, start + k * 180000, rng);
      sets.push(set.logged);
      dose.stimulus += set.dose.stimulus;
      dose.fatigue += set.dose.fatigue;
    }
    if (today && record && sidePlan) {
      plannedDays.add(d);
      const done = sessionSets > 0 ? modelDays(sets, "left").find((m) => m.day === day) : undefined;
      const doseRatio = done ? compareSession(record, done, sessionSets).doseRatio : null;
      const defaultRatio = done ? done.dose.fatigue / prescriptionDose(record.prescription).fatigue : null;
      planned.push({ day: d, cutoff: today.cutoff, fitted, learning: sidePlan.learning, overThreshold: sidePlan.overThreshold, done: !!done, followed: !!done && stop.kind === "cue", doseRatio, defaultRatio });
    }
    person.body.step(dose);
  }

  let lockOut = 0;
  let run = 0;
  for (let d = 0; d < days; d++) {
    run = plannedDays.has(d) || fatigue[d] > limit ? 0 : run + 1;
    lockOut = Math.max(lockOut, run);
  }

  const fit = fitRepsAtCutoff(sets, "left");
  const lateStart = dayAt(days - 21, 0).getTime();
  const byCutoff = new Map<number, number[]>();
  for (const s of sets) {
    if (s.startedAt < lateStart || s.cutoff === undefined || s.failed || s.reps.length < 3) continue;
    byCutoff.set(s.cutoff, [...(byCutoff.get(s.cutoff) ?? []), s.reps.length]);
  }
  const ratios = fit ? [...byCutoff].map(([cutoff, reps]) => fittedRepsAtCutoff(fit, cutoff) / average(reps)) : [];
  const late = fatigue.slice(14);
  return {
    under: late.filter((f) => f <= limit).length / late.length,
    peakOverLimit: Math.max(...late) / limit,
    lockOut,
    planned,
    repsRatio: ratios.length ? average(ratios) : null,
    lossPerRepRatio: fit ? fit.lossPerRep / person.execution.lossPerRep : null,
  };
}

const average = (values: readonly number[]): number => values.reduce((a, b) => a + b, 0) / values.length;
const median = (values: readonly number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

interface Case {
  physiology: Physiology;
  sigma: number;
  policy: Policy;
}

/** Results of one case over the seeds, as the checks read them. */
interface Summary extends Case {
  runs: RunResult[];
  under: number;
  minUnder: number;
  peak: number;
  maxPeak: number;
  maxLockOut: number;
  /** Planned sessions a run, and those done. */
  planned: number;
  done: number;
  /**
   * Median logged ÷ planned fatigue dose over the seeds' sessions done at the cue once the fit was
   * in use, over the last three weeks only (once the fit has the plan's own cutoffs), and the
   * same against the default rule.
   */
  doseRatio: number;
  lateDoseRatio: number;
  defaultRatio: number;
  /** Median logged ÷ planned over every planned session done, cue or not: what the adherence line shows. */
  adherenceRatio: number;
  repsRatio: number;
  lossPerRepRatio: number;
  /** Planned sessions the learning phase prescribed although the plan had found fatigue over the limit. */
  learningOverLimit: number;
}

function summarise(c: Case, runs: RunResult[]): Summary {
  const rows = runs.flatMap((r) => r.planned);
  const known = (values: (number | null)[]) => values.filter((v): v is number => v !== null);
  const followed = rows.filter((r) => r.followed && r.fitted && !r.learning);
  return {
    ...c,
    runs,
    under: average(runs.map((r) => r.under)),
    minUnder: Math.min(...runs.map((r) => r.under)),
    peak: average(runs.map((r) => r.peakOverLimit)),
    maxPeak: Math.max(...runs.map((r) => r.peakOverLimit)),
    maxLockOut: Math.max(...runs.map((r) => r.lockOut)),
    planned: rows.length / runs.length,
    done: rows.filter((r) => r.done).length / runs.length,
    doseRatio: followed.length ? median(known(followed.map((r) => r.doseRatio))) : NaN,
    lateDoseRatio: followed.some((r) => r.day >= WEEKS * 7 - 21) ? median(known(followed.filter((r) => r.day >= WEEKS * 7 - 21).map((r) => r.doseRatio))) : NaN,
    defaultRatio: followed.length ? median(known(followed.map((r) => r.defaultRatio))) : NaN,
    adherenceRatio: rows.some((r) => r.done && !r.learning) ? median(known(rows.filter((r) => !r.learning).map((r) => r.doseRatio))) : NaN,
    repsRatio: average(known(runs.map((r) => r.repsRatio))),
    lossPerRepRatio: average(known(runs.map((r) => r.lossPerRepRatio))),
    learningOverLimit: rows.filter((r) => r.learning && r.overThreshold).length / runs.length,
  };
}

const SEEDS = [1, 2, 3];
const WEEKS = 8;
const CASES: Case[] = (["banister", "mismatch"] as const).flatMap((physiology) => [
  ...(["follow", "miss30", "overshoot", "fixed"] as const).map((policy) => ({ physiology, sigma: 0.03, policy })),
  ...(["follow", "miss30"] as const).map((policy) => ({ physiology, sigma: 0.08, policy })),
]);

const f = (v: number, n = 2) => (Number.isFinite(v) ? v.toFixed(n) : "—");
const table = (summaries: readonly Summary[]) =>
  [
    "user      σ    policy     under (min)  peak/limit (max)  lock-out  planned done  logged÷planned fit, last 3 wk (default)  adherence  fit reps÷done  loss/rep fit÷true  learning over limit",
    ...summaries.map((s) =>
      [
        s.physiology.padEnd(9),
        f(s.sigma).padEnd(4),
        s.policy.padEnd(10),
        `${f(s.under)} (${f(s.minUnder)})`.padEnd(12),
        `${f(s.peak)} (${f(s.maxPeak)})`.padEnd(17),
        String(s.maxLockOut).padEnd(9),
        f(s.planned, 1).padEnd(7),
        f(s.done, 1).padEnd(4),
        `${f(s.doseRatio)}, ${f(s.lateDoseRatio)} (${f(s.defaultRatio)})`.padEnd(39),
        f(s.adherenceRatio).padEnd(10),
        f(s.repsRatio).padEnd(14),
        f(s.lossPerRepRatio).padEnd(18),
        f(s.learningOverLimit, 1),
      ].join(" "),
    ),
  ].join("\n");

describe.skipIf(!SLOW)("closed loop through the app's log, model and planner (slow)", () => {
  let summaries: Summary[] = [];
  const get = (policy: Policy, physiology: Physiology, sigma: number) => summaries.find((s) => s.policy === policy && s.physiology === physiology && s.sigma === sigma)!;
  const where = (pred: (s: Summary) => boolean) => summaries.filter(pred);

  beforeAll(() => {
    summaries = CASES.map((c) => summarise(c, SEEDS.map((seed) => run({ ...c, seed, weeks: WEEKS }))));
    console.log(table(summaries));
  }, 600000);

  it("never locks anyone out: no 21-day run without a planned session while fatigue is under the limit", () => {
    // The fixed user trains on every training day whatever the plan says, so the plan, which
    // counts their sessions, keeps pushing the next one back: that is the plan answering
    // non-adherence, not a lock-out, and is not checked.
    for (const s of where((s) => s.policy !== "fixed")) expect(s.maxLockOut, `${s.physiology} σ=${s.sigma} ${s.policy}`).toBeLessThan(21);
  });

  it("keeps fatigue near the limit for people who follow the plan, and bounded when they don't", () => {
    // Following: the filter's own physiology stays under the limit about as often as the 95%
    // bound promises. The mismatched one (fast fatigue, Busso gain) is let through more often,
    // which a fast fatigue compartment is for (audit A-08, phase 3.1).
    for (const sigma of [0.03, 0.08]) {
      expect(get("follow", "banister", sigma).minUnder).toBeGreaterThanOrEqual(0.9);
      expect(get("follow", "mismatch", sigma).under).toBeGreaterThanOrEqual(0.8);
    }
    // The bounds sit above the worst seed seen: they catch a loop that lets fatigue run away, not
    // noise. Under overshoot and fixed the person ignores the plan, so only the size is bounded.
    const bounds: Record<Policy, number> = { follow: 1.8, miss30: 2.6, fixed: 3, overshoot: 6 };
    for (const s of summaries) expect(s.maxPeak, `${s.physiology} σ=${s.sigma} ${s.policy}`).toBeLessThanOrEqual(bounds[s.policy]);
  });

  it("fits each person's reps-to-cutoff: reps at the cued cutoffs within 15%, loss per rep close to theirs", () => {
    for (const s of where((s) => s.policy === "follow" || s.policy === "miss30")) {
      const label = `${s.physiology} σ=${s.sigma} ${s.policy}`;
      expect(Math.abs(s.repsRatio - 1), `${label} reps`).toBeLessThanOrEqual(0.15);
      // The stop cue ends a set sooner when noise makes its line read steep, so the sets the fit
      // sees read steeper than the person is: a few percent at 3% rep noise, up to about 30% for
      // short 10% sets at 8% (sets.ts velocityFit on cue-ended sets). The reps and the dose,
      // fitted against that same reading, still agree with what is logged.
      expect(Math.abs(s.lossPerRepRatio - 1), `${label} loss/rep`).toBeLessThanOrEqual(s.sigma <= 0.03 ? 0.1 : 0.3);
    }
  });

  it("plans the dose people do once the fit is in use: logged ÷ planned near 1, and closer than the default rule", () => {
    for (const s of where((s) => s.policy === "follow" || s.policy === "miss30")) {
      const label = `${s.physiology} σ=${s.sigma} ${s.policy}`;
      expect(Math.abs(s.lateDoseRatio - 1), `${label} last 3 weeks`).toBeLessThanOrEqual(0.15);
      expect(Math.abs(s.doseRatio - 1), label).toBeLessThanOrEqual(0.2);
      expect(Math.abs(s.doseRatio - 1), label).toBeLessThan(Math.abs(s.defaultRatio - 1));
    }
  });

  it("shows an overshooting person's adherence as well over plan", () => {
    // describeAdherence warns at 1.5× the planned volume.
    for (const physiology of ["banister", "mismatch"] as const) expect(get("overshoot", physiology, 0.03).adherenceRatio).toBeGreaterThanOrEqual(1.5);
  });
});
