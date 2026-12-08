import { describe, expect, it } from "vitest";
import { referenceLoad } from "../history";
import { SetTracker, setDoses, type SetRecord } from "../sets";
import type { RepVelocity } from "../velocity";
import { DEFAULT_PLANNER_CONFIG, DOSE_SCALE, defaultRepsAtCutoff, plan, plannedDose, type Prescription } from "./planner";
import { MIN_FIT_SETS, doseHooks, fitRepsAtCutoff, fittedLossAtCutoff, fittedRepsAtCutoff } from "./repsFit";
import { Rng } from "./simulate";
import { buildSideModel } from "./trainingModel";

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

/** A simulated user: how fast they slow down, how noisy each rep reads, and how many reps they do past the stop cue. */
interface User {
  lossPerRep: number;
  noise: number;
  pastCue: number;
  /** If set, reps past the cue vary from set to set instead: one more with this chance, and a second with it again. */
  pastCueChance?: number;
}

/** One set through the real SetTracker, the stop cue at `cutoff`. */
function performSet(user: User, cutoff: number, start: number, rng: Rng, load = 12): SetRecord {
  const tracker = new SetTracker("right");
  tracker.calibrated = true;
  tracker.cutoff = cutoff;
  const pastCue = user.pastCueChance === undefined ? user.pastCue : rng.uniform() < user.pastCueChance ? (rng.uniform() < user.pastCueChance ? 2 : 1) : 0;
  let extra = -1;
  for (let i = 0; i < 80 && extra < pastCue; i++) {
    const velocity = 300 * Math.max(0.05, 1 - user.lossPerRep * i) * (1 + user.noise * rng.normal());
    const { stop } = tracker.addRep(rep(velocity), start + i * 3000, load);
    if (extra >= 0 || stop) extra += 1;
  }
  return tracker.end()!;
}

const DAY = 86400000;
/** Monday 4 January 2027, at noon local time. */
const MONDAY = new Date(2027, 0, 4, 12).getTime();

/** `sessions` sessions on Mon/Wed/Fri of `sets` sets each at `cutoff`. */
function logSessions(user: User, sessions: number, sets: number, cutoff: number, rng: Rng): SetRecord[] {
  const offsets = [0, 2, 4];
  return Array.from({ length: sessions }, (_, s) => MONDAY + (7 * Math.floor(s / 3) + offsets[s % 3]) * DAY).flatMap((day) =>
    Array.from({ length: sets }, (_, k) => performSet(user, cutoff, day + k * 180000, rng)),
  );
}

/** What the model logs for a session: the sets' doses against the reference load, times DOSE_SCALE. */
const loggedFatigue = (sets: readonly SetRecord[], reference: number | null) => sets.reduce((sum, set) => sum + setDoses(set, reference).fatigue, 0) * DOSE_SCALE;

/** The mean dose the user really gets from `p`, over several sessions. */
function realisedFatigue(user: User, p: Prescription, reference: number | null, rng: Rng, sessions = 6): number {
  let total = 0;
  for (let s = 0; s < sessions; s++) total += loggedFatigue(Array.from({ length: p.sets }, (_, k) => performSet(user, p.cutoff, k * 180000, rng)), reference);
  return total / sessions;
}

const slowFader: User = { lossPerRep: 0.02, noise: 0.02, pastCue: 0 };

describe("reps-to-cutoff fitted from the log (audit A-05)", () => {
  it("keeps the default with too few usable sets", () => {
    const rng = new Rng(1);
    const sets = logSessions(slowFader, 1, MIN_FIT_SETS - 1, 0.25, rng);
    expect(fitRepsAtCutoff(sets, "right")).toBeNull();
    const hooks = doseHooks(sets, "right");
    expect(hooks.repsAtCutoff).toBe(defaultRepsAtCutoff);
    expect(plannedDose({ sets: 3, cutoff: 0.25 }, hooks)).toEqual(plannedDose({ sets: 3, cutoff: 0.25 }, DEFAULT_PLANNER_CONFIG));
  });

  it("ignores sets without a stop cue, failed sets, and sets far from the usual load", () => {
    const rng = new Rng(2);
    const good = logSessions(slowFader, 1, 2, 0.25, rng);
    const noCue = logSessions(slowFader, 1, 3, 0.25, rng).map(({ cutoff: _cutoff, ...set }) => set);
    const failed = logSessions(slowFader, 1, 3, 0.25, rng).map((set) => ({ ...set, failed: true, velocityLoss: 1 }));
    const heavy = [...good, ...good, ...good].map((set, i) => ({ ...set, startedAt: set.startedAt + 1000 + i, load: 30 }));
    // Without the cueless and failed sets, two are too few; with the heavy sets as the usual load, only those six are fitted.
    expect(fitRepsAtCutoff([...good, ...noCue, ...failed], "right")).toBeNull();
    expect(fitRepsAtCutoff([...good, ...heavy], "right")?.sets).toBe(6);
    expect(fitRepsAtCutoff([...good, ...good, ...good], "left")).toBeNull();
  });

  it("finds a user's loss per rep and the stop cue's overshoot", () => {
    const rng = new Rng(3);
    const fit = fitRepsAtCutoff(logSessions(slowFader, 6, 3, 0.25, rng), "right")!;
    expect(fit.lossPerRep).toBeCloseTo(0.02, 2);
    // The cue needs two reps in a row past the cutoff: the line crosses 25% at rep 13.5, the set ends at rep 15.
    expect(fit.extraReps).toBeGreaterThan(0.5);
    expect(fit.extraReps).toBeLessThan(2.5);
    expect(fittedRepsAtCutoff(fit, 0.25)).toBeGreaterThanOrEqual(14);
    expect(fittedLossAtCutoff(fit, 0.25)).toBeGreaterThan(0.26);
    // Going two reps past the cue shows up as two more extra reps.
    const keen = fitRepsAtCutoff(logSessions({ ...slowFader, pastCue: 2 }, 6, 3, 0.25, new Rng(3)), "right")!;
    expect(keen.extraReps - fit.extraReps).toBeCloseTo(2, 0);
  });

  it("predicts the dose a user who does more reps than assumed really does, at the logged cutoff and at others", () => {
    const rng = new Rng(4);
    const log = logSessions(slowFader, 6, 3, 0.25, rng);
    const reference = referenceLoad(log);
    const hooks = doseHooks(log, "right");
    // Within 10% at the cutoff logged; within 15% at cutoffs never logged, read off the same line
    // (short noisy sets overshoot the cue by a little more than long ones).
    for (const [cutoff, tolerance] of [
      [0.1, 0.15],
      [0.25, 0.1],
      [0.4, 0.15],
    ]) {
      const p = { sets: 3, cutoff };
      const ratio = plannedDose(p, hooks).fatigue / realisedFatigue(slowFader, p, reference, rng);
      expect(Math.abs(ratio - 1)).toBeLessThan(tolerance);
    }
    // The default assumes far fewer reps: at 25% it underrates the session by well over a quarter.
    const p = { sets: 3, cutoff: 0.25 };
    expect(realisedFatigue(slowFader, p, reference, rng) / plannedDose(p, DEFAULT_PLANNER_CONFIG).fatigue).toBeGreaterThan(1.3);
  });

  it("gives plans whose predicted dose matches what the user then does", () => {
    const rng = new Rng(5);
    const user: User = { lossPerRep: 0.018, noise: 0.03, pastCue: 1 };
    const log = logSessions(user, 9, 3, 0.25, rng);
    const reference = referenceLoad(log);
    const hooks = doseHooks(log, "right");
    const config = { ...DEFAULT_PLANNER_CONFIG, repsAtCutoff: hooks.repsAtCutoff, lossAtCutoff: hooks.lossAtCutoff };
    const side = buildSideModel(log, "right", new Date(MONDAY + 21 * DAY));
    const result = plan({ model: side.model, startWeekday: side.startDate.getDay(), recentWeeklyDose: side.recentWeeklyDose, learning: side.learning }, config);
    expect(result.next).not.toBeNull();
    const prescription = result.next!.prescription;
    const done = realisedFatigue(user, prescription, reference, rng);
    expect(plannedDose(prescription, config).fatigue / done).toBeGreaterThan(0.9);
    expect(plannedDose(prescription, config).fatigue / done).toBeLessThan(1.1);
    expect(done / plannedDose(prescription, DEFAULT_PLANNER_CONFIG).fatigue).toBeGreaterThan(1.2);
    // The plan's own first-week dose is counted with the fitted doses.
    const firstWeek = result.best.candidate.days.slice(0, 7).reduce((sum, day) => sum + (day ? plannedDose(day, config).fatigue : 0), 0);
    expect(result.best.firstWeekDose).toBeCloseTo(firstWeek);
  });

  it("predicts a cutoff from the sets logged at it once there are enough, not from a line fitted mostly at another", () => {
    // How far past the cue this user goes varies from set to set (0, 1 or 2 reps). The line's
    // median overshoot misses the long sets, which weigh most on short 10% sets.
    const user: User = { lossPerRep: 0.03, noise: 0.03, pastCue: 0, pastCueChance: 0.5 };
    const rng = new Rng(8);
    const learning = logSessions(user, 6, 3, 0.25, rng);
    const atTen = logSessions(user, 3, 3, 0.1, rng).map((set) => ({ ...set, startedAt: set.startedAt + 21 * DAY, endedAt: set.endedAt + 21 * DAY }));
    const log = [...learning, ...atTen];
    const fit = fitRepsAtCutoff(log, "right")!;
    expect(fit.atCutoff.size).toBe(2);
    const reference = referenceLoad(log);
    const p = { sets: 3, cutoff: 0.1 };
    const done = realisedFatigue(user, p, reference, rng, 40);
    expect(Math.abs(plannedDose(p, doseHooks(log, "right")).fatigue / done - 1)).toBeLessThan(0.1);
    // Read off the 25% sets' line alone, the same sessions come out well under what is done.
    expect(plannedDose(p, doseHooks(learning, "right")).fatigue / done).toBeLessThan(0.9);
  });

  it("caps the predicted reps at the reps the user says they could do", () => {
    const rng = new Rng(6);
    const log = logSessions(slowFader, 2, 3, 0.25, rng);
    // Every set ended with one rep in reserve: about 16 reps is all this user has.
    const withRir = log.map((set) => ({ ...set, rir: 1 }));
    const fit = fitRepsAtCutoff(withRir, "right")!;
    expect(fit.repsToFailure).toBeCloseTo(log[0].reps.length + 1, -1);
    expect(fittedRepsAtCutoff(fit, 0.4)).toBeLessThanOrEqual(fit.repsToFailure!);
    expect(fittedRepsAtCutoff(fitRepsAtCutoff(log, "right")!, 0.4)).toBeGreaterThan(fit.repsToFailure!);
    // "4 or more" says nothing about where failure is.
    expect(fitRepsAtCutoff(log.map((set) => ({ ...set, rir: 4 })), "right")!.repsToFailure).toBeNull();
  });
});
