/**
 * How long the user's sets really last at a velocity-loss cutoff, fitted from their own log
 * (audit A-05), so the doses the planner assumes are the doses the user does.
 *
 * The planner's default, `defaultRepsAtCutoff` (4 + 20 × cutoff reps, ending at the cutoff),
 * is the same for everyone and ignores the stop cue, which needs two reps in a row past the
 * cutoff: a user who loses 2% a rep does about 15 reps at a 25% cutoff where 9 were assumed, so
 * the plan underrates every session by 1.1-1.9×.
 *
 * The fit has two numbers, both medians so a few odd sets don't move them:
 *
 * - loss per rep: how much of the set's opening speed each rep loses, from the same fitted line
 *   through each set's reps that sets.ts reads velocity loss from;
 * - extra reps: how many reps a set runs past the rep where the line crosses its cutoff, the
 *   stop cue's overshoot plus however far the user goes past the cue (negative if they stop
 *   early).
 *
 * A set at cutoff c then lasts 1 + c / loss per rep + extra reps, and ends at that many reps'
 * worth of loss. Sets logged at one cutoff therefore predict the others, on the assumption that
 * speed falls about linearly through a set: in simulation (repsFit.test.ts) the predicted session
 * dose is within 10% of what is done at the cutoff logged, and within 15% at cutoffs never
 * logged, where short, noisy sets overshoot the cue a little more.
 *
 * The line is only as good as its two medians, though. How far a user goes past the cue varies
 * from set to set, and the median overshoot misses the sets that run long, which weigh most on
 * short sets: with the log mostly at the learning sessions' 25%, the line underrated the plan's
 * 10% sessions by 10-15% in simulation, more with noisy reps (closedLoop.slow.test.ts). So once
 * MIN_FIT_SETS sets have been logged at a cutoff, that cutoff is predicted from them alone: the
 * mean of their reps and of their final velocity loss, read the same way as the logged doses. The
 * mean, not the median, since a session's dose adds up its sets, and at a low cutoff noise makes
 * a few sets run long. The line still predicts cutoffs with fewer sets.
 *
 * Where the user has tapped reps in reserve (sets.ts `rir`), reps plus reps in reserve is how
 * many they could have done; a set that ended in a failed rep had none left. The median of those
 * caps the predicted reps, since no set can run past failure. "4 or more" says too little to use.
 *
 * Only sets whose stop cue was showing (they carry a `cutoff`), that did not end in a failed rep,
 * with at least three reps and at about the user's usual load, are fitted: the planner's
 * prescriptions are at the usual load. With fewer than MIN_FIT_SETS of them, the planner keeps
 * its default.
 */

import { referenceLoad } from "../history";
import { RIR_MAX, velocityFit, type SetRecord } from "../sets";
import { defaultRepsAtCutoff, type PlannerConfig } from "./planner";

/** Fitted sets needed before the user's own numbers replace the default. */
export const MIN_FIT_SETS = 3;
/** Sets with reps in reserve (or a failed rep) needed before they cap the predicted reps. */
export const MIN_FAILURE_SETS = 2;
/** A set's load counts as the usual load within this fraction of it. */
const LOAD_TOLERANCE = 0.1;
/** Below this loss per rep, sets barely slow down and a cutoff's reps can't be predicted from them. */
const MIN_LOSS_PER_REP = 0.005;
/** Fewest and most reps a predicted set can have. */
const MIN_REPS = 3;
const MAX_REPS = 60;

export interface RepsFit {
  /** Fraction of the opening speed lost each rep. */
  lossPerRep: number;
  /** Reps past the rep that crosses the cutoff before the set ends: the stop cue's overshoot. */
  extraReps: number;
  /** Reps the user could do before failing, from reps in reserve and failed sets; null if too few say. */
  repsToFailure: number | null;
  /** Sets the fit is from. */
  sets: number;
  /**
   * Per cutoff with at least MIN_FIT_SETS fitted sets (keyed by cutoffKey): the mean reps of
   * those sets and their mean final velocity loss.
   */
  atCutoff: ReadonlyMap<number, { reps: number; loss: number }>;
}

/** A cutoff as a map key, so the same cutoff read back from storage finds its sets. */
const cutoffKey = (cutoff: number): number => Math.round(cutoff * 1000);

const median = (values: readonly number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const mean = (values: readonly number[]): number => values.reduce((sum, v) => sum + v, 0) / values.length;

/** One side's reps-to-cutoff, or null while its log has too few usable sets. */
export function fitRepsAtCutoff(sets: readonly SetRecord[], side: SetRecord["side"]): RepsFit | null {
  const own = sets.filter((set) => set.side === side);
  const reference = referenceLoad(own);
  const atUsualLoad = (set: SetRecord) => set.load === null || reference === null || Math.abs(set.load / reference - 1) <= LOAD_TOLERANCE;
  const usable = own.filter((set) => atUsualLoad(set) && set.cutoff !== undefined && !set.failed && set.reps.length >= MIN_REPS);
  const fitted = usable.flatMap((set) => {
    const line = velocityFit(set.reps);
    return line && line.intercept > 0 ? [{ set, lossPerRep: -line.slope / line.intercept }] : [];
  });
  if (fitted.length < MIN_FIT_SETS) return null;
  const lossPerRep = median(fitted.map((f) => f.lossPerRep));
  if (!(lossPerRep >= MIN_LOSS_PER_REP)) return null;
  // Against the pooled loss per rep, so a set that barely slowed can't blow up its crossing rep.
  const extraReps = median(fitted.map(({ set }) => set.reps.length - 1 - set.cutoff! / lossPerRep));
  const capacities = own
    .filter(atUsualLoad)
    .flatMap((set) => (set.failed ? [set.reps.length] : set.rir !== undefined && set.rir < RIR_MAX ? [set.reps.length + set.rir] : []));
  const repsToFailure = capacities.length >= MIN_FAILURE_SETS ? median(capacities) : null;
  const byCutoff = new Map<number, SetRecord[]>();
  for (const { set } of fitted) byCutoff.set(cutoffKey(set.cutoff!), [...(byCutoff.get(cutoffKey(set.cutoff!)) ?? []), set]);
  const atCutoff = new Map(
    [...byCutoff]
      .filter(([, logged]) => logged.length >= MIN_FIT_SETS)
      .map(([key, logged]) => [key, { reps: mean(logged.map((set) => set.reps.length)), loss: mean(logged.map((set) => set.velocityLoss)) }] as const),
  );
  return { lossPerRep, extraReps, repsToFailure, sets: fitted.length, atCutoff };
}

/** Reps a set stopped at `cutoff` lasts, by the fit: the sets logged at that cutoff if there are enough, otherwise the line. */
export function fittedRepsAtCutoff(fit: RepsFit, cutoff: number): number {
  const logged = fit.atCutoff.get(cutoffKey(cutoff));
  const reps = Math.round(logged ? logged.reps : 1 + cutoff / fit.lossPerRep + fit.extraReps);
  return Math.max(MIN_REPS, Math.min(reps, fit.repsToFailure ?? MAX_REPS, MAX_REPS));
}

/** Velocity loss a set stopped at `cutoff` ends at, by the fit. */
export function fittedLossAtCutoff(fit: RepsFit, cutoff: number): number {
  const logged = fit.atCutoff.get(cutoffKey(cutoff));
  if (logged && fittedRepsAtCutoff(fit, cutoff) === Math.round(logged.reps)) return Math.min(1, logged.loss);
  return Math.min(1, (fittedRepsAtCutoff(fit, cutoff) - 1) * fit.lossPerRep);
}

/**
 * The planner's dose hooks for one side: the user's own reps-to-cutoff and final loss once the
 * log has enough sets, otherwise the defaults (`defaultRepsAtCutoff`, ending at the cutoff).
 */
export function doseHooks(sets: readonly SetRecord[], side: SetRecord["side"]): Pick<PlannerConfig, "repsAtCutoff" | "lossAtCutoff"> {
  const fit = fitRepsAtCutoff(sets, side);
  if (!fit) return { repsAtCutoff: defaultRepsAtCutoff, lossAtCutoff: undefined };
  return { repsAtCutoff: (cutoff) => fittedRepsAtCutoff(fit, cutoff), lossAtCutoff: (cutoff) => fittedLossAtCutoff(fit, cutoff) };
}
