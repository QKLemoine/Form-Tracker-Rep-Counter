// Groups one side's reps into sets and measures fatigue within each set as velocity loss: how much
// slower the latest rep's concentric phase was than the set's best opening rep. Velocity loss is the
// standard way to see how close a set has come to failure without going there, and it is also what
// the planner prescribes ("stop the set at 20% velocity loss").
//
// The set's training doses (setDoses) are what the fitness-fatigue model takes as its input. How
// much stimulus and fatigue a set causes is not something the camera can measure. setDoses is an
// explicit assumption, documented below, which can be changed in one place.

import type { TrainingDose } from "./model/fitnessFatigue";
import type { RepVelocity } from "./velocity";

export interface RepRecord {
  /** When the rep finished, in ms on the caller's clock. */
  t: number;
  /** Mean concentric velocity, degrees per second. */
  velocity: number;
  concentricMs: number;
  romDegrees: number;
}

export interface SetRecord {
  side: "left" | "right";
  /** First and last rep, in ms on the caller's clock (the page uses Date.now()). */
  startedAt: number;
  endedAt: number;
  /** Weight in kg, or null if none was entered. */
  load: number | null;
  reps: RepRecord[];
  /** Velocity loss of the last rep, 0-1. */
  velocityLoss: number;
}

export interface SetConfig {
  /** A set ends once this long has passed with no rep. */
  setGapMs: number;
  /** Velocity loss, 0-1, at which the set should stop, unless a plan sets another. */
  defaultCutoff: number;
  /** Reps in a row at or over the cutoff before the stop cue shows, so one slow misread rep can't end a set. */
  cueReps: number;
}

export const DEFAULT_SET_CONFIG: SetConfig = { setGapMs: 25000, defaultCutoff: 0.25, cueReps: 2 };

/** The fastest of a set's first two reps: the baseline its later reps are compared with. */
export function baselineVelocity(reps: readonly { velocity: number }[]): number | null {
  if (reps.length === 0) return null;
  return Math.max(...reps.slice(0, 2).map((rep) => rep.velocity));
}

/** Each rep's velocity loss against the set's baseline, 0-1, never negative. */
export function velocityLosses(reps: readonly { velocity: number }[]): number[] {
  const best = baselineVelocity(reps);
  if (!best) return reps.map(() => 0);
  return reps.map((rep) => Math.max(0, (best - rep.velocity) / best));
}

/** Velocity loss at which a rep's stimulus weight reaches its full value. */
const STIMULUS_FULL_LOSS = 0.2;
/** Velocity loss at which a rep's fatigue weight reaches its full value. */
const FATIGUE_FULL_LOSS = 0.4;
/** Fatigue weight of a rep at full speed, and of a rep at or past FATIGUE_FULL_LOSS. */
const FATIGUE_FRESH_WEIGHT = 0.4;
const FATIGUE_FULL_WEIGHT = 1.6;

/**
 * Training doses of one set: what it adds to adaptation (stimulus) and to fatigue. Every rep
 * counts load / reference load (1 without a load or reference load), weighted by how slow it was
 * against the set's best:
 *
 * - stimulus: from 0.5 for a rep at full speed up to 1 for a rep 20% or more slower. Reps past
 *   that add stimulus at the same rate, with no extra credit for grinding.
 * - fatigue: from 0.4 at full speed up to 1.6 for a rep 40% or more slower, so the last reps of
 *   a long set cost far more fatigue than they add stimulus. At the default 25% cutoff a set's
 *   two doses come out about equal, so the model's priors (about 10 units a session) fit both.
 *   Stopping at 10% costs about 0.88 units of fatigue per unit of stimulus; at 40%, about 1.16.
 *
 * The shape, not the exact numbers, is what the evidence supports. Stopping squat sets at 20%
 * velocity loss gave the same strength gains as 40% with 40% fewer reps (Pareja-Blanco et al.
 * 2017, doi:10.1111/sms.12678), and velocity loss tracks metabolic stress (Sánchez-Medina and
 * González-Badillo 2011, doi:10.1249/MSS.0b013e318213f880). The weights themselves are
 * assumptions. The model learns how strongly each dose affects the user, so only the doses'
 * relative size between sets, and the stimulus-to-fatigue ratio across set lengths, matter.
 */
export function setDoses(set: { reps: readonly { velocity: number }[]; load: number | null }, referenceLoad: number | null): TrainingDose {
  const loadRatio = set.load && referenceLoad ? set.load / referenceLoad : 1;
  let stimulus = 0;
  let fatigue = 0;
  for (const loss of velocityLosses(set.reps)) {
    stimulus += loadRatio * (0.5 + 0.5 * Math.min(1, loss / STIMULUS_FULL_LOSS));
    fatigue += loadRatio * (FATIGUE_FRESH_WEIGHT + (FATIGUE_FULL_WEIGHT - FATIGUE_FRESH_WEIGHT) * Math.min(1, loss / FATIGUE_FULL_LOSS));
  }
  return { stimulus, fatigue };
}

export interface RepUpdate {
  /** Velocity loss of this rep, 0-1. */
  velocityLoss: number;
  /** True once `cueReps` reps in a row have reached the cutoff: time to stop the set. */
  stop: boolean;
  /** The previous set, if this rep came after a long enough gap to start a new one and tick() had not yet ended it. */
  ended: SetRecord | null;
}

/** One side's sets. Feed it each completed rep and call tick() every frame so a set ends after a gap. */
export class SetTracker {
  private current: SetRecord | null = null;
  /** Velocity loss, 0-1, at which the stop cue shows. */
  cutoff: number;

  constructor(
    private readonly side: "left" | "right",
    private readonly config: SetConfig = DEFAULT_SET_CONFIG,
  ) {
    this.cutoff = config.defaultCutoff;
  }

  /** The set in progress, if any. */
  get set(): Readonly<SetRecord> | null {
    return this.current;
  }

  /** Add a completed rep, starting a set if none is open. `load` is the weight in kg at the time, or null. */
  addRep(velocity: RepVelocity, t: number, load: number | null): RepUpdate {
    // A rep with a non-finite figure is left out: stored, it would make the whole set unreadable.
    const { meanConcentricVelocity, concentricMs, romDegrees } = velocity;
    if (![t, meanConcentricVelocity, concentricMs, romDegrees].every(Number.isFinite)) {
      return { velocityLoss: this.current?.velocityLoss ?? 0, stop: false, ended: null };
    }
    const ended = this.tick(t);
    this.current ??= { side: this.side, startedAt: t, endedAt: t, load, reps: [], velocityLoss: 0 };
    this.current.reps.push({ t, velocity: velocity.meanConcentricVelocity, concentricMs: velocity.concentricMs, romDegrees: velocity.romDegrees });
    this.current.endedAt = t;
    const losses = velocityLosses(this.current.reps);
    this.current.velocityLoss = losses.at(-1)!;
    const recent = losses.slice(-this.config.cueReps);
    const stop = this.current.reps.length > 2 && recent.length === this.config.cueReps && recent.every((loss) => loss >= this.cutoff);
    return { velocityLoss: this.current.velocityLoss, stop, ended };
  }

  /** Returns the finished set once `setGapMs` has passed since its last rep, then forgets it. */
  tick(now: number): SetRecord | null {
    if (!this.current || now - this.current.endedAt <= this.config.setGapMs) return null;
    return this.end();
  }

  /** End the set in progress now, returning it, or null if none was open. */
  end(): SetRecord | null {
    const done = this.current;
    this.current = null;
    return done;
  }
}
