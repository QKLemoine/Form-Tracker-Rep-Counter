// Groups one side's reps into sets and measures fatigue within each set as velocity loss: how much
// slower the set's reps have become than its first. Velocity loss is the standard way to see how
// close a set has come to failure without going there, and it is also what the planner prescribes
// ("stop the set at 20% velocity loss").
//
// A single rep's velocity is noisy (several percent with a good side-on view, far more otherwise),
// so velocity loss is read from a robust straight line through the set's reps so far rather than
// from the last rep against the faster of the first two, which overstated every loss: the faster of
// two noisy readings is biased upward. A rep that leaves rest but fails to reach the top ends the
// set as a failed rep, at 100% velocity loss. Until a side's range is calibrated, its reps cover an
// unknown part of a full rep, so no stop cue and no failed rep comes from them.
//
// The set's training doses (setDoses) are what the fitness-fatigue model takes as its input. How
// much stimulus and fatigue a set causes is not something the camera can measure. setDoses is an
// explicit assumption, documented below, which can be changed in one place.

import type { TrainingDose } from "./model/fitnessFatigue";
import type { RepVelocity } from "./velocity";

/**
 * How well a rep was measured, kept with it so the model can tell a clean reading from a shaky one
 * (audit A-04). Reps logged before history v2 have none.
 */
export interface RepQuality {
  /** Frames of the rep where the tracked angle was measured, and where it was filled in across a gap. */
  observedFrames: number;
  interpolatedFrames: number;
  /** Mean confidence of the tracked angle over the rep's frames with a pose, on the track's scale (0-1); null without one. */
  meanConfidence: number | null;
  /** Frames per second the rep was tracked at, and camera frames dropped during it. */
  fps: number;
  droppedFrames: number;
  /** Degrees from side-on the camera was (view.ts); null if not known. */
  yaw: number | null;
  /** The pose model's delegate ("GPU" or "CPU"), and the model as in PoseTrack `source` (poseModels.ts); null if not known. */
  delegate: string | null;
  modelSource: string | null;
}

export interface RepRecord {
  /** When the rep finished, in ms on the caller's clock. */
  t: number;
  /** Mean concentric velocity, degrees per second. */
  velocity: number;
  concentricMs: number;
  romDegrees: number;
  /** How well it was measured; absent on reps logged before history v2. */
  quality?: RepQuality;
}

/** What a rep's quality record takes from outside velocity.ts: the camera view and the pose model. */
export type RepContext = Pick<RepQuality, "yaw" | "delegate" | "modelSource">;

export interface SetRecord {
  side: "left" | "right";
  /** First and last rep, in ms on the caller's clock (the page uses Date.now()). */
  startedAt: number;
  endedAt: number;
  /** Weight in kg, or null if none was entered. */
  load: number | null;
  reps: RepRecord[];
  /** Velocity loss of the last rep, 0-1, from the line fitted through the set's reps; 1 if the set ended in a failed rep. */
  velocityLoss: number;
  /** True if the set ended in a rep that left rest but failed to reach the top. */
  failed: boolean;
  /** Spread of the reps' velocities about the set's fitted line (velocitySigma), deg/s; null under three reps. */
  velocitySigma: number | null;
  /**
   * Reps the user said they had left in reserve when the set ended, tapped after it (audit A-16):
   * 0-3, or 4 for "4 or more". Absent if they skipped it, and on sets logged before it was asked.
   */
  rir?: number;
  /**
   * Velocity loss, 0-1, the stop cue was set to during the set; absent if no cue could show (the
   * side was not calibrated) and on sets logged before it was kept. What the user's reps-to-cutoff
   * is fitted from (model/repsFit.ts).
   */
  cutoff?: number;
}

/** The answers to "reps left in reserve?" after a set: 0-3, and 4 meaning 4 or more. */
export const RIR_CHOICES = [0, 1, 2, 3, 4] as const;
/** The largest answer, which means "this many or more". */
export const RIR_MAX = 4;

/** True for a stored or tapped reps-in-reserve answer. */
export const isRir = (v: unknown): v is number => Number.isInteger(v) && (v as number) >= 0 && (v as number) <= RIR_MAX;

export interface SetConfig {
  /** A set ends once this long has passed with no rep. */
  setGapMs: number;
  /** Velocity loss, 0-1, at which the set should stop, unless a plan sets another. */
  defaultCutoff: number;
  /** Reps in a row at or over the cutoff before the stop cue shows, so one slow misread rep can't end a set. */
  cueReps: number;
}

export const DEFAULT_SET_CONFIG: SetConfig = { setGapMs: 25000, defaultCutoff: 0.25, cueReps: 2 };

const median = (values: number[]): number => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

/**
 * A Theil-Sen line through the set's velocities against rep number (0 for the first rep): the
 * median of the slopes between every pair of reps, and the median intercept given that slope. Up to
 * about three in ten reps can be misreads without moving it much. A single rep is a flat line.
 */
export function velocityFit(reps: readonly { velocity: number }[]): { intercept: number; slope: number } | null {
  if (reps.length === 0) return null;
  const slopes: number[] = [];
  for (let i = 0; i < reps.length; i++) for (let j = i + 1; j < reps.length; j++) slopes.push((reps[j].velocity - reps[i].velocity) / (j - i));
  const slope = slopes.length ? median(slopes) : 0;
  return { intercept: median(reps.map((rep, i) => rep.velocity - slope * i)), slope };
}

/** The set's opening velocity, the baseline its later reps are compared with: the fitted line at the first rep. */
export function baselineVelocity(reps: readonly { velocity: number }[]): number | null {
  return velocityFit(reps)?.intercept ?? null;
}

/** Each rep's velocity loss on the fitted line, against its baseline, 0-1. */
export function velocityLosses(reps: readonly { velocity: number }[]): number[] {
  const fit = velocityFit(reps);
  if (!fit || !(fit.intercept > 0)) return reps.map(() => 0);
  return reps.map((_, i) => Math.min(1, Math.max(0, (-fit.slope * i) / fit.intercept)));
}

/**
 * How far the set's reps scatter about its fitted line, in deg/s: the root mean square of their
 * residuals, over n - 2 degrees of freedom (the line has two). It measures rep-to-rep noise,
 * misreads included. Null under three reps, where a line fits any two exactly.
 */
export function velocitySigma(reps: readonly { velocity: number }[]): number | null {
  const fit = velocityFit(reps);
  if (!fit || reps.length < 3) return null;
  const squares = reps.reduce((sum, rep, i) => sum + (rep.velocity - fit.intercept - fit.slope * i) ** 2, 0);
  return Math.sqrt(squares / (reps.length - 2));
}

/**
 * The outcome the stimulus dose is for: strength, as the model reads it through readiness (the
 * speed of the first working set at the reference load). Not hypertrophy, for which long sets do
 * add more (Pareja-Blanco et al. 2017, 2020); a hypertrophy outcome would need its own curve.
 */
export const STIMULUS_OUTCOME = "strength";
/** Stimulus of a rep up to this velocity loss. Past it, each rep's stimulus decays. */
const STIMULUS_FULL_LOSS = 0.2;
const STIMULUS_REP_WEIGHT = 0.85;
/** Velocity loss over which a rep's stimulus past STIMULUS_FULL_LOSS falls by a factor of e. */
const STIMULUS_DECAY_LOSS = 0.1;
/** Fatigue weight of a rep at full speed, and what it adds at FATIGUE_REFERENCE_LOSS, growing with the square of the loss. */
const FATIGUE_FRESH_WEIGHT = 0.6;
const FATIGUE_LOSS_WEIGHT = 1.2;
const FATIGUE_REFERENCE_LOSS = 0.4;

/**
 * Training doses of one set: what it adds to adaptation (stimulus, for STIMULUS_OUTCOME,
 * strength) and to fatigue. Every rep counts load / reference load (1 without a load or
 * reference load), weighted by its velocity loss on the set's fitted line:
 *
 * - stimulus: concave and near-flat past 20% velocity loss. Each rep adds 0.85 up to 20% loss;
 *   past that a rep's stimulus decays by a factor of e every further 10%, so a set's stimulus
 *   levels off however long it goes on. On the planner's idealised sets a
 *   set stopped at 40% gets about 5% more stimulus than one stopped at 20%, and one stopped at
 *   10% about 75% of it.
 * - fatigue: convex, 0.6 a rep plus 1.2 × (loss / 40%)², so each rep costs more than the one
 *   before and the last reps of a long set cost far more fatigue than they add stimulus. A set
 *   stopped at 40% costs about twice the fatigue of one stopped at 20%.
 *
 * At the default 25% cutoff both doses come out about where the old linear weights put them
 * (about 7 a set), so the model's priors (about 10 units a session) still fit. Stopping at 10%
 * costs about 0.74 units of fatigue per unit of stimulus; at 20%, 0.83; at 40%, 1.70.
 *
 * A set that ended in a failed rep counts that rep too, at full loss: almost no stimulus and a
 * large fatigue cost (about 8 reps' worth), as training to failure slows recovery
 * (Morán-Navarro et al. 2017, doi:10.1007/s00421-017-3725-7) without adding strength.
 *
 * The shape, not the exact numbers, is what the evidence supports. Stopping squat sets at 20%
 * velocity loss gave the same strength gains as 40% with 40% fewer reps, and greater jump gains
 * (Pareja-Blanco et al. 2017, doi:10.1111/sms.12678); across 0, 10, 20 and 40% loss, strength
 * gains did not differ (Pareja-Blanco et al. 2020, doi:10.1249/MSS.0000000000002295). Velocity
 * loss tracks metabolic stress (Sánchez-Medina and González-Badillo 2011,
 * doi:10.1249/MSS.0b013e318213f880). The weights themselves are assumptions. The model learns how
 * strongly each dose affects the user, so only the doses' relative size between sets, and the
 * stimulus-to-fatigue ratio across set lengths, matter.
 */
export function setDoses(set: { reps: readonly { velocity: number }[]; load: number | null; failed?: boolean }, referenceLoad: number | null): TrainingDose {
  const loadRatio = set.load && referenceLoad ? set.load / referenceLoad : 1;
  let stimulus = 0;
  let fatigue = 0;
  for (const loss of [...velocityLosses(set.reps), ...(set.failed ? [1] : [])]) {
    stimulus += loadRatio * STIMULUS_REP_WEIGHT * Math.exp(-Math.max(0, loss - STIMULUS_FULL_LOSS) / STIMULUS_DECAY_LOSS);
    fatigue += loadRatio * (FATIGUE_FRESH_WEIGHT + FATIGUE_LOSS_WEIGHT * (loss / FATIGUE_REFERENCE_LOSS) ** 2);
  }
  return { stimulus, fatigue };
}

export interface RepUpdate {
  /** Velocity loss of this rep, 0-1. */
  velocityLoss: number;
  /** True once `cueReps` reps in a row have reached the cutoff, on a calibrated side: time to stop the set. */
  stop: boolean;
  /** The previous set, if this rep came after a long enough gap to start a new one and tick() had not yet ended it. */
  ended: SetRecord | null;
}

/** One side's sets. Feed it each completed rep and call tick() every frame so a set ends after a gap. */
export class SetTracker {
  private current: SetRecord | null = null;
  /** Velocity loss, 0-1, at which the stop cue shows. */
  cutoff: number;
  /** Whether the side's range is calibrated. Until it is, no stop cue shows and failed reps are ignored. */
  calibrated = false;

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

  /**
   * Add a completed rep, starting a set if none is open. `load` is the weight in kg at the time, or
   * null; `context` is the rep's camera view and pose model, kept with its quality.
   */
  addRep(velocity: RepVelocity, t: number, load: number | null, context: RepContext = { yaw: null, delegate: null, modelSource: null }): RepUpdate {
    // A rep with a non-finite figure is left out: stored, it would make the whole set unreadable.
    const { meanConcentricVelocity, concentricMs, romDegrees } = velocity;
    if (![t, meanConcentricVelocity, concentricMs, romDegrees].every(Number.isFinite)) {
      return { velocityLoss: this.current?.velocityLoss ?? 0, stop: false, ended: null };
    }
    const ended = this.tick(t);
    this.current ??= { side: this.side, startedAt: t, endedAt: t, load, reps: [], velocityLoss: 0, failed: false, velocitySigma: null };
    const { observedFrames, interpolatedFrames, meanConfidence, fps, droppedFrames } = velocity;
    const quality: RepQuality = { observedFrames, interpolatedFrames, meanConfidence, fps, droppedFrames, ...context };
    this.current.reps.push({ t, velocity: meanConcentricVelocity, concentricMs, romDegrees, quality });
    this.current.endedAt = t;
    if (this.calibrated) this.current.cutoff = this.cutoff;
    else delete this.current.cutoff;
    this.current.velocitySigma = velocitySigma(this.current.reps);
    const losses = velocityLosses(this.current.reps);
    this.current.velocityLoss = losses.at(-1)!;
    const recent = losses.slice(-this.config.cueReps);
    const stop = this.calibrated && this.current.reps.length > 2 && recent.length === this.config.cueReps && recent.every((loss) => loss >= this.cutoff);
    return { velocityLoss: this.current.velocityLoss, stop, ended };
  }

  /**
   * A rep that left rest but failed to reach the top: the set went to failure. Ends the set in
   * progress at 100% velocity loss and returns it, or null if no set was open or the side is not
   * calibrated (an uncalibrated top may be beyond the person's real range). A set already over by
   * `setGapMs` is returned as it was: the failed rep came after it.
   */
  addFailedRep(t: number): SetRecord | null {
    if (!this.calibrated || !Number.isFinite(t)) return null;
    const over = this.tick(t);
    if (over || !this.current) return over;
    this.current.failed = true;
    this.current.velocityLoss = 1;
    this.current.endedAt = t;
    return this.end();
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
