/**
 * Per-user fitness-fatigue model (Banister impulse-response), estimated with an EKF.
 *
 * What it models, in plain words
 * ------------------------------
 * Every training session leaves two traces. One builds slowly and fades slowly ("adaptation",
 * A); the other builds fast and fades fast ("fatigue", D). Both are counted in the same units as
 * the training dose the app computes for a session. How ready the user is on a given day is
 *
 *     readiness = p0 + kA·A − kD·D
 *
 * where p0 is their baseline and kA, kD are how strongly this user responds to each trace.
 * Readiness is measured as the mean concentric velocity (deg/s) of the first rep at a reference
 * load, so a fresh, well-adapted user moves that load faster.
 *
 * IMPORTANT: the app cannot measure muscle growth. "Adaptation" here is a performance proxy:
 * the slow-moving part of first-rep speed that training seems to explain. It may reflect
 * strength, skill or familiarity with the movement as much as hypertrophy. Nothing in this file
 * should be read or presented as a measure of muscle size.
 *
 * The filter
 * ----------
 * One filter per exercise, stepped once per day. Its state is z = [A, D, p0, kA, kD]:
 *
 * - Each day A and D decay by exp(−1/τA) and exp(−1/τD) and then gain that day's dose u
 *   (0 on rest days). τA ≈ 42 days and τD ≈ 7 days by default; the time constants are fixed,
 *   not learned, because a few months of 3-sessions-a-week data cannot pin them down.
 * - p0, kA and kD are learned. They are allowed to drift slowly (a random walk with small
 *   process noise), so the model can follow a user whose response changes over months.
 * - A and D get process noise proportional to the dose, since the dose is itself an estimate.
 * - At most one readiness measurement per day. The caller passes its noise variance R and can
 *   inflate it for a shaky measurement (few reps, poor tracking).
 * - Outliers are down-weighted Huber-style (see `ekf.ts`) instead of being trusted in full.
 *
 * Assumptions worth knowing
 * - A and D start near zero: training before the app was installed is folded into p0.
 * - The parameters are Gaussian, so kA or kD can briefly go negative early on even though a
 *   negative response makes no physical sense. Read early estimates through their intervals.
 * - The default priors assume a typical session dose of about 10 dose units and readiness around
 *   200 deg/s. If the dose scale in `sets.ts` differs, pass priors to match.
 * - Order within a day: `observe()` the readiness measured at the start of that day's session
 *   (before its dose), then `stepDay(dose)` at the end of the day to move to tomorrow.
 *
 * All intervals are linearised: the variance of a derived value g(z) is ∇gᵀ P ∇g.
 */

import { ExtendedKalmanFilter, type UpdateResult } from "./ekf";
import { diag, isFiniteMatrix, quadraticForm, type Matrix, type Vector } from "./linalg";

export interface Prior {
  mean: number;
  sd: number;
}

export interface FitnessFatigueConfig {
  /** Adaptation time constant in days. */
  tauA: number;
  /** Fatigue time constant in days. */
  tauD: number;
  prior: { A: Prior; D: Prior; p0: Prior; kA: Prior; kD: Prior };
  /** Daily process noise (standard deviations). */
  processNoise: {
    /** Dose uncertainty as a fraction of the dose, added to A and D. */
    doseFraction: number;
    /** Floor on A and D noise per day, in dose units, so P never collapses on rest days. */
    traceFloor: number;
    /** Random-walk sd per day of p0 (deg/s), kA and kD. */
    p0: number;
    kA: number;
    kD: number;
  };
  /** NIS above which an observation is down-weighted; `Infinity` disables it. */
  robustThreshold: number;
}

export const DEFAULT_FITNESS_FATIGUE_CONFIG: FitnessFatigueConfig = {
  tauA: 42,
  tauD: 7,
  prior: {
    A: { mean: 0, sd: 1 },
    D: { mean: 0, sd: 1 },
    p0: { mean: 200, sd: 60 },
    kA: { mean: 0.15, sd: 0.15 },
    kD: { mean: 0.8, sd: 0.6 },
  },
  processNoise: {
    doseFraction: 0.1,
    traceFloor: 0.1,
    p0: 0.3,
    kA: 0.001,
    kD: 0.005,
  },
  robustThreshold: 9,
};

/** A derived value with its linearised 95% interval. */
export interface Estimate {
  mean: number;
  sd: number;
  lower: number;
  upper: number;
}

export interface FitnessFatigueSnapshot {
  version: 1;
  config: FitnessFatigueConfig;
  /** Days stepped since the model was created. */
  day: number;
  observedToday: boolean;
  /** Mean of [A, D, p0, kA, kD]. */
  x: Vector;
  /** 5×5 covariance of the state. */
  P: Matrix;
}

export type FitnessFatigueOptions = Partial<
  Omit<FitnessFatigueConfig, "prior" | "processNoise">
> & {
  prior?: Partial<FitnessFatigueConfig["prior"]>;
  processNoise?: Partial<FitnessFatigueConfig["processNoise"]>;
};

const Z95 = 1.959964;
const IDX = { A: 0, D: 1, p0: 2, kA: 3, kD: 4 } as const;

function resolveConfig(options: FitnessFatigueOptions): FitnessFatigueConfig {
  const d = DEFAULT_FITNESS_FATIGUE_CONFIG;
  return {
    tauA: options.tauA ?? d.tauA,
    tauD: options.tauD ?? d.tauD,
    prior: { ...d.prior, ...options.prior },
    processNoise: { ...d.processNoise, ...options.processNoise },
    robustThreshold: options.robustThreshold ?? d.robustThreshold,
  };
}

function estimate(mean: number, variance: number): Estimate {
  const sd = Math.sqrt(Math.max(0, variance));
  return { mean, sd, lower: mean - Z95 * sd, upper: mean + Z95 * sd };
}

export class FitnessFatigueModel {
  readonly config: FitnessFatigueConfig;
  private filter: ExtendedKalmanFilter;
  private dayCount = 0;
  private observed = false;

  constructor(options: FitnessFatigueOptions = {}) {
    this.config = resolveConfig(options);
    if (!(this.config.tauA > 0 && this.config.tauD > 0)) {
      throw new RangeError("Time constants must be positive");
    }
    const p = this.config.prior;
    const order = [p.A, p.D, p.p0, p.kA, p.kD];
    this.filter = new ExtendedKalmanFilter(
      order.map((q) => q.mean),
      diag(order.map((q) => q.sd * q.sd)),
    );
  }

  /** Rebuilds a model from `snapshot()` output (e.g. loaded from storage). */
  static fromSnapshot(snapshot: FitnessFatigueSnapshot): FitnessFatigueModel {
    const model = new FitnessFatigueModel(snapshot.config);
    model.restore(snapshot);
    return model;
  }

  /** An independent copy, for rolling candidate schedules forward. */
  clone(): FitnessFatigueModel {
    return FitnessFatigueModel.fromSnapshot(this.snapshot());
  }

  /** Days stepped since the model was created. */
  get day(): number {
    return this.dayCount;
  }

  /** Ends the current day: decays A and D, adds `dose` (0 on rest days) to both. */
  stepDay(dose: number): void {
    if (!Number.isFinite(dose) || dose < 0) {
      throw new RangeError(`Dose must be a finite number ≥ 0, got ${dose}`);
    }
    const { tauA, tauD, processNoise: q } = this.config;
    const a = Math.exp(-1 / tauA);
    const d = Math.exp(-1 / tauD);
    const traceVar = (q.doseFraction * dose) ** 2 + q.traceFloor ** 2;
    this.filter.predict(
      (z) => [z[IDX.A] * a + dose, z[IDX.D] * d + dose, z[IDX.p0], z[IDX.kA], z[IDX.kD]],
      () => diag([a, d, 1, 1, 1]),
      diag([traceVar, traceVar, q.p0 ** 2, q.kA ** 2, q.kD ** 2]),
    );
    this.dayCount += 1;
    this.observed = false;
  }

  /**
   * Folds in today's readiness (deg/s) with noise variance R ((deg/s)²). At most once per day;
   * a second call before `stepDay` throws. Returns the innovation, its variance and the NIS.
   */
  observe(readiness: number, R: number): UpdateResult {
    if (this.observed) throw new Error("Readiness already observed today; call stepDay first");
    if (!(R > 0) || !Number.isFinite(R)) {
      throw new RangeError(`Observation variance must be finite and > 0, got ${R}`);
    }
    const result = this.filter.update(
      [readiness],
      (z) => [z[IDX.p0] + z[IDX.kA] * z[IDX.A] - z[IDX.kD] * z[IDX.D]],
      (z) => [[z[IDX.kA], -z[IDX.kD], 1, z[IDX.A], -z[IDX.D]]],
      [[R]],
      { robustThreshold: this.config.robustThreshold },
    );
    // Count the day as observed even when the update was skipped, so a retry with a corrected
    // value is an explicit decision (restore a snapshot) rather than an accident.
    this.observed = true;
    return result;
  }

  /** Whether `observe` has been called since the last `stepDay`. */
  get observedToday(): boolean {
    return this.observed;
  }

  /**
   * Predicted readiness today, `p0 + kA·A − kD·D`. With `observationVariance` the interval is
   * for a measured value (adds R); without it, for the underlying true readiness.
   */
  readiness(observationVariance = 0): Estimate {
    const [A, D, p0, kA, kD] = this.filter.x;
    const grad = [kA, -kD, 1, A, -D];
    return estimate(
      p0 + kA * A - kD * D,
      quadraticForm(this.filter.P, grad) + observationVariance,
    );
  }

  /** How much fatigue is holding readiness down today, `kD·D` (deg/s). */
  fatigueEffect(): Estimate {
    const [, D, , , kD] = this.filter.x;
    return estimate(kD * D, quadraticForm(this.filter.P, [0, kD, 0, 0, D]));
  }

  /** How much accumulated adaptation is lifting readiness today, `kA·A` (deg/s). A proxy only. */
  adaptationEffect(): Estimate {
    const [A, , , kA] = this.filter.x;
    return estimate(kA * A, quadraticForm(this.filter.P, [kA, 0, 0, A, 0]));
  }

  /** Current estimates of each state element. */
  parameters(): { A: Estimate; D: Estimate; p0: Estimate; kA: Estimate; kD: Estimate } {
    const x = this.filter.x;
    const P = this.filter.P;
    const at = (i: number) => estimate(x[i], P[i][i]);
    return { A: at(IDX.A), D: at(IDX.D), p0: at(IDX.p0), kA: at(IDX.kA), kD: at(IDX.kD) };
  }

  /** Mean and covariance as plain JSON-safe data. */
  snapshot(): FitnessFatigueSnapshot {
    const { x, P } = this.filter.state;
    return {
      version: 1,
      config: structuredClone(this.config),
      day: this.dayCount,
      observedToday: this.observed,
      x,
      P,
    };
  }

  /**
   * Replaces the state with a snapshot's. The snapshot's config must match this model's time
   * constants; use `fromSnapshot` to adopt a snapshot's config wholesale.
   */
  restore(snapshot: FitnessFatigueSnapshot): void {
    if (snapshot.version !== 1) throw new Error(`Unknown snapshot version ${snapshot.version}`);
    if (snapshot.config.tauA !== this.config.tauA || snapshot.config.tauD !== this.config.tauD) {
      throw new Error("Snapshot was made with different time constants");
    }
    if (snapshot.x.length !== 5 || snapshot.P.length !== 5 || !isFiniteMatrix(snapshot.P)) {
      throw new RangeError("Snapshot state must be 5 finite values with a 5×5 covariance");
    }
    this.filter.state = { x: snapshot.x, P: snapshot.P };
    this.dayCount = snapshot.day;
    this.observed = snapshot.observedToday;
  }
}
