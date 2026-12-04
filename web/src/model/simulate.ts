/**
 * Seeded synthetic users, for testing the fitness-fatigue filter and the planner against a known
 * truth. There are two kinds:
 *
 * - `simulateUser` and `BanisterTrainee` follow exactly the model in `fitnessFatigue.ts` (same
 *   equations, same time constants) with fixed "true" parameters, plus Gaussian measurement noise.
 *   They test the filter's arithmetic and calibration in the best case, where its model is right.
 * - `MismatchedTrainee` is built differently from the filter on purpose, in the ways real people
 *   are likely to differ: fatigue with a fast and a slow part, a fatigue response that grows when
 *   training piles up, an adaptation time constant that is not 42 days, day-to-day swings in
 *   readiness from things the app never sees, and measurement noise with heavy tails. A filter or
 *   planner that only works on the first kind is not ready for real users.
 *
 * Everything is driven by a small deterministic PRNG (mulberry32), so a seed always gives the
 * same user, schedule and noise. Nothing here touches Math.random.
 */

import type { TrainingDose } from "./fitnessFatigue";

/** mulberry32: a tiny 32-bit PRNG. Good enough for simulations, not for anything secret. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Rng {
  private readonly next: () => number;
  private spare: number | null = null;

  constructor(seed: number) {
    this.next = mulberry32(seed);
  }

  /** Uniform in [0, 1). */
  uniform(): number {
    return this.next();
  }

  /** Uniform in [lo, hi). */
  between(lo: number, hi: number): number {
    return lo + (hi - lo) * this.next();
  }

  /** Integer in [0, n). */
  int(n: number): number {
    return Math.floor(this.next() * n);
  }

  /** Gaussian via Box-Muller. */
  normal(mean = 0, sd = 1): number {
    if (this.spare !== null) {
      const z = this.spare;
      this.spare = null;
      return mean + sd * z;
    }
    const u = 1 - this.next(); // (0, 1], so log is finite.
    const v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return mean + sd * r * Math.cos(2 * Math.PI * v);
  }
}

export interface TrueParams {
  /** Baseline readiness, deg/s. */
  p0: number;
  kA: number;
  kD: number;
  tauA: number;
  tauD: number;
  /** Standard deviation of a readiness measurement, deg/s. */
  noiseSd: number;
}

/**
 * Draws a plausible user. Gains are kept positive. The spread is narrower than the filter's
 * default priors, as a real population should be.
 */
export function sampleTrueParams(rng: Rng, overrides: Partial<TrueParams> = {}): TrueParams {
  return {
    p0: rng.normal(200, 30),
    kA: Math.max(0.03, rng.normal(0.15, 0.05)),
    kD: Math.max(0.2, rng.normal(0.8, 0.25)),
    tauA: 42,
    tauD: 7,
    noiseSd: 6,
    ...overrides,
  };
}

export interface ScheduleOptions {
  weeks: number;
  sessionsPerWeek: number;
  /** Typical session dose. */
  baseDose: number;
  /** Each session's dose is baseDose × uniform(1 − jitter, 1 + jitter). */
  doseJitter: number;
  /** 0-based weeks trained at half dose. */
  deloadWeeks: number[];
}

const DEFAULT_SCHEDULE: ScheduleOptions = {
  weeks: 8,
  sessionsPerWeek: 3,
  baseDose: 10,
  doseJitter: 0.3,
  deloadWeeks: [3],
};

/**
 * Daily doses (0 on rest days) for a weekly plan: each week picks `sessionsPerWeek` distinct
 * days at random, so the spacing between sessions varies.
 */
export function makeSchedule(rng: Rng, options: Partial<ScheduleOptions> = {}): number[] {
  const o = { ...DEFAULT_SCHEDULE, ...options };
  if (o.sessionsPerWeek < 0 || o.sessionsPerWeek > 7) {
    throw new RangeError("sessionsPerWeek must be 0–7");
  }
  const doses: number[] = [];
  for (let week = 0; week < o.weeks; week++) {
    const days = [0, 1, 2, 3, 4, 5, 6];
    // Partial Fisher-Yates to pick the training days.
    for (let i = 0; i < o.sessionsPerWeek; i++) {
      const j = i + rng.int(7 - i);
      [days[i], days[j]] = [days[j], days[i]];
    }
    const training = new Set(days.slice(0, o.sessionsPerWeek));
    const weekScale = o.deloadWeeks.includes(week) ? 0.5 : 1;
    for (let day = 0; day < 7; day++) {
      doses.push(
        training.has(day)
          ? o.baseDose * weekScale * rng.between(1 - o.doseJitter, 1 + o.doseJitter)
          : 0,
      );
    }
  }
  return doses;
}

export interface SimDay {
  day: number;
  dose: number;
  /** True adaptation and fatigue at the start of the day, before its dose. */
  trueA: number;
  trueD: number;
  /** Noise-free readiness at the start of the day. */
  trueReadiness: number;
  /** Noisy measurement at the start of a training session; null on rest days. */
  observed: number | null;
}

/**
 * Runs the true model over `doses`. Readiness is measured at the start of each training day,
 * before that day's dose, matching the filter's observe-then-stepDay order.
 */
export function simulateUser(truth: TrueParams, doses: number[], rng: Rng): SimDay[] {
  const a = Math.exp(-1 / truth.tauA);
  const d = Math.exp(-1 / truth.tauD);
  let A = 0;
  let D = 0;
  return doses.map((dose, day) => {
    const trueReadiness = truth.p0 + truth.kA * A - truth.kD * D;
    const observed = dose > 0 ? rng.normal(trueReadiness, truth.noiseSd) : null;
    const record: SimDay = { day, dose, trueA: A, trueD: D, trueReadiness, observed };
    A = A * a + dose;
    D = D * d + dose;
    return record;
  });
}

/** A simulated person trained day by day in closed loop: the planner sees only `measure()`. */
export interface SimulatedTrainee {
  /** Readiness at the reference load at the start of today, without measurement noise, deg/s. */
  readonly readiness: number;
  /** How much fatigue is holding readiness down today, deg/s: what a fatigue limit refers to. */
  readonly fatigueEffect: number;
  /** How much adaptation is lifting readiness today, deg/s. */
  readonly adaptationEffect: number;
  /** Readiness with no training history, deg/s: fatigue limits are a fraction of this. */
  readonly baseline: number;
  /** Today's measured readiness, with noise. Call at most once a day, before `step`. */
  measure(): number;
  /** Ends the day with this training (zero doses on rest days). */
  step(dose: TrainingDose): void;
}

/** The filter's own model, with stimulus driving adaptation and fatigue dose driving fatigue. */
export class BanisterTrainee implements SimulatedTrainee {
  private A = 0;
  private D = 0;

  constructor(
    readonly truth: TrueParams,
    private readonly rng: Rng,
  ) {}

  get baseline() {
    return this.truth.p0;
  }
  get fatigueEffect() {
    return this.truth.kD * this.D;
  }
  get adaptationEffect() {
    return this.truth.kA * this.A;
  }
  get readiness() {
    return this.truth.p0 + this.adaptationEffect - this.fatigueEffect;
  }
  measure() {
    return this.rng.normal(this.readiness, this.truth.noiseSd);
  }
  step(dose: TrainingDose) {
    this.A = this.A * Math.exp(-1 / this.truth.tauA) + dose.stimulus;
    this.D = this.D * Math.exp(-1 / this.truth.tauD) + dose.fatigue;
  }
}

export interface MismatchParams {
  p0: number;
  kA: number;
  /** Adaptation time constant, days. The filter assumes 42. */
  tauA: number;
  /** Slow fatigue: gain and time constant (days). */
  kD: number;
  tauD: number;
  /** Fast fatigue, gone in a day or two: gain and time constant (days). */
  kF: number;
  tauF: number;
  /**
   * Variable dose-response (after Busso 2003, doi:10.1249/01.MSS.0000074465.13621.37): the slow
   * fatigue gain is kD × (1 + busso × recent load), where recent load is the fatigue dose of
   * about the last 4 days in units of 40, a hard week's worth.
   */
  busso: number;
  /** Day-to-day readiness swing from sleep, stress and the like: AR(1) with this daily sd (deg/s) and carry-over. */
  offsetSd: number;
  offsetCarry: number;
  /** Measurement noise sd (deg/s); drawn from a Student t with 4 degrees of freedom, so outliers happen. */
  noiseSd: number;
}

/** Draws a user who differs from the filter's model in every way listed on MismatchedTrainee. */
export function sampleMismatchParams(rng: Rng, overrides: Partial<MismatchParams> = {}): MismatchParams {
  return {
    p0: rng.normal(200, 30),
    kA: Math.max(0.03, rng.normal(0.15, 0.05)),
    tauA: rng.between(28, 60),
    kD: Math.max(0.15, rng.normal(0.55, 0.2)),
    tauD: rng.between(5, 9),
    kF: Math.max(0.3, rng.normal(1.5, 0.5)),
    tauF: rng.between(1, 2),
    busso: rng.between(0, 1),
    offsetSd: 3,
    offsetCarry: 0.7,
    noiseSd: 6,
    ...overrides,
  };
}

const RECENT_LOAD_TAU = 4;
const RECENT_LOAD_UNIT = 40;

/** A user whose physiology is not the filter's model. See MismatchParams for each difference. */
export class MismatchedTrainee implements SimulatedTrainee {
  private A = 0;
  private D = 0;
  private F = 0;
  private recent = 0;
  private offset = 0;

  constructor(
    readonly truth: MismatchParams,
    private readonly rng: Rng,
  ) {}

  get baseline() {
    return this.truth.p0;
  }
  get fatigueEffect() {
    const t = this.truth;
    return t.kD * (1 + t.busso * this.recent) * this.D + t.kF * this.F;
  }
  get adaptationEffect() {
    return this.truth.kA * this.A;
  }
  get readiness() {
    return this.truth.p0 + this.adaptationEffect - this.fatigueEffect + this.offset;
  }
  measure() {
    // Student t with 4 degrees of freedom has variance 2, so scale by 1/√2 for an sd of noiseSd.
    const chi2 = [0, 0, 0, 0].reduce((sum) => sum + this.rng.normal() ** 2, 0);
    return this.readiness + (this.truth.noiseSd / Math.SQRT2) * (this.rng.normal() / Math.sqrt(chi2 / 4));
  }
  step(dose: TrainingDose) {
    const t = this.truth;
    this.A = this.A * Math.exp(-1 / t.tauA) + dose.stimulus;
    this.D = this.D * Math.exp(-1 / t.tauD) + dose.fatigue;
    this.F = this.F * Math.exp(-1 / t.tauF) + dose.fatigue;
    this.recent = this.recent * Math.exp(-1 / RECENT_LOAD_TAU) + dose.fatigue / RECENT_LOAD_UNIT;
    this.offset = t.offsetCarry * this.offset + this.rng.normal(0, t.offsetSd);
  }
}
