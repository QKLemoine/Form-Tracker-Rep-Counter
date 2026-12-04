/**
 * A seeded synthetic user, for testing the fitness-fatigue filter against a known truth.
 *
 * The synthetic user follows exactly the model in `fitnessFatigue.ts` (same equations, same
 * time constants) with fixed "true" parameters, plus Gaussian measurement noise on readiness.
 * That makes it a test of the filter's arithmetic and calibration, not of whether the Banister
 * model describes real people: real users will fit worse.
 *
 * Everything is driven by a small deterministic PRNG (mulberry32), so a seed always gives the
 * same user, schedule and noise. Nothing here touches Math.random.
 */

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
