/**
 * A generic extended Kalman filter (EKF).
 *
 * The filter keeps a Gaussian belief about a hidden state: a mean vector `x` and a covariance `P`
 * (how unsure we are about each element and how the uncertainties are linked). Two steps:
 *
 * - `predict` moves the belief forward in time through a (possibly nonlinear) model `f`. The
 *   model's Jacobian `F` (its local slope) carries the uncertainty forward, and `Q` adds the
 *   uncertainty the model itself does not explain.
 * - `update` folds in a measurement `z` of a (possibly nonlinear) function `h` of the state. It
 *   compares `z` with what the filter expected (the innovation), weighs the two by their
 *   uncertainties, and nudges the state.
 *
 * Assumptions and safeguards:
 * - "Extended" means the model is linearised around the current mean. That is fine while the
 *   uncertainty is small relative to the model's curvature; it gets optimistic otherwise.
 * - Covariance updates use the Joseph form, `P = (I−KH)P(I−KH)ᵀ + K R Kᵀ`, then symmetrise. It
 *   stays symmetric positive semi-definite under rounding, which the short form does not.
 * - Every update reports the normalised innovation squared (NIS, `νᵀ S⁻¹ ν`). For a correct,
 *   well-tuned filter it follows a chi-square distribution with one degree of freedom per
 *   measured value, so its average should sit near the measurement dimension.
 * - An outlier must not wreck the state or produce NaN. With `robustThreshold` set, a
 *   measurement whose NIS exceeds it is down-weighted (its noise is inflated) so that its pull on
 *   the state is capped at what a measurement right at the threshold would do: a Huber-style
 *   update. A run of genuine shifts is still followed, just at a bounded speed, so the filter can
 *   never lock itself out. Non-finite measurements or a broken innovation covariance leave the
 *   state untouched.
 */

import {
  add,
  cholesky,
  choleskySolve,
  identity,
  isFiniteMatrix,
  multiply,
  multiplyVector,
  scale,
  subtract,
  symmetrize,
  transpose,
  type Matrix,
  type Vector,
} from "./linalg";

export interface UpdateOptions {
  /**
   * NIS above which the measurement is down-weighted (Huber style). Omit or `Infinity` for a
   * plain EKF update.
   */
  robustThreshold?: number;
}

export interface UpdateResult {
  /** Measurement minus prediction, `z − h(x)`, before the update. */
  innovation: Vector;
  /** Innovation covariance `S = H P Hᵀ + R`, using the R that was passed in. */
  innovationCovariance: Matrix;
  /** Normalised innovation squared `νᵀ S⁻¹ ν`; `Infinity` if it could not be computed. */
  nis: number;
  /** False when the state was left untouched (non-finite input or a degenerate S). */
  applied: boolean;
  /** Factor the innovation covariance was scaled by for robustness (1 = full weight). */
  inflation: number;
}

export interface EkfState {
  x: Vector;
  P: Matrix;
}

export class ExtendedKalmanFilter {
  private mean: Vector;
  private cov: Matrix;

  constructor(x0: Vector, P0: Matrix) {
    if (P0.length !== x0.length || P0.some((row) => row.length !== x0.length)) {
      throw new RangeError("EKF: P0 must be n×n for an n-element state");
    }
    this.mean = x0.slice();
    this.cov = symmetrize(P0);
  }

  get x(): Vector {
    return this.mean.slice();
  }

  get P(): Matrix {
    return this.cov.map((row) => row.slice());
  }

  get state(): EkfState {
    return { x: this.x, P: this.P };
  }

  set state(s: EkfState) {
    if (s.x.length !== this.mean.length || s.P.length !== this.mean.length) {
      throw new RangeError("EKF: state has the wrong size");
    }
    if (!s.x.every(Number.isFinite) || !isFiniteMatrix(s.P)) {
      throw new RangeError("EKF: state is not finite");
    }
    this.mean = s.x.slice();
    this.cov = symmetrize(s.P);
  }

  /** `x ← f(x)`, `P ← F P Fᵀ + Q`, with F evaluated at the old mean. */
  predict(f: (x: Vector) => Vector, jacobian: (x: Vector) => Matrix, Q: Matrix): void {
    const F = jacobian(this.mean);
    const next = f(this.mean);
    const nextCov = add(multiply(multiply(F, this.cov), transpose(F)), Q);
    if (!next.every(Number.isFinite) || !isFiniteMatrix(nextCov)) {
      throw new RangeError("EKF predict produced a non-finite state");
    }
    this.mean = next;
    this.cov = symmetrize(nextCov);
  }

  /** Folds in measurement `z ≈ h(x) + noise(R)`; see the file comment for the safeguards. */
  update(
    z: Vector,
    h: (x: Vector) => Vector,
    jacobian: (x: Vector) => Matrix,
    R: Matrix,
    options: UpdateOptions = {},
  ): UpdateResult {
    const n = this.mean.length;
    const H = jacobian(this.mean);
    const predicted = h(this.mean);
    const innovation = z.map((zi, i) => zi - predicted[i]);
    const PHt = multiply(this.cov, transpose(H));
    const S = symmetrize(add(multiply(H, PHt), R));
    const skip = (nis: number): UpdateResult => ({
      innovation,
      innovationCovariance: S,
      nis,
      applied: false,
      inflation: 1,
    });

    if (!innovation.every(Number.isFinite) || !isFiniteMatrix(S)) return skip(Infinity);
    const L = cholesky(S);
    if (!L) return skip(Infinity);
    const solved = choleskySolve(
      L,
      innovation.map((v) => [v]),
    );
    const nis = innovation.reduce((sum, v, i) => sum + v * solved[i][0], 0);
    if (!Number.isFinite(nis)) return skip(Infinity);

    // Huber-style down-weighting: scale S by c = sqrt(nis / threshold) so the step K·ν has the
    // size it would have had at the threshold. Equivalent to R_eff = R + (c − 1)·S.
    const threshold = options.robustThreshold ?? Infinity;
    const inflation = nis > threshold ? Math.sqrt(nis / threshold) : 1;
    const Reff = inflation === 1 ? R : add(R, scale(S, inflation - 1));
    const Seff = inflation === 1 ? S : scale(S, inflation);
    const Leff = inflation === 1 ? L : cholesky(Seff);
    if (!Leff) return skip(nis);

    // K = P Hᵀ S⁻¹, computed as (S⁻¹ H P)ᵀ because S and P are symmetric.
    const K = transpose(choleskySolve(Leff, transpose(PHt)));
    const step = multiplyVector(K, innovation);
    const IKH = subtract(identity(n), multiply(K, H));
    const joseph = add(
      multiply(multiply(IKH, this.cov), transpose(IKH)),
      multiply(multiply(K, Reff), transpose(K)),
    );
    const nextMean = this.mean.map((v, i) => v + step[i]);
    if (!nextMean.every(Number.isFinite) || !isFiniteMatrix(joseph)) return skip(nis);

    this.mean = nextMean;
    this.cov = symmetrize(joseph);
    return { innovation, innovationCovariance: S, nis, applied: true, inflation };
  }
}
