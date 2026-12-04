/**
 * Small dense linear algebra for the fitness-fatigue filter.
 *
 * Matrices are plain row-major `number[][]` and vectors are `number[]`, so they serialise to JSON
 * as they are. Sizes here are tiny (5×5 state, 1×1 observation), so clarity beats speed: no
 * BLAS tricks, no typed arrays. Every function returns a new array and never mutates its inputs.
 */

export type Vector = number[];
export type Matrix = number[][];

export function zeros(rows: number, cols: number): Matrix {
  return Array.from({ length: rows }, () => new Array<number>(cols).fill(0));
}

export function identity(n: number): Matrix {
  const out = zeros(n, n);
  for (let i = 0; i < n; i++) out[i][i] = 1;
  return out;
}

/** Diagonal matrix from a vector. */
export function diag(values: Vector): Matrix {
  const out = zeros(values.length, values.length);
  values.forEach((v, i) => (out[i][i] = v));
  return out;
}

export function clone(a: Matrix): Matrix {
  return a.map((row) => row.slice());
}

export function transpose(a: Matrix): Matrix {
  const rows = a.length;
  const cols = rows ? a[0].length : 0;
  const out = zeros(cols, rows);
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[j][i] = a[i][j];
  return out;
}

export function multiply(a: Matrix, b: Matrix): Matrix {
  const n = a.length;
  const inner = b.length;
  const m = inner ? b[0].length : 0;
  if (n && a[0].length !== inner) {
    throw new RangeError(`multiply: ${n}×${a[0].length} by ${inner}×${m}`);
  }
  const out = zeros(n, m);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < inner; k++) {
      const aik = a[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < m; j++) out[i][j] += aik * b[k][j];
    }
  }
  return out;
}

export function multiplyVector(a: Matrix, v: Vector): Vector {
  if (a.length && a[0].length !== v.length) {
    throw new RangeError(`multiplyVector: ${a.length}×${a[0].length} by ${v.length}`);
  }
  return a.map((row) => row.reduce((sum, aij, j) => sum + aij * v[j], 0));
}

function sameShape(a: Matrix, b: Matrix, name: string): void {
  if (a.length !== b.length || (a.length && a[0].length !== b[0].length)) {
    throw new RangeError(`${name}: shapes differ`);
  }
}

export function add(a: Matrix, b: Matrix): Matrix {
  sameShape(a, b, "add");
  return a.map((row, i) => row.map((v, j) => v + b[i][j]));
}

export function subtract(a: Matrix, b: Matrix): Matrix {
  sameShape(a, b, "subtract");
  return a.map((row, i) => row.map((v, j) => v - b[i][j]));
}

export function scale(a: Matrix, s: number): Matrix {
  return a.map((row) => row.map((v) => v * s));
}

export function dot(a: Vector, b: Vector): number {
  if (a.length !== b.length) throw new RangeError("dot: lengths differ");
  return a.reduce((sum, v, i) => sum + v * b[i], 0);
}

/** `vᵀ A v`, the variance of `v·x` when `x` has covariance `A`. */
export function quadraticForm(a: Matrix, v: Vector): number {
  return dot(v, multiplyVector(a, v));
}

/** `(A + Aᵀ) / 2`: removes the rounding asymmetry that creeps into covariance updates. */
export function symmetrize(a: Matrix): Matrix {
  return a.map((row, i) => row.map((v, j) => 0.5 * (v + a[j][i])));
}

/**
 * Lower-triangular Cholesky factor L with `A = L Lᵀ`, or `null` when A is not (numerically)
 * symmetric positive definite. Returning null instead of throwing lets callers treat a bad
 * covariance as "skip this step" rather than crash.
 */
export function cholesky(a: Matrix): Matrix | null {
  const n = a.length;
  const l = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i][j];
      for (let k = 0; k < j; k++) sum -= l[i][k] * l[j][k];
      if (i === j) {
        if (!(sum > 0) || !Number.isFinite(sum)) return null;
        l[i][i] = Math.sqrt(sum);
      } else {
        l[i][j] = sum / l[j][j];
      }
    }
  }
  return l;
}

/** Solves `A X = B` for symmetric positive definite A given its Cholesky factor L. */
export function choleskySolve(l: Matrix, b: Matrix): Matrix {
  const n = l.length;
  const m = b.length ? b[0].length : 0;
  const y = zeros(n, m);
  // Forward: L y = b.
  for (let c = 0; c < m; c++) {
    for (let i = 0; i < n; i++) {
      let sum = b[i][c];
      for (let k = 0; k < i; k++) sum -= l[i][k] * y[k][c];
      y[i][c] = sum / l[i][i];
    }
  }
  // Back: Lᵀ x = y.
  const x = zeros(n, m);
  for (let c = 0; c < m; c++) {
    for (let i = n - 1; i >= 0; i--) {
      let sum = y[i][c];
      for (let k = i + 1; k < n; k++) sum -= l[k][i] * x[k][c];
      x[i][c] = sum / l[i][i];
    }
  }
  return x;
}

/** Solves `A X = B` for symmetric positive definite A; `null` if A is not SPD. */
export function solveSymmetric(a: Matrix, b: Matrix): Matrix | null {
  const l = cholesky(a);
  return l ? choleskySolve(l, b) : null;
}

/** Inverse of a symmetric positive definite matrix; `null` if A is not SPD. */
export function inverseSymmetric(a: Matrix): Matrix | null {
  const inv = solveSymmetric(a, identity(a.length));
  return inv ? symmetrize(inv) : null;
}

export function isFiniteMatrix(a: Matrix): boolean {
  return a.every((row) => row.every(Number.isFinite));
}
