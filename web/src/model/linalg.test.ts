import { describe, expect, it } from "vitest";
import {
  add,
  cholesky,
  diag,
  identity,
  inverseSymmetric,
  multiply,
  multiplyVector,
  quadraticForm,
  solveSymmetric,
  subtract,
  symmetrize,
  transpose,
  type Matrix,
} from "./linalg";

const expectMatrixClose = (a: Matrix, b: Matrix, digits = 9) => {
  expect(a.length).toBe(b.length);
  a.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(b[i][j], digits)));
};

// A 5×5 symmetric positive definite matrix shaped like a filter covariance.
const spd: Matrix = [
  [4, 1, 0.5, 0.1, 0],
  [1, 3, 0.2, 0, 0.3],
  [0.5, 0.2, 2, 0.4, 0.1],
  [0.1, 0, 0.4, 1, 0.2],
  [0, 0.3, 0.1, 0.2, 0.5],
];

describe("basic operations", () => {
  it("multiplies with the right shapes", () => {
    const a = [
      [1, 2, 3],
      [4, 5, 6],
    ];
    const b = [
      [1, 0],
      [0, 1],
      [1, 1],
    ];
    expect(multiply(a, b)).toEqual([
      [4, 5],
      [10, 11],
    ]);
    expect(() => multiply(a, a)).toThrow(RangeError);
  });

  it("leaves a matrix alone when multiplied by the identity", () => {
    expectMatrixClose(multiply(spd, identity(5)), spd);
    expectMatrixClose(multiply(identity(5), spd), spd);
  });

  it("transposes, adds and subtracts", () => {
    const a = [
      [1, 2],
      [3, 4],
      [5, 6],
    ];
    expect(transpose(a)).toEqual([
      [1, 3, 5],
      [2, 4, 6],
    ]);
    expect(subtract(add(spd, spd), spd)).toEqual(spd);
  });

  it("computes matrix-vector products and quadratic forms", () => {
    expect(multiplyVector(diag([1, 2, 3]), [1, 1, 1])).toEqual([1, 2, 3]);
    expect(quadraticForm(diag([1, 2, 3]), [1, 1, 1])).toBe(6);
  });

  it("symmetrizes", () => {
    const s = symmetrize([
      [1, 2],
      [4, 1],
    ]);
    expect(s).toEqual([
      [1, 3],
      [3, 1],
    ]);
  });

  it("does not mutate its inputs", () => {
    const copy = spd.map((row) => row.slice());
    multiply(spd, spd);
    add(spd, spd);
    inverseSymmetric(spd);
    expect(spd).toEqual(copy);
  });
});

describe("Cholesky", () => {
  it("factors an SPD matrix", () => {
    const l = cholesky(spd)!;
    expectMatrixClose(multiply(l, transpose(l)), spd);
    l.forEach((row, i) => row.forEach((v, j) => j > i && expect(v).toBe(0)));
  });

  it("returns null for matrices that are not positive definite", () => {
    expect(
      cholesky([
        [1, 2],
        [2, 1],
      ]),
    ).toBeNull();
    expect(cholesky([[0]])).toBeNull();
    expect(cholesky([[NaN]])).toBeNull();
  });

  it("solves and inverts", () => {
    const b = [[1], [2], [3], [4], [5]];
    const x = solveSymmetric(spd, b)!;
    expectMatrixClose(multiply(spd, x), b);
    expectMatrixClose(multiply(spd, inverseSymmetric(spd)!), identity(5));
    expect(inverseSymmetric([[-1]])).toBeNull();
  });
});
