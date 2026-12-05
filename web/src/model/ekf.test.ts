import { describe, expect, it } from "vitest";
import { ExtendedKalmanFilter } from "./ekf";
import { diag, identity, type Matrix } from "./linalg";

const isSymmetric = (P: Matrix) => P.every((row, i) => row.every((v, j) => v === P[j][i]));

/** Constant-value model: one hidden number, measured directly. */
const scalar = (x0: number, p0: number) => new ExtendedKalmanFilter([x0], [[p0]]);
const id = (x: number[]) => x;
const jacId = (x: number[]) => identity(x.length);

describe("ExtendedKalmanFilter", () => {
  it("matches the closed-form scalar Kalman update", () => {
    const f = scalar(0, 4);
    const r = f.update([2], id, jacId, [[1]]);
    // K = 4 / 5, x = 1.6, P = (1 − K)·4 = 0.8.
    expect(f.x[0]).toBeCloseTo(1.6);
    expect(f.P[0][0]).toBeCloseTo(0.8);
    expect(r.innovation[0]).toBe(2);
    expect(r.innovationCovariance[0][0]).toBe(5);
    expect(r.nis).toBeCloseTo(4 / 5);
    expect(r.applied).toBe(true);
    expect(r.inflation).toBe(1);
  });

  it("predicts through a linear model", () => {
    const f = new ExtendedKalmanFilter([1, 2], diag([1, 1]));
    const F = [
      [1, 1],
      [0, 1],
    ];
    f.predict(
      (x) => [x[0] + x[1], x[1]],
      () => F,
      diag([0.1, 0.1]),
    );
    expect(f.x).toEqual([3, 2]);
    expect(f.P).toEqual([
      [2.1, 1],
      [1, 1.1],
    ]);
  });

  it("handles a nonlinear measurement and keeps P symmetric", () => {
    // State [a, b], measurement a·b.
    const f = new ExtendedKalmanFilter([2, 3], [
      [1, 0.2],
      [0.2, 0.5],
    ]);
    for (let i = 0; i < 20; i++) {
      f.update(
        [6.5],
        (x) => [x[0] * x[1]],
        (x) => [[x[1], x[0]]],
        [[0.01]],
      );
      expect(isSymmetric(f.P)).toBe(true);
    }
    expect(f.x[0] * f.x[1]).toBeCloseTo(6.5, 1);
  });

  it("gives an outlier a huge NIS and stays finite", () => {
    const f = scalar(100, 4);
    const r = f.update([1e9], id, jacId, [[1]]);
    expect(r.nis).toBeGreaterThan(1e15);
    expect(Number.isFinite(r.nis)).toBe(true);
    expect(f.x.every(Number.isFinite)).toBe(true);
    expect(f.P[0][0]).toBeGreaterThan(0);
  });

  it("caps an outlier's pull when a robust threshold is set", () => {
    const plain = scalar(100, 4);
    const robust = scalar(100, 4);
    plain.update([1000], id, jacId, [[1]]);
    const r = robust.update([1000], id, jacId, [[1]], { robustThreshold: 9 });
    expect(r.inflation).toBeGreaterThan(1);
    expect(r.applied).toBe(true);
    // At the threshold (|ν| = 3·√5) the step would be K·ν = 0.8·3·√5 ≈ 5.4.
    expect(robust.x[0] - 100).toBeCloseTo(0.8 * 3 * Math.sqrt(5), 6);
    expect(plain.x[0]).toBeGreaterThan(800);
  });

  it("does not down-weight ordinary measurements", () => {
    const f = scalar(0, 4);
    const r = f.update([2], id, jacId, [[1]], { robustThreshold: 9 });
    expect(r.inflation).toBe(1);
    expect(f.x[0]).toBeCloseTo(1.6);
  });

  it("still follows a genuine shift under the robust threshold", () => {
    const f = scalar(0, 1);
    for (let i = 0; i < 200; i++) {
      f.predict(id, jacId, [[0.01]]);
      f.update([50], id, jacId, [[1]], { robustThreshold: 9 });
    }
    expect(f.x[0]).toBeCloseTo(50, 0);
  });

  it("skips NaN and infinite measurements without touching the state", () => {
    const f = scalar(5, 2);
    for (const z of [NaN, Infinity, -Infinity]) {
      const r = f.update([z], id, jacId, [[1]]);
      expect(r.applied).toBe(false);
      expect(r.nis).toBe(Infinity);
    }
    expect(f.x).toEqual([5]);
    expect(f.P).toEqual([[2]]);
  });

  it("skips an update whose innovation covariance is not positive", () => {
    const f = scalar(5, 0);
    const r = f.update([6], id, jacId, [[0]]);
    expect(r.applied).toBe(false);
    expect(f.x).toEqual([5]);
  });

  it("round-trips its state", () => {
    const f = new ExtendedKalmanFilter([1, 2], diag([3, 4]));
    const g = new ExtendedKalmanFilter([0, 0], diag([1, 1]));
    g.state = JSON.parse(JSON.stringify(f.state));
    expect(g.state).toEqual(f.state);
    expect(() => (g.state = { x: [1], P: [[1]] })).toThrow(RangeError);
  });
});
