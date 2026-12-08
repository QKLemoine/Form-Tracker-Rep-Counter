import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { addSets, dayKey, exportHistory, importHistory, loadHistory } from "./history";
import { prescriptionDose } from "./model/planner";
import { buildSideModel, modelDays, type ModelDay } from "./model/trainingModel";
import {
  addPlannedSessions,
  compareSession,
  describeAdherence,
  exportPlannedSessions,
  importPlannedSessions,
  latestAdherence,
  loadPlannedSessions,
  plannedSession,
  type PlannedSession,
} from "./plannedSessions";
import type { SetRecord } from "./sets";

const KEY = "form-trainer:planned:v1:curl";

let items: Map<string, string>;
function stubStorage(overrides: Partial<Storage> = {}) {
  items = new Map();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => items.get(k) ?? null,
    setItem: (k: string, v: string) => void items.set(k, v),
    removeItem: (k: string) => void items.delete(k),
    ...overrides,
  });
}
beforeEach(() => stubStorage());
afterEach(() => vi.unstubAllGlobals());

const day = (n: number, hour = 18) => new Date(2026, 10, 2 + n, hour);

/** A set with reps slowing from `speed` by `drop` deg/s per rep. */
function set(date: Date, speed = 150, reps = 8, drop = 3, side: "left" | "right" = "right"): SetRecord {
  const t = date.getTime();
  return {
    side,
    startedAt: t,
    endedAt: t + reps * 3000,
    load: 10,
    reps: Array.from({ length: reps }, (_, i) => ({ t: t + i * 3000, velocity: speed - drop * i, concentricMs: 800, romDegrees: 60 })),
    velocityLoss: (drop * (reps - 1)) / speed,
    failed: false,
    velocitySigma: 0,
  };
}

const record = (dayIndex: number, overrides: Partial<PlannedSession> = {}): PlannedSession => ({
  day: dayKey(day(dayIndex).getTime()),
  side: "right",
  recordedAt: day(dayIndex).getTime(),
  prescription: { sets: 3, cutoff: 0.2 },
  plannedDose: { stimulus: 8, fatigue: 10 },
  predictedReadiness: { mean: 150, sd: 5 },
  ...overrides,
});

describe("plannedSession", () => {
  it("records the prescription, its planned dose and the model's prediction before the day's reading", () => {
    const sets = [set(day(0)), set(day(2)), set(day(4))];
    const model = buildSideModel(sets, "right", day(7, 9));
    const today = { day: dayKey(day(7).getTime()), sets: 4, cutoff: 0.25 };
    const { mean, sd } = model.model.readiness();
    expect(plannedSession(today, "right", model)).toEqual({
      day: today.day,
      side: "right",
      recordedAt: 0,
      prescription: { sets: 4, cutoff: 0.25 },
      plannedDose: prescriptionDose({ sets: 4, cutoff: 0.25 }),
      predictedReadiness: { mean, sd },
    });
  });

  it("uses the planner's reps-to-cutoff for the planned dose", () => {
    const model = buildSideModel([set(day(0))], "right", day(2, 9));
    const today = { day: dayKey(day(2).getTime()), sets: 3, cutoff: 0.2 };
    const repsAtCutoff = () => 12;
    expect(plannedSession(today, "right", model, repsAtCutoff).plannedDose).toEqual(prescriptionDose({ sets: 3, cutoff: 0.2 }, repsAtCutoff));
  });
});

describe("addPlannedSessions", () => {
  it("stores one record per side and day: the first stands", () => {
    expect(addPlannedSessions("curl", [record(0)])).toBe(1);
    // A later set of the same session tries again, with the plan as re-planned since.
    expect(addPlannedSessions("curl", [record(0, { prescription: { sets: 5, cutoff: 0.3 }, recordedAt: day(0, 19).getTime() })])).toBe(0);
    expect(addPlannedSessions("curl", [record(0, { side: "left" }), record(2)])).toBe(2);
    expect(loadPlannedSessions("curl")).toEqual([record(0), record(0, { side: "left" }), record(2)]);
  });

  it("keeps one record of a side and day passed twice at once", () => {
    expect(addPlannedSessions("curl", [record(0), record(0, { plannedDose: { stimulus: 1, fatigue: 1 } })])).toBe(1);
    expect(loadPlannedSessions("curl")).toEqual([record(0)]);
  });

  it("skips malformed records", () => {
    expect(addPlannedSessions("curl", [record(0, { predictedReadiness: { mean: Number.NaN, sd: 1 } }), record(1)])).toBe(1);
    expect(loadPlannedSessions("curl")).toEqual([record(1)]);
  });

  it("never writes over a stored list it can't read", () => {
    items.set(KEY, "{not json");
    expect(addPlannedSessions("curl", [record(0)], 7)).toBeNull();
    expect(items.get(KEY)).toBe("{not json");
    expect(items.get(`${KEY}:corrupt:7`)).toBe("{not json");
  });

  it("copies a list with unreadable records aside before leaving them out, and backs up before each write", () => {
    const raw = JSON.stringify([record(0), { day: "bad" }]);
    items.set(KEY, raw);
    expect(addPlannedSessions("curl", [record(1)], 7)).toBe(1);
    expect(items.get(`${KEY}:corrupt:7`)).toBe(raw);
    expect(items.get(`${KEY}:backup`)).toBe(raw);
    expect(loadPlannedSessions("curl")).toEqual([record(0), record(1)]);
  });

  it("returns null when the browser refuses", () => {
    stubStorage({
      setItem: () => {
        throw new Error("quota");
      },
    });
    expect(addPlannedSessions("curl", [record(0)])).toBeNull();
  });
});

describe("adherence", () => {
  const done = (fatigue: number, readiness = 140, noise = 0.04): ModelDay => ({ day: record(0).day, dose: { stimulus: 0, fatigue }, readiness, noise });

  it("is the logged fatigue dose over the planned one", () => {
    const a = compareSession(record(0), done(18), 5);
    expect(a.doseRatio).toBeCloseTo(1.8, 10);
    expect(a.setsDone).toBe(5);
    expect(a.readiness).toBe(140);
    // The prediction's own sd and the reading's noise (4% of 150 = 6) add in quadrature.
    expect(a.predictionSd).toBeCloseTo(Math.sqrt(5 ** 2 + 6 ** 2), 10);
    expect(describeAdherence(a)).toBe(`5 of 3 sets, 1.8× the planned volume; first set 140°/s, predicted 150 ± ${Math.round(1.96 * Math.sqrt(61))}°/s. Well over plan: the fatigue limit only holds for the planned dose.`);
  });

  it("does not warn near the plan, and gives no ratio when nothing was planned", () => {
    expect(describeAdherence(compareSession(record(0), done(10), 3))).toMatch(/^3 of 3 sets, 1\.0× the planned volume; [^W]*$/);
    expect(compareSession(record(0, { plannedDose: { stimulus: 0, fatigue: 0 } }), done(10), 3).doseRatio).toBeNull();
  });

  it("compares the latest recorded session on the side with its logged sets", () => {
    const sets = [set(day(0)), set(day(0, 19)), set(day(2)), ...[18, 19, 20, 21, 22, 23].map((h) => set(day(4, h))), set(day(4), 150, 8, 3, "left")];
    const records = [record(0), record(2), record(4), record(6), record(4, { side: "left" })];
    const a = latestAdherence(records, sets, "right")!;
    // Day 6 has no sets yet, so day 4's record is the latest with something to compare.
    expect(a.record).toEqual(record(4));
    expect(a.setsDone).toBe(6);
    const logged = modelDays(sets, "right").find((d) => d.day === record(4).day)!;
    expect(a.doseRatio).toBeCloseTo(logged.dose.fatigue / 10, 10);
    expect(latestAdherence(records, sets, "left")!.setsDone).toBe(1);
  });

  it("is null without records, as for every log from before they existed", () => {
    expect(latestAdherence([], [set(day(0))], "right")).toBeNull();
    expect(latestAdherence([record(0, { side: "left" })], [set(day(0))], "right")).toBeNull();
  });
});

describe("old logs and export files", () => {
  it("loads an empty list when nothing was ever recorded, and leaves the training log as it was", () => {
    const v1 = [set(day(0))].map(({ failed: _f, velocitySigma: _s, ...rest }) => rest);
    items.set("form-trainer:history:v1:curl", JSON.stringify(v1));
    expect(loadPlannedSessions("curl")).toEqual([]);
    expect(loadHistory("curl")).toHaveLength(1);
    expect(latestAdherence(loadPlannedSessions("curl"), loadHistory("curl"), "right")).toBeNull();
  });

  it("imports a history export made before records were exported", () => {
    addSets("curl", [set(day(0))]);
    const file = JSON.stringify(exportHistory(["curl"]));
    stubStorage();
    expect(importHistory(file, ["curl"])).toEqual({ curl: 1 });
    expect(importPlannedSessions(file, ["curl"])).toEqual({});
  });

  it("round-trips records with the export, beside its sets", () => {
    addSets("curl", [set(day(0))]);
    addPlannedSessions("curl", [record(0)]);
    const file = JSON.stringify({ ...exportHistory(["curl"]), plannedSessions: exportPlannedSessions(["curl"]) });
    stubStorage();
    expect(importHistory(file, ["curl"])).toEqual({ curl: 1 });
    expect(importPlannedSessions(file, ["curl"])).toEqual({ curl: 1 });
    expect(loadPlannedSessions("curl")).toEqual([record(0)]);
    expect(importPlannedSessions(file, ["curl"])).toEqual({ curl: 0 });
  });

  it("rejects malformed records in a file without storing any", () => {
    const file = JSON.stringify({ plannedSessions: { curl: [record(0), { day: 1 }] } });
    expect(importPlannedSessions(file, ["curl"])).toBeNull();
    expect(loadPlannedSessions("curl")).toEqual([]);
  });
});
