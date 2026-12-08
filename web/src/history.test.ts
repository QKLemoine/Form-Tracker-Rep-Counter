import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  addSets,
  dayKey,
  exportHistory,
  importHistory,
  loadHistory,
  loadLoadPreference,
  parseSets,
  parseStoredSets,
  recordRir,
  referenceLoad,
  saveLoadPreference,
  trainingDays,
} from "./history";
import type { SetRecord } from "./sets";

const set = (startedAt: number, load: number | null = 10, side: "left" | "right" = "right"): SetRecord => ({
  side,
  startedAt,
  endedAt: startedAt + 20000,
  load,
  reps: [
    { t: startedAt, velocity: 100, concentricMs: 600, romDegrees: 60 },
    { t: startedAt + 20000, velocity: 80, concentricMs: 750, romDegrees: 60 },
  ],
  velocityLoss: 0.2,
  failed: false,
  velocitySigma: null,
});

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

describe("parseSets", () => {
  it("parses what is stored", () => {
    expect(parseSets(JSON.stringify([set(1), set(2, null)]))).toEqual([set(1), set(2, null)]);
  });

  it.each([
    ["nothing", null],
    ["not JSON", "{"],
    ["not a list", "{}"],
    ["unknown side", JSON.stringify([{ ...set(1), side: "up" }])],
    ["no reps", JSON.stringify([{ ...set(1), reps: [] }])],
    ["a bad rep", JSON.stringify([{ ...set(1), reps: [{ t: 1, velocity: "fast", concentricMs: 1, romDegrees: 1 }] }])],
    ["zero load", JSON.stringify([{ ...set(1), load: 0 }])],
    ["reps in reserve out of range", JSON.stringify([{ ...set(1), rir: 5 }])],
    ["reps in reserve not a whole number", JSON.stringify([{ ...set(1), rir: 1.5 }])],
    ["a cutoff over 100%", JSON.stringify([{ ...set(1), cutoff: 1.5 }])],
    ["a zero cutoff", JSON.stringify([{ ...set(1), cutoff: 0 }])],
    ["one bad set among good ones", JSON.stringify([set(1), { ...set(2), startedAt: null }])],
  ])("rejects %s", (_name, json) => {
    expect(parseSets(json)).toBeNull();
  });
});

describe("parseStoredSets", () => {
  it("keeps the good sets of a list and counts the malformed ones", () => {
    expect(parseStoredSets(JSON.stringify([set(1), { ...set(2), velocityLoss: null }, set(3)]))).toEqual({ sets: [set(1), set(3)], dropped: 1 });
  });

  it("rejects what is not a list", () => {
    expect(parseStoredSets("{")).toBeNull();
    expect(parseStoredSets("{}")).toBeNull();
  });
});

describe("the log", () => {
  it("adds sets in time order and skips ones already logged", () => {
    expect(addSets("bicep_curl", [set(2000), set(1000)])).toBe(2);
    expect(addSets("bicep_curl", [set(1000), set(1000, 10, "left")])).toBe(1);
    expect(loadHistory("bicep_curl").map((s) => [s.startedAt, s.side])).toEqual([
      [1000, "right"],
      [1000, "left"],
      [2000, "right"],
    ]);
    expect(loadHistory("squat")).toEqual([]);
  });

  it("reports a refusal to store", () => {
    stubStorage({ setItem: () => { throw new Error("quota"); } });
    expect(addSets("bicep_curl", [set(1)])).toBeNull();
    expect(loadHistory("bicep_curl")).toEqual([]);
  });

  it("keeps every good set when one stored set is malformed", () => {
    const key = "form-trainer:history:v2:bicep_curl";
    const good = Array.from({ length: 50 }, (_, i) => set(1000 * (i + 1)));
    const stored = JSON.stringify([...good.slice(0, 25), { ...set(999_999), velocityLoss: null }, ...good.slice(25)]);
    items.set(key, stored);
    expect(loadHistory("bicep_curl")).toEqual(good);
    expect(addSets("bicep_curl", [set(100_000)], 42)).toBe(1);
    expect(loadHistory("bicep_curl")).toEqual([...good, set(100_000)]);
    // The unreadable original is kept, and so is the log before the write.
    expect(items.get(`${key}:corrupt:42`)).toBe(stored);
    expect(items.get(`${key}:backup`)).toBe(stored);
  });

  it("never writes over a stored log that is not a list of sets", () => {
    const key = "form-trainer:history:v2:bicep_curl";
    items.set(key, "{truncated");
    expect(addSets("bicep_curl", [set(1)], 7)).toBeNull();
    expect(items.get(key)).toBe("{truncated");
    expect(items.get(`${key}:corrupt:7`)).toBe("{truncated");
  });

  it("does not store a set with a non-finite value", () => {
    expect(addSets("bicep_curl", [set(1000), { ...set(2000), velocityLoss: NaN }])).toBe(1);
    expect(addSets("bicep_curl", [set(3000)])).toBe(1);
    expect(loadHistory("bicep_curl")).toEqual([set(1000), set(3000)]);
  });

  it("keeps the log before each write under a backup key", () => {
    addSets("bicep_curl", [set(1000)]);
    addSets("bicep_curl", [set(2000)]);
    expect(parseSets(items.get("form-trainer:history:v2:bicep_curl:backup") ?? null)).toEqual([set(1000)]);
  });

  it("round-trips through export and import", () => {
    addSets("bicep_curl", [set(1000), set(2000)]);
    addSets("squat", [set(3000, 60)]);
    const file = JSON.stringify(exportHistory(["bicep_curl", "squat"], new Date(0)));
    stubStorage();
    expect(importHistory(file, ["bicep_curl", "squat"])).toEqual({ bicep_curl: 2, squat: 1 });
    expect(loadHistory("bicep_curl")).toEqual([set(1000), set(2000)]);
    expect(loadHistory("squat")).toEqual([set(3000, 60)]);
    // Importing the same file again adds nothing.
    expect(importHistory(file, ["bicep_curl", "squat"])).toEqual({ bicep_curl: 0, squat: 0 });
  });

  it("rejects a malformed import without changing anything", () => {
    addSets("bicep_curl", [set(1000)]);
    const bad = JSON.stringify({ format: "form-trainer-history", version: 1, exercises: { bicep_curl: [set(5000)], squat: [{ nope: 1 }] } });
    expect(importHistory(bad, ["bicep_curl", "squat"])).toBeNull();
    expect(importHistory("not json", ["bicep_curl"])).toBeNull();
    expect(importHistory(JSON.stringify({ format: "other", version: 1, exercises: {} }), ["bicep_curl"])).toBeNull();
    expect(loadHistory("bicep_curl")).toEqual([set(1000)]);
  });
});

describe("helpers", () => {
  it("takes the median entered load as the reference", () => {
    expect(referenceLoad([])).toBeNull();
    expect(referenceLoad([set(1, null)])).toBeNull();
    expect(referenceLoad([set(1, 10), set(2, null), set(3, 14), set(4, 12)])).toBe(12);
    expect(referenceLoad([set(1, 10), set(2, 14)])).toBe(12);
  });

  it("groups sets by local calendar day", () => {
    const morning = new Date(2026, 11, 1, 9).getTime();
    const evening = new Date(2026, 11, 1, 20).getTime();
    const next = new Date(2026, 11, 2, 9).getTime();
    expect(dayKey(morning)).toBe("2026-12-01");
    const days = trainingDays([set(next), set(evening), set(morning)]);
    expect(days.map((d) => [d.day, d.sets.length])).toEqual([
      ["2026-12-01", 2],
      ["2026-12-02", 1],
    ]);
  });

  it("remembers the weight and unit per exercise", () => {
    expect(loadLoadPreference("bicep_curl")).toEqual({ kg: null, unit: "kg" });
    saveLoadPreference("bicep_curl", { kg: 9.07, unit: "lb" });
    expect(loadLoadPreference("bicep_curl")).toEqual({ kg: 9.07, unit: "lb" });
    expect(loadLoadPreference("squat")).toEqual({ kg: null, unit: "kg" });
  });
});

describe("reps in reserve (audit A-16)", () => {
  it("keeps the stop cue's cutoff with the set", () => {
    expect(parseSets(JSON.stringify([{ ...set(1), cutoff: 0.25 }]))![0].cutoff).toBe(0.25);
  });

  it("is optional: sets without it, v1 and v2, still load", () => {
    expect(parseSets(JSON.stringify([set(1)]))).toEqual([set(1)]);
    expect(parseSets(JSON.stringify([set(1)]))![0]).not.toHaveProperty("rir");
    items.set("form-trainer:history:v1:bicep_curl", JSON.stringify([set(1000)]));
    expect(loadHistory("bicep_curl")).toEqual([set(1000)]);
  });

  it("is stored with the set it was tapped for, and survives export and import", () => {
    addSets("bicep_curl", [set(1000), set(1000, 10, "left"), set(2000)]);
    expect(recordRir("bicep_curl", "left", 1000, 2)).toBe(true);
    expect(recordRir("bicep_curl", "right", 2000, 4)).toBe(true);
    expect(loadHistory("bicep_curl").map((s) => [s.side, s.startedAt, s.rir])).toEqual([
      ["right", 1000, undefined],
      ["left", 1000, 2],
      ["right", 2000, 4],
    ]);
    const file = JSON.stringify(exportHistory(["bicep_curl"], new Date(0)));
    stubStorage();
    importHistory(file, ["bicep_curl"]);
    expect(loadHistory("bicep_curl")[1].rir).toBe(2);
  });

  it("can be cleared, and keeps the log before the change under the backup key", () => {
    addSets("bicep_curl", [set(1000)]);
    recordRir("bicep_curl", "right", 1000, 1);
    expect(recordRir("bicep_curl", "right", 1000, null)).toBe(true);
    expect(loadHistory("bicep_curl")).toEqual([set(1000)]);
    expect(parseSets(items.get("form-trainer:history:v2:bicep_curl:backup") ?? null)).toEqual([{ ...set(1000), rir: 1 }]);
  });

  it("changes nothing for an unknown set, a bad answer, or a log it cannot fully read", () => {
    addSets("bicep_curl", [set(1000)]);
    const before = items.get("form-trainer:history:v2:bicep_curl");
    expect(recordRir("bicep_curl", "right", 9999, 1)).toBe(false);
    expect(recordRir("bicep_curl", "right", 1000, 7)).toBe(false);
    expect(recordRir("bicep_curl", "right", 1000, -1)).toBe(false);
    expect(items.get("form-trainer:history:v2:bicep_curl")).toBe(before);
    const corrupt = JSON.stringify([set(1000), { nope: 1 }]);
    items.set("form-trainer:history:v2:bicep_curl", corrupt);
    expect(recordRir("bicep_curl", "right", 1000, 1)).toBe(false);
    expect(items.get("form-trainer:history:v2:bicep_curl")).toBe(corrupt);
  });
});
