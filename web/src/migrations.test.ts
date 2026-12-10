import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { addSets, exportHistory, importHistory, loadHistory } from "./history";
import { historyV1ToV2, migrateHistoryV1 } from "./migrations";
import { setDoses, velocitySigma, type SetRecord } from "./sets";

const V1 = "form-trainer:history:v1:bicep_curl";
const V2 = "form-trainer:history:v2:bicep_curl";
const BACKUP = `${V1}:pre-v2`;

/** A set as history v1 stored it: no quality, no spread, and a failed flag only if step 1.4 wrote one. */
const v1Set = (startedAt: number, velocities: number[], extra: Record<string, unknown> = {}) => ({
  side: "right",
  startedAt,
  endedAt: startedAt + 3000 * (velocities.length - 1),
  load: 12,
  reps: velocities.map((velocity, i) => ({ t: startedAt + 3000 * i, velocity, concentricMs: 60000 / velocity, romDegrees: 60 })),
  velocityLoss: 0.1,
  ...extra,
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

describe("history v1 to v2", () => {
  const clean = v1Set(2000, [100, 98, 95, 93]);
  // Written after step 1.4: the raw entry carries the failed flag that v1's parser dropped.
  const failed = v1Set(1000, [100, 96, 90], { failed: true, velocityLoss: 1 });
  const raw = JSON.stringify([clean, { ...v1Set(1500, [90]), velocityLoss: null }, failed]);

  it("migrates a v1 log on first read, unchanged in meaning, keeping the raw log first", () => {
    items.set(V1, raw);
    const sets = loadHistory("bicep_curl");
    // Every v1 field is as it was; the sets are in time order, and the malformed one is left out.
    expect(sets.map(({ failed: _f, velocitySigma: _s, ...v1 }) => v1)).toEqual([failed, clean].map((v1) => ({ ...v1, failed: undefined })).map(({ failed: _f, ...v1 }) => v1));
    expect(sets.map((set) => set.failed)).toEqual([true, false]);
    expect(sets[1].velocitySigma).toBeCloseTo(velocitySigma(clean.reps)!);
    expect(sets.every((set) => set.reps.every((rep) => rep.quality === undefined))).toBe(true);
    // The raw v1 log is kept byte for byte, malformed set included, and the v1 key is gone.
    expect(items.get(BACKUP)).toBe(raw);
    expect(items.has(V1)).toBe(false);
    expect(JSON.parse(items.get(V2)!)).toEqual(sets);
    // A second read finds v2 and leaves it alone.
    expect(migrateHistoryV1(V1, V2)).toBe("current");
    expect(loadHistory("bicep_curl")).toEqual(sets);
  });

  it("counts the failed rep in doses rebuilt from a migrated log", () => {
    items.set(V1, raw);
    const migrated = loadHistory("bicep_curl")[0];
    const asV1Read = { ...migrated, failed: false };
    expect(setDoses(migrated, 12).fatigue).toBeGreaterThan(setDoses(asV1Read, 12).fatigue + 1.5);
  });

  it("migrates before adding a set, so the v1 sets are not orphaned", () => {
    items.set(V1, raw);
    const next: SetRecord = { ...historyV1ToV2(JSON.stringify([v1Set(9000, [100, 97, 95])]))!.sets[0] };
    expect(addSets("bicep_curl", [next])).toBe(1);
    expect(loadHistory("bicep_curl").map((set) => set.startedAt)).toEqual([1000, 2000, 9000]);
  });

  it("leaves an unreadable v1 log exactly as it is, and writes nothing over it", () => {
    items.set(V1, "{truncated");
    expect(loadHistory("bicep_curl")).toEqual([]);
    expect(addSets("bicep_curl", historyV1ToV2(JSON.stringify([v1Set(9000, [100, 97])]))!.sets)).toBeNull();
    expect(items.get(V1)).toBe("{truncated");
    expect(items.has(V2)).toBe(false);
  });

  it("leaves the v1 log in place if the browser refuses the v2 write", () => {
    items.set(V1, raw);
    stubStorage({ getItem: (k: string) => (k === V1 ? raw : null), setItem: () => { throw new Error("quota"); } });
    expect(migrateHistoryV1(V1, V2)).toBe("blocked");
    expect(addSets("bicep_curl", [])).toBeNull();
  });

  it("does nothing without a v1 log", () => {
    expect(migrateHistoryV1(V1, V2)).toBe("none");
    expect(items.size).toBe(0);
  });

  it("imports a v1 export file as its log would have migrated, and exports v2", () => {
    const file = JSON.stringify({ format: "form-trainer-history", version: 1, exportedAt: "2026-01-01T00:00:00.000Z", exercises: { bicep_curl: [failed, clean] } });
    expect(importHistory(file, ["bicep_curl"])).toEqual({ bicep_curl: 2 });
    const sets = loadHistory("bicep_curl");
    expect(sets.map((set) => set.failed)).toEqual([true, false]);
    const exported = exportHistory(["bicep_curl"]);
    expect(exported.version).toBe(2);
    stubStorage();
    expect(importHistory(JSON.stringify(exported), ["bicep_curl"])).toEqual({ bicep_curl: 2 });
    expect(loadHistory("bicep_curl")).toEqual(sets);
  });

  it("round-trips each rep's quality through the v2 log", () => {
    const quality = { observedFrames: 28, interpolatedFrames: 2, meanConfidence: 0.91, fps: 29.7, droppedFrames: 1, yaw: 8.5, delegate: "GPU", modelSource: "mediapipe-pose-full@4eaa5eb7a983" };
    const [base] = historyV1ToV2(JSON.stringify([v1Set(1000, [100, 97, 96])]))!.sets;
    const set: SetRecord = { ...base, reps: base.reps.map((rep) => ({ ...rep, quality })) };
    expect(addSets("bicep_curl", [set])).toBe(1);
    expect(loadHistory("bicep_curl")).toEqual([set]);
    // A malformed quality record makes the set unreadable, so it is not stored.
    const bad = { ...set, startedAt: 5000, reps: [{ ...set.reps[0], quality: { ...quality, fps: "fast" } }] };
    expect(addSets("bicep_curl", [bad as unknown as SetRecord])).toBe(0);
  });
});
