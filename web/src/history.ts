// The training log: every finished set, per exercise, in the browser's localStorage. Only per-set
// summaries are kept (weight, and each rep's velocity and timing), never video or landmarks, so
// years of training stay well under the storage limit. Export and import move it between devices
// and keep it safe from the browser clearing site data; the fitness-fatigue model is fitted from it.
//
// The log is in format v2: each rep also keeps how well it was measured (sets.ts RepQuality), and
// each set its velocity spread and whether it ended in a failed rep, and optionally the reps the
// user said they had left in reserve (tapped after the set; recordRir) and the cutoff its stop
// cue was set to. A v1 log is moved to v2 the
// first time it is read or written (migrations.ts), and v1 export files still import.

import { historyV1ToV2, migrateHistoryV1 } from "./migrations";
import { isRir, velocitySigma, type RepQuality, type RepRecord, type SetRecord } from "./sets";
import { load, save } from "./storage";

const historyKey = (exerciseName: string) => `form-trainer:history:v2:${exerciseName}`;
const historyV1Key = (exerciseName: string) => `form-trainer:history:v1:${exerciseName}`;
const loadKey = (exerciseName: string) => `form-trainer:load:v1:${exerciseName}`;

const isFiniteNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isCount = (v: unknown): v is number => Number.isInteger(v) && (v as number) >= 0;
const isNullable = <T>(v: unknown, check: (v: unknown) => v is T): v is T | null => v === null || check(v);
const isString = (v: unknown): v is string => typeof v === "string";

function parseQuality(data: unknown): RepQuality | null {
  if (typeof data !== "object" || data === null) return null;
  const { observedFrames, interpolatedFrames, meanConfidence, fps, droppedFrames, yaw, delegate, modelSource } = data as Record<string, unknown>;
  if (![observedFrames, interpolatedFrames, droppedFrames].every(isCount)) return null;
  if (!(isFiniteNumber(fps) && fps >= 0) || !isNullable(meanConfidence, isFiniteNumber) || !isNullable(yaw, isFiniteNumber)) return null;
  if (!isNullable(delegate, isString) || !isNullable(modelSource, isString)) return null;
  return {
    observedFrames: observedFrames as number,
    interpolatedFrames: interpolatedFrames as number,
    meanConfidence,
    fps,
    droppedFrames: droppedFrames as number,
    yaw,
    delegate,
    modelSource,
  };
}

function parseRep(data: unknown): RepRecord | null {
  if (typeof data !== "object" || data === null) return null;
  const { t, velocity, concentricMs, romDegrees, quality } = data as Record<string, unknown>;
  if (![t, velocity, concentricMs, romDegrees].every(isFiniteNumber)) return null;
  const rep: RepRecord = { t: t as number, velocity: velocity as number, concentricMs: concentricMs as number, romDegrees: romDegrees as number };
  if (quality === undefined) return rep;
  const parsed = parseQuality(quality);
  return parsed ? { ...rep, quality: parsed } : null;
}

/**
 * One stored set, or null if anything about it is malformed. A set without a velocity spread gets
 * one from its reps, and one without a failed flag did not fail.
 */
export function parseSet(data: unknown): SetRecord | null {
  if (typeof data !== "object" || data === null) return null;
  const { side, startedAt, endedAt, load: weight, reps, velocityLoss, failed, velocitySigma: sigma, rir, cutoff } = data as Record<string, unknown>;
  if (side !== "left" && side !== "right") return null;
  if (![startedAt, endedAt, velocityLoss].every(isFiniteNumber)) return null;
  if (weight !== null && !(isFiniteNumber(weight) && weight > 0)) return null;
  if (failed !== undefined && typeof failed !== "boolean") return null;
  if (sigma !== undefined && sigma !== null && !(isFiniteNumber(sigma) && sigma >= 0)) return null;
  if (rir !== undefined && !isRir(rir)) return null;
  if (cutoff !== undefined && !(isFiniteNumber(cutoff) && cutoff > 0 && cutoff <= 1)) return null;
  if (!Array.isArray(reps) || reps.length === 0) return null;
  const parsed = reps.map(parseRep);
  if (parsed.some((rep) => rep === null)) return null;
  const repRecords = parsed as RepRecord[];
  return {
    side,
    startedAt: startedAt as number,
    endedAt: endedAt as number,
    load: weight as number | null,
    reps: repRecords,
    velocityLoss: velocityLoss as number,
    failed: failed === true,
    velocitySigma: sigma === undefined ? velocitySigma(repRecords) : (sigma as number | null),
    ...(rir === undefined ? {} : { rir: rir as number }),
    ...(cutoff === undefined ? {} : { cutoff: cutoff as number }),
  };
}

/** Every well-formed set in a stored list, and how many malformed ones were left out; null if it is not a list at all. */
export function parseStoredSets(json: string | null): { sets: SetRecord[]; dropped: number } | null {
  if (!json) return null;
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    return null;
  }
  if (!Array.isArray(data)) return null;
  const sets = data.map(parseSet).filter((set): set is SetRecord => set !== null);
  return { sets, dropped: data.length - sets.length };
}

/** A stored list of sets, or null if it is not one. One malformed set rejects the whole list, so an import is never silently half-read. */
export function parseSets(json: string | null): SetRecord[] | null {
  const parsed = parseStoredSets(json);
  return parsed && parsed.dropped === 0 ? parsed.sets : null;
}

/** Every well-formed logged set of an exercise, oldest first; empty if none, or if storage is blocked. A malformed set is skipped, not the whole log. */
export function loadHistory(exerciseName: string): SetRecord[] {
  migrateHistoryV1(historyV1Key(exerciseName), historyKey(exerciseName));
  return load(historyKey(exerciseName), parseStoredSets)?.sets ?? [];
}

/** The log as it was before the last save, so one bad write can be undone by hand. */
const backupKey = (exerciseName: string) => `${historyKey(exerciseName)}:backup`;
/** A stored log that could not be fully read, kept as it was before anything was written over it. */
const corruptKey = (exerciseName: string, t: number) => `${historyKey(exerciseName)}:corrupt:${t}`;

function setRaw(storageKey: string, value: string): boolean {
  try {
    localStorage.setItem(storageKey, value);
    return true;
  } catch {
    return false;
  }
}

const sameSet = (a: SetRecord, b: SetRecord) => a.side === b.side && a.startedAt === b.startedAt;
const byStart = (a: SetRecord, b: SetRecord) => a.startedAt - b.startedAt;

/**
 * Add sets to an exercise's log, skipping any already in it and any malformed (a non-finite value
 * would be stored as null and make the set unreadable). Returns how many were new, or null if
 * nothing was stored: the browser refused, or the stored log (v2, or a v1 one not yet migrated) is
 * not a list of sets, which is never written over. A stored log with some unreadable sets is copied to a corrupt key before those sets
 * are left out, and the previous log is kept under a backup key before every write.
 */
export function addSets(exerciseName: string, sets: readonly SetRecord[], now = Date.now()): number | null {
  const key = historyKey(exerciseName);
  // Never start a v2 log beside a v1 one that has not moved: its sets would be orphaned. An
  // unreadable v1 log blocks writing, as an unreadable v2 one does, and is left as it is.
  const migration = migrateHistoryV1(historyV1Key(exerciseName), key);
  if (migration === "blocked" || migration === "unreadable") return null;
  let raw: string | null;
  try {
    raw = localStorage.getItem(key);
  } catch {
    return null; // storage blocked
  }
  const stored = raw === null ? { sets: [], dropped: 0 } : parseStoredSets(raw);
  if (raw !== null && (!stored || stored.dropped > 0) && !setRaw(corruptKey(exerciseName, now), raw)) return null;
  if (!stored) return null;
  const existing = stored.sets;
  const fresh = sets.map(parseSet).filter((set): set is SetRecord => set !== null && !existing.some((old) => sameSet(old, set)));
  if (fresh.length === 0) return 0;
  if (raw !== null && !setRaw(backupKey(exerciseName), raw)) return null;
  return save(key, [...existing, ...fresh].sort(byStart)) ? fresh.length : null;
}

/**
 * Store the reps in reserve the user tapped for a logged set, found by side and start time, or
 * clear it with null. Returns false if nothing was changed: no such set, an answer that is not
 * 0-4, storage refused, or a stored log with unreadable sets (left for addSets to deal with, so
 * this never writes over what it could not read). The previous log is kept under the backup key.
 */
export function recordRir(exerciseName: string, side: SetRecord["side"], startedAt: number, rir: number | null): boolean {
  if (rir !== null && !isRir(rir)) return false;
  const key = historyKey(exerciseName);
  let raw: string | null;
  try {
    raw = localStorage.getItem(key);
  } catch {
    return false;
  }
  const stored = parseStoredSets(raw);
  if (!stored || stored.dropped > 0) return false;
  const index = stored.sets.findIndex((set) => set.side === side && set.startedAt === startedAt);
  if (index < 0) return false;
  const { rir: _old, ...rest } = stored.sets[index];
  const sets = [...stored.sets];
  sets[index] = rir === null ? rest : { ...rest, rir };
  if (!setRaw(backupKey(exerciseName), raw!)) return false;
  return save(key, sets);
}

export interface HistoryExport {
  format: "form-trainer-history";
  version: 2;
  exportedAt: string;
  exercises: Record<string, SetRecord[]>;
}

/** Everything logged for the given exercises, as one file's contents. */
export function exportHistory(exerciseNames: readonly string[], now = new Date()): HistoryExport {
  return {
    format: "form-trainer-history",
    version: 2,
    exportedAt: now.toISOString(),
    exercises: Object.fromEntries(exerciseNames.map((name) => [name, loadHistory(name)])),
  };
}

/**
 * Merge an exported file into the log. Returns how many sets were new per exercise, or null if the
 * file is not a valid export (then nothing is changed). Exercises this app doesn't know are skipped.
 * A v1 file is read with v1's parser, as its log would have been migrated.
 */
export function importHistory(json: string, exerciseNames: readonly string[]): Record<string, number> | null {
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    return null;
  }
  if (typeof data !== "object" || data === null) return null;
  const { format, version, exercises } = data as Record<string, unknown>;
  if (format !== "form-trainer-history" || (version !== 1 && version !== 2) || typeof exercises !== "object" || exercises === null) return null;
  const parsed: Record<string, SetRecord[]> = {};
  for (const name of exerciseNames) {
    const sets = (exercises as Record<string, unknown>)[name];
    if (sets === undefined) continue;
    const v1 = version === 1 ? historyV1ToV2(JSON.stringify(sets)) : null;
    const valid = version === 1 ? (v1 && v1.dropped === 0 ? v1.sets : null) : parseSets(JSON.stringify(sets));
    if (!valid) return null;
    parsed[name] = valid;
  }
  const added: Record<string, number> = {};
  for (const [name, sets] of Object.entries(parsed)) {
    const count = addSets(name, sets);
    if (count === null) return null;
    added[name] = count;
  }
  return added;
}

/** The weight most often trained with, used as the reference load for dose: the median of the logged loads, or null if none were entered. */
export function referenceLoad(sets: readonly Pick<SetRecord, "load">[]): number | null {
  const loads = sets.map((set) => set.load).filter((v): v is number => v !== null).sort((a, b) => a - b);
  if (loads.length === 0) return null;
  const mid = Math.floor(loads.length / 2);
  return loads.length % 2 ? loads[mid] : (loads[mid - 1] + loads[mid]) / 2;
}

/** The calendar day a time falls on, in the device's time zone, as YYYY-MM-DD. */
export function dayKey(t: number): string {
  const d = new Date(t);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

export interface TrainingDay {
  day: string;
  sets: SetRecord[];
}

/** Sets grouped by calendar day, oldest first. */
export function trainingDays(sets: readonly SetRecord[]): TrainingDay[] {
  const days = new Map<string, SetRecord[]>();
  for (const set of [...sets].sort(byStart)) {
    const key = dayKey(set.startedAt);
    days.set(key, [...(days.get(key) ?? []), set]);
  }
  return [...days].map(([day, daySets]) => ({ day, sets: daySets }));
}

export type WeightUnit = "kg" | "lb";
export const KG_PER_LB = 0.45359237;

export interface LoadPreference {
  /** The weight last entered, in kg, or null if none. */
  kg: number | null;
  unit: WeightUnit;
}

function parseLoadPreference(json: string | null): LoadPreference | null {
  if (!json) return null;
  try {
    const { kg, unit } = JSON.parse(json) as Record<string, unknown>;
    if (unit !== "kg" && unit !== "lb") return null;
    if (kg !== null && !(isFiniteNumber(kg) && kg > 0)) return null;
    return { kg: kg as number | null, unit };
  } catch {
    return null;
  }
}

/** The weight and unit last used for an exercise. */
export function loadLoadPreference(exerciseName: string): LoadPreference {
  return load(loadKey(exerciseName), parseLoadPreference) ?? { kg: null, unit: "kg" };
}

export function saveLoadPreference(exerciseName: string, preference: LoadPreference): boolean {
  return save(loadKey(exerciseName), preference);
}
