// Moving stored data to a new format (audit A-25). A format change moves the data to a new key:
// the old entry is read with the parser of its own version, which is frozen here and never
// changed, converted, and written under the new key. The old entry is copied as it was, byte for
// byte, to a backup key before anything is written, and removed only once the new one is stored.
// An old entry that can't be read at all is left exactly where it is, never written over (as in
// history.ts), so nothing a migration does can lose data.
//
// History v1 to v2: v2 adds each rep's measurement quality (sets.ts RepQuality), each set's
// velocity spread (velocitySigma) and whether it ended in a failed rep. v1 reps have no quality,
// and stay without one: nothing is guessed. A v1 set's spread is computed from its reps, and its
// failed flag is kept where the raw entry has it: step 1.4 wrote it, though v1's parser dropped it
// on reading, so a dose rebuilt from v1 missed the failed rep.

import { velocitySigma, type RepRecord, type SetRecord } from "./sets";

const isFiniteNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function parseRepV1(data: unknown): RepRecord | null {
  if (typeof data !== "object" || data === null) return null;
  const { t, velocity, concentricMs, romDegrees } = data as Record<string, unknown>;
  if (![t, velocity, concentricMs, romDegrees].every(isFiniteNumber)) return null;
  return { t: t as number, velocity: velocity as number, concentricMs: concentricMs as number, romDegrees: romDegrees as number };
}

/** One history v1 set, as v2, or null if v1 would not have read it. */
export function parseSetV1(data: unknown): SetRecord | null {
  if (typeof data !== "object" || data === null) return null;
  const { side, startedAt, endedAt, load: weight, reps, velocityLoss, failed } = data as Record<string, unknown>;
  if (side !== "left" && side !== "right") return null;
  if (![startedAt, endedAt, velocityLoss].every(isFiniteNumber)) return null;
  if (weight !== null && !(isFiniteNumber(weight) && weight > 0)) return null;
  if (!Array.isArray(reps) || reps.length === 0) return null;
  const parsed = reps.map(parseRepV1);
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
    velocitySigma: velocitySigma(repRecords),
  };
}

/** A stored history v1 list as v2 sets, with how many malformed sets were left out; null if it is not a list. */
export function historyV1ToV2(json: string): { sets: SetRecord[]; dropped: number } | null {
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    return null;
  }
  if (!Array.isArray(data)) return null;
  const sets = data.map(parseSetV1).filter((set): set is SetRecord => set !== null);
  return { sets, dropped: data.length - sets.length };
}

/**
 * What a migration did: nothing to do ("current": the new entry exists, or "none": no old one),
 * "migrated", "unreadable" (the old entry is not a list, and is left as it is) or "blocked" (the
 * browser refused; whatever was stored is unchanged, apart from a backup).
 */
export type MigrationResult = "current" | "none" | "migrated" | "unreadable" | "blocked";

/** Where a migration keeps the old entry as it was: the old key, suffixed. */
export const preMigrationKey = (oldKey: string, newVersion: string) => `${oldKey}:pre-${newVersion}`;

/**
 * Move one exercise's history from its v1 key to its v2 key, unless the v2 key already holds
 * something. The raw v1 entry is copied to its backup key first; the v1 key is removed only once
 * v2 is stored. Sets v1 could not read are left out of v2 but stay in the backup.
 */
export function migrateHistoryV1(v1Key: string, v2Key: string): MigrationResult {
  let raw: string | null;
  try {
    if (localStorage.getItem(v2Key) !== null) return "current";
    raw = localStorage.getItem(v1Key);
  } catch {
    return "blocked";
  }
  if (raw === null) return "none";
  const converted = historyV1ToV2(raw);
  if (!converted) return "unreadable";
  const sets = [...converted.sets].sort((a, b) => a.startedAt - b.startedAt);
  try {
    localStorage.setItem(preMigrationKey(v1Key, "v2"), raw);
    localStorage.setItem(v2Key, JSON.stringify(sets));
  } catch {
    return "blocked";
  }
  try {
    localStorage.removeItem(v1Key);
  } catch {
    // Left in place: the v2 entry now wins, and the old one only uses space.
  }
  return "migrated";
}
