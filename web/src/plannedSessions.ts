// What the plan asked for, kept beside what was done (audit A-18). When a planned session starts
// (its day's first set on that side is logged), the app stores what it prescribed, the dose that
// prescription was planned to give, and the readiness the model predicted for the day before
// seeing it. Comparing that with the day's logged sets shows how closely the plan was followed
// ("1.8× the planned volume"); the planner's fatigue limit only holds for the dose it planned.
//
// Records go under a key of their own per exercise, beside the training log and with the same
// guarantees as history.ts: one record per side and day, never replaced once stored; a stored list
// that can't be read is never written over; one with unreadable records is copied to a corrupt
// key before they are left out; and the list before each write is kept under a backup key. A log
// from before this existed simply has no records, and nothing else changes.

import type { Side } from "./exercises";
import { dayKey } from "./history";
import type { TrainingDose } from "./model/fitnessFatigue";
import { prescriptionDose, type Prescription } from "./model/planner";
import { modelDays, type ModelDay, type SideModel, type TodaySession } from "./model/trainingModel";
import type { SetRecord } from "./sets";
import { load, save } from "./storage";

export interface PlannedSession {
  /** The day it was planned for (dayKey). */
  day: string;
  side: Side;
  /** When it was recorded: the start of the day's first set. */
  recordedAt: number;
  prescription: Prescription;
  /** Model doses of the session done as prescribed (prescriptionDose). */
  plannedDose: TrainingDose;
  /** Readiness the model predicted for the day before its first reading, deg/s at the reference load. */
  predictedReadiness: { mean: number; sd: number };
}

/**
 * The record of today's planned session on a side, from the model as it stood before the day's
 * first set: its prediction for today has not seen today's reading. `recordedAt` is set when the
 * session starts.
 */
export function plannedSession(today: TodaySession, side: Side, model: SideModel, repsAtCutoff?: (cutoff: number) => number, lossAtCutoff?: (cutoff: number) => number): PlannedSession {
  const prescription = { sets: today.sets, cutoff: today.cutoff };
  const { mean, sd } = model.model.readiness();
  return { day: today.day, side, recordedAt: 0, prescription, plannedDose: prescriptionDose(prescription, repsAtCutoff, lossAtCutoff), predictedReadiness: { mean, sd } };
}

const plannedKey = (exerciseName: string) => `form-trainer:planned:v1:${exerciseName}`;
const backupKey = (exerciseName: string) => `${plannedKey(exerciseName)}:backup`;
const corruptKey = (exerciseName: string, t: number) => `${plannedKey(exerciseName)}:corrupt:${t}`;

const isFiniteNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null;

/** One stored record, or null if anything about it is malformed. */
export function parsePlannedSession(data: unknown): PlannedSession | null {
  if (!isObject(data)) return null;
  const { day, side, recordedAt, prescription, plannedDose, predictedReadiness } = data;
  if (typeof day !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(day)) return null;
  if ((side !== "left" && side !== "right") || !isFiniteNumber(recordedAt)) return null;
  if (!isObject(prescription) || !isObject(plannedDose) || !isObject(predictedReadiness)) return null;
  const { sets, cutoff } = prescription;
  if (!Number.isInteger(sets) || (sets as number) <= 0 || !isFiniteNumber(cutoff) || !(cutoff > 0 && cutoff < 1)) return null;
  const { stimulus, fatigue } = plannedDose;
  if (!isFiniteNumber(stimulus) || !isFiniteNumber(fatigue) || stimulus < 0 || fatigue < 0) return null;
  const { mean, sd } = predictedReadiness;
  if (!isFiniteNumber(mean) || !isFiniteNumber(sd) || sd < 0) return null;
  return { day, side, recordedAt, prescription: { sets: sets as number, cutoff }, plannedDose: { stimulus, fatigue }, predictedReadiness: { mean, sd } };
}

/** Every well-formed record in a stored list, and how many malformed ones were left out; null if it is not a list. */
export function parsePlannedSessions(json: string | null): { records: PlannedSession[]; dropped: number } | null {
  if (!json) return null;
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    return null;
  }
  if (!Array.isArray(data)) return null;
  const records = data.map(parsePlannedSession).filter((r): r is PlannedSession => r !== null);
  return { records, dropped: data.length - records.length };
}

/** Every well-formed planned-session record of an exercise, oldest first; empty if none, or if storage is blocked. */
export function loadPlannedSessions(exerciseName: string): PlannedSession[] {
  return load(plannedKey(exerciseName), parsePlannedSessions)?.records ?? [];
}

function setRaw(storageKey: string, value: string): boolean {
  try {
    localStorage.setItem(storageKey, value);
    return true;
  } catch {
    return false;
  }
}

const sameSession = (a: PlannedSession, b: PlannedSession) => a.side === b.side && a.day === b.day;

/**
 * Store records, skipping malformed ones and any for a side and day already stored (the first one
 * stands). Returns how many were new, or null if nothing was stored: the browser refused, or the
 * stored list is not a list, which is never written over.
 */
export function addPlannedSessions(exerciseName: string, records: readonly PlannedSession[], now = Date.now()): number | null {
  const key = plannedKey(exerciseName);
  let raw: string | null;
  try {
    raw = localStorage.getItem(key);
  } catch {
    return null;
  }
  const stored = raw === null ? { records: [], dropped: 0 } : parsePlannedSessions(raw);
  if (raw !== null && (!stored || stored.dropped > 0) && !setRaw(corruptKey(exerciseName, now), raw)) return null;
  if (!stored) return null;
  const fresh: PlannedSession[] = [];
  for (const record of records.map(parsePlannedSession)) {
    if (record && ![...stored.records, ...fresh].some((old) => sameSession(old, record))) fresh.push(record);
  }
  if (fresh.length === 0) return 0;
  if (raw !== null && !setRaw(backupKey(exerciseName), raw)) return null;
  const all = [...stored.records, ...fresh].sort((a, b) => a.day.localeCompare(b.day) || a.recordedAt - b.recordedAt);
  return save(key, all) ? fresh.length : null;
}

/** How a planned session went, against its record. */
export interface Adherence {
  record: PlannedSession;
  /** Sets logged that day on that side. */
  setsDone: number;
  /** Logged fatigue dose over the planned one: 1 is as planned, 1.8 is 1.8× the planned volume; null if none was planned. */
  doseRatio: number | null;
  /** The day's readiness reading, deg/s at the reference load. */
  readiness: number;
  /** Its standard deviation about the prediction: the prediction's and the reading's own noise. */
  predictionSd: number;
}

/** A planned session against its logged day (modelDays) and the number of sets logged that day. */
export function compareSession(record: PlannedSession, done: ModelDay, setsDone: number): Adherence {
  const planned = record.plannedDose.fatigue;
  const noise = done.noise * record.predictedReadiness.mean;
  return {
    record,
    setsDone,
    doseRatio: planned > 0 ? done.dose.fatigue / planned : null,
    readiness: done.readiness,
    predictionSd: Math.sqrt(record.predictedReadiness.sd ** 2 + noise ** 2),
  };
}

/** The latest recorded planned session on a side that has logged sets, compared with what was done; null if none has. */
export function latestAdherence(records: readonly PlannedSession[], sets: readonly SetRecord[], side: Side): Adherence | null {
  const own = sets.filter((s) => s.side === side);
  const loggedDays = new Set(own.map((s) => dayKey(s.startedAt)));
  const record = records.filter((r) => r.side === side && loggedDays.has(r.day)).at(-1);
  if (!record) return null;
  // Only built when a record matches: modelDays replays the side's whole log.
  const done = modelDays(own, side).find((d) => d.day === record.day)!;
  return compareSession(record, done, own.filter((s) => dayKey(s.startedAt) === record.day).length);
}

/** Adherence in plain words, e.g. "5 of 3 sets, 1.8× the planned volume; first set 142°/s, predicted 150 ± 12°/s". */
export function describeAdherence(a: Adherence): string {
  const ratio = a.doseRatio === null ? "" : `, ${a.doseRatio.toFixed(1)}× the planned volume`;
  const warning = a.doseRatio !== null && a.doseRatio >= 1.5 ? " Well over plan: the fatigue limit only holds for the planned dose." : "";
  const speed = `first set ${Math.round(a.readiness)}°/s, predicted ${Math.round(a.record.predictedReadiness.mean)} ± ${Math.round(1.96 * a.predictionSd)}°/s`;
  return `${a.setsDone} of ${a.record.prescription.sets} sets${ratio}; ${speed}.${warning}`;
}

/** Every exercise's records, for the export file. */
export const exportPlannedSessions = (exerciseNames: readonly string[]): Record<string, PlannedSession[]> =>
  Object.fromEntries(exerciseNames.map((name) => [name, loadPlannedSessions(name)]));

/**
 * Merge the records of an export file. Returns how many were new per exercise, an empty result for
 * a file made before records were exported, or null if its records are malformed or could not be
 * stored. Exercises this app doesn't know are skipped.
 */
export function importPlannedSessions(json: string, exerciseNames: readonly string[]): Record<string, number> | null {
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    return null;
  }
  if (!isObject(data)) return null;
  const { plannedSessions } = data;
  if (plannedSessions === undefined) return {};
  if (!isObject(plannedSessions)) return null;
  const parsed: Record<string, PlannedSession[]> = {};
  for (const name of exerciseNames) {
    const list = plannedSessions[name];
    if (list === undefined) continue;
    const read = parsePlannedSessions(JSON.stringify(list));
    if (!read || read.dropped > 0) return null;
    parsed[name] = read.records;
  }
  const added: Record<string, number> = {};
  for (const [name, records] of Object.entries(parsed)) {
    const count = addPlannedSessions(name, records);
    if (count === null) return null;
    added[name] = count;
  }
  return added;
}
