// The page: camera, drawing and controls. All tracking decisions live in tracking.ts.

import { DrawingUtils, PoseLandmarker, type NormalizedLandmark } from "@mediapipe/tasks-vision";
import { angleFrames, angleMatchPercent, angleRepDistance, collectingGoldenReps, goldenRepsPerArm, type CollectedRep } from "./angleScoring";
import { DEFAULT_CALIBRATION_CONFIG } from "./calibration";
import { DEFAULT_EXERCISE, EXERCISES, SIDES, type AngleRange, type Side } from "./exercises";
import { matchPercent, mostTypicalRep, repDistance, torsoSwing } from "./formScoring";
import { PoseDetector, type ModelVariant, type Pose } from "./pose";
import { poseSource } from "./poseModels";
import { mediapipeHeader } from "./poseTrack";
import { RECORDED_LANDMARKS, recordFrame, round, type LandmarkRecording, type RecordedFrame } from "./recording";
import { KG_PER_LB, addSets, dayKey, exportHistory, importHistory, loadHistory, loadLoadPreference, recordRir, saveLoadPreference, trainingDays, type LoadPreference } from "./history";
import { DEFAULT_PLANNER_CONFIG, LEARNING_PRESCRIPTION, planAndFrontier, plannedDose, type FrontierPoint, type Plan, type PlannerConfig, type Prescription } from "./model/planner";
import { doseHooks } from "./model/repsFit";
import {
  buildSideModel,
  loadPlanSettings,
  loadTodaySession,
  plansExercise,
  savePlanSettings,
  saveTodaySession,
  sessionCutoff,
  todaysSession,
  type PlanSettings,
  type SideModel,
  type TodaySession,
} from "./model/trainingModel";
import { errorMessage, runFrame } from "./frameLoop";
import { describePrescription, forecastChart, frontierChart } from "./planView";
import {
  addPlannedSessions,
  describeAdherence,
  exportPlannedSessions,
  importPlannedSessions,
  latestAdherence,
  loadPlannedSessions,
  plannedSession,
  type Adherence,
  type PlannedSession,
} from "./plannedSessions";
import { DEFAULT_SET_CONFIG, RIR_CHOICES, RIR_MAX, SetTracker, type RepUpdate, type SetRecord } from "./sets";
import { loadAngleGolden, loadGolden, saveAngleGolden, saveGolden, type AngleGoldenRep, type GoldenRep } from "./storage";
import { MotionTracker, trackingConfigFor, type SideSnapshot } from "./tracking";
import { FrameClock } from "./frameClock";
import { repVelocity, type RepVelocity } from "./velocity";
import { SIDE_ON_MAX_YAW, type RepView } from "./view";

/** Time to step back from the phone before recording or calibrating starts. */
const COUNTDOWN_MS = 5000;
/** Good reps a golden rep is chosen from (per arm, for the angle scorer); the most typical one is kept, so one sloppy rep can't become the reference. */
const GOLDEN_REPS = 3;
/** Landmark recordings stop by themselves after this long. */
const MAX_LANDMARK_RECORDING_MS = 60000;
const SIDE_COLOR: Record<Side, string> = { left: "#4c8dff", right: "#2dd4bf" };
/** A "set" of fewer reps is more likely stray movement (walking to the phone) than training, so it isn't logged. */
const MIN_SET_REPS = 2;
/** Training days shown in the History panel. */
const HISTORY_DAYS = 14;
/** The pose model the page loads; tracking uses its visibility thresholds. */
const POSE_MODEL: ModelVariant = "full";
/** That model, as recorded in PoseTrack headers: variant and the start of its pinned hash. */
const POSE_SOURCE = poseSource(POSE_MODEL);

/**
 * Which scorer the page shows and records golden reps for: joint angles by default, or the older
 * position-based one with ?scorer=position. Each keeps its own golden rep; the debug panel shows
 * both scores whenever both golden reps exist, to compare them on the same reps.
 */
type Scorer = "angle" | "position";
const scorer: Scorer = new URLSearchParams(location.search).get("scorer") === "position" ? "position" : "angle";

const $ = <T extends HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const stage = $<HTMLDivElement>("#stage");
const video = $<HTMLVideoElement>("#video");
const canvas = $<HTMLCanvasElement>("#overlay");
const statusEl = $<HTMLParagraphElement>("#status");
const noticeEl = $<HTMLParagraphElement>("#notice");
const setupCard = $<HTMLElement>("#setup-card");
const setupSteps = $<HTMLOListElement>("#setup-steps");
const setupGuide = $<HTMLDetailsElement>("#setup-guide");
const startButton = $<HTMLButtonElement>("#start");
const flipButton = $<HTMLButtonElement>("#flip");
const calibrateButton = $<HTMLButtonElement>("#calibrate");
const recordButton = $<HTMLButtonElement>("#record");
const exerciseSelect = $<HTMLSelectElement>("#exercise");
const debugToggle = $<HTMLButtonElement>("#debug-toggle");
const debugPanel = $<HTMLElement>("#debug");
const debugText = $<HTMLPreElement>("#debug-text");
const landmarksButton = $<HTMLButtonElement>("#record-landmarks");
const resetCalibrationButton = $<HTMLButtonElement>("#reset-calibration");
const weightInput = $<HTMLInputElement>("#weight");
const weightUnitSelect = $<HTMLSelectElement>("#weight-unit");
const endSetButton = $<HTMLButtonElement>("#end-set");
const rirPrompts = $<HTMLDivElement>("#rir-prompts");
const historyToggle = $<HTMLButtonElement>("#history-toggle");
const historyPanel = $<HTMLElement>("#history");
const historyList = $<HTMLOListElement>("#history-list");
const exportHistoryButton = $<HTMLButtonElement>("#export-history");
const importHistoryButton = $<HTMLButtonElement>("#import-history");
const importFileInput = $<HTMLInputElement>("#import-file");
const planToggle = $<HTMLButtonElement>("#plan-toggle");
const planPanel = $<HTMLElement>("#plan");
const thresholdInput = $<HTMLInputElement>("#threshold");
const thresholdValue = $<HTMLElement>("#threshold-value");
const weekdayList = $<HTMLDivElement>("#weekdays");
const planSides = $<HTMLDivElement>("#plan-sides");
const priorSessionsInput = $<HTMLSelectElement>("#prior-sessions");
const trainTab = $<HTMLButtonElement>("#train-tab");
const trainView = $<HTMLElement>("#train");
const trainColumn = $<HTMLElement>("#train > .column");
const appHeader = $<HTMLElement>(".app-header");
const tabBar = $<HTMLElement>(".tabbar");
const historySummary = $<HTMLElement>("#history-summary");
const sideEls = (side: Side) => ({
  reps: $<HTMLSpanElement>(`#reps-${side}`),
  match: $<HTMLSpanElement>(`#match-${side}`),
  velocity: $<HTMLSpanElement>(`#velocity-${side}`),
  loss: $<HTMLSpanElement>(`#loss-${side}`),
  panel: document.querySelector<HTMLElement>(`.panel[data-side="${side}"]`)!,
  note: $<HTMLDivElement>(`#note-${side}`),
  /** The ring arc around the rep count: the current rep's progress. */
  bar: document.querySelector<SVGCircleElement>(`#bar-${side}`)!,
  all: document.querySelectorAll<HTMLElement>(`[data-side="${side}"]`),
});
const hud: Record<Side, ReturnType<typeof sideEls>> = { left: sideEls("left"), right: sideEls("right") };

const ctx = canvas.getContext("2d")!;
const drawing = new DrawingUtils(ctx);

/**
 * A hands-free step in progress: counting down until `armAt`, then either collecting good reps for
 * the golden rep, or relearning each side's range from its next good reps (calibrate).
 */
type Session =
  | { kind: "golden"; armAt: number; armed: boolean; reps: CollectedRep[] }
  | { kind: "calibrate"; armAt: number; armed: boolean };

/** If a side shows no good rep this long into calibrating or recording golden reps, it is out of view or not exercising; stop waiting for it. */
const CALIBRATION_WAIT_MS = 20000;

let exercise = EXERCISES[DEFAULT_EXERCISE];
let tracker = new MotionTracker(exercise, trackingConfigFor(POSE_MODEL));
let snapshots: Record<Side, SideSnapshot> | null = null;
const noDistances = (): Record<Side, Record<Scorer, number | null>> => ({ left: { angle: null, position: null }, right: { angle: null, position: null } });
/** Distance of each side's last completed rep from each scorer's golden rep, once there is one. */
let lastDistance = noDistances();
/** The position scorer's golden rep (stored as v2). */
let golden: GoldenRep | null = loadGolden(exercise.name);
const loadAngleGoldens = (name: string): Record<Side, AngleGoldenRep | null> => ({ left: loadAngleGolden(name, "left"), right: loadAngleGolden(name, "right") });
/** The angle scorer's golden rep for each arm (stored as v3). */
let angleGoldens = loadAngleGoldens(exercise.name);
/** Which arm's golden rep each side's last rep was scored against: its own, or the other arm's when it has none. */
let angleScoredAgainst: Record<Side, Side | null> = { left: null, right: null };
const otherSide = (side: Side): Side => (side === "left" ? "right" : "left");
const hasGolden = () => (scorer === "angle" ? SIDES.some((side) => angleGoldens[side]) : golden !== null);
const percentFor = (kind: Scorer, distance: number) => (kind === "angle" ? angleMatchPercent(distance) : matchPercent(distance));
let session: Session | null = null;
let noticeTimer: ReturnType<typeof setTimeout> | undefined;
let landmarkRecording: { startedAt: number; frames: RecordedFrame[] } | null = null;
let frameIntervalMs = 0;
let lastFrameAt = 0;
const frameClock = new FrameClock();

/** Each side's sets, timed on the wall clock so logged sets carry real dates. */
const newSetTrackers = (): Record<Side, SetTracker> => ({ left: new SetTracker("left"), right: new SetTracker("right") });
let setTrackers = newSetTrackers();
/** Each side's last rep's velocity, and where its set stands. Cleared when the set ends. */
let lastVelocity: Record<Side, RepVelocity | null> = { left: null, right: null };
let lastRepUpdate: Record<Side, RepUpdate | null> = { left: null, right: null };
/** Each side's last rep's camera view; a rep filmed too far from side-on gets no velocity. */
let lastView: Record<Side, RepView | null> = { left: null, right: null };
/** Each side's tracker count when its last set ended, so the HUD counts this set's reps and End set knows reps happened. */
let countAtSetEnd: Record<Side, number> = { left: 0, right: 0 };
const repsThisSet = (side: Side) => Math.max(0, (snapshots?.[side]?.count ?? 0) - countAtSetEnd[side]);
/** The weight entered for the current exercise, in kg, and the unit it is shown in. */
let loadPreference: LoadPreference = loadLoadPreference(exercise.name);

/** Fatigue limit and training days the planner works to. */
let planSettings: PlanSettings = loadPlanSettings();
/** Fatigue limits the trade-off curve is drawn over. */
const FRONTIER_THRESHOLDS = [0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3];
interface SidePlan {
  side: Side;
  model: SideModel;
  plan: Plan;
  frontier: FrontierPoint[];
  /** What the side was planned with: its doses fitted from its own sets once there are enough (repsFit.ts). */
  config: PlannerConfig;
  /** Today's session as planned before its first set, kept all day; null if today is off-plan. */
  today: TodaySession | null;
  /** This side's sets logged today. */
  setsToday: number;
  /** Record of today's planned session, stored when its first set is logged; null once it has started or if none is planned. */
  planned: PlannedSession | null;
  /** The latest recorded planned session with logged sets, against what was done. */
  adherence: Adherence | null;
}
/** Each side's current plan, for sides with logged sets. */
let sidePlans: SidePlan[] = [];

// Back camera by default: a propped-up phone filming side-on is the main use case.
let facingMode: "environment" | "user" = "environment";
let stream: MediaStream | null = null;
let detectorPromise: Promise<PoseDetector> | null = null;
let detector: PoseDetector | null = null;
let loopRunning = false;

for (const { name, label, experimental } of Object.values(EXERCISES)) {
  exerciseSelect.add(new Option(experimental ? `${label} (experimental)` : label, name, false, name === DEFAULT_EXERCISE));
}

function setStatus(text: string, isError = false): void {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

type NoticeTone = "info" | "warn" | "danger";

/** An event (a set logged, a rep not used, an error), shown for a while under the status without replacing it. */
function showNotice(text: string, ms = 4000, tone: NoticeTone = "info"): void {
  noticeEl.textContent = text;
  noticeEl.className = `notice ${tone}`;
  noticeEl.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => (noticeEl.hidden = true), ms);
}

async function startCamera(): Promise<void> {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setStatus("Camera access needs HTTPS. Open this page over https://.", true);
    return;
  }

  stream?.getTracks().forEach((track) => track.stop());
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (err) {
    const denied = err instanceof DOMException && err.name === "NotAllowedError";
    setStatus(denied ? "Camera permission was denied. Allow it in your browser settings." : `Could not start the camera: ${err}`, true);
    return;
  }

  video.srcObject = stream;
  await video.play();
  // The first start swaps the setup card for the stage; the setup steps move under the set row with the camera tools.
  if (!setupCard.hidden) {
    setupCard.hidden = true;
    setupGuide.querySelector("summary")!.after(setupSteps);
    setupGuide.hidden = false;
    setupGuide.open = false;
  }
  document.body.classList.add("running");
  stage.hidden = false;
  stage.classList.toggle("mirrored", facingMode === "user");
  fitStage();
  startButton.hidden = true;
  flipButton.disabled = false;

  try {
    setStatus("Loading pose model…");
    detectorPromise ??= PoseDetector.create(POSE_MODEL);
    detector = await detectorPromise;
  } catch (err) {
    detectorPromise = null;
    setStatus(`Could not load the pose model: ${err}`, true);
    return;
  }
  for (const button of [calibrateButton, recordButton, landmarksButton, resetCalibrationButton]) button.disabled = false;
  renderHud();

  if (!loopRunning) {
    loopRunning = true;
    video.requestVideoFrameCallback(onFrame);
  }
}

/** The status line under the stage on one column (its min-height while running, in style.css). */
const STATUS_LINE = 28;
/** Breathing room fitStage keeps under End set on one column. */
const STAGE_FOOT = 8;
/**
 * Layout breakpoints, as in style.css: the tabs move to the top bar at TABLET; during a set the controls move to a
 * rail beside the stage at RAIL (wide screens, and any landscape screen big enough for two columns).
 */
const TABLET = "(min-width: 720px), (orientation: landscape) and (min-width: 600px) and (max-height: 500px)";
const RAIL = "(min-width: 960px), (orientation: landscape) and (min-width: 600px)";

/** Size the stage to the video's aspect ratio within the room the layout leaves it, so the overlay lines up with the video. */
function fitStage(): void {
  const { videoWidth: w, videoHeight: h } = video;
  if (!w || !h) return;
  canvas.width = w;
  canvas.height = h;
  const rail = matchMedia(RAIL).matches;
  const tablet = matchMedia(TABLET).matches;
  const style = getComputedStyle(trainView);
  const px = (value: string) => parseFloat(value) || 0;
  const innerWidth = trainView.clientWidth - px(style.paddingLeft) - px(style.paddingRight);
  const viewHeight = window.innerHeight - appHeader.offsetHeight;
  let maxWidth: number;
  let maxHeight: number;
  if (rail) {
    // Beside the rail: all the width it leaves and the full height under the top bar.
    maxWidth = innerWidth - px(style.columnGap) - trainColumn.offsetWidth;
    maxHeight = viewHeight - px(style.paddingTop) - px(style.paddingBottom);
  } else {
    // One column: edge to edge on a phone, within the page padding on a tablet. Leave room under the stage for the
    // status line, End set and (on a phone) the tab bar, so they show without scrolling.
    maxWidth = tablet ? innerWidth : document.documentElement.clientWidth;
    const navRoom = tablet ? 0 : tabBar.offsetHeight;
    const under = px(style.rowGap) + STATUS_LINE + px(getComputedStyle(trainColumn).rowGap) + endSetButton.offsetHeight + STAGE_FOOT;
    maxHeight = Math.max(viewHeight - px(style.paddingTop) - under - navRoom, window.innerHeight * 0.4);
  }
  const scale = Math.min(maxWidth / w, maxHeight / h);
  stage.style.width = `${Math.round(w * scale)}px`;
  stage.style.height = `${Math.round(h * scale)}px`;
}

function draw(landmarks: NormalizedLandmark[] | null): void {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarks) return;
  const lineWidth = Math.max(2, canvas.width / 320);
  drawing.drawConnectors(landmarks, PoseLandmarker.POSE_CONNECTIONS, { color: "#4cc38a", lineWidth });
  // Highlight each limb being measured in its side's colour.
  for (const side of SIDES) {
    if (!snapshots?.[side].visible) continue;
    const [a, b, c] = exercise.joints[side];
    drawing.drawConnectors(landmarks, [{ start: a, end: b }, { start: b, end: c }], { color: SIDE_COLOR[side], lineWidth: lineWidth * 2 });
  }
  drawing.drawLandmarks(landmarks, { color: "#e8eaed", radius: lineWidth, lineWidth: 1 });
}

function startSession(kind: Session["kind"]): void {
  const armAt = performance.now() + COUNTDOWN_MS;
  session = kind === "golden" ? { kind, armAt, armed: false, reps: [] } : { kind, armAt, armed: false };
  renderHud();
}

const notStored = (stored: boolean) => (stored ? "" : " (this visit only: the browser blocked storage)");

/** Position scorer: keep the most typical of the reps, from either arm, as its one golden rep. The angle scorer's are left as they are. */
function finishPositionGolden(reps: CollectedRep[]): void {
  const chosen = reps[mostTypicalRep(reps.map((rep) => rep.samples.map((s) => s.position)))];
  golden = { side: chosen.side, frames: chosen.samples.map((s) => s.position) };
  const stored = saveGolden(exercise.name, golden);
  session = null;
  // Earlier scores were against the previous golden rep.
  lastDistance = noDistances();
  showNotice(`Golden rep saved: the most typical of your ${reps.length} reps, from your ${chosen.side} side${notStored(stored)}`);
}

/**
 * Angle scorer: for each arm with enough good reps, keep the most typical as that arm's golden rep.
 * An arm without enough keeps the golden rep it had. The position scorer's is left as it is.
 */
function finishAngleGoldens(reps: CollectedRep[]): void {
  session = null;
  const chosen = goldenRepsPerArm(reps, exercise, GOLDEN_REPS);
  const saved = SIDES.filter((side) => chosen[side]);
  if (saved.length === 0) {
    showNotice(`No golden rep saved: neither arm did ${GOLDEN_REPS} good full reps`, 8000);
    return;
  }
  let stored = true;
  for (const side of saved) {
    const samples = chosen[side]!;
    const startedAt = samples[0].pose.t;
    const frames = samples.map(({ pose }) => ({ ...pose, t: round(pose.t - startedAt, 1) }));
    const rep: AngleGoldenRep = { side, track: { ...mediapipeHeader(POSE_SOURCE, exercise.name, false), frames } };
    angleGoldens[side] = rep;
    stored = saveAngleGolden(exercise.name, rep) && stored;
  }
  lastDistance = noDistances();
  let text = `Golden rep saved for your ${saved.join(" and ")} arm${saved.length > 1 ? "s" : ""}`;
  for (const side of SIDES.filter((s) => !chosen[s])) {
    text += `; ${side} arm: fewer than ${GOLDEN_REPS} good reps, ${angleGoldens[side] ? "kept its earlier golden rep" : `scored against your ${otherSide(side)} arm's`}`;
  }
  showNotice(text + notStored(stored), 8000);
}

const describeRange = ([rest, top]: AngleRange) => `${Math.round(rest)}°→${Math.round(top)}°`;

function resetCalibration(): void {
  tracker.resetCalibration();
}

const capitalized = (side: Side) => side[0].toUpperCase() + side.slice(1);
const span = ([rest, top]: AngleRange) => Math.abs(top - rest);

function reportCalibration(side: Side, snaps: Record<Side, SideSnapshot>): void {
  const event = snaps[side].calibrationEvent;
  if (!event) return;
  if (event.kind === "rejected") {
    showNotice(`${capitalized(side)} rep not used for calibration: ${event.reason}`);
  } else if (event.kind === "calibrated") {
    let text = `${capitalized(side)} arm calibrated from ${DEFAULT_CALIBRATION_CONFIG.repsNeeded} reps: ${describeRange(event.range)}`;
    const other = snaps[side === "left" ? "right" : "left"];
    // A big difference in range between the sides is worth pointing out, though it may be real.
    if (other.calibrated && Math.min(span(event.range), span(other.range)) < 0.6 * Math.max(span(event.range), span(other.range))) {
      const smaller = span(event.range) < span(other.range) ? side : side === "left" ? "right" : "left";
      text += `. Your ${smaller} arm moved through much less range than your other arm; recalibrate if that was a short rep.`;
    }
    showNotice(text, 8000);
  }
}

const percentText = (fraction: number) => `${Math.round(fraction * 100)}%`;

/** Log a finished set, if it has enough reps to be training rather than stray movement. */
function logSet(set: SetRecord | null): void {
  if (!set) return;
  lastRepUpdate[set.side] = null;
  lastVelocity[set.side] = null;
  lastView[set.side] = null;
  countAtSetEnd[set.side] = snapshots?.[set.side]?.count ?? countAtSetEnd[set.side];
  if (set.reps.length < MIN_SET_REPS) return;
  // The first set of a planned session starts it: store what was planned, once per side and day.
  const planned = sidePlans.find((p) => p.side === set.side)?.planned;
  if (planned?.day === dayKey(set.startedAt)) addPlannedSessions(exercise.name, [{ ...planned, recordedAt: set.startedAt }]);
  const added = addSets(exercise.name, [set]);
  showNotice(`${capitalized(set.side)} set logged: ${set.reps.length} reps${set.failed ? " and a failed rep" : ""}, velocity loss ${percentText(set.velocityLoss)}${added === null ? " (this visit only: the browser blocked storage)" : ""}`, 4000, added === null ? "warn" : "info");
  if (added !== null) askRir(set);
  renderHistory();
  schedulePlans();
}

/**
 * After a logged set, one tap for the reps the user had left in reserve (audit A-16), stored with
 * the set. Skippable, and replaced by the side's next set if left unanswered.
 */
function askRir(set: SetRecord): void {
  const exerciseName = exercise.name;
  rirPrompts.querySelector(`[data-rir-side="${set.side}"]`)?.remove();
  const row = document.createElement("div");
  row.className = "card rir-prompt";
  row.dataset.rirSide = set.side;
  const head = document.createElement("div");
  head.className = "rir-head";
  const label = document.createElement("p");
  label.className = "rir-question";
  const sideName = document.createElement("span");
  sideName.className = "side-name";
  sideName.dataset.side = set.side;
  sideName.textContent = `${capitalized(set.side)} set`;
  label.textContent = "Reps left in reserve?";
  const choices = document.createElement("div");
  choices.className = "rir-choices";
  row.append(head, label, choices);
  for (const rir of RIR_CHOICES) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = rir === RIR_MAX ? `${rir}+` : String(rir);
    button.addEventListener("click", () => {
      row.remove();
      if (!recordRir(exerciseName, set.side, set.startedAt, rir)) showNotice("Couldn't save reps in reserve: the browser blocked storage.", 4000, "warn");
      renderHistory();
      schedulePlans();
    });
    choices.append(button);
  }
  const skip = document.createElement("button");
  skip.type = "button";
  skip.className = "quiet skip";
  skip.textContent = "Skip";
  skip.addEventListener("click", () => row.remove());
  head.append(sideName, skip);
  rirPrompts.append(row);
}

let plansScheduled = false;
/**
 * Re-plan once the page is idle rather than now: a set is logged from inside the camera's frame
 * callback, and rebuilding the models and planning takes tens of milliseconds, which would stall
 * frames just as the user is moving. Several sets ending together re-plan once. The next set
 * cannot start before the set gap has passed, so its cutoff is ready in time.
 */
function schedulePlans(): void {
  if (plansScheduled) return;
  plansScheduled = true;
  const run = () => {
    plansScheduled = false;
    updatePlans();
  };
  if ("requestIdleCallback" in window) requestIdleCallback(run, { timeout: 1000 });
  else setTimeout(run, 0);
}

const sameDay = (a: Date, b: Date) => a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
const addDays = (date: Date, days: number) => new Date(date.getFullYear(), date.getMonth(), date.getDate() + days);

/** The calendar date of a plan's next session. */
const nextSessionDate = (p: SidePlan) => (p.plan.next ? addDays(p.model.startDate, p.plan.next.dayOffset) : null);

/**
 * Rebuild each side's model from the log and re-plan. A side with a session planned for today
 * stops every set of it at the planned cutoff, as the plan stood before the day's first set
 * (stored, so re-planning after each set only changes the days to come); otherwise, training
 * off-plan or past the planned sets, at the default.
 */
function updatePlans(): void {
  if (!plansExercise(exercise)) {
    sidePlans = [];
    for (const side of SIDES) setTrackers[side].cutoff = DEFAULT_SET_CONFIG.defaultCutoff;
    renderPlan();
    return;
  }
  const sets = loadHistory(exercise.name);
  const now = new Date();
  const records = loadPlannedSessions(exercise.name);
  sidePlans = [];
  for (const side of SIDES) {
    const { repsAtCutoff, lossAtCutoff } = doseHooks(sets, side);
    const config: PlannerConfig = { ...DEFAULT_PLANNER_CONFIG, fatigueThreshold: planSettings.threshold, trainingWeekdays: planSettings.weekdays, repsAtCutoff, lossAtCutoff };
    const model = buildSideModel(sets, side, now, planSettings.priorSessionsPerWeek[exercise.name] ?? 0);
    if (model.sessions > 0) {
      const input = { model: model.model, startWeekday: model.startDate.getDay(), recentWeeklyDose: model.recentWeeklyDose, learning: model.learning };
      const { plan: sidePlan, frontier: curve } = planAndFrontier(input, FRONTIER_THRESHOLDS, config);
      const setsToday = sets.filter((s) => s.side === side && sameDay(new Date(s.startedAt), now)).length;
      const today = todaysSession(loadTodaySession(exercise.name, side), model, sidePlan, setsToday, now);
      // Until the first set is in, today's session follows the plan (and any change of settings).
      if (setsToday === 0) saveTodaySession(exercise.name, side, today);
      const planned = today && setsToday === 0 ? plannedSession(today, side, model, config.repsAtCutoff, config.lossAtCutoff) : null;
      sidePlans.push({ side, model, plan: sidePlan, frontier: curve, config, today, setsToday, planned, adherence: latestAdherence(records, sets, side) });
      setTrackers[side].cutoff = sessionCutoff(today, setsToday, DEFAULT_SET_CONFIG.defaultCutoff);
    } else {
      setTrackers[side].cutoff = DEFAULT_SET_CONFIG.defaultCutoff;
    }
  }
  renderPlan();
}

const upperFirst = (text: string) => text[0].toUpperCase() + text.slice(1);
const WEEKDAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const describeDate = (date: Date) =>
  sameDay(date, new Date()) ? "today" : sameDay(date, addDays(new Date(), 1)) ? "tomorrow" : date.toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "short" });
/** Relative width of a 95% interval, as a percentage of the estimate. */
/**
 * What one session costs, in plain words: the model's fatigue gain times the dose of the next
 * prescribed session, with its 95% interval. While the interval still includes zero the model
 * has not yet seen enough to say.
 */
function sessionCost(entry: SidePlan): string {
  const { kD } = entry.model.model.parameters();
  const dose = plannedDose(entry.plan.next?.prescription ?? LEARNING_PRESCRIPTION, entry.config).fatigue;
  const mean = kD.mean * dose;
  const half = 1.96 * kD.sd * dose;
  return mean - half > 0 ? `a session like this slows you by about ${Math.round(mean)} ± ${Math.round(half)}°/s at first` : "how much a session tires you is not clear yet";
}

/** The chance of going over the fatigue limit in the next two weeks, in plain words. */
function describeRisk(risk: number): string {
  if (!Number.isFinite(risk)) return "the chance of going over your limit could not be worked out";
  if (risk < 0.01) return "under 1% chance of going over your limit in the next 2 weeks";
  return `about ${Math.round(risk * 100)}% chance of going over your limit on some day in the next 2 weeks`;
}

/** Shown on a selected training day, so the state isn't colour alone. */
const CHECK_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5" /></svg>';

/** The range input's track is teal up to its thumb (style.css reads --fill). */
function fillRange(input: HTMLInputElement): void {
  const min = Number(input.min), max = Number(input.max);
  input.style.setProperty("--fill", `${((Number(input.value) - min) / (max - min)) * 100}%`);
}

/** Sides whose plan Details are open, kept across re-renders. */
const openPlanDetails = new Set<Side>();

function renderPlan(): void {
  thresholdInput.value = String(Math.round(planSettings.threshold * 100));
  thresholdValue.textContent = `${Math.round(planSettings.threshold * 100)}%`;
  fillRange(thresholdInput);
  priorSessionsInput.value = String(Math.min(4, planSettings.priorSessionsPerWeek[exercise.name] ?? 0));
  weekdayList.replaceChildren(
    ...WEEKDAY_NAMES.map((name, day) => {
      const button = document.createElement("button");
      button.type = "button";
      button.innerHTML = CHECK_ICON;
      button.append(name);
      if (day === new Date().getDay()) button.dataset.today = "";
      button.setAttribute("aria-pressed", String(planSettings.weekdays.includes(day)));
      button.addEventListener("click", () => {
        const weekdays = planSettings.weekdays.includes(day) ? planSettings.weekdays.filter((d) => d !== day) : [...planSettings.weekdays, day].sort();
        planSettings = { ...planSettings, weekdays };
        savePlanSettings(planSettings);
        updatePlans();
      });
      return button;
    }),
  );
  if (planPanel.hidden) return;
  if (sidePlans.length === 0) {
    const empty = emptyState(
      "div",
      "empty-plan",
      plansExercise(exercise) ? "No plan yet" : "Not planned yet",
      plansExercise(exercise)
        ? `No ${exercise.label.toLowerCase()} sets logged yet. Train as usual (side-on, weight entered) and a plan appears after your first set.`
        : `${exercise.label} is experimental, so it is not planned yet: its speed readings are not reliable enough to learn from. Sets still stop at ${percentText(DEFAULT_SET_CONFIG.defaultCutoff)} velocity loss.`,
    );
    planSides.replaceChildren(empty);
    return;
  }
  planSides.replaceChildren(
    ...sidePlans.map((entry) => {
      const { side, model, plan: p } = entry;
      const card = document.createElement("article");
      card.className = "card plan-card";
      card.dataset.side = side;
      const heading = document.createElement("h2");
      heading.className = "arm-name";
      heading.textContent = `${capitalized(side)} arm`;
      const date = nextSessionDate(entry);
      // The next session as a title, a big sets count and its cutoff; the same facts the sentence used to give.
      const upcoming: { title: string; prescription: Prescription | null; line?: string } =
        planSettings.weekdays.length === 0
          ? { title: "Pick at least one day you can train.", prescription: null }
          : !p.next || !date
            ? { title: "Rest", prescription: null, line: "Fatigue is predicted to stay over your limit for the next two weeks." }
            : { title: upperFirst(describeDate(date)), prescription: p.next.prescription };
      const upcomingSentence = upcoming.prescription ? `${upcoming.title}: ${describePrescription(upcoming.prescription)}` : upcoming.line ? `${upcoming.title}: ${upcoming.line[0].toLowerCase()}${upcoming.line.slice(1)}` : upcoming.title;
      const { today, setsToday } = entry;
      const lines: string[] = [];
      let doneLine: string | null = null;
      let shown = upcoming;
      if (today && setsToday < today.sets) {
        shown = { title: "Today", prescription: { sets: today.sets, cutoff: today.cutoff } };
        lines.push(`Set ${setsToday + 1} of ${today.sets} is next.`);
        if (date && !sameDay(date, new Date())) lines.push(`Then ${upcomingSentence[0].toLowerCase()}${upcomingSentence.slice(1)}`);
      } else if (today) {
        doneLine = `Today's ${today.sets} sets are done. Next:`;
      }
      const next = document.createElement("div");
      next.className = "next";
      const title = document.createElement("p");
      title.className = "next-title";
      title.textContent = shown.title;
      next.append(title);
      if (shown.prescription) {
        // After "Today's sets are done. Next:" the label would only repeat it.
        if (!doneLine) title.before(Object.assign(document.createElement("p"), { className: "next-label", textContent: "Next session" }));
        const dose = document.createElement("p");
        dose.className = "dose";
        const n = document.createElement("span");
        n.className = "dose-n";
        n.textContent = String(shown.prescription.sets);
        dose.append(n, shown.prescription.sets === 1 ? "set" : "sets");
        const chips = document.createElement("div");
        chips.className = "chips";
        chips.append(Object.assign(document.createElement("span"), { className: "chip", textContent: `stop at ${percentText(shown.prescription.cutoff)} loss` }));
        const doseRow = document.createElement("div");
        doseRow.className = "dose-row";
        doseRow.append(dose, chips);
        next.append(doseRow);
      } else if (shown.line) {
        lines.unshift(shown.line);
      }
      const line = (text: string) => Object.assign(document.createElement("p"), { className: "line", textContent: text });
      next.append(...lines.map(line));
      // "Done for today" leads, above the next session it points to.
      if (doneLine) next.prepend(line(doneLine));
      // How the latest planned session went against its plan (audit A-18).
      const adherence = document.createElement("div");
      adherence.className = "line adherence";
      adherence.hidden = !entry.adherence;
      if (entry.adherence) {
        const day = entry.adherence.record.day === dayKey(Date.now()) ? "Today so far" : `Last planned session (${new Date(`${entry.adherence.record.day}T00:00`).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "short" })})`;
        adherence.textContent = `${day}: ${describeAdherence(entry.adherence)}`;
      }
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = p.learning
        ? `Learning how you respond (${model.sessions} of 6 sessions): a steady routine until then.`
        : `${p.best.candidate.label}${p.overThreshold ? " · resting until fatigue is back under your limit" : ""} · from ${model.sessions} sessions · ${sessionCost(entry)} · ${describeRisk(p.risk)}`;
      // The running NIS check: recent readings keep landing further from the forecast than its noise allows.
      const misfit = document.createElement("p");
      misfit.className = "notice warn misfit";
      misfit.hidden = !model.fit.notFitting;
      const lead = document.createElement("strong");
      lead.textContent = "Model not fitting.";
      misfit.append(
        lead,
        ` Your last ${model.fit.readings} readings were further from its forecasts than their noise explains (NIS ${model.fit.meanNis?.toFixed(1) ?? "–"}, about 1 when it fits), so treat this plan with caution.`,
      );
      const legend = document.createElement("div");
      legend.className = "legend";
      legend.innerHTML = `<span style="--swatch: var(--fatigue)">fatigue</span><span style="--swatch: var(--adaptation)">adaptation</span><span style="--swatch: var(--ink)">session</span>`;
      const forecast = document.createElement("div");
      forecast.innerHTML = forecastChart(p);
      const curve = document.createElement("div");
      const curveSvg = frontierChart(entry.frontier, planSettings.threshold);
      curve.innerHTML = curveSvg ? `<div class="meta">Training stimulus the best plan builds up at each fatigue limit</div>${curveSvg}` : "";
      // The next session is what matters; how the plan was chosen is for the curious.
      const details = document.createElement("details");
      details.className = "plan-details";
      details.open = openPlanDetails.has(side);
      details.addEventListener("toggle", () => (details.open ? openPlanDetails.add(side) : openPlanDetails.delete(side)));
      const summary = document.createElement("summary");
      summary.textContent = "Details";
      details.append(summary, meta, legend, forecast, curve);
      card.append(heading, next, adherence, misfit, details);
      return card;
    }),
  );
}

/**
 * Which way to turn so a side faces the camera: to show your left side you turn to your right, and
 * the reverse. The arrow points the way you'll face as the preview shows you: the front camera's
 * preview is mirrored, so your right is on the right of the screen; the back camera's is not.
 */
function turnHint(side: Side): { word: string; arrow: string } {
  const turn = side === "left" ? "right" : "left";
  const towardScreenRight = (turn === "right") === (facingMode === "user");
  return { word: turn, arrow: towardScreenRight ? "\u2192" : "\u2190" };
}

function endSets(): void {
  // Reps filmed off side-on are counted but never timed, so they open no set; End set still ends them.
  const untimed = SIDES.some((side) => repsThisSet(side) > 0 && !setTrackers[side].set);
  for (const side of SIDES) logSet(setTrackers[side].end());
  for (const side of SIDES) countAtSetEnd[side] = snapshots?.[side]?.count ?? 0;
  if (untimed) showNotice("Set ended. Reps filmed off side-on were counted but not timed, so they weren't logged.", 4000, "warn");
}

/** Measure a completed rep's velocity and add it to its side's set. */
function trackVelocity(side: Side, rep: NonNullable<SideSnapshot["completedRep"]>, snap: SideSnapshot): void {
  lastView[side] = snap.completedRepView;
  if (!snap.completedRepView?.sideOn) {
    // Off side-on the speed reads high by a factor that grows with the angle, so the rep is left out of the set.
    lastVelocity[side] = null;
    const yaw = snap.completedRepView?.yawDegrees;
    const hint = turnHint(side);
    showNotice(`${capitalized(side)} rep not timed: the camera is ${yaw === null || yaw === undefined ? "not" : `${Math.round(yaw)}° from`} side-on. Turn ${hint.word} ${hint.arrow} so your ${side} side faces the camera.`);
    return;
  }
  const velocity = repVelocity(rep, exercise, side, snap.range, snap.completedRepLeadIn);
  if (!velocity) return;
  setTrackers[side].calibrated = snap.calibrated;
  const context = { yaw: snap.completedRepView.yawDegrees, delegate: detector?.delegate ?? null, modelSource: POSE_SOURCE };
  const update = setTrackers[side].addRep(velocity, Date.now(), loadPreference.kg, context);
  logSet(update.ended);
  lastVelocity[side] = velocity;
  lastRepUpdate[side] = update;
}

function handleSnapshots(snaps: Record<Side, SideSnapshot>, now: number): void {
  for (const side of SIDES) logSet(setTrackers[side].tick(Date.now()));
  for (const side of SIDES) {
    reportCalibration(side, snaps);
    if (snaps[side].failedRep) {
      setTrackers[side].calibrated = snaps[side].calibrated;
      logSet(setTrackers[side].addFailedRep(Date.now()));
    }
    const rep = snaps[side].completedRep;
    if (!rep) continue;
    trackVelocity(side, rep, snaps[side]);
    if (session?.kind === "golden" && session.armed) {
      if (torsoSwing(rep.map((s) => s.position)) > DEFAULT_CALIBRATION_CONFIG.maxTorsoSwingDegrees) {
        showNotice(`${capitalized(side)} rep not used for the golden rep: body swing`);
        continue;
      }
      session.reps.push({ side, samples: rep, at: now });
      if (scorer === "position" && session.reps.length >= GOLDEN_REPS) finishPositionGolden(session.reps);
    } else {
      if (golden) lastDistance[side].position = repDistance(golden.frames, rep.map((s) => s.position));
      const reference = angleGoldens[side] ?? angleGoldens[otherSide(side)];
      if (reference) {
        const goldenAngles = angleFrames(reference.track.frames, exercise, reference.side);
        lastDistance[side].angle = angleRepDistance(goldenAngles, angleFrames(rep.map((s) => s.pose), exercise, side));
        angleScoredAgainst[side] = reference.side;
      }
    }
  }
  // Golden reps for the angle scorer are done once each arm has enough, or has shown no good rep for a while.
  if (session?.kind === "golden" && session.armed && scorer === "angle" && !collectingGoldenReps(session.reps, session.armAt, now, GOLDEN_REPS, CALIBRATION_WAIT_MS)) {
    finishAngleGoldens(session.reps);
  }
  // Calibrating is done once every side has its range, or has shown no good rep for a while.
  if (session?.kind === "calibrate" && session.armed) {
    const patient = now - session.armAt < CALIBRATION_WAIT_MS;
    const waiting = SIDES.some((side) => tracker.isCalibrating(side) && (patient || snaps[side].calibrationProgress!.reps > 0));
    if (!waiting) {
      session = null;
      tracker.stopCalibrating();
    }
  }
}

/** A camera tool's label, beside its icon. */
const toolLabel = (button: HTMLButtonElement) => button.querySelector<HTMLElement>(".tool-label")!;

function renderHud(): void {
  let anyStop = false;
  for (const side of SIDES) {
    const snap = snapshots?.[side];
    const els = hud[side];
    const distance = lastDistance[side][scorer];
    els.reps.textContent = String(repsThisSet(side));
    // A hidden side keeps its last value instead of dropping to zero.
    const percent = Math.max(0, Math.min(100, snap?.percent ?? 0));
    els.bar.style.strokeDasharray = `${percent} 100`;
    els.bar.classList.toggle("empty", percent <= 0);
    els.bar.classList.toggle("peaked", snap?.phase === "peaked");
    els.match.textContent = distance === null ? "–" : `${percentFor(scorer, distance)}%`;
    els.match.dataset.distance = distance === null ? "" : distance.toFixed(3);
    const progress = snap?.calibrationProgress;
    const velocity = lastVelocity[side];
    const update = lastRepUpdate[side];
    const turn = !velocity && lastView[side]?.sideOn === false;
    els.velocity.textContent = velocity ? `${Math.round(velocity.meanConcentricVelocity)}°/s` : turn ? `${turnHint(side).arrow} turn ${turnHint(side).word}` : "–";
    // Guidance, not a reading: shown as a pill in the speed slot.
    els.velocity.classList.toggle("guidance", turn);
    els.loss.textContent = update ? `−${percentText(update.velocityLoss)}` : "";
    const stop = update?.stop ?? false;
    anyStop ||= stop;
    els.panel.classList.toggle("stop", stop);
    els.bar.classList.toggle("stop", stop);
    // The loss is already in the speed line, so the stop note is the one word.
    els.note.textContent = !snap ? "" : !snap.visible ? "not visible" : stop ? "STOP" : progress ? `calibrating ${progress.reps}/${progress.needed}` : "";
    els.all.forEach((el) => el.classList.toggle("hidden-side", !snap?.visible));
  }
  stage.classList.toggle("stop", anyStop);
  endSetButton.disabled = !SIDES.some((side) => setTrackers[side].set || repsThisSet(side) > 0);
  toolLabel(calibrateButton).textContent = session?.kind === "calibrate" ? "Cancel" : "Calibrate";
  calibrateButton.classList.toggle("active", session?.kind === "calibrate");
  toolLabel(recordButton).textContent = session?.kind === "golden" ? "Cancel" : hasGolden() ? "Re-record golden rep" : "Record golden rep";
  recordButton.classList.toggle("active", session?.kind === "golden");
  if (detector) {
    calibrateButton.disabled = session?.kind === "golden";
    recordButton.disabled = session?.kind === "calibrate";
  }
  landmarksButton.textContent = landmarkRecording ? "Stop and save landmarks" : "Record landmarks";
  landmarksButton.classList.toggle("active", landmarkRecording !== null);
}

function statusText(tracking: boolean, now: number): string {
  const seconds = (until: number) => Math.max(1, Math.ceil((until - now) / 1000));
  if (session && !session.armed) return `Get in position… ${seconds(session.armAt)}`;
  const progress = () =>
    SIDES.filter((side) => snapshots?.[side].calibrationProgress)
      .map((side) => `${side} ${snapshots![side].calibrationProgress!.reps}/${snapshots![side].calibrationProgress!.needed}`)
      .join(", ");
  if (session?.kind === "golden" && scorer === "angle") {
    const collected = session.reps;
    const counts = SIDES.map((side) => `${side} ${Math.min(GOLDEN_REPS, collected.filter((rep) => rep.side === side).length)}/${GOLDEN_REPS}`);
    return `Recording golden reps — do ${GOLDEN_REPS} good full reps with each arm (${counts.join(", ")})`;
  }
  if (session?.kind === "golden") return `Recording golden rep — do ${GOLDEN_REPS} good full reps (${session.reps.length}/${GOLDEN_REPS})`;
  if (session?.kind === "calibrate") return `Calibrating — do ${DEFAULT_CALIBRATION_CONFIG.repsNeeded} slow full reps, arms straight to fully curled (${progress()})`;
  if (!tracking) return "No one in view — step into the frame";
  const base = "Tracking";
  if (SIDES.some((side) => snapshots?.[side].calibrationProgress && snapshots[side].visible)) return `${base} — learning your range from your first full reps (${progress()})`;
  return hasGolden() ? base : `${base} — record a golden rep to score your form`;
}

function renderDebug(): void {
  if (debugPanel.hidden) return;
  const n = (value: number | null | undefined, places = 0) => (value === null || value === undefined ? "–" : value.toFixed(places));
  const score = (side: Side, kind: Scorer) => {
    const distance = lastDistance[side][kind];
    if (distance === null) return "–";
    const against = kind === "angle" && angleScoredAgainst[side] !== side ? `, vs ${angleScoredAgainst[side]} arm` : "";
    return `${percentFor(kind, distance)}% (${kind === "angle" ? `${distance.toFixed(1)}°` : distance.toFixed(3)}${against})`;
  };
  const lines = [
    `${frameIntervalMs ? (1000 / frameIntervalMs).toFixed(0) : "–"} fps   ${detector?.delegate ?? "–"}   video ${video.videoWidth}x${video.videoHeight}   ${facingMode === "user" ? "front" : "back"} camera`,
    `scorer ${scorer} · golden angle ${SIDES.filter((side) => angleGoldens[side]).join("+") || "none"}, position ${golden?.side ?? "none"}`,
  ];
  for (const side of SIDES) {
    const snap = snapshots?.[side];
    if (!snap) continue;
    lines.push(
      "",
      `${side.toUpperCase().padEnd(5)} ${snap.visible ? "visible" : "NOT VISIBLE"}   ${snap.phase}   reps ${snap.count}`,
      `  joint visibility  ${snap.jointVisibility?.map((v) => v.toFixed(2)).join("  ") ?? "–"}`,
      `  angle  3D raw ${n(snap.rawAngle, 1)}   smoothed ${n(snap.angle, 1)}   2D ${n(snap.angle2d, 1)}${snap.implausibleJump ? "   JUMP IGNORED" : ""}`,
      `  range  ${describeRange(snap.range)} ${snap.calibrated ? "(calibrated)" : "(default)"}${snap.calibrationProgress ? ` learning ${snap.calibrationProgress.reps}/${snap.calibrationProgress.needed}` : ""}   bar ${n(snap.percent)}%`,
      `  last rep  angle ${score(side, "angle")}   position ${score(side, "position")}   view ${n(lastView[side]?.yawDegrees ?? null)}° from side-on (max ${SIDE_ON_MAX_YAW}°)`,
    );
    const v = lastVelocity[side];
    if (v) {
      lines.push(
        `  velocity  mean ${n(v.meanConcentricVelocity)}°/s   peak ${n(v.peakConcentricVelocity)}°/s   ${n(v.romDegrees)}° in ${n(v.concentricMs)} ms`,
        `            hold ${n(v.topHoldMs)} ms   lower ${n(v.eccentricMs)} ms   ${v.distalSpeed === null ? "" : `${exercise.name === "squat" ? "ankle" : "wrist"} ${n(v.distalSpeed, 2)} m/s (est.)`}`,
        `  set       ${setTrackers[side].set?.reps.length ?? 0} reps   loss ${lastRepUpdate[side] ? percentText(lastRepUpdate[side]!.velocityLoss) : "–"}   cutoff ${percentText(setTrackers[side].cutoff)}`,
      );
    }
  }
  debugText.textContent = lines.join("\n");
}

function saveLandmarkRecording(): void {
  if (!landmarkRecording) return;
  const recording: LandmarkRecording & Record<string, unknown> = {
    source: "form-trainer web app",
    mirrored: false,
    width: canvas.width,
    height: canvas.height,
    landmarkIds: RECORDED_LANDMARKS,
    exercise: exercise.name,
    camera: facingMode === "user" ? "front" : "back",
    delegate: detector?.delegate,
    frames: landmarkRecording.frames,
  };
  landmarkRecording = null;
  downloadJson(recording, `landmarks-${exercise.name}-${new Date().toISOString().replace(/[:.]/g, "-")}.json`);
  showNotice(`Saved ${recording.frames.length} frames of landmarks`);
}

const toUnit = (kg: number) => (loadPreference.unit === "lb" ? kg / KG_PER_LB : kg);
const formatWeight = (kg: number | null) => (kg === null ? "no weight" : `${Number(toUnit(kg).toFixed(1))} ${loadPreference.unit}`);

/** Show the stored weight in the chosen unit. */
function renderWeight(): void {
  weightUnitSelect.value = loadPreference.unit;
  weightInput.value = loadPreference.kg === null ? "" : String(Number(toUnit(loadPreference.kg).toFixed(1)));
}

function readWeight(): void {
  const value = weightInput.valueAsNumber;
  const kg = Number.isFinite(value) && value > 0 ? (loadPreference.unit === "lb" ? value * KG_PER_LB : value) : null;
  loadPreference = { ...loadPreference, kg };
  saveLoadPreference(exercise.name, loadPreference);
}

/** A centred icon, title and line, for a view with nothing in it yet. */
function emptyState(tag: "div" | "li", kind: string, title: string, text: string): HTMLElement {
  const box = document.createElement(tag);
  box.className = `card empty ${kind}`;
  box.append(Object.assign(document.createElement("h3"), { textContent: title }), Object.assign(document.createElement("p"), { textContent: text }));
  return box;
}

/** The most recent training days, newest first. */
function renderHistory(): void {
  if (historyPanel.hidden) return;
  const days = trainingDays(loadHistory(exercise.name)).slice(-HISTORY_DAYS).reverse();
  historyList.replaceChildren();
  // One glance before the log: the training days of the last 7 days, counting what is listed below.
  const weekAgo = dayKey(addDays(new Date(), -6).getTime());
  const recentDays = days.filter(({ day }) => day >= weekAgo);
  const recent = recentDays.flatMap(({ sets }) => sets);
  historySummary.hidden = days.length === 0;
  const stat = (label: string, value: number) => {
    const box = Object.assign(document.createElement("div"), { className: "stat", textContent: label });
    box.append(Object.assign(document.createElement("span"), { className: "stat-n", textContent: String(value) }));
    return box;
  };
  historySummary.replaceChildren(
    Object.assign(document.createElement("p"), { className: "eyebrow stat-title", textContent: "Last 7 days" }),
    stat("Sets", recent.length),
    stat("Reps", recent.reduce((sum, set) => sum + set.reps.length, 0)),
    stat("Days trained", recentDays.length),
  );
  if (days.length === 0) {
    historyList.append(emptyState("li", "empty-history", "No sets yet", `No ${exercise.label.toLowerCase()} sets logged yet.`));
    return;
  }
  const el = (tag: "span" | "strong" | "small", text: string) => Object.assign(document.createElement(tag), { textContent: text });
  for (const { day, sets } of days) {
    const item = document.createElement("li");
    item.className = "day-group";
    const heading = document.createElement("h2");
    heading.className = "day eyebrow";
    heading.textContent = new Date(`${day}T00:00`).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
    const card = document.createElement("div");
    card.className = "card list";
    for (const set of sets) {
      const line = document.createElement("div");
      line.className = "set";
      const main = document.createElement("div");
      main.className = "set-main";
      const name = el("strong", `${capitalized(set.side)} · ${formatWeight(set.load)}`);
      name.dataset.side = set.side;
      const rir = set.rir === undefined ? "" : ` · RIR ${set.rir}${set.rir === RIR_MAX ? "+" : ""}`;
      main.append(name, el("small", `−${percentText(set.velocityLoss)} loss${rir}`));
      const best = Math.max(...set.reps.slice(0, 2).map((rep) => rep.velocity));
      const values = document.createElement("div");
      values.className = "set-values";
      values.append(el("span", `${set.reps.length} reps`), el("small", `best ${Math.round(best)}°/s`));
      line.append(main, values);
      card.append(line);
    }
    item.append(heading, card);
    historyList.append(item);
  }
}

function downloadJson(data: unknown, filename: string): void {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

/** Show an error that would otherwise pass unseen, and log it once per distinct message. */
let lastReportedError: string | null = null;
function reportError(error: unknown): void {
  const message = errorMessage(error);
  if (message !== lastReportedError) console.error(error);
  lastReportedError = message;
  const text = `Something went wrong: ${message}. Tracking continues; reload the page if it misbehaves.`;
  showNotice(text, 8000, "danger");
}

window.addEventListener("error", (event) => reportError(event.error ?? event.message));
window.addEventListener("unhandledrejection", (event) => reportError(event.reason));

/** Runs once per new camera frame. A throw is shown, and the next frame is still requested. */
function onFrame(_callbackTime: number, timing: VideoFrameCallbackMetadata): void {
  runFrame(() => processFrame(timing), reportError, () => video.requestVideoFrameCallback(onFrame));
}

function processFrame(timing: VideoFrameCallbackMetadata): void {
  if (detector && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    const now = performance.now();
    // Tracking runs on when the frame was taken; timers the page shows run on now.
    const frameTime = frameClock.time(timing, now);
    if (lastFrameAt) frameIntervalMs = frameIntervalMs ? frameIntervalMs * 0.9 + (now - lastFrameAt) * 0.1 : now - lastFrameAt;
    lastFrameAt = now;

    if (session && !session.armed && now >= session.armAt) {
      session.armed = true;
      // Whatever the limbs did while walking into position is not part of the golden rep.
      if (session.kind === "golden") tracker.abandonReps();
      else tracker.recalibrate();
    }

    const pose: Pose | null = detector.detect(video, frameTime);
    snapshots = tracker.update(pose, frameTime, { width: canvas.width, height: canvas.height });
    handleSnapshots(snapshots, now);

    if (landmarkRecording) {
      landmarkRecording.frames.push(recordFrame(pose, Math.max(0, frameTime - landmarkRecording.startedAt)));
      if (now - landmarkRecording.startedAt >= MAX_LANDMARK_RECORDING_MS) saveLandmarkRecording();
    }

    draw(pose?.image ?? null);
    renderHud();
    renderDebug();
    setStatus(statusText(pose !== null, now));
  }
}

function toggleSession(kind: Session["kind"]): void {
  if (session?.kind === kind) {
    if (session.kind === "calibrate" && session.armed) tracker.stopCalibrating();
    session = null;
    renderHud();
  } else {
    startSession(kind);
  }
}

startButton.addEventListener("click", () => void startCamera());
flipButton.addEventListener("click", () => {
  facingMode = facingMode === "environment" ? "user" : "environment";
  // The other camera sees the body from a different position, so its ranges don't carry over.
  resetCalibration();
  void startCamera();
});
calibrateButton.addEventListener("click", () => toggleSession("calibrate"));
recordButton.addEventListener("click", () => toggleSession("golden"));
resetCalibrationButton.addEventListener("click", () => {
  resetCalibration();
  showNotice("Calibration reset: each side will relearn its range from your next full reps");
});
landmarksButton.addEventListener("click", () => {
  if (landmarkRecording) saveLandmarkRecording();
  else landmarkRecording = { startedAt: performance.now(), frames: [] };
  renderHud();
});
debugToggle.addEventListener("click", () => {
  debugPanel.hidden = !debugPanel.hidden;
  debugToggle.setAttribute("aria-expanded", String(!debugPanel.hidden));
  renderDebug();
});
weightInput.addEventListener("change", readWeight);
weightUnitSelect.addEventListener("change", () => {
  loadPreference = { ...loadPreference, unit: weightUnitSelect.value === "lb" ? "lb" : "kg" };
  saveLoadPreference(exercise.name, loadPreference);
  renderWeight();
  renderHistory();
});
endSetButton.addEventListener("click", () => {
  endSets();
  renderHud();
});
/**
 * Train, Plan and History are three tabs. Plan and History open as views over Train, which is
 * never hidden: its video drives the frame loop, which may stop for a video that isn't rendered.
 */
function showTab(open: HTMLElement | null): void {
  for (const [tab, view] of [
    [trainTab, null],
    [planToggle, planPanel],
    [historyToggle, historyPanel],
  ] as const) {
    if (view) view.hidden = view !== open;
    if (view === open) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  trainView.inert = open !== null;
  if (open) open.scrollTop = 0;
  renderPlan();
  renderHistory();
}
trainTab.addEventListener("click", () => showTab(null));
planToggle.addEventListener("click", () => showTab(planPanel));
thresholdInput.addEventListener("input", () => {
  thresholdValue.textContent = `${thresholdInput.value}%`;
  fillRange(thresholdInput);
});
thresholdInput.addEventListener("change", () => {
  planSettings = { ...planSettings, threshold: Number(thresholdInput.value) / 100 };
  savePlanSettings(planSettings);
  updatePlans();
});
priorSessionsInput.addEventListener("change", () => {
  planSettings = { ...planSettings, priorSessionsPerWeek: { ...planSettings.priorSessionsPerWeek, [exercise.name]: Number(priorSessionsInput.value) } };
  savePlanSettings(planSettings);
  updatePlans();
});
historyToggle.addEventListener("click", () => showTab(historyPanel));
exportHistoryButton.addEventListener("click", () => {
  downloadJson({ ...exportHistory(Object.keys(EXERCISES)), plannedSessions: exportPlannedSessions(Object.keys(EXERCISES)) }, `form-trainer-history-${new Date().toISOString().slice(0, 10)}.json`);
});
importHistoryButton.addEventListener("click", () => importFileInput.click());
importFileInput.addEventListener("change", async () => {
  const file = importFileInput.files?.[0];
  importFileInput.value = "";
  if (!file) return;
  const text = await file.text();
  const added = importHistory(text, Object.keys(EXERCISES));
  const total = added ? Object.values(added).reduce((sum, n) => sum + n, 0) : 0;
  // Planned-session records ride along; a file from before they were exported has none.
  const plansRead = added ? importPlannedSessions(text, Object.keys(EXERCISES)) !== null : true;
  setStatus(
    added ? `Imported ${total} new set${total === 1 ? "" : "s"}${plansRead ? "" : " (its planned-session records could not be read, so they were left out)"}` : "That file is not a Form Trainer history export; nothing was changed.",
    !added,
  );
  renderHistory();
  updatePlans();
});
exerciseSelect.addEventListener("change", () => {
  // Sets in progress belong to the exercise they were done for.
  endSets();
  setTrackers = newSetTrackers();
  exercise = EXERCISES[exerciseSelect.value];
  loadPreference = loadLoadPreference(exercise.name);
  renderWeight();
  renderHistory();
  updatePlans();
  tracker = new MotionTracker(exercise, trackingConfigFor(POSE_MODEL));
  snapshots = null;
  countAtSetEnd = { left: 0, right: 0 };
  lastDistance = noDistances();
  golden = loadGolden(exercise.name);
  angleGoldens = loadAngleGoldens(exercise.name);
  session = null;
  renderHud();
});
// A set still open when the page goes away is logged rather than lost.
window.addEventListener("pagehide", endSets);
renderWeight();
updatePlans();
video.addEventListener("loadedmetadata", fitStage);
window.addEventListener("resize", fitStage);
