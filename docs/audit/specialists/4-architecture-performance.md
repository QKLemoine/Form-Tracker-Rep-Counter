# Architecture and performance audit (area: arch)

Repo: `/Users/quintenlemoine/Developer/HandTrackingProj`, branch `feat/velocity-training-planner`, read-only. I wrote all scratch work in `/tmp/hand-audit-arch/` (`bench/bench.test.ts`, `bench/storage.test.ts`, `pybench.py`, `bench-results.txt`, `py-*/ts-*.posetrack.json`, `webcopy/` for coverage). The timings come from Node 24 / V8 on an Apple-silicon MacBook Pro. A mid-range phone is typically 3–5× slower, and I give that as an estimate, not a measurement.

## Checks run (exact results)

| Check | Result |
|---|---|
| `./venv/bin/pytest -q` (repo) | **64 passed**, 0 failed (3.3 s) |
| `cd web && npx vitest run --no-file-parallelism` | **19 files, 263 tests passed**, 0 failed (54.8 s; 98% of the time is in tests) |
| `npx tsc --noEmit` (TypeScript 7) | **clean**, 0 errors |
| Web coverage (`@vitest/coverage-v8@5.0.4`, installed only in the `/tmp` copy `webcopy/`, which has the same `src` as the repo, checked with `diff -rq`) | **All files 64.3% lines / 61.7% branches / 70.2% funcs.** `src/model/*` 97.5% lines. `main.ts` 0% (801 lines), `pose.ts` 0%, `planView.ts` 0%. tracking.ts 90.8%, history.ts 98.6%, storage.ts 97.7%, poseTrack.ts 100% |
| Python coverage | Not run: `pytest-cov` is not installed in the repo venv. I did not install it. |

The Python tests could not run in the old location: the venv files were iCloud-evicted ("dataless") and failed with `OSError: Resource deadlock avoided`. Moving the repo out of `~/Documents` fixed that. Keep it out of iCloud-synced folders.

## Architecture overview (as traced)

```
camera ─► pose.ts PoseDetector.detect (sync, main thread, rVFC)
        └► tracking.ts MotionTracker.update ─► frameFromPose (PoseTrack frame, shared by both sides)
              └► SideTracker: HysteresisGate → jointAngle → plausible() speed gate → OneEuroFilter
                   → angleToPercent → RepTracker (state machine) → RangeCalibrator
        └► main.ts handleSnapshots ─► velocity.ts repVelocity ─► sets.ts SetTracker ─► history.ts addSets (localStorage)
                                   ─► angleScoring/formScoring DTW vs golden (storage.ts)
                                   ─► logSet → updatePlans → trainingModel.buildSideModel (replay EKF) → planner.plan + frontier → planView SVG
```

The core is well separated. `tracking.ts` has no DOM dependency and is driven by recorded fixtures in its tests. The model layer (`linalg` → `ekf` → `fitnessFatigue` → `trainingModel` → `planner`) is a clean, pure, layered stack. PoseTrack is a real intermediate representation with a JSON Schema. The weak points are the 801-line `main.ts`, which mixes orchestration, persistence and rendering with no tests; synchronous heavy work in the frame callback; and fragile persistence.

## Findings

### ARCH-1: One malformed stored set wipes the whole training log on the next save — **Critical**, Immediate, VERIFIED
- **Where:** `web/src/history.ts` `parseSets` (L35–46), `loadHistory` (L49–51), `addSets` (L57–62).
- **What it does now:** `parseSets` rejects the entire list if any one set is malformed, and `loadHistory` then returns `[]`. `addSets` reads that `[]` as the existing history and saves `[...existing, ...fresh]`, which overwrites the stored log.
- **Repro** (`bench/storage.test.ts`, stub localStorage): I stored 50 good sets plus 1 with `velocityLoss: null`. `loadHistory` returned 0 sets, and after one `addSets` call the store held **1** set; the other 50 were gone. Separately, calling `addSets` with a set whose `velocityLoss` is `NaN` stores `null` (that is what `JSON.stringify` writes for `NaN`), and every later `loadHistory` returns 0.
- **Why it matters:** `addSets` does not validate its input, so one non-finite value (see ARCH-2) corrupts the store, and the next logged set destroys years of history. The fitness-fatigue model is rebuilt from this log, so the planner silently resets to "learning".
- **Fix:**
  - Validate in `addSets` with `parseSet` before writing, and reject non-finite values.
  - Never write when the stored value is present but unparseable: keep the raw string under a `…:corrupt:<ts>` key and refuse the save, or merge.
  - Make `parseSets` tolerant per set (drop bad sets, count them, show a warning) rather than all-or-nothing.
  - Optionally keep a rolling backup key.
- **Expected gain:** removes a silent, total data-loss path. Small change (~20 lines plus tests).

### ARCH-2: A NaN pose value permanently freezes a side's angle and rep count — **High**, Immediate, behaviour VERIFIED, trigger frequency HYPOTHESIS
- **Where:** `web/src/tracking.ts` `SideTracker.update` (L188–243) and `plausible` (L158–173); `web/src/filters.ts` `OneEuroFilter.filter` (L21–33); `exercises.ts` `jointAngle` (L46–53).
- **What it does now:** nothing checks `rawAngle` for finiteness. In `plausible`, `Math.abs(NaN) > max` is false, so a NaN frame counts as plausible. It goes into the One Euro filter, where `this.x` becomes NaN and stays NaN, because the filter only resets after a gap of more than `filterResetMs` with no used frames. `percent` then becomes NaN, every threshold comparison in `RepTracker.update` is false, and the rep never completes.
- **Repro** (`bench.test.ts` "nan probe", fixture `curl-side-right`): I set the x coordinates of frame 40 to NaN. From then on the right side read `angle=NaN, percent=NaN`, with `updated=true` on every later frame and a final count of **0**. The clean run counted 1.
- **Consequence:**
  - The side keeps tracking visually but stops counting.
  - NaN angles flow into PoseTrack frames, become `null` in JSON with `origin:"observed"`, which breaks the schema's "null exactly when the angle is null" rule.
  - They can also reach `repVelocity` → `SetTracker` → ARCH-1.
- **Fix:** treat non-finite world or image coordinates as a missing pose. Do this in one place, `frameFromPose` / `SideTracker.update`: `if (!Number.isFinite(rawAngle)) usable = false`. Add `Number.isFinite` guards in `OneEuroFilter.filter` and in `SetTracker.addRep`.
- **Expected gain:** robustness against MediaPipe glitches and degenerate inputs, at negligible cost.

### ARCH-3: Planner and model rebuild run synchronously inside the camera frame callback — **High**, Immediate→Architectural, VERIFIED
- **Where:** `web/src/main.ts`:
  - `onFrame` (L668–696) calls `handleSnapshots`.
  - `handleSnapshots` calls `logSet` via `setTrackers[side].tick` (L456) and `trackVelocity`.
  - `logSet` calls `updatePlans` (L319).
  - For each side, `updatePlans` (L332–351) runs `buildSideModel` (`trainingModel.ts` L156) plus `plan` plus `frontier` (`planner.ts` L375, L408).
- **Measured:**

  | Operation | Time |
  |---|---|
  | `candidateSchedules` | 325 candidates for Mon/Wed/Fri, 505 for 7 days |
  | `plan()` | ~30–39 ms |
  | `frontier()` over 11 thresholds | ~30–46 ms |
  | `breachRisk` | 0.8–1.0 ms |
  | One rollout | ~0.1 ms |
  | `buildSideModel` | 0.65 ms (30 d), 6.2 ms (180 d), 16 ms (1 y), **72 ms (2 y)**, roughly quadratic |
  | `updatePlans()` total, 2 sides | **~150–280 ms** desktop |

  The other specialists measured 200–355 ms. I estimate 0.5–1 s on a phone. That cost is a stall of 5–30 camera frames, and it lands at set end, which is exactly when the user is moving.
- **Further problems:**
  - `plan()` and `frontier()` each call `rolloutAll`, so all 325–505 rollouts run **twice**.
  - `modelDays` (L100–123) re-filters every day for each day's 56-day slope window (`days.filter(...)` with `daysBetween` re-parsing date strings). That is O(D²) and dominates long histories.
- **Fix, in order of effort:**
  1. Compute the rollouts once and pass them to both `plan` and `frontier`. This alone saves about 2× of the planner time.
  2. Replace the O(D²) window with a sliding window over sorted days, using numeric day indices.
  3. Defer `updatePlans` out of the frame path: queue it with `requestIdleCallback`/`setTimeout`, or only when the plan panel opens.
  4. Move model and planner into a Web Worker. The code is pure and the model state serialises via `snapshot()`, so this fits.
  5. Cache the replayed model and update it incrementally with new days instead of replaying from day 0. The snapshot API already exists.
- **Expected gain:** zero frame-loop stalls. Planner CPU roughly halved by (1), and model rebuild linear instead of quadratic by (2).

### ARCH-4: Uncaught exceptions kill the frame loop silently — **High**, Immediate, VERIFIED by code trace
- **Where:** `main.ts` `onFrame` (L668–696). `video.requestVideoFrameCallback(onFrame)` is the last statement, and there is no try/finally.
- **Problem:** several things can throw inside the frame path:
  - `detector.detect`, for example on a lost WebGL context.
  - `FitnessFatigueModel.stepDay`, which throws `RangeError` on a non-finite dose (`fitnessFatigue.ts` L202).
  - `ExtendedKalmanFilter.predict`, which throws on a non-finite state (`ekf.ts` L112).
  - Anything in `updatePlans`, `renderPlan` or `repVelocity`.

  Any throw means the loop is never rescheduled, and `loopRunning` stays true, so `startCamera` will not restart it. The UI freezes on the last frame with no message, and nothing is logged.
- **Fix:** wrap the body of `onFrame` in `try { … } catch (e) { report(e) } finally { video.requestVideoFrameCallback(onFrame) }`. Isolate `updatePlans` errors so a planner failure shows "plan unavailable" instead of stopping tracking. Add a global `error`/`unhandledrejection` handler that writes to the status line.
- **Expected gain:** failures become visible and can be recovered from.

### ARCH-5: Inference is synchronous on the main thread — **Medium**, Architectural, VERIFIED (code) / gain HYPOTHESIS
- **Where:** `pose.ts` `PoseDetector.detect` (L41–49) calls `detectForVideo` synchronously, from `onFrame` in rVFC.
- **Measured:** tracking costs only **7.1 µs/frame** (`MotionTracker.update` over 1987 frames in 14 ms; `frameFromPose` 4.1 µs of that), so the JS pipeline is not the bottleneck. Inference is. MediaPipe Tasks takes roughly 10–40 ms per frame on phones, and DOM and status updates share the same thread. So does ARCH-3's work.
- **Fix:** move the landmarker into a dedicated Worker. Send it `createImageBitmap(video)` frames (transferable) and get landmarks back, keeping tracking on whichever side is simpler (it is cheap either way). MediaPipe Tasks Vision can run in workers when the model is loaded by `modelAssetBuffer`. Use frame dropping (one frame in flight) to bound latency.
- **Expected gain:** a responsive UI under load and room for the heavy model. This is worth doing only after ARCH-3, which is the bigger and cheaper win.

### ARCH-6: Python and TypeScript implementations diverged; Python analytics is effectively legacy — **Medium**, Architectural, VERIFIED
- **Exercises:** `src/exercises.py` has only the right side, with `bicep_curl` range (150, 50) in 2D. `web/src/exercises.ts` has both sides, (150, 90) in 3D, plus `maxAngularSpeed` and `scoredAngles`.
- **Angle math:** `src/core/PoseEstimationModule.py` `joint_angle` (L39) is 2D atan2. `src/posetrack.py` `joint_angle` and TS `jointAngle` are 3D acos and agree.
- **Rep counting:** `src/analytics/rep_tracker.py` `update` needs `per == 100` and `per == 0` exactly, and counts half reps. `repTracker.ts` uses hysteresis bands, dwell frames and `minRepMs`. The TS header says so.
- **DTW:**
  - `src/analytics/form_scoring.py` uses `fastdtw`, which is approximate, with 2D positions of all 33 landmarks, centred and scaled on the left hip and shoulder.
  - TS `formScoring.ts` uses exact DTW on the exercise's side joints with mirror handling.
  - The default TS scorer, `angleScoring.ts`, compares joint angles.

  Python and TS scores are not comparable.
- **Consequence:** `trainer_app.py` (the desktop path) gives different counts and scores from the web app for the same video. Fixes made in TS do not reach Python. Only PoseTrack is cross-checked between them.
- **Fix:** declare TS the runtime implementation. Keep Python for offline tooling only (`posetrack.py`, `scripts/extract_landmarks.py`, GVHMR import). Either move `rep_tracker.py`, `form_scoring.py` and `trainer_app.py` to `legacy/`, or drive both sides from a shared `schema/exercises.json` (ranges, joints, scored angles) with fixture-based parity tests like the PoseTrack ones. Do not port the planner to Python.
- **Expected gain:** a single source of truth and fewer misleading results.

### ARCH-7: The PoseTrack schema and the two implementations agree; the checks have gaps — **Low**, Immediate, VERIFIED
- **Round-trip:** I converted all three landmark fixtures with Python (`python -m src.posetrack`) and with TS `fromRecording`, then compared the results.
  - Byte-identical JSON for `curl-side-right` (162 frames), `curl-side-left-mirrored` (162) and `curl-front-screenrec` (1987).
  - 0 angle differences.
  - Same header key order.
  - Rounding matches: Python `js_round` uses floor(x+0.5), which is what `Math.round` does.
  - The repo tests already validate one fixture against the schema and check `curl-side-right.posetrack.json` is current.
- **Gaps:**
  1. The schema cannot express "origin null exactly when the angle is null", and NaN becomes `null` with `origin:"observed"` (ARCH-2). Add a test or validator check.
  2. Only `fromRecording`/`from_landmark_recording` are cross-checked. Interpolated and rep-prior frames (`interpolateFrame`) exist only in TS, and so does live `frameFromPose`, which rounds positions to 4 dp and confidence to 3 dp; the recording path relies on pre-rounded input.
  3. `version` is `const 1` with no migration function on either side (ARCH-8).
  4. Python has `jsonschema` as a dev dependency, but TS never validates against the schema at runtime. `parseAngleGolden` (`storage.ts` L88–107) only checks the angles.
- **Fix:** add a schema-validation test over golden-rep tracks produced by `finishAngleGoldens`-like code, including interpolated frames, and assert the null/origin invariant in `observedFrame`.

### ARCH-8: No migration story for stored data — **Medium**, Architectural, VERIFIED
- **Where:**
  - `storage.ts` keys `form-trainer:golden:v2:*` and `…:v3:*[:side]`, plus the single-key v3 fallback.
  - `history.ts` keys `history:v1`, `load:v1`.
  - `trainingModel.ts` key `plan:v1`.
  - `fitnessFatigue.ts` `restore` throws on `version !== 1` (L300).
  - The schema has `version` const 1.
- **What happens now:** a version bump means a new key. Old data is simply ignored, never read, converted or deleted.
- **Consequences:**
  - Old golden reps orphaned in storage still use quota.
  - Users lose their golden rep on upgrade.
  - The v3 per-arm change already needed ad-hoc fallback code in `loadAngleGolden`.
  - Any future history format change combined with ARCH-1 means data loss.
- **Fix:** one `migrations.ts` with `migrate(key, raw) → current | null`, run at startup, with versioned parsers. Keep raw backups before migrating. Export/import (`exportHistory`) already gives a file-level backup, so advertise it.

### ARCH-9: `main.ts` is an untested god-module with global mutable state — **Medium**, Architectural, VERIFIED
- **What it holds:** 801 lines, 0% coverage, about 25 module-level `let` variables (`exercise`, `tracker`, `snapshots`, `golden`, `angleGoldens`, `session`, `setTrackers`, `lastVelocity`, `sidePlans`, …), and these responsibilities:
  - DOM lookup
  - the camera
  - the session state machine (golden/calibrate countdowns)
  - golden-rep selection
  - scoring dispatch
  - set logging
  - planning orchestration
  - plan rendering via `innerHTML` strings
  - history rendering
  - debug panel
  - landmark recording
  - import/export
- **Testability:** the business rules embedded in it cannot be tested: when a golden session finishes (`handleSnapshots` L462–491), torso-swing rejection, which golden rep scores a side (`angleGoldens[side] ?? angleGoldens[otherSide]`), and `MIN_SET_REPS`.
- **Coupling:** changing the exercise has to reset eight pieces of state by hand (L779–795). Missing one is a bug; for example `angleScoredAgainst` is not reset.
- **Fix:** extract a DOM-free `TrainingSession` (or `AppController`) class that takes `(pose, now, wallClock)` and returns a view model and events. Move into it the session state machine, golden collection, scoring, set logging and the plan trigger. `main.ts` then keeps only DOM wiring and rendering. Split the renderers (`renderPlan`, `renderHistory`, `renderDebug`) into a `views/` folder. That makes about 300 lines testable with the existing fixtures. Do not introduce a framework; it isn't needed at this size.

### ARCH-10: DTW cost is fine now; the Python path is approximate and slow — **Low**, Longer-term, VERIFIED
- **TS exact DTW** (`formScoring.ts` `dtwDistance` L44–64, rolling rows, O(N·M) time, O(M) memory). Measured:

  | Frames (N) | `angleRepDistance` (d=3) | `repDistance` (d=8, two DTWs for the mirror) |
  |---|---|---|
  | 30 | 0.013 ms | 0.05 ms |
  | 60 | 0.10 ms | 0.18 ms |
  | 120 | 0.38 ms | 0.71 ms |
  | 240 | 1.6 ms | 3.4 ms |
  | 480 | 9.0 ms | 13 ms |
  | 960 | 27.7 ms | 52 ms |

  That is about 26–39 ns per cell. `mostTypicalRep` over 3 reps of 90 frames takes 2.6 ms. A rep at 30 fps is 45–120 frames, so the cost per rep is below 1 ms and DTW is **not** a bottleneck.
- **Minor waste:**
  - Each cell allocates via destructuring (`[best, bestSteps] = …`).
  - Each row allocates fresh arrays.
  - `handleSnapshots` recomputes `angleFrames(reference.track.frames)` for the golden rep on every rep.

  Typed arrays plus a Sakoe-Chiba band of about 20% would cut the cost 3–10× if reps ever get long (slow eccentrics at 60 fps). This is optional.
- **Python `fastdtw`** (`form_scoring.py` L59) with `scipy.spatial.distance.euclidean` as a Python callback:

  | Frames (N) | `evaluate_rep` time | Distance above exact DTW (random data) |
  |---|---|---|
  | 30 | 1.8 ms | 0% |
  | 60 | 3.5 ms | +0.1% |
  | 120 | 7.6 ms | +0.3% |
  | 240 | 15.9 ms | +0.6% |
  | 480 | 33 ms | — |

  The literature backs this: Wu & Keogh (2020, "FastDTW is approximate and generally slower than the algorithm it approximates", IEEE TKDE, doi:10.1109/TKDE.2020.3033752) show that for short series, exact banded DTW is faster than FastDTW. If the Python scorer survives ARCH-6, replace it with exact DTW, either vectorised or via `dtaidistance`/`tslearn`.

### ARCH-11: EKF and linear algebra are cheap but allocation-heavy — **Low**, Longer-term, VERIFIED
- **Measured:**

  | Operation | Time |
  |---|---|
  | `stepDay` | 5.3 µs |
  | `stepDay` + `observe` | 21 µs |
  | `clone()` | 6.5 µs (snapshot + `structuredClone(config)`) |
  | 3 estimates | 0.7 µs |

  A 14-day rollout is therefore about 0.1 ms, which accounts for the ~30 ms per 325-candidate plan. `ExtendedKalmanFilter.x`/`.P` getters copy on each access, and `readiness`/`fatigueEffect`/`adaptationEffect` each copy P.
- **Assessment:** fine at a 5×5 state. If ARCH-3's incremental and worker fixes are done, no tuning is needed. Otherwise, a rollout-specialised closed-form predict (the transition is diagonal) could make the planner about 10× faster. The comment in `linalg.ts` ("clarity beats speed") is the right call for now.

### ARCH-12: Reproducibility — Python unpinned, pose model "latest" — **Medium**, Immediate, VERIFIED
- **Python dependencies:** `requirements.txt` and `pyproject.toml` use only `>=` and there is no lock file. A fresh install today resolved mediapipe 1.3.0, opencv-contrib 5.1.0.95, numpy 2.4.6 and scipy 1.17.1, which is a major opencv version beyond the `>=4.11` floor.
- **Web dependencies:** these are locked (`web/package-lock.json`), and `@mediapipe/tasks-vision` is pinned exactly at 1.0.1. That is good.
- **Pose model:** both `pose.ts` `modelUrl` (L5–7) and `PoseEstimationModule.py` `MODEL_URL` fetch `…/float16/latest/…task`, so the model can change under the app without a code change. Python also caches the first download forever, so the desktop and web apps can silently run different model versions. Recorded fixtures and calibrated constants (`maxAngularSpeed`, `ZERO_MATCH_DEGREES = 15`) are tuned to one model version.
- **Seeds:** simulation and `breachRisk` are seeded (`Rng(1)`, mulberry32), so they are deterministic.
- **CI:** `.github/workflows/tests.yml` runs only on pushes and PRs to `main`, so this feature branch is untested until a PR is opened.
- **Fix:** add a `requirements.lock` (pip-tools/uv). Pin the model by version path or hash, vendor it under `web/public/`, and record the model id/hash in PoseTrack `source` (the field exists: use `mediapipe-pose-full@<hash>`). Run CI on all branches.

### ARCH-13: Configuration is scattered; observability is minimal — **Low**, Architectural, VERIFIED
- **Configuration:** tuning constants live in many modules: `DEFAULT_TRACKING_CONFIG`, `DEFAULT_REP_CONFIG`, `DEFAULT_CALIBRATION_CONFIG`, `DEFAULT_SET_CONFIG`, `DEFAULT_PLANNER_CONFIG`, `DEFAULT_FITNESS_FATIGUE_CONFIG`, constants at the top of `main.ts` (`GOLDEN_REPS`, `MIN_SET_REPS`, `CALIBRATION_WAIT_MS`), and `trainingModel.ts` constants. That structure is fine, typed and documented, but the only runtime switch is `?scorer=`. No config version is stored with logged sets or golden reps. If thresholds change, old sets were measured under different rules and nothing records which.
- **Observability:** there is no logging at all in `web/src`: zero `console.*` calls outside tests. There is a good debug panel (fps, delegate, per-side angles, jump rejections). Errors are swallowed: `load()` returns null on any exception, and `save()` returns false. Storage failures appear only as a "this visit only" notice, and history parse failures (ARCH-1) appear nowhere.
- **Fix:**
  - Store `{appVersion, modelSource, configHash}` with each set and golden rep.
  - Add a small ring-buffer event log (warnings: parse failures, dropped NaN frames, planner errors, frame-time over budget) shown in the debug panel and included in landmark/history exports.
  - Measure `updatePlans` and detect time with `performance.mark`.

### ARCH-14: localStorage growth and write pattern — **Low**, Longer-term, VERIFIED (sizes) / HYPOTHESIS (quota timing)
- **Write pattern:** `addSets` re-reads, re-parses, re-sorts and re-writes the whole per-exercise log on every set. That takes 5 ms at 2 years (939 sets, about 726 KB of JSON, one side). Both sides would be about 1.5 MB per 2 years against a typical 5 MB quota, which gives roughly 5–7 years before `save` fails.
- **On failure:** the set survives only in memory, and the user is told "this visit only".
- **Fix (later):** IndexedDB with one record per set (append-only), which also removes the read-modify-write race with a second tab. This is not urgent.

### ARCH-15: Python test environment fragility — **Low**, Immediate, VERIFIED
In the old `~/Documents` location, iCloud evicted files under `venv/` and `legacy/`, and every import failed with `EDEADLK`. The move fixed this. Document "don't keep the repo in iCloud Drive" and keep `venv/` out of synced folders.

## Fits the current architecture vs needs redesign

**Fits now (small, local changes):**
- ARCH-1: validate-before-write and never overwrite unparseable data.
- ARCH-2: finiteness guards.
- ARCH-4: try/finally in `onFrame`.
- ARCH-3 steps 1–3: shared rollouts, a linear slope window, and deferring `updatePlans` off the frame.
- ARCH-12: pins and lock file.
- ARCH-7: schema invariant tests.

None of these change module boundaries, and each is under about 50 lines.

**Architectural, but natural for this codebase:**
- ARCH-3 steps 4–5: a worker for model and planner, plus an incremental model with the existing `snapshot()`/`fromSnapshot()`.
- ARCH-9: a `TrainingSession` controller out of `main.ts`.
- ARCH-8: a migrations module.
- ARCH-6: retire or explicitly scope the Python analytics, sharing exercise definitions via JSON.

The pure-function core (tracking, scoring, model) already makes these straightforward.

**Needs redesign only if requirements grow:**
- ARCH-5: an inference worker, needed when targeting low-end phones or the heavy model.
- ARCH-14: IndexedDB, needed for multi-year or multi-exercise logs or sync.

A UI framework or a rewrite is not justified. The structure is sound apart from `main.ts`.

## Numbers summary

| Item | Cost |
|---|---|
| Tracking per frame (`MotionTracker.update`) | 7.1 µs (frameFromPose 4.1 µs) |
| Angle DTW, 120×120 | 0.38 ms; 960×960: 27.7 ms |
| Position `repDistance`, 120×120 | 0.71 ms |
| Python `evaluate_rep` (fastdtw), N=120 | 7.6 ms |
| EKF `stepDay` / `+observe` / `clone` | 5.3 / 21 / 6.5 µs |
| Planner candidates | 325 (3 days/wk), 505 (7 days) |
| `plan()` / `frontier(11)` | ~30–39 ms / ~30–46 ms (rollouts computed twice) |
| `buildSideModel` | 0.65 ms (30 d) → 72 ms (2 y), ~quadratic |
| `updatePlans()` (2 sides, in the frame loop) | ~150–280 ms desktop |
