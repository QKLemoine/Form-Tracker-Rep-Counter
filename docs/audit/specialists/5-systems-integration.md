# Integration & training-optimisation audit (end-to-end loop)

Scope: one rep traced from camera frame → landmarks → angle → rep segmentation → velocity / velocity loss → set record → localStorage log → EKF observation and dose → state → MPC plan → UI → what happens when the user follows, misses or overshoots. Repo: `/Users/quintenlemoine/Developer/HandTrackingProj` (branch `feat/velocity-training-planner`), paths below relative to `web/src/`. All experiments are scratch scripts in `/tmp/hand-audit-integration/` (e1–e6, run through the repo's vitest against the real modules; no repo files touched). The Python side (`src/`) has no velocity, dose, model or planner code; the training loop exists only in the web app.

## 1. The pipeline as built

| Stage | Where | What crosses the boundary | What is dropped |
|---|---|---|---|
| Frame | `main.ts onFrame` 668–696 | `performance.now()` at callback time as timestamp | rVFC `metadata` (captureTime/mediaTime), effective fps, delegate |
| Pose → side state | `tracking.ts SideTracker.update` 188–262 | raw 3D angle (One Euro only for the rep bar), PoseTrack frame incl. per-joint confidence and `origin` (observed/interpolated) | — |
| Rep segmentation | `repTracker.ts update` 41–80 | frames from leaving the 25% band to returning | — |
| Rep velocity | `velocity.ts repVelocity` 70–120 | `meanConcentricVelocity`, durations, ROM | **confidence, # interpolated frames, frame count, fps** |
| Set | `sets.ts SetTracker.addRep` 124–134 → `RepRecord` | t, velocity, concentricMs, ROM | peak velocity, eccentric, distal speed |
| Log | `history.ts addSets` | SetRecord in localStorage | the prescription that was active |
| Model input | `model/trainingModel.ts modelDays` 100–123 | per day: dose {stimulus, fatigue}, readiness = faster of first two reps of the first working set, R = (0.08·speed)² | all other sets' velocity, rep count, quality |
| State | `model/fitnessFatigue.ts` | EKF on [A, D, p0, kA, kD], one step/day | — |
| Plan | `model/planner.ts plan` 375–395 | best of ~400 two-week templates under fatigue UCB + weekly-dose cap | — |
| UI | `main.ts updatePlans/renderPlan` 332–439 | text "Today: N sets, ending each at X%", stop cue at X% | set count is never tracked |

Timescales: frames at ~30 fps (ms), reps (~1 s), sets (25 s gap closes one), days (EKF steps once per calendar day, one readiness reading per day), 14-day horizon. The day boundary is the device-local calendar day (`dayKey`), so a session that crosses midnight splits into two days.

## 2. End-to-end experiment (E3)

`e3.test.ts`: simulated users (the repo's `BanisterTrainee` = filter's own model, and `MismatchedTrainee` = two fatigue timescales, Busso-type load-dependent fatigue, AR(1) daily swings, t-distributed noise). Each training day the **real** `buildSideModel` (log → `modelDays` → EKF replay) and `plan` are run exactly as `updatePlans` does. The user then performs sets rep by rep: true velocity falls 2.5%/rep, later sets start 3% slower, each rep is measured with multiplicative camera noise σ, and the **real** `SetTracker` decides when to stop. Logged sets go into the log, the true (noise-free) doses go into the simulated body. 8 weeks, Mon/Wed/Fri, 15% fatigue limit, 3 seeds per row (kept small on purpose: the Mac was overheating). Policies: follow the plan, *fixed* (learning default 3×3 @25% every session), *miss30* (skip 30% of planned sessions at random), *overshoot* (whenever a session is planned, do 5 sets to 40%).

Means over 3 seeds, days 15–56 ("under" = share of days true fatigue effect ≤ limit):

| user | σ | policy | under (min) | peak/limit | true fatigue dose/wk | final adaptation (deg/s) | true ÷ planned dose | kD est/true | kA sd/mean |
|---|---|---|---|---|---|---|---|---|---|
| Banister | 3% | follow | 0.98 (0.98) | 0.98 | 14.6 | 16.9 | **1.33** | 0.94 | 0.94 |
| Banister | 3% | fixed | 0.07 (0.00) | 1.58 | 46.5 | 37.1 | — | 1.01 | 0.63 |
| Banister | 3% | miss30 | 0.97 (0.90) | 1.07 | 14.6 | 14.6 | 1.34 | 1.03 | 0.72 |
| Banister | 3% | overshoot | 0.44 (0.40) | **3.08** | 27.0 | 30.9 | — | 1.01 | 0.59 |
| Banister | 8% | follow | 0.98 (0.95) | 0.94 | 13.7 | 16.0 | 1.30 | 1.10 | **1.27** |
| Mismatch | 3% | follow | 0.96 (0.93) | **1.26** | 13.2 | 15.7 | 1.31 | 0.57* | 0.51 |
| Mismatch | 3% | miss30 | 0.91 (0.83) | **1.86** | 12.8 | 12.7 | 1.38 | 0.67* | 0.51 |
| Mismatch | 8% | follow | 0.96 (0.93) | 1.22 | 11.1 | 13.5 | 1.28 | 0.64* | 0.58 |
| Mismatch | 3% | overshoot | 0.55 (0.48) | **8.04** | 18.8 | 25.7 | — | 0.87* | 0.38 |

(*kD truth for the mismatched user taken as kD + kF; it isn't a parameter of the filter's model, so read this only as a direction. Full table in `e3.out`. A re-plan cost ~9 ms here because the log is short; see F9 for long logs.)

What it shows:
- **The loop is closed for state, not for parameters of the plant model.** Missed sessions are handled naturally: they become rest days in the replay, and the planner keeps fatigue under the limit (≥ 0.90 of days for the Banister user, ≥ 0.83 for the mismatched one). The overshooting user is detected: logged doses raise D, the planner prescribes rest on most later days (only 8–10 sessions planned vs 18–21), but because the user ignores it, true fatigue reaches 3–8× the limit. Nothing in the app notices or reports non-adherence.
- **Every planned session underdelivers its dose prediction by ~1.3×** (F2). The 95% UCB and the prior-wide kD hide this in simulation (follow stays ≥ 0.93 under), but the margin is spent on correcting a bias the system could have measured.
- **The objective rests on a prior-dominated kA.** After 8 weeks the kA interval is still ±50–130% of its mean (kA sd/mean 0.5–1.3); with σ = 8% it barely moves off the prior. kD is learned better (sd/mean ≈ 0.4) but is biased low (≈0.6×) for the mismatched user.
- **The plan is conservative:** at a 15% limit MPC delivers ~14 fatigue units/week and less than half of the fixed plan's adaptation; the fixed plan breaks the limit on 80–95% of days. Whether 15% is the right default is a product decision, but the trade-off curve the UI shows is only as reliable as kA/kD (F7).

## 3. Findings

**F1 — Planned stop point applies only to the first set of a planned session** · High · Immediate · VERIFIED (e6)
- *Where:* `main.ts updatePlans` 332–351 (cutoff chosen at 345), together with `model/trainingModel.ts buildSideModel` 172–173.
- *Now:* `logSet` → `updatePlans` after every set. Once one set exists today, `trainedToday` moves `startDate` to tomorrow, `today` becomes false, and `setTrackers[side].cutoff` goes back to `DEFAULT_SET_CONFIG.defaultCutoff` (25%). The plan card switches to the next session.
- *Problem/consequence:* e6: before set 1, "6 sets @10%" with a 10% cue. After set 1, the cue is 25% and the card shows Wednesday. Sets 2–N run at 25%, so a tight-fatigue plan turns into a high-fatigue session. The planner's main lever is silently not applied.
- *Fix:* store the day's active prescription (date, sets, cutoff) when the session starts and keep it until the day ends or N sets are logged. Show "set k of N". Re-plan the future from tomorrow, but don't replace today's prescription.
- *Gain:* the doses the plan assumes actually happen; this is the precondition for F2's calibration.

**F2 — Planned dose ≠ performed dose (1.1–1.9×); never calibrated** · High · Immediate→Architectural · VERIFIED (e2, e3)
- *Where:* `model/planner.ts defaultRepsAtCutoff` 51 and `prescriptionDose` 54–61. `sets.ts SetTracker.addRep` 132 (`cueReps = 2`). The comment at planner.ts:50 points to "the user's own history (see trainingModel.ts)", but no such fit exists (grep: `repsAtCutoff` is only ever the default).
- *Now:* reps-to-cutoff is a fixed linear rule, `4 + 20·cutoff`. The stop cue needs 2 reps in a row past the cutoff, so every set runs at least one rep over (true velocity loss at stop ≈ 12% for a 10% cutoff, 28% for 25%, 42% for 40%).
- *Consequence:* e2: a user losing 2%/rep does 15 reps where 9 were assumed at 25% (fatigue dose 6.15 vs 3.49 per set, 1.76×); at 3.5%/rep it is 1.1–1.25×. e3: 1.28–1.38× in closed loop. The fatigue UCB and the weekly cap are checked against loads smaller than what happens; the volume cap (`weeklyDoseLimit`, logged doses) and the plan (`prescriptionDose`, assumed doses) are in inconsistent units.
- *Fix:* per user and exercise, fit reps-to-cutoff (and the mean velocity-loss overshoot) from the logged sets, e.g. a robust regression of reps on cutoff and load. Pass it as `config.repsAtCutoff`, or better, predict the dose directly as the median logged dose of past sets at that cutoff. Also have `prescriptionDose` model the cue's overshoot. Individual RIR/velocity relationships fit much better than generic ones (Jukic et al. 2024, doi:10.14814/phy2.15955).
- *Gain:* removes a 30–80% systematic error in the plan's main input; the safety margin then covers uncertainty instead of bias.

**F3 — Measurement uncertainty is dropped at `repVelocity`, and R is a constant** · High · Architectural · VERIFIED (code trace, e5)
- *Where:* `velocity.ts repVelocity` 70–120 returns no quality info, although frames carry `confidence` and `origin`. `sets.ts addRep` 127 stores only velocity/time/ROM. `model/trainingModel.ts modelDays` 115: `R = (0.08·speed)²`, inflated only for an uncorrected load. `main.ts onFrame` ignores the rVFC metadata; fps and delegate are never stored.
- *Now:* the per-frame visibility gate (`tracking.ts` 203) is binary. Below the gate a frame is dropped or interpolated, above it every frame counts fully; after the rep, nothing about quality survives. `fitnessFatigue.ts` (doc line 37–38) says the caller can inflate R for shaky measurements, but nothing does.
- *Consequence:* e5 (synthetic minimum-jerk curls through the real `repVelocity`): camera-only CV of mean concentric velocity ranges from 2–3% (30 fps, clean angle) to 8–10% (30 fps, 4° angle noise) and 15–27% (15 fps, 4° noise, pause at top). Fps also **biases** the mean: the same rep reads ≈6% faster at 15 fps than at 30 fps (367 vs 347°/s), and pause + noise reads ≈10% slower. A GPU→CPU fallback or phone thermal throttling therefore shifts "readiness" by about as much as one session's fatigue effect (kD·dose ≈ 8°/s ≈ 4%), and the EKF will attribute it to fatigue/adaptation. Day-level reliability of good velocity devices is ~3–6% CV (Banyard 2018, doi:10.1123/ijspp.2017-0610; Jukic 2023, doi:10.1038/s41598-023-34416-0); smartphone video apps vary widely (Renner 2024, doi:10.1371/journal.pone.0313919).
- *Fix:* (a) use `metadata.captureTime ?? mediaTime` as the frame timestamp; (b) return from `repVelocity` the number of observed/interpolated frames, the mean confidence and the effective fps, and store them on `RepRecord` (schema bump); (c) in `modelDays`, set R from the within-day rep-to-rep spread of the first working set (empirical variance / n, floored at a calibrated minimum) times quality and fps factors; (d) record the delegate and fps per set, and treat a change in either as a measurement-model change (separate bias state or larger R).
- *Gain:* the filter's confidence matches the data; bad-tracking days stop moving the state; the EKF can stop relying on the conservative 8% (which, per the repo's own comment in `planner.test.ts` 290–301, is what hides model mismatch).

**F4 — "Top of rep" rule is fragile with a pause or drift at the top** · Medium–High · Immediate · VERIFIED (e1, e1b)
- *Where:* `velocity.ts repVelocity` 81–89: the end of the concentric phase is the first frame reaching 90% of the way to the global maximum of a 60 ms moving average.
- *Consequence:* on the real recording `fixtures/curl-front-screenrec.json`, ±8 ms timestamp jitter or halving the frame rate changed single reps 3–5× (67→14°/s, 101→34°/s; concentric time 0.5 s → 2.7 s). The cause: a brief early overshoot does or doesn't cross 90% of a maximum reached at the end of a 2.5 s pause. Caveat: front view isn't the supported camera angle, but any paused rep has the same failure. One such rep in a set's first two reps corrupts both the readiness reading and the velocity-loss baseline.
- *Fix:* define the segment by fixed fractions of the calibrated range (e.g. 25%→80%), the same bands `repTracker` uses. Interpolate the crossing times linearly between frames (sub-frame). Reject a rep whose concentric time is an outlier against the set's median.
- *Gain:* removes the largest per-rep outliers; reduces quantisation noise at low fps.

**F5 — Noise biases what gets logged (dose, stop cue, readiness)** · Medium · Immediate · VERIFIED (e2)
- *Where:* `sets.ts baselineVelocity` 46–49 (max of first two reps), `velocityLosses`, `setDoses` 85–94, the cue at 132.
- *Consequence:* at 8% per-rep noise: logged fatigue dose +8–22%, stimulus +2–14% (it distorts the stimulus:fatigue ratio the planner optimises); readiness +2.5–3.7% (max-of-two bias, which changes with tracking quality, so it is not absorbed into p0); 11–22% of sets cued to stop > 5 points early.
- *Fix:* use the mean (or a robust fit) of the first 2–3 reps as the baseline. Compute velocity loss from a fitted line through the set's reps rather than the last raw rep. Base the cue on the fitted value. Compute doses from the fitted profile.
- *Gain:* unbiased dose and readiness; fewer false stops.

**F6 — No record of prescribed vs performed; adherence is invisible** · Medium · Architectural · VERIFIED (code + e3 overshoot)
- *Where:* `history.ts` `SetRecord` has no prescription field. Plans are recomputed from scratch and never persisted (`main.ts updatePlans`).
- *Consequence:* the system re-plans from whatever happened (good: state stays grounded), but cannot (a) learn the plan→dose mapping (F2), (b) tell a user who ignores rest that they are 3–8× over the limit (e3 overshoot), or (c) evaluate whether its own recommendations helped.
- *Fix:* log `{date, prescription, plannedDose, predictedReadiness±sd}` when a session starts; compare with logged doses and next-session readiness. Surface "you did 1.8× the planned volume" and track the calibration of predicted vs observed readiness (NIS) per user.
- *Gain:* closes the loop on the plan, not just the state; makes F2 and F7 measurable.

**F7 — The estimated state is mostly prior where the objective needs it** · Medium · Research · VERIFIED (e3) / partly HYPOTHESIS
- *Where:* `fitnessFatigue.ts` (one scalar readiness observation per session); `planner.ts rollout` 226 (objective = mean of kA·A).
- *Consequence:* after 8 weeks the kA sd is 50–130% of its mean. Since the objective is kA·A, candidate ranking is effectively "most stimulus dose under the fatigue bound", which is fine, but if kA's mean drifts negative (possible early, as the file doc admits), `choose` ranks all-rest best (VERIFIED by trace: every training schedule's objective is negative, rest = 0). The frontier chart and the "adaptation" forecast shown to users are prior-driven. This matches Hellard et al. 2006 (doi:10.1080/02640410500244697): Banister parameters are ill-conditioned and highly correlated even with a season of data.
- *Fix:* make the objective explicitly stimulus dose (or kA clamped to its prior mean, or a lower confidence bound > 0), and present adaptation as a hypothesis. Get more information per session: use every set's first-rep velocity (with set index as a covariate) and the within-session velocity-loss slope as extra observations. Consider a hierarchical/population prior on kA, kD.
- *Gain:* plans don't flip on noise; the UI doesn't overclaim.

**F8 — Safety rests entirely on the model** · Medium · Architectural · VERIFIED (code)
- *Where:* `planner.ts judge` 238–250, `fatigueLimit` 340–342, `weeklyDoseLimit` 334–337.
- *Now:* the fatigue effect kD·D is never observed directly. The limit scales with the estimated p0 (its uncertainty isn't in the bound). The only model-free guardrails are the 1.2×/week cap (on logged doses, so it ratchets upward with an overshooting user), max 4 sessions/week and max 6 sets. There is no minimum spacing between sessions beyond the weekday choice, and no readiness-drop trigger (e.g. "first-rep speed > 2 SD below prediction → reduce today").
- *Consequence:* under model mismatch (e3 Mismatch) peak fatigue reached 1.2–1.9× the limit while the planner believed it was under. The "≈95%" claim holds only if the model is right.
- *Fix:* add an in-session autoregulation rule driven by the observed innovation (today's first rep vs predicted, using the NIS the EKF already returns). Cap weekly volume against the planned trajectory, not just logged behaviour. Require ≥ 48 h between sessions of the same exercise. Include p0's uncertainty in the limit.
- *Gain:* safety that degrades gracefully when the model is wrong.

**F9 — Re-planning runs synchronously in the camera frame loop** · Low–Medium · Immediate · VERIFIED (e4)
- *Where:* `main.ts handleSnapshots` 456 → `logSet` → `updatePlans` (plan + frontier for both sides, full log replay).
- *Consequence:* on this laptop: ~200 ms at 90 days of history, 355 ms at 3 years (`buildSideModel` 229 ms, quadratic slope window in `modelDays` 110); expect several times that on a phone. That is a frame stall at every set end, plus a gap in the frame timestamps. `plan` and `frontier` each roll out all candidates separately.
- *Fix:* defer to `requestIdleCallback`/a Worker; cache the model snapshot per day and replay only new days; share the rollouts between `plan` and `frontier`.

**F10 — Closed-loop tests skip the vision/log path** · Medium · Immediate · VERIFIED (code)
- *Where:* `model/planner.test.ts closedLoop` 185–209.
- *Now:* they assume the planned dose is exactly what is done, measure readiness with 6°/s noise, and seed p0 from the truth. The app instead goes through `SetTracker`, `setDoses` on noisy reps, max-of-two readiness, R = 8%, and priors from the first noisy reading.
- *Consequence:* F1 and F2 slip through a green test suite.
- *Fix:* adopt an e3-style harness (real `buildSideModel` + `SetTracker` + per-rep noise + adherence policies) as a slow test, with 2–3 seeds.

**F11 — Bilateral lifts get two independent "arm" models** · Low (experimental) · Architectural · VERIFIED (code)
- *Where:* `main.ts updatePlans` loops over `SIDES` for every exercise; the plan card says "Left/Right arm" (`renderPlan` 412). Squat is in `EXERCISES` (experimental).
- *Consequence:* one squat session is logged twice, and the user can get two different prescriptions for one lift. Systemic fatigue across exercises is not shared either (one model per exercise).
- *Fix:* add a per-exercise flag `bilateral: true` → one model fed by the better-tracked side.

**F12 — Priors scaled from one noisy first reading** · Low · Immediate · VERIFIED (code) / impact HYPOTHESIS
- *Where:* `trainingModel.ts buildSideModel` 161–169: `scale = days[0].readiness / 200` sets p0's prior mean, the kA/kD priors and the process noise.
- *Consequence:* with the 3–27% per-reading CV of F3, a single bad first day mis-scales every gain prior and the fatigue limit (which is a fraction of p0).
- *Fix:* scale from the median of the first 2–3 days, or re-scale the priors once the learning sessions are done.

## 4. Answers to the brief, in short
- *Right inputs?* Mostly, in principle: first-rep velocity at a reference load as readiness, and a velocity-loss-weighted dose, match VBT practice. But only one scalar per session reaches the EKF; per-set and within-set information is used for dose only.
- *Sampling/synchronisation:* callback-time timestamps, no fps record, per-rep endpoints quantised to frames; fps changes bias velocity (F3, F4).
- *Uncertainty end to end:* dropped at `repVelocity` (velocity.ts 111–119) and replaced by a constant in `modelDays` (trainingModel.ts 115).
- *Grounded or prior?* p0 and D are grounded; kD partly; kA mostly prior after 2 months (F7).
- *Reliable predictions/constraints?* Fatigue bounds are conservative but biased by the planned-dose error (F2) and the first-set-only cutoff (F1). Guardrails are thin and model-dependent (F8).
- *Learns from outcomes?* State yes (replay from the log every time); plan→outcome no (F6); personalised only in p0/kA/kD, everything else generic (τ, dose weights, reps-to-cutoff).

## 5. What fits the current architecture vs needs redesign
**Fits as-is (small, local changes):** F1 (persist today's prescription), F4 (range-fraction segmentation with sub-frame crossings), F5 (robust baseline/fit), F9 (defer + cache), F10 (test harness), F12, the rVFC timestamp and passing a quality-based R through the existing `ModelDay.R` field. Fitting reps-to-cutoff (F2) plugs into the existing `PlannerConfig.repsAtCutoff` hook.
**Needs a schema/data-model change:** storing quality, fps and delegate per rep/set (F3), and prescription records (F6); bump the history format to v2 with migration.
**Needs redesign / research:** extra observation channels in the EKF (per-set first reps, velocity-loss slope), hierarchical priors, a model-free autoregulation layer (F7, F8), and a decision on whether "adaptation" should be optimised or treated as stimulus dose. Not justified: replacing the EKF or the MPC. Both behave sensibly once their inputs (F1–F3) are fixed.
