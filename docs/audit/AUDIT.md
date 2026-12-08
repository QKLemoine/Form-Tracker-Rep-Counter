# HandTrackingProj — multidisciplinary research and engineering audit

- **Audited:** branch `feat/velocity-training-planner` at commit `84f4c12`, December 2026.
- **Scope:** `src/`, `web/src`, `tests/`, `schema/`, `scripts/`.
- **Method:** five specialist reviews ran in parallel, one per perspective. Each specialist read and traced the code and ran experiments against the real modules. This document consolidates and reconciles their results. The full specialist reports are in [`specialists/`](specialists/):

1. [Computer vision and pose estimation](specialists/1-computer-vision.md)
2. [Predictive engineering and state estimation](specialists/2-state-estimation-mpc.md)
3. [Biomechanics and exercise physiology](specialists/3-biomechanics-physiology.md)
4. [Software architecture and performance](specialists/4-architecture-performance.md)
5. [Systems integration and training optimisation](specialists/5-systems-integration.md)

No source code was changed. The experiment scripts were scratch files outside the repo and are not committed. Each specialist report lists what its experiments did and what they printed.

**Labels used throughout:**
- **Severity:** Critical / High / Medium / Low.
- **Horizon:** Immediate (a local fix that fits today's architecture) / Architectural (changes a data model or module boundary) / Research (needs data or a study) / Longer-term.
- **Evidence:**
  - **VERIFIED** means it was reproduced by running the code or traced line by line.
  - **ESTABLISHED** means it is supported by the cited literature.
  - **HYPOTHESIS** means it is plausible but not tested here.

---

## 1. Executive summary

The engineering is careful and honest. These parts are correct and well tested:

- **Model core.** The EKF is correct: its Jacobians match finite differences to about 1e-8, it uses a Joseph-form update and a Huber gate, and its NIS and NEES are consistent when its model is true. The model layer (`linalg → ekf → fitnessFatigue → trainingModel → planner`) is pure and layered.
- **PoseTrack.** The Python and TypeScript writers produce byte-identical files for all three fixtures.
- **Tests.**
  - pytest: **64/64 passed**.
  - vitest: **263/263 passed**, in 19 files.
  - `tsc --noEmit`: **clean**.
  - Web line coverage: 64%. The model layer is at 97.5%, but `main.ts`, `pose.ts` and `planView.ts` are at 0%.
- **Documentation.** It is candid that "adaptation" is a performance proxy, not muscle growth.

The weaknesses sit at the boundaries between disciplines. The planner is a well-built controller fed by a measurement chain that loses precision and uncertainty at every step. It optimises a dose model whose shape and time constants are assumptions, not data. In order of consequence:

1. **The camera's velocity number isn't yet reliable enough for velocity-based training (VBT) decisions.**
   - The tracked angle comes from BlazePose's 3D world landmarks. Their depth is a learned prior: in front-on footage the full and heavy models disagree by a median of 23° per frame. One rep read 95, 168 and 261 °/s on the full, lite and heavy models. Side-on, the models agree within about 7%.
   - Nothing checks which way the camera faces. 45° of yaw inflates 2D angular velocity by 1.27×.
   - Frame timestamps are taken at callback time, the end-of-lift rule is fragile, and the baseline is the maximum of two noisy reps. Together these give 11–22% of sets a stop cue more than 5 points early at 8% per-rep noise, and about half at front-view noise.
   - For squats, the phase measured as "concentric" is actually the descent.
2. **Uncertainty is discarded at the vision–model boundary.** Per-frame visibility, interpolated-frame counts and frame rate are dropped in `repVelocity`. The EKF then gets a constant noise of 8% of speed. Camera-only noise was measured at 2–27% depending on conditions, and dropping from 30 to 15 fps biases velocity by about 6%, which is the size of one session's fatigue effect.
3. **The plan isn't what the user does.**
   - The planned stop point is applied only to the first set of a session; after that it falls back to 25%.
   - Planned doses use a fixed reps-to-cutoff rule that is never fitted to the user, plus a stop cue that overshoots by at least one rep. As a result, real fatigue dose is 1.1–1.9× the planned dose (about 1.3× in closed loop).
   - What was prescribed is never stored, so the system can't learn the plan-to-outcome mapping.
4. **The model mostly smooths one noisy signal; it doesn't estimate physiological state.**
   - Only one scalar per training day reaches the filter. Fatigue sensitivity kD and baseline p0 are weakly observable: after 12 weeks kD is uncertain by ±79% at best, and corr(p0, kD) = 0.84.
   - On a steady Mon/Wed/Fri routine the 7-day forecast is only about 6% better than a filter that ignores training doses. It is 25–41% better when sessions vary.
   - The safety constraint is placed on kD·D, the least identifiable quantity in the model.
   - If the kA estimate ever goes to zero or below, the planner rests indefinitely. This happened to 1 in 6 simulated users.
5. **The dose and recovery assumptions point the planner the wrong way.**
   - τD = 7 days is an endurance-literature constant. Velocity at a load recovers within 24–48 h after sets not taken to failure.
   - Stimulus rises linearly with reps, which contradicts the velocity-loss randomised trials (RCTs) the code itself cites.
   - Net effect today: the learning prescription alone uses 13.3% of the 15% fatigue budget. Plans stall at 10% cutoffs and lose about half the adaptation available to a planner that knows the user's true parameters.
6. **Engineering safety.**
   - **One malformed stored set wipes the whole training log** on the next save (Critical).
   - A NaN landmark freezes that side's rep counter permanently.
   - Any exception in `onFrame` silently stops the camera loop.
   - Re-planning takes 150–355 ms synchronously inside the frame callback on a laptop, probably 0.5–1 s on a phone.

**Bottom line:** the architecture does not need a rewrite. The EKF, the snapshot-and-replay design, the template-based MPC and PoseTrack are sound foundations. The highest-value work, roughly in order:

1. Stop data loss and frame-loop failures.
2. Apply the plan the user is actually shown.
3. Make the velocity measurement trustworthy: side-on 2D, a camera-view gate, robust segmentation and baseline, and real timestamps.
4. Carry measurement uncertainty into the filter.
5. Fit doses and reps-to-cutoff from the user's own log, with a one-tap reps-in-reserve (RIR) input.
6. Only then change the model: a fast fatigue component, a constraint on observable readiness, and deliberate excitation.

A small ground-truth study (10–20 curls against an IMU or linear position transducer) should come before any change of pose model.

### Top findings at a glance

| # | Finding | Severity | Horizon |
|---|---|---|---|
| A-01 | One bad stored set wipes the training log (`history.ts` `parseSets`/`addSets`) | **Critical** | Immediate |
| A-02 | Planned cutoff applies only to the first set of a session (`main.ts` `updatePlans`) | High | Immediate |
| A-03 | Velocity depends on model depth and camera view; nothing checks the view | High | Immediate |
| A-04 | Measurement uncertainty is dropped in `repVelocity`; R is a constant | High | Architectural |
| A-05 | Planned dose is 1.1–1.9× smaller than the dose actually done; reps-to-cutoff never fitted | High | Immediate → Architectural |
| A-06 | A kA estimate ≤ 0 makes the planner rest indefinitely | High | Immediate |
| A-07 | Fatigue constraint sits on weakly observable kD·D / p0 | High | Architectural |
| A-08 | τD = 7 d with no fast-fatigue component; plans over-cautious and wrong in-week | High | Architectural |
| A-09 | Squat "concentric" phase is the descent | High (Critical if squat ships) | Immediate |
| A-10 | Max-of-two baseline inflates velocity loss (VL); stop cue noisy | High | Immediate |
| A-11 | NaN pose value freezes a side permanently | High | Immediate |
| A-12 | Exceptions in `onFrame` kill the camera loop silently | High | Immediate |
| A-13 | Re-planning runs synchronously in the frame loop (150–355 ms) | High | Immediate → Architectural |

---

## 2. System as traced

```
camera ─► pose.ts PoseDetector.detect          (MediaPipe Tasks, full model, GPU, sync on main thread)
   ─► main.ts onFrame                           (timestamp = performance.now() at callback; rVFC metadata ignored)
   ─► tracking.ts SideTracker.update            (visibility hysteresis 0.6/0.4 → 3D world angle → 650°/s jump gate
                                                 → One Euro filter (display/counting) → % of calibrated range)
   ─► repTracker.ts                             (rest ≤25%, top ≥85%, 2-frame dwell, ≥400 ms)
   ─► velocity.ts repVelocity                   (raw angles, 60 ms moving average; concentric = 25% band → 90% of own peak)
                                                 ✗ visibility, interpolated-frame count, fps dropped here
   ─► sets.ts SetTracker                        (VL vs max of first two reps; stop after 2 reps ≥ cutoff; setDoses)
   ─► history.ts addSets → localStorage         (prescription not recorded)
   ─► model/trainingModel.ts modelDays          (1 readiness/day = first working set, load-corrected; R = (0.08·v)²)
   ─► model/fitnessFatigue.ts (EKF)             (z = [A, D, p0, kA, kD]; τA = 42, τD = 7 fixed; 1 step/day)
   ─► model/planner.ts plan / frontier          (325–505 two-week templates; per-day fatigue UCB ≤ threshold·p0;
                                                 1.2×/wk volume cap; maximise mean kA·A; breachRisk Monte Carlo)
   ─► main.ts renderPlan / planView.ts          ("Today: N sets, ending each at X%"; stop cue at X%)
```

**Timescales:**
- frames (about 30 fps)
- reps (about 1 s)
- sets (closed after a 25 s gap)
- days (one EKF step and at most one observation per calendar day)
- a 14-day planning horizon

The Python side (`src/`) has no velocity, dose, model or planner code. It is a separate, older desktop path that has diverged from the web app (§7).

---

## 3. Computer vision and pose estimation

Full report: [specialists/1-computer-vision.md](specialists/1-computer-vision.md).

**Evidence base:** MediaPipe 1.0.1 ran lite, full and heavy models on the repo's own videos:
- `IMG_5970.mov`: side-on curl, 27.8 fps, 162 frames.
- A front-on screen recording: 60 fps, 3,974 frames, about 13 reps per arm.

The real `MotionTracker` and `repVelocity` were driven with each model's landmarks. A projection simulation was run for camera yaw. There is no ground truth in the repo, so every accuracy statement below is **agreement between model variants**, not error against truth.

### Inference speed (VERIFIED, Apple M2, Metal GPU delegate)

| Model | Median ms/frame | p95 ms/frame |
|---|---|---|
| lite | 4.5–4.8 | 6.4–6.8 |
| full | 5.6–5.8 | 7.2–8.0 |
| heavy | 11.1–11.8 | 13.8–14.8 |

- Feeding 480 px instead of 1280 px changed neither latency nor accuracy, because the landmark network sees a 256×256 crop.
- The CPU delegate crashes on macOS, as the code already notes.
- Phone frame rates were **not measured**.
- The JavaScript tracking pipeline itself costs 7.1 µs per frame, so inference is the only per-frame cost that matters.

### Where precision is lost

| Source | Size of effect | Status |
|---|---|---|
| 3D world-landmark depth (front-on) | full vs heavy elbow angle: median 23°, p95 53° per frame. 2D image angles from the same models differ by 2.2°. Per-rep MCV 95 / 168 / 261 °/s across variants | VERIFIED |
| Camera yaw off sagittal (2D) | Max angle error / velocity ratio: 4° / 1.11× at 30°, 10° / 1.27× at 45°, 19° / 1.56× at 60° | VERIFIED (simulation) |
| Visibility thresholds vs model | Right arm below 0.4 on 6.9% of frames (full) vs 27.7% (heavy). Heavy counted 0 right-arm reps | VERIFIED |
| One Euro lag sets the rep window | Raw angle already 31–50% through the rep when the filtered angle crosses 25% (67–100 ms). About 3% MCV bias; ROM truncated by different amounts per rep | VERIFIED |
| Callback-time timestamps | Main-thread jitter goes straight into `concentricMs`; dropped frames invisible | Code VERIFIED; magnitude HYPOTHESIS |
| Landmark jitter | 1–2° per frame gives only 1.4–3.2% per-rep MCV CV | VERIFIED |
| World bone lengths | Forearm CV 8–27% within a clip, so the m/s `distalSpeed` figure is meaningless | VERIFIED |
| Trunk lean vs image vertical | A tilted phone biases lean by the tilt angle; the schema's `device_gravity` slot is unused | Code VERIFIED |

**Key conclusion:** the velocity noise is **systematic, not random**. It comes from model depth priors, window placement and visibility thresholds, not jitter. Steady reps from one person in the real pipeline ranged from 25 to 126 °/s front-on. Smoothing harder won't fix this. Choosing the right signal (side-on 2D) and checking the camera view will.

### Findings

- **CV-1: Velocity and ROM depend on model depth in front-on and oblique views.** High · Immediate · VERIFIED.
  - Where: `tracking.ts` `SideTracker.update` (L197, raw angle from `pose.world`); `poseTrack.ts` `frameFromPose`; `velocity.ts` `repVelocity`.
  - Fix:
    1. Make side-on filming the supported mode for velocity.
    2. Use the 2D image angle as the primary velocity signal side-on; it is about 2× less noisy there. Keep 3D for view checks.
    3. Refuse to report velocity outside ±30° of side-on.
    4. Record the model variant in PoseTrack `source`.
  - Gain: removes the dominant error. Variants agree within about 7% side-on versus 2–3× front-on.
- **CV-2: No camera-view or yaw estimate exists.** High · Immediate · VERIFIED.
  - Fix: estimate yaw per rep from the world shoulder axis or the image shoulder-width ratio. Store it with the rep, flag a change of more than 15° within a set, and add a "turn your side to the phone" setup guide.
  - Gain: controls the bias across sessions, which a ratio like VL does not cancel across days or in the load-velocity profile.
- **CV-3: Fixed visibility thresholds across models; `presence` is ignored.** Medium · Immediate · VERIFIED.
  - Fix: set thresholds per model or per session, for example exit at the session's own p5 at rest. Also use `presence`, and log visibility percentiles in the PoseTrack header.
- **CV-4: The live One Euro filter places the velocity window.** Medium · Immediate · VERIFIED.
  - Fix: after each rep completes, re-segment it from the raw samples with a zero-phase smoother (Savitzky–Golay or a centred average), defining the phase on the rep's own extrema. Keep One Euro for display and counting only; its beta could rise from 0.01 to about 0.05–0.1 to reduce lag.
- **CV-5: Timestamps are callback time.** Medium · Immediate.
  - Where: `main.ts` `onFrame` L668–695.
  - Fix: use `metadata.captureTime ?? mediaTime`, and count `presentedFrames` gaps per rep.
- **CV-6: The m/s `distalSpeed` figure is meaningless.** Low · Immediate. Fix: drop it, or rescale 2D pixel motion by a per-session median segment length or the user's height.
- **CV-7: Trunk lean is measured against the image vertical.** Low · Immediate. Fix: read the phone's gravity vector via `DeviceOrientationEvent` and set `up.source = "device_gravity"`.
- **CV-8: The Python path has no visibility gating.** Low · Immediate. It uses 2D integer pixels and counts reps from limbs the model is guessing at. See §7.
- **CV-9: The model variant is neither exposed nor recorded.** Low · Immediate. Constants such as `maxAngularSpeed` and `ZERO_MATCH_DEGREES` are implicitly tuned to the full model.
- **CV-10: Squat is untested in this pipeline.** Medium · Architectural · HYPOTHESIS (there is no squat footage).
  - Fix: require a full-body side-on view with hip, knee and ankle all at visibility ≥ 0.6 for 1 s before a set.
  - Use the 2D knee angle or the hip's vertical displacement as the velocity signal.
  - Knee valgus is out of scope for a single side-on camera.
- **CV-11: No measurement-uncertainty channel from vision.** Medium · Architectural.
  - Fix: smooth each completed rep with an RTS or Savitzky–Golay smoother and pass a per-rep MCV standard error downstream. Base it on residual jitter plus a view-dependent term. See A-04.

### Alternatives

Accuracy figures are ESTABLISHED, from the cited sources; the fit judgements are the reviewer's.

| Option | Evidence | Fit for a phone browser | Verdict |
|---|---|---|---|
| BlazePose (current) | Elbow MAE about 10.5° against motion capture (Rode et al. 2025); direct 3D lower-limb MPJPE about 122 mm | 4.5–12 ms on M2; first-party web runtime | **Keep.** Use 2D side-on for velocity and 3D only for view checks |
| RTMPose-s/m | 72.2 / 75.8 AP on COCO; >70 fps on a Snapdragon 865 (Jiang et al. 2023, arXiv:2303.07399) | Needs an ONNX Runtime Web port plus a detector | Longer-term, only if side-on 2D proves to be the limiting error |
| RTMW | 70.2 mAP on COCO-WholeBody (arXiv:2407.08634) | Heavy | Not recommended (hands and face are unneeded) |
| ViTPose | Top COCO accuracy (arXiv:2204.12484) | Too heavy for live use | Offline or server only |
| MoveNet | 2D, 17 keypoints, fast | Very fast | Fallback for low-end phones only; loses the world landmarks |
| MotionBERT-style 2D→3D lifting | 37.5–39.2 mm MPJPE on H36M (Zhu et al., ICCV 2023), using a 243-frame window | Acausal, not real-time | Plausible for post-set re-analysis of front-on reps; the schema already anticipates GVHMR. Research |
| Multi-view | Triangulation removes the depth ambiguity | Sync, calibration and UX cost | Lab or coach mode only |
| One Euro vs Kalman/RTS | One Euro: Casiez et al., CHI 2012 | Both cost almost nothing | One Euro live; RTS or Savitzky–Golay offline, with the variance passed downstream |

Context: smartphone VBT apps that track a bar in a fixed plane reach about 4–13% MCV CV (Pérez-Castilla et al. 2021; Renner et al. 2024, *PLOS ONE*). The joint-angle, front-on 3D path here is well outside that band today. Side-on 2D could plausibly reach it (HYPOTHESIS). The cheapest next step is a ground-truth check on 10–20 curls against a goniometer, IMU or LPT, before any model swap.

---

## 4. Predictive engineering and state estimation

Full report: [specialists/2-state-estimation-mpc.md](specialists/2-state-estimation-mpc.md).

Experiments exp1–exp6 ran byte-identical copies of the model files:
- finite-difference Jacobians
- Fisher information and Cramér-Rao bounds
- NIS and NEES consistency on 150 users per arm
- forecast skill against a dose-free baseline
- planner timing and the gap to the best schedule
- a 12-week closed loop against an MPC that knows the user's true parameters, with 6 users per arm

### Trace: observation → estimation → prediction → optimisation → feedback

- **Observation.** One reading per training day: the faster of the first two reps of the first working set, corrected to the reference load. R = (0.08·v)².
- **Estimation.** A 5-state EKF that is linear in time, with a bilinear observation y = p0 + kA·A − kD·D. Random walks on p0, kA and kD, and a Huber gate at NIS 9. The filter is rebuilt from the full log on every logged set.
- **Prediction.** Prediction-only rollouts over 14 days. Uncertainty grows only through Q, so forecasts become more uncertain the further ahead they look, as they should.
- **Optimisation.** Template enumeration, followed by a per-day one-sided 95% UCB on kD·D ≤ threshold·p̂0 and a 1.2×/week cap on dose growth. The objective is mean kA·A. A joint breach risk is reported (400 samples, accurate to about ±0.003) but is not used as a constraint.
- **Feedback.** A receding horizon on the next session's first-set speed only. Nothing is observed on rest days, or on days the plan says to rest.

### Does it predict physiology or extrapolate measurements?

**It is a structured smoother of one noisy performance proxy, not an estimator of physiological state.**

- A and D are deterministic exponential filters of the app's own dose formula. Nothing the model calls "fatigue" or "adaptation" is observed independently.
- On a steady routine its 7-day forecast beats a dose-free random-walk filter by about 6% (RMSE 6.11 vs 6.49 deg/s).
- With varied sessions the dose structure adds real value: 25–41% better (6.97 vs 9.22 on users built from its own model; 10.5 vs 17.9 on the deliberately mismatched users).
- It is wrong within the week whenever real fatigue has a fast component. On the day after a session it over-predicts readiness by +11.7 deg/s, and those days are never observed.
- The "fatigue effect" and "adaptation effect" shown in the UI are model-implied splits of one signal and are poorly identified. They should not be presented as physiological state.

### Findings

- **EST-F1: A kA estimate ≤ 0 makes the planner rest indefinitely.** High · Immediate · VERIFIED.
  - Where: `planner.ts` `rollout` L226, `choose` L344–351; `fitnessFatigue.ts` `adaptationEffect`.
  - Mechanism: the objective is mean(kA_mean·A). When kA_mean ≤ 0, rest scores best. Rest brings no observation, so the plan never changes.
  - Closed loop: kA went ≤ 0 for 1 of 6 typical users and 2 of 6 low responders. One user per arm went 21+ days without training and finished at 10–11% of the oracle's adaptation.
  - Corollary: while kA > 0, its size never changes which plan wins. Learning kA only matters through its sign.
  - Fix: maximise mean A (or discounted stimulus) directly, so kA is display-only. Add a minimum exploration session whenever the plan is to rest while under the limit.
- **EST-F2: The constrained quantities are weakly observable.** High · Architectural · VERIFIED.
  - Cramér-Rao bounds after 12 weeks of Mon/Wed/Fri: kD sd 0.63 (true value 0.8), kA ±59%, corr(p0, kD) = 0.84, condition number 2.9e5. After 26 weeks kD sd is still 0.52.
  - Fatigue carried in from training before logging started is effectively unobservable: its eigenvalues are 6e-10 and 9e-5.
  - Cause: on a regular schedule, D at each reading is nearly constant, so it is collinear with p0.
  - Varying weekly dose 0.5–1.5× improves kD's sd to 0.41.
  - This matches the literature on Banister ill-conditioning (Hellard et al. 2006, doi:10.1080/02640410500244697).
  - Fix:
    - Constrain an **observable** quantity: the predicted readiness drop relative to the rested prediction, or a chance constraint on readiness itself.
    - Vary dose and spacing on purpose within safe bounds (dual control; Mesbah 2018).
    - Add a second fatigue-sensitive observation: within-session VL slope, last-set speed, or a morning-after probe.
- **EST-F3: Plans are very conservative.** Medium · Immediate / Architectural · VERIFIED, with a caveat.
  - Final adaptation is a median 52% of the oracle's (low responders 43%). True peak fatigue reaches only about 0.5 of the limit. The 7-day fatigue bound covers the truth 98.4–99.9% of the time against a nominal 95%.
  - Caveat: the oracle skips the 6-session learning phase.
  - Fix: use the existing `breachRisk` Monte Carlo as the constraint (chance-constrained or scenario MPC; Farina et al. 2016; Mesbah 2016), for example risk ≤ 10%.
- **EST-F4: Calibration rests on an inflated, fixed R.** Medium · Immediate / Architectural · VERIFIED.
  - Matched model with matched R: NIS 0.92 and NEES 2.1 against an ideal of 5, so consistent and slightly conservative.
  - App R is about 7× the simulated noise (NIS 0.14). This hides model error.
  - Mismatched users with their true R: 95% intervals cover the truth only 24–80% of the time.
  - Taking R from the measured speed biases the level about 1.3% low.
  - Fix:
    - Estimate R per user from rep-to-rep spread, or adaptively from the innovations (Mehra 1972).
    - Base R on the predicted speed rather than the measured one.
    - Add an AR(1) day-offset state.
    - Show "model not fitting" when the running mean NIS leaves [0.5, 2].
- **EST-F5: The tests are circular.** Medium · Immediate · VERIFIED.
  - Simulated users, even the "mismatched" one, receive exactly the doses the filter is told, so `setDoses` is never tested.
  - Planned dose always equals received dose.
  - Closed-loop tests start the filter at the user's true p0.
  - Fix: give simulated users their own hidden dose map, reps-to-cutoff and execution noise, and use app-style priors in the tests.
- **EST-F6: The first reading is counted twice.** Low · Immediate · VERIFIED.
  - The prior on p0 is centred on the first reading, and that reading is then observed again. The preload offset of −4.9 deg/s is also ignored.
  - Fix: centre the prior on y₀ − ĥ(A, D) and skip the first observation, or use a population prior.
- **EST-F7: No fast-fatigue component.** Medium · Architectural · VERIFIED.
  - Forecasts for the day after a session are biased by +11.7 deg/s. Only the weekly templates prevent the planner from scheduling consecutive days; a finer per-day search "improved" the objective exactly by exploiting this.
  - Fix: add a fast-fatigue state or a Busso variable gain (Busso 2003; Kolossa et al. 2017 show a Kalman form). Until then, forbid back-to-back sessions of the same exercise.
- **EST-F8: Fixed time constants and no model selection.** Low–Medium · Research · HYPOTHESIS.
  - Given τ, the problem is linear in [p0, kA, kD].
  - Run a bank of about nine exact linear Kalman filters on a τ grid and weight them by marginal likelihood. This is cheap and removes the need for linearisation.
- **EST-F9: The EKF is correct; a UKF or particle filter would not help.** Informational · VERIFIED.
  - The errors come from how little information reaches the filter and from model structure, not from linearisation.
  - Minor: the reported NIS is computed before the Huber inflation. Document this.
- **EST-F10: The planner search is adequate.** Low.
  - 505 candidates take about 83 ms. A finer search gains only 1.9%, and only by exploiting EST-F7.
  - Problem: the work is recomputed on every set. See A-13.
- **EST-F11: The learning phase is the least informative design possible.** Medium · Immediate / Research.
  - Six identical sessions make D collinear with p0. After 2 weeks, kA sd is 2.2 and kD sd is 4.1, which means no information.
  - Fix: alternate 2 and 4 sets, include a 48 h and a 72 h gap (a D-optimal design), and end learning when a posterior criterion is met rather than after a fixed count.

### Comparison with established approaches (ESTABLISHED, with citations in the specialist report)

- **Banister impulse-response.** It fits well retrospectively but is ill-conditioned and predicts poorly prospectively (Hellard 2006; Imbach et al. 2022).
- **Busso time-varying gains.** Recursive least squares (Busso 1997) and the variable dose-response model (Busso 2003). The repo's random-walk gains are the Kalman analogue.
- **Kalman fitness-fatigue.** Kolossa et al. 2017 is the closest prior art.
- **Bayesian and hierarchical models.** Informative priors fix the precision problems (Peng et al., SFU). A hierarchical population prior per exercise is the largest single information gain available for kD (HYPOTHESIS for this repo).
- **PerPot** (Perl 2001). It models an overtraining collapse, which linear Banister cannot.
- **Robust and stochastic MPC.** Chance-constrained, scenario and dual-control MPC (Farina 2016; Mesbah 2016, 2018). These map directly onto EST-F2 and EST-F3.

---

## 5. Biomechanics and exercise physiology

Full report, including the full variable table and references checked on PubMed: [specialists/3-biomechanics-physiology.md](specialists/3-biomechanics-physiology.md).

### What the pipeline measures, physiologically

- **Velocity** is the mean angular velocity of the tracked joint over a mid-range window, from the 25% band to 90% of the rep's own peak. It is neither mean concentric velocity (MCV) nor mean propulsive velocity (MPV).
- **For a curl:** hand speed = ω × forearm length, which is constant per person. So relative measures (VL%, readiness trend, load-velocity slope) are valid within one person. Absolute m/s thresholds from the literature (González-Badillo & Sánchez-Medina 2010) **cannot** be transferred.
- **For a squat:** knee ω is not proportional to bar or centre-of-mass velocity.

The VBT design is sound in principle:
- VL against the fastest early rep.
- Velocity at a reference load as a readiness marker (Sánchez-Medina & González-Badillo 2011).
- An honest "performance proxy" framing.

### Verified numbers

| Item | Result |
|---|---|
| Dose per set (stimulus / fatigue / ratio) | 10%: 1.88 / 1.65 / 0.88 · 20%: 3.00 / 2.80 / 0.93 · 40%: 5.18 / 6.00 / 1.16. A VL40 set earns **1.73×** the stimulus of a VL20 set |
| Steady state of the learning prescription (3×/wk, 3×25%, 8 wk) | Fatigue effect **13.3% of p0** (limit 15%). Readiness 195 deg/s, below the untrained 200 |
| Planner's choice at a 0.15 threshold | 4 sets at 10% VL; 10% is chosen at every threshold up to 0.2 |
| Impulse response turns net-positive after | 14.1 days |
| Squat: ascent slowed 2× | Reported "MCV" unchanged at 29.7 deg/s, because it measures the descent |
| VL bias from max-of-two baseline at σ = 8% | +3.8 points; 12% of 20–25% sets stop more than 5 points early (about 50% at front-view noise) |

### Findings

- **B1: The squat "concentric" phase is the descent.** High (Critical if squat leaves `experimental`) · Immediate · VERIFIED.
  - `velocity.ts` `repVelocity` measures from rest to the peak of the range. For squat `angleRange: [170, 90]`, that is standing to the bottom, i.e. the lowering.
  - The same applies to any lift that lowers first (bench, push-up, RDL).
  - Fix: add a per-exercise `concentric: "towardPeak" | "fromPeak"` field, and an asymmetric-tempo test.
- **B2: The stimulus model contradicts its own cited evidence.** High · Immediate (reshape) / Research (fit) · ESTABLISHED.
  - Pareja-Blanco 2017: VL20 gave similar squat strength gains to VL40 with 40% fewer reps, and greater CMJ gains.
  - Pareja-Blanco 2020: no strength difference across VL0–40.
  - The code instead makes stimulus linear in reps.
  - Fix: make stimulus concave, near-flat beyond about 20% VL, for a strength/readiness outcome; make fatigue convex in VL; name the outcome explicitly.
- **B3: τD = 7 d is too slow for local neuromuscular fatigue.** High · Architectural · VERIFIED by simulation; physiology ESTABLISHED; specific fix HYPOTHESIS.
  - Morán-Navarro et al. 2017: velocity recovers within 24–48 h after sets not taken to failure. τD = 7 d comes from whole-body endurance fits.
  - Fix, in order of cost:
    1. τD ≈ 2–3 d.
    2. Fast (1–2 d) and slow (7–10 d) fatigue compartments.
    3. A Busso variable gain.
  - Validate with a 24/48/72 h retest at the reference load. Reconciled with EST-F7 in §8.
- **B4: VL and the stop cue are too noisy for the camera; the baseline is biased up.** High · Immediate · VERIFIED (simulation).
  - The 8% noise figure is assumed: the fixtures contain only one side-on rep.
  - Fix:
    - Baseline from the mean of the first two reps, or the intercept of a robust (Theil-Sen) line.
    - VL from the fitted line rather than the last rep.
    - Estimate σ per user and turn off cutoffs below about 3σ.
    - Gate on a side-on view; store σ in `SetRecord`.
- **B5: The metric is a mid-range angular velocity, and failed reps vanish.** Medium · Immediate · VERIFIED.
  - With the uncalibrated curl range [150, 90], "top" is about 99° of elbow angle, roughly half a curl.
  - A rep that never reaches the top (`lifting → rest`) is silently discarded, so the most fatigued rep never enters VL.
  - Fix: emit a "failed rep" event (VL = 100%, RIR 0); flag ROM below about 90% of the calibrated range; block VBT until calibration is done.
- **B6: Angular vs linear velocity.** Medium · Architectural. For multi-joint lifts, use the vertical velocity of the hip or shoulder midpoint, scaled by the user's height.
- **B7: Pose accuracy.** Medium · Research · ESTABLISHED.
  - Elbow MAE is 10.5° and RMSE 14.7°, with angle-dependent bias on Bland-Altman analysis (Rode et al. 2025).
  - Camera-measured velocity needs a reliability study (typical error, smallest worthwhile change) before it drives readiness (Weakley et al. 2021).
- **B8: No RIR or RPE input, and reps-to-cutoff ignores load.** Medium–High · Immediate · ESTABLISHED.
  - Reps to failure vary between people (CV 15–34%; Rodríguez-Rosell et al. 2020). RIR-based RPE tracks velocity (r = −0.88; Zourdos et al. 2016).
  - Fix: a one-tap "reps left: 0/1/2/3/4+" after each set, used to fit a per-user VL→RIR curve and reps-to-cutoff by load. **This is the largest information gain per unit of user effort.**
- **B9: Dose uses volume-load rather than relative intensity; there is no e1RM.** Medium · Architectural. The within-day load-velocity slope already exists, so an e1RM with intervals is one step away and is a better progress readout than kA·A.
- **B10: Local vs systemic and cross-exercise fatigue are ignored.** Low now · Longer-term. Each exercise and each side has its own model.
- **B11: The form score is a global DTW similarity, not named faults.** Medium · Immediate / Architectural. Report per-variable faults instead: trunk excursion, elbow drift in degrees, ROM %, tempo ratio.
- **B12: Python and web disagree on the curl range and rep counting.** Low · Immediate. See §7.
- **B13: Some thresholds have no data behind them.** Low · HYPOTHESIS. Examples: the 650 °/s speed gate, the 25 s set gap, and rest between sets going unused.

### Variable availability (abridged; full table in the specialist report)

| Measurable by camera | Estimable (assumptions / extra input) | Needs a sensor or user input |
|---|---|---|
| Rep count, tempo, time under tension; joint ROM and depth (±10–15° absolute); trunk swing and elbow drift (side-on); knee valgus (front-on); relative angular velocity and VL% within one person; first-rep velocity at a reference load (readiness); failed or partial reps | Linear bar or centre-of-mass velocity (with a height scale); %1RM and e1RM (with load); RIR from VL (per-user curve); rough joint moment (load × lever arm); power | Load (kg); RIR/RPE to calibrate; soreness, sleep, motivation; HRV and resting HR; other training of the same muscles; height for scale; true mechanical tension (force plate or EMG) |

**Missing variables ranked by practical value per unit of effort:**
1. Failed or partial-rep events and ROM per rep (the data is already there).
2. A post-set RIR tap.
3. Required load entry, then e1RM.
4. A correct concentric phase per exercise.
5. Camera orientation and per-user noise σ.
6. Rest between sets (already derivable).
7. User height.
8. A short wellness check (sleep and soreness, 1–5).
9. A cross-training log.
10. HRV, which has low value for local resistance fatigue.

---

## 6. Systems integration and training optimisation

Full report: [specialists/5-systems-integration.md](specialists/5-systems-integration.md).

**The E3 closed-loop run** used the real `buildSideModel`, `plan` and `SetTracker` on simulated users whose reps are measured with 3% or 8% camera noise. It ran over 8 weeks, 3 seeds per row, at a 15% limit. Days 15–56:

| User | Noise σ | Policy | Days under limit | Peak / limit | True ÷ planned dose |
|---|---|---|---|---|---|
| Banister | 3% | follow plan | 0.98 | 0.98 | **1.33** |
| Banister | 3% | fixed 3×3 @ 25% | 0.07 | 1.58 | — |
| Banister | 3% | miss 30% of sessions | 0.97 | 1.07 | 1.34 |
| Banister | 3% | overshoot (5 sets to 40%) | 0.44 | **3.08** | — |
| Mismatched | 3% | follow plan | 0.96 | **1.26** | 1.31 |
| Mismatched | 3% | overshoot | 0.55 | **8.04** | — |

**What it shows:**
- The loop is closed for **state** but not for **plant parameters or adherence**.
- Missed sessions are handled well.
- Overshooting is detected: the planner prescribes rest. But the app never tells a user who ignores that advice that they are 3–8× over the limit.
- Every planned session delivers about 1.3× its predicted dose.
- After 8 weeks the kA interval is still ±50–130% of its mean.

### Findings

- **INT-F1: The planned stop point applies only to the first set.** High · Immediate · VERIFIED (experiment e6; confirmed in the code at `main.ts` L337–346 and `trainingModel.ts` `buildSideModel` L172–173).
  - After one set is logged today, `startDate` moves to tomorrow, `today` becomes false, and the cutoff reverts to `DEFAULT_SET_CONFIG.defaultCutoff` (25%). "6 sets @ 10%" becomes 1 set at 10% and 5 sets at 25%. Nothing counts sets against the prescription.
  - Fix: persist the day's active prescription (date, sets, cutoff) when the session starts, keep it until the day ends or N sets are done, and show "set k of N".
- **INT-F2: Planned dose ≠ performed dose (1.1–1.9×).** High · Immediate → Architectural · VERIFIED.
  - `defaultRepsAtCutoff = 4 + 20·c` is never fitted to the user, although the comment at `planner.ts:50` says it will be.
  - The 2-rep cue (`sets.ts` L132) overshoots: true VL at stop is about 12% for a 10% cutoff, 28% for 25%, and 42% for 40%.
  - A user losing 2% speed per rep did 15 reps where 9 were assumed, 1.76× the planned fatigue dose.
  - Fix: fit reps-to-cutoff and the overshoot from the log, passed through the existing `PlannerConfig.repsAtCutoff` hook, or predict the dose as the median logged dose at that cutoff. Jukic et al. 2024 show individual VL/RIR relationships fit much better than generic ones.
- **INT-F3: Uncertainty is dropped at `repVelocity`, and R is constant.** High · Architectural · VERIFIED. Merged into **A-04**.
- **INT-F4: The "top of rep" rule is fragile when the user pauses at the top.** Medium–High · Immediate · VERIFIED.
  - Where: `velocity.ts` L81–89.
  - On the real front-view recording, ±8 ms of timestamp jitter or halving the frame rate changed single reps' speed 3–5× (e.g. 67 → 14 °/s).
  - Fix: define the phase by fixed fractions of the calibrated range (e.g. 25% → 80%), interpolate crossing times between frames, and reject outlier concentric durations.
- **INT-F5: Noise biases what gets logged.** Medium · Immediate · VERIFIED. At 8% noise, logged fatigue dose is 8–22% too high, stimulus 2–14% too high, and readiness 2.5–3.7% too high. Same root cause as B4.
- **INT-F6: No record of prescribed vs performed.** Medium · Architectural · VERIFIED.
  - Fix: log `{date, prescription, plannedDose, predictedReadiness ± sd}` when a session starts. Compare it with what was done, show the user "1.8× planned volume", and track the calibration of predicted vs observed readiness per user.
- **INT-F7: The state is mostly prior where the objective needs it.** Medium · Research. Same as EST-F1 and EST-F2.
- **INT-F8: Safety rests entirely on the model.** Medium · Architectural · VERIFIED.
  - Under model mismatch, peak fatigue reached 1.2–1.9× the limit.
  - The weekly cap is computed from logged doses, so it ratchets upward with a user who overshoots.
  - There is no readiness-drop trigger and no minimum spacing between sessions.
  - Fix: add model-free guardrails:
    - In-session autoregulation when today's first rep falls more than 2 SD below the prediction, using the NIS the EKF already returns.
    - At least 48 h between sessions of the same exercise.
    - Include p0's uncertainty in the limit.
- **INT-F9: Re-planning runs in the frame loop.** See A-13.
- **INT-F10: The closed-loop tests skip the vision and log path.** Medium · Immediate. This is why INT-F1 and INT-F2 pass a green suite. Fix: adopt the E3 harness as a slow test with 2–3 seeds.
- **INT-F11: Bilateral lifts get two independent arm models.** Low · Architectural.
- **INT-F12: Priors are scaled from one noisy first reading.** Low · Immediate. Scale from the median of the first 2–3 days instead.

### Answers to the brief

- **Right inputs?** In principle yes: first-rep velocity at a reference load, and a VL-weighted dose. But only one scalar per day reaches the EKF; per-set and within-set information is used for dose only.
- **Sampling and synchronisation:**
  - Timestamps are taken at callback time, frame rate is not recorded, and rep endpoints are quantised to frames.
  - A session that crosses midnight splits into two days, because `dayKey` uses the device's local calendar day.
- **Uncertainty end to end:** dropped at `velocity.ts` `repVelocity` (L111–119) and replaced by a constant in `trainingModel.ts` `modelDays` (L115).
- **Grounded or prior?**
  - p0 and D are grounded, and kD partly.
  - kA is mostly prior after 2 months.
- **Learns from outcomes?**
  - State: yes, the model is replayed from the log.
  - Plan → outcome: no.
- **Personalised?** Only in p0, kA and kD. τ, the dose weights and reps-to-cutoff are the same for everyone.

---

## 7. Software architecture and performance

Full report: [specialists/4-architecture-performance.md](specialists/4-architecture-performance.md).

### Checks run

| Check | Result |
|---|---|
| `./venv/bin/pytest -q` | **64 passed**, 0 failed (3.3 s) |
| `cd web && npx vitest run --no-file-parallelism` | **19 files, 263 tests passed** (54.8 s) |
| `npx tsc --noEmit` | clean |
| Web coverage (`@vitest/coverage-v8`, in a scratch copy) | 64.3% lines overall. `src/model/*` 97.5%; `main.ts` (801 lines), `pose.ts` and `planView.ts` 0% |
| Python coverage | not run: `pytest-cov` isn't installed |
| PoseTrack round-trip, Python vs TypeScript | **Byte-identical** for all 3 fixtures, 0 angle differences |

### Measured costs (Node 24, Apple silicon; a phone is likely 3–5× slower, which is an estimate)

| Item | Cost |
|---|---|
| Tracking per frame (`MotionTracker.update`) | 7.1 µs |
| Angle DTW, 120×120 / 960×960 | 0.38 ms / 27.7 ms (26–39 ns per cell) |
| Python `fastdtw`, N = 120 | 7.6 ms (approximate; Wu & Keogh 2020 show exact banded DTW is faster at this size) |
| EKF `stepDay` / with `observe` / `clone` | 5.3 / 21 / 6.5 µs |
| `plan()` / `frontier(11 thresholds)` | about 30–39 ms / 30–46 ms. **All rollouts are computed twice** |
| `buildSideModel` | 0.65 ms at 30 days, 16 ms at 1 year, 72 ms at 2 years. Grows quadratically: the 56-day slope window is re-filtered for every day |
| `updatePlans()` for 2 sides, inside the frame callback | **about 150–355 ms** on desktop |

**Conclusion:** DTW, per-frame tracking and the EKF are not bottlenecks. The planner and model rebuild are, because of where and how often they run.

### Findings

- **ARCH-1: One malformed stored set wipes the whole training log.** **Critical** · Immediate · VERIFIED (a repro, and confirmed in the code).
  - `history.ts` `parseSets` (L35–46) returns `null` for the whole list if any one set is bad. `loadHistory` then returns `[]`, and `addSets` (L57–62) saves `[...[], ...fresh]` over the stored log. In the repro, 50 good sets plus 1 bad one became 1 set after the next save.
  - A NaN `velocityLoss` written by `addSets` is stored as `null`, which itself makes every later load return nothing.
  - Fix:
    - Validate in `addSets` before writing and reject non-finite values.
    - Never overwrite a present but unparseable value; keep it under a `…:corrupt:<ts>` key.
    - Parse per set: drop bad sets and warn.
- **ARCH-2: A NaN pose value freezes a side permanently.** High · Immediate · behaviour VERIFIED; how often it happens is a HYPOTHESIS.
  - `Math.abs(NaN) > max` is false, so `tracking.ts` `plausible` lets NaN through. The One Euro filter (`filters.ts`) keeps it, the percentage becomes NaN, and `RepTracker` never completes a rep. In the repro the side counted 0 reps instead of 1.
  - Fix: treat a non-finite angle as a missing pose; add finiteness guards in `OneEuroFilter.filter` and `SetTracker.addRep`.
- **ARCH-3: Planner and model rebuild run synchronously in the frame callback.** High · Immediate → Architectural · VERIFIED.
  - Call chain: `onFrame` → `handleSnapshots` → `logSet` → `updatePlans`.
  - Fix, in order:
    1. Compute the rollouts once and share them between `plan` and `frontier` (about 2× saving).
    2. Make the slope window linear in the number of days.
    3. Defer `updatePlans` with `requestIdleCallback`.
    4. Run the model and planner in a Worker; they are pure and serialise via `snapshot()`.
    5. Cache the model and replay only new days.
- **ARCH-4: Any exception in `onFrame` silently stops the camera loop.** High · Immediate · VERIFIED by code trace.
  - `requestVideoFrameCallback` is re-registered only on the function's last line, and `loopRunning` stays true, so `startCamera` never restarts the loop.
  - Possible throwers: `stepDay` on a non-finite dose, `ekf.predict` on a non-finite state, a lost WebGL context.
  - Fix: `try/catch/finally` around the body, isolate planner errors ("plan unavailable"), and add a global error handler that writes to the status line.
- **ARCH-5: Inference is synchronous on the main thread.** Medium · Architectural.
  - Fix: a landmarker Worker fed `ImageBitmap`s, with one frame in flight.
  - Do this after ARCH-3, which is cheaper and gains more.
- **ARCH-6: The Python and TypeScript implementations have diverged.** Medium · Architectural · VERIFIED.
  - Curl range: (150, 50) in 2D vs (150, 90) in 3D.
  - Rep counting: exact 0/100% in Python vs hysteresis bands in TypeScript.
  - DTW: `fastdtw` on all 33 landmarks vs exact DTW on joint angles.
  - Python only tracks the right side, with no visibility gating.
  - Fix: declare TypeScript the runtime implementation and keep Python for offline tooling (`posetrack.py`, `extract_landmarks.py`, GVHMR import). Either move `rep_tracker.py`, `form_scoring.py` and `trainer_app.py` to `legacy/`, or drive both sides from a shared `schema/exercises.json` with parity tests.
- **ARCH-7: PoseTrack agrees across both writers; its checks have gaps.** Low · Immediate.
  - The schema can't express "origin is null exactly when the angle is null", and NaN becomes `null` with `origin: "observed"`.
  - Interpolated and live frames exist only in TypeScript and are not cross-checked.
- **ARCH-8: No migration path for stored data.** Medium · Architectural.
  - Version bumps orphan old keys (`golden:v2/v3`, `history:v1`, `plan:v1`).
  - Fix: one `migrations.ts` run at startup, with raw backups.
- **ARCH-9: `main.ts` is an untested god module.** Medium · Architectural.
  - 801 lines and about 25 module-level `let` variables.
  - Changing exercise resets eight pieces of state by hand, and `angleScoredAgainst` is missed.
  - Fix: extract a DOM-free `TrainingSession` controller (session state machine, golden-rep collection, scoring, set logging, plan trigger) that the existing fixtures can test. No UI framework is needed.
- **ARCH-10: DTW is fine.** Low · Longer-term. Optional improvements: typed arrays and a Sakoe-Chiba band. Replace `fastdtw` with exact DTW if the Python scorer is kept.
- **ARCH-11: The EKF and linear algebra are cheap but allocate a lot.** Low. No action needed once ARCH-3 is done.
- **ARCH-12: Reproducibility.** Medium · Immediate · VERIFIED.
  - Python dependencies are only lower-bounded and there is no lock file; a fresh install pulled opencv 5.1 against a `>=4.11` floor.
  - Both apps fetch the pose model from a `…/latest/…` URL.
  - CI runs only on `main`.
  - Web dependencies are locked, and the seeds are deterministic.
  - Fix: a lock file (uv or pip-tools), a pinned or vendored model with its hash recorded in PoseTrack `source`, and CI on all branches.
- **ARCH-13: Configuration is scattered; observability is minimal.** Low · Architectural.
  - There are no `console.*` calls in `web/src`, and errors are swallowed by `load`/`save`.
  - Fix: store `{appVersion, modelSource, configHash}` with every set and golden rep, and keep a ring-buffer event log shown in the debug panel and included in exports.
- **ARCH-14: localStorage read-modify-write of the whole log on every set.** Low · Longer-term.
  - About 1.5 MB per 2 years for both sides, against a typical 5 MB quota.
  - Fix later: IndexedDB, one record per set.
- **ARCH-15: iCloud evicted `venv/` files.** Low · Immediate. Resolved by moving the repo; document "don't keep the repo in iCloud Drive".

---

## 8. Cross-cutting synthesis

Several findings from different specialists share a root cause. They are merged into single items in the table in §9.

1. **Uncertainty is lost at every boundary** (CV-11, INT-F3, EST-F4, B4). Vision has per-joint confidence, `origin` (observed or interpolated) and could have frame rate. `repVelocity` drops all of it, `SetRecord` can't store it, and `modelDays` substitutes a constant 8%. That constant is about 7× the simulated noise, which also hides model mismatch from the NIS check. **One change fixes all four:** a per-rep quality record that flows into `ModelDay.R`. The `ModelDay.R` field already exists.
2. **The velocity measurement has systematic, not random, error** (CV-1, CV-2, CV-4, CV-5, INT-F4, B4, B5).
   - Its sources are model depth priors, camera yaw, lagged window placement, a fragile end-of-lift rule, callback timestamps and a max-of-two baseline.
   - Each source is a few percent to several-fold.
   - These are addressed by the measurement-quality steps in phase 1 of §10 (side-on 2D, view gate, re-segmentation, real timestamps, robust baseline).
3. **The plan, the dose and the actual training are three different things** (INT-F1, INT-F2, B2, B8, EST-F5). The plan assumes a reps-to-cutoff rule, the stop cue overshoots it, the cutoff isn't applied after the first set, the dose weights aren't grounded in data, and the tests assume all of these agree. Fixing INT-F1 and INT-F2 and adding the RIR tap closes this gap. The E3-style harness (INT-F10) is the regression test for it.
4. **The fatigue model's time structure.** B3 (τD too slow, so the planner is over-cautious across days) and EST-F7 (no fast component, so readiness is over-predicted on the day after) are **the same structural gap seen from two sides**. The planner is too cautious about 2–7-day recovery and blind to 24–48 h fatigue. The physiologically supported fix is two fatigue compartments, fast (1–2 d) and slow (7–10 d), or a Busso variable gain. Until then, forbid back-to-back sessions and consider τD ≈ 3 d. The τ model bank (EST-F8) is how to choose between them from data.
5. **Interactions that set the order of the fixes.**
   - Fixing INT-F2 (real doses are about 1.3× the planned doses) makes plans **tighter**.
   - Fixing B3 (τD) and EST-F3 (a joint chance constraint) makes them **looser**.
   - Fixing B2 (concave stimulus) changes which cutoff wins.

   Change the dose and measurement side first (phases 0–2) so the planner is retuned against correct inputs. Re-tuning the planner now would only fit it to biased doses.
6. **Safety and the objective rest on the least identifiable quantities** (EST-F1, EST-F2, INT-F7, INT-F8). The constraint is on kD·D, the objective on kA·A, and the limit scales with p̂0. Each has a cheap immediate mitigation (objective on A, no-rest lock-out, at least 48 h spacing, readiness-drop autoregulation) and an architectural fix (an observable-readiness constraint, excitation, a second observation, hierarchical priors).
7. **The squat path is wrong on three counts** (B1, CV-10, INT-F11): the phase direction, the camera view, and two "arm" models for one lift. It is marked experimental. Keep it hidden from planning until all three are fixed.
8. **Python vs TypeScript divergence** (B12, CV-8, ARCH-6). The two are only cross-checked through PoseTrack. Decide that TypeScript is the runtime and Python is offline tooling.

---

## 9. Prioritised findings table

Ordered by severity, then by impact per unit of effort. The "Source" column gives the specialist finding IDs from §3–§7.

| ID | Finding | Location | Severity | Horizon | Evidence | Source |
|---|---|---|---|---|---|---|
| A-01 | One malformed stored set makes `loadHistory` return `[]`; the next `addSets` overwrites the log | `history.ts` `parseSets`, `loadHistory`, `addSets` | **Critical** | Immediate | VERIFIED | ARCH-1 |
| A-02 | Planned cutoff applies only to a session's first set; set count never tracked | `main.ts` `updatePlans` L337–346; `trainingModel.ts` `buildSideModel` L172 | High | Immediate | VERIFIED | INT-F1 |
| A-03 | Velocity depends on model depth (3D world landmarks) and unmeasured camera yaw | `tracking.ts` `SideTracker.update`; `velocity.ts` `repVelocity` | High | Immediate | VERIFIED | CV-1, CV-2 |
| A-04 | Visibility, interpolation and frame rate dropped in `repVelocity`; R fixed at 8% (about 7× the simulated noise) | `velocity.ts` L70–120; `sets.ts` L127; `trainingModel.ts` L115 | High | Architectural | VERIFIED | INT-F3, CV-11, EST-F4 |
| A-05 | Planned dose is 1.1–1.9× smaller than the dose actually done: reps-to-cutoff never fitted; 2-rep cue overshoots | `planner.ts` `defaultRepsAtCutoff`, `prescriptionDose`; `sets.ts` `addRep` | High | Immediate → Architectural | VERIFIED | INT-F2, B8 |
| A-06 | kA ≤ 0 makes the planner rest indefinitely (1 in 6 simulated users); kA's size never affects the choice | `planner.ts` `rollout`, `choose` | High | Immediate | VERIFIED | EST-F1, INT-F7 |
| A-07 | Fatigue constraint on weakly observable kD·D / p̂0 (kD ±79% after 12 wk; corr 0.84) | `planner.ts` `judge`, `fatigueLimit`; `fitnessFatigue.ts` `observe` | High | Architectural | VERIFIED | EST-F2, INT-F8 |
| A-08 | τD = 7 d fixed, no fast fatigue: over-cautious across days (13.3% of budget at learning dose), +11.7 deg/s bias the day after | `fitnessFatigue.ts` `DEFAULT_FITNESS_FATIGUE_CONFIG`, `stepDay` | High | Architectural | VERIFIED (simulation) + ESTABLISHED | B3, EST-F7, EST-F8 |
| A-09 | Squat "concentric" is the descent; squat also needs a side-on full-body view and one model, not two | `velocity.ts` `repVelocity`; `exercises.ts` squat; `main.ts` `SIDES` loop | High (Critical if shipped) | Immediate | VERIFIED | B1, CV-10, INT-F11 |
| A-10 | Max-of-two baseline inflates VL (+3.8 pt at 8%); 12–50% of sets stop more than 5 pt early; dose and readiness biased | `sets.ts` `baselineVelocity`, `velocityLosses`, `addRep` | High | Immediate | VERIFIED | B4, INT-F5 |
| A-11 | NaN pose value passes the jump gate and poisons the One Euro filter; the side never counts again | `tracking.ts` `plausible`; `filters.ts` `OneEuroFilter` | High | Immediate | VERIFIED | ARCH-2 |
| A-12 | Any exception in `onFrame` stops the camera loop silently and permanently | `main.ts` `onFrame` | High | Immediate | VERIFIED (trace) | ARCH-4 |
| A-13 | `updatePlans` runs 150–355 ms synchronously in the frame loop; rollouts computed twice; O(D²) slope window | `main.ts` `logSet` → `updatePlans`; `planner.ts` `plan` / `frontier`; `trainingModel.ts` `modelDays` | High | Immediate → Architectural | VERIFIED | ARCH-3, INT-F9, EST-F10 |
| A-14 | Stimulus linear in reps contradicts Pareja-Blanco 2017/2020; fatigue-to-stimulus ratio only 0.88–1.16 | `sets.ts` `setDoses` | High | Immediate / Research | VERIFIED + ESTABLISHED | B2 |
| A-15 | End-of-lift rule (90% of own peak) swings single reps 3–5× under jitter or a pause; One Euro lag sets window start | `velocity.ts` L81–89; `tracking.ts` L208–215 | Medium–High | Immediate | VERIFIED | INT-F4, CV-4 |
| A-16 | No RIR/RPE input; failed reps silently discarded; half-curl counts as a rep when uncalibrated | `repTracker.ts`; `planner.ts` L51; `exercises.ts` curl range | Medium–High | Immediate | VERIFIED + ESTABLISHED | B8, B5 |
| A-17 | Plans conservative: about 52% of the adaptation an MPC with the true parameters gets; fatigue bound covers 98–99.9% vs nominal 95% | `planner.ts` `judge` (per-day z bound) | Medium | Immediate / Architectural | VERIFIED | EST-F3 |
| A-18 | Prescribed vs performed never stored; no adherence feedback (overshooter reaches 3–8× the limit unwarned) | `history.ts` `SetRecord`; `main.ts` | Medium | Architectural | VERIFIED | INT-F6 |
| A-19 | Model-dependent guardrails only: weekly cap computed from logged doses ratchets up; no spacing rule; no readiness-drop trigger | `planner.ts` `weeklyDoseLimit`, `judge` | Medium | Architectural | VERIFIED | INT-F8 |
| A-20 | Callback-time timestamps; rVFC metadata and dropped frames ignored; frame rate biases MCV about 6% (15 vs 30 fps) | `main.ts` `onFrame` | Medium | Immediate | VERIFIED (code) / magnitude partly HYPOTHESIS | CV-5, INT-F3 |
| A-21 | Fixed visibility thresholds across model variants; `presence` unused | `tracking.ts` `DEFAULT_TRACKING_CONFIG` | Medium | Immediate | VERIFIED | CV-3 |
| A-22 | Circular tests: simulator shares the dose map; planned = received dose; true p0 prior; closed-loop tests skip the vision and log path | `simulate.ts`; `planner.test.ts` `closedLoop` | Medium | Immediate | VERIFIED | EST-F5, INT-F10 |
| A-23 | Learning phase of 6 identical sessions is uninformative (kA sd 2.2 and kD sd 4.1 after 2 weeks) | `planner.ts` `learningSchedule`; `trainingModel.ts` `LEARNING_SESSIONS` | Medium | Immediate / Research | VERIFIED | EST-F11 |
| A-24 | Python and TypeScript diverged: ranges, 2D vs 3D, rep logic, fastdtw vs exact DTW, no gating | `src/exercises.py`, `src/analytics/*`, `trainer_app.py` | Medium | Architectural | VERIFIED | ARCH-6, B12, CV-8 |
| A-25 | No storage migrations; version bumps orphan data | `storage.ts`, `history.ts`, `trainingModel.ts` keys | Medium | Architectural | VERIFIED | ARCH-8 |
| A-26 | `main.ts` is an untested 801-line god module with about 25 globals | `main.ts` | Medium | Architectural | VERIFIED | ARCH-9 |
| A-27 | Unpinned Python dependencies; pose model fetched as "latest"; CI only on `main` | `requirements.txt`, `pyproject.toml`, `pose.ts`, `PoseEstimationModule.py`, `.github/workflows/tests.yml` | Medium | Immediate | VERIFIED | ARCH-12 |
| A-28 | Angular velocity is not linear velocity: literature m/s thresholds don't transfer; multi-joint lifts need a body-point velocity | `velocity.ts` | Medium | Architectural | ESTABLISHED | B6 |
| A-29 | No e1RM or %1RM; dose is volume-load | `sets.ts`, `history.ts` | Medium | Architectural | ESTABLISHED | B9 |
| A-30 | Form score is a single DTW similarity, not named faults; trunk lean measured against image vertical | `angleScoring.ts`; `poseTrack.ts` `frameFromPose` | Medium | Immediate / Architectural | VERIFIED | B11, CV-7 |
| A-31 | First reading counted twice; priors scaled from one noisy reading; preload offset ignored | `trainingModel.ts` `buildSideModel` L161–170 | Low | Immediate | VERIFIED | EST-F6, INT-F12 |
| A-32 | `distalSpeed` (m/s) meaningless: bone-length CV 8–27% | `velocity.ts` L101–118 | Low | Immediate | VERIFIED | CV-6 |
| A-33 | PoseTrack null/origin invariant not checkable; NaN serialised as `observed` null | `schema/posetrack.schema.json`; `poseTrack.ts` | Low | Immediate | VERIFIED | ARCH-7 |
| A-34 | No observability: no logging, swallowed errors, no config or model version stored with data | `storage.ts` `load` / `save`; web/src | Low | Architectural | VERIFIED | ARCH-13 |
| A-35 | Local vs systemic and cross-exercise fatigue ignored | model per exercise and side | Low (Medium later) | Longer-term | ESTABLISHED | B10 |
| A-36 | localStorage whole-log rewrite per set; quota in about 5–7 years | `history.ts` `addSets` | Low | Longer-term | VERIFIED (sizes) | ARCH-14 |
| A-37 | Untested thresholds: 650 °/s gate, 25 s set gap, rest between sets unused | `exercises.ts`, `sets.ts` | Low | Research | HYPOTHESIS | B13 |
| A-38 | Python `fastdtw` approximate and slower than exact banded DTW at rep lengths | `src/analytics/form_scoring.py` | Low | Longer-term | VERIFIED + ESTABLISHED | ARCH-10 |

Informational, no action needed: the EKF is correct (EST-F9), DTW and per-frame tracking costs are negligible (ARCH-10/11), and PoseTrack's Python and TypeScript writers agree byte for byte (ARCH-7).

---

## 10. Roadmap

### Top weaknesses, in one line each

1. Data safety and frame-loop robustness (A-01, A-11, A-12).
2. The plan the user sees isn't the plan applied (A-02), and the dose it assumes isn't the dose done (A-05).
3. The velocity signal is systematically biased by view, model and segmentation (A-03, A-09, A-10, A-15, A-20).
4. Uncertainty doesn't survive from camera to filter (A-04).
5. The model's time structure and dose shape are assumptions that bias the planner (A-08, A-14).
6. The constraint and objective sit on unobservable parameters (A-06, A-07, A-17).

### Phase 0: stop harm (days; all fit the current architecture)

| Step | Items | Change | Done when |
|---|---|---|---|
| 0.1 | A-01 | Validate before write; never overwrite unparseable storage; per-set tolerant parse; backup key | Repro test: 50 good + 1 bad set leaves 50 + new after `addSets` |
| 0.2 | A-11 | `Number.isFinite` guards in `SideTracker.update`, `OneEuroFilter.filter`, `SetTracker.addRep` | NaN-frame fixture still counts 1 rep |
| 0.3 | A-12 | `try/catch/finally` in `onFrame`; planner errors isolated; global error handler | Injected throw in `updatePlans` leaves tracking running and shows a message |
| 0.4 | A-02 | Persist today's prescription; "set k of N"; re-plan only from tomorrow | Test: 6 × 10% plan cues every set at 10% |
| 0.5 | A-06 | Objective = mean A (or discounted stimulus); minimum-exploration session when resting under the limit | Closed loop: zero lock-outs of 21+ days in the e5 setup |
| 0.6 | A-09 | Keep squat out of planning; add the per-exercise `concentric` direction field | Asymmetric squat test: MCV follows the ascent |
| 0.7 | A-13 (steps 1–3) | Share rollouts between `plan` and `frontier`; linear slope window; defer `updatePlans` to idle | `updatePlans` off the frame path; plan + frontier ≤ 40 ms on desktop |
| 0.8 | Interim guard (A-08 / EST-F7) | Forbid back-to-back sessions of the same exercise in `candidateSchedules` | No candidate has consecutive training days |

### Phase 1: trustworthy measurement (1–3 weeks; mostly fits, with one schema bump)

| Step | Items | Change | Depends on |
|---|---|---|---|
| 1.1 | A-20 | rVFC `captureTime`/`mediaTime` timestamps; count dropped frames per rep | — |
| 1.2 | A-03 | Camera-view (yaw) estimate per rep; velocity only within ±30° of side-on; 2D image angle as the side-on velocity signal; setup guide | — |
| 1.3 | A-15 | Post-rep re-segmentation on raw samples with a zero-phase smoother; phase from fixed fractions of the calibrated range; sub-frame crossing times; outlier rejection | 1.1 |
| 1.4 | A-10, A-16 | Robust baseline (mean of first two reps or Theil-Sen intercept); VL from the fitted line; "failed rep" event; block VBT until calibrated | 1.3 |
| 1.5 | A-04, A-25 | History format v2: per-rep `{observedFrames, interpolatedFrames, meanConfidence, fps, yaw, delegate, modelSource}`; per-set σ; `migrations.ts` with a raw backup | 1.1–1.3, 0.1 |
| 1.6 | A-04 | `modelDays` R from within-day rep spread × quality and frame-rate factors, based on predicted speed; running-NIS "model not fitting" indicator | 1.5 |
| 1.7 | A-21, A-27 | Per-model or per-session visibility thresholds plus `presence`; pin or vendor the pose model with its hash in PoseTrack `source`; Python lock file; CI on all branches | — |

### Phase 2: ground the doses (2–4 weeks; fits via existing hooks)

| Step | Items | Change | Depends on |
|---|---|---|---|
| 2.1 | A-16 | One-tap post-set RIR (0/1/2/3/4+); store with the set | 1.5 |
| 2.2 | A-05 | Fit reps-to-cutoff and cue overshoot per user from the log (and RIR) → `PlannerConfig.repsAtCutoff`, or predict dose as the median logged dose at that cutoff | 0.4, 1.4, 2.1 |
| 2.3 | A-18 | Log `{date, prescription, plannedDose, predictedReadiness ± sd}` at session start; show adherence ("1.8× planned volume") | 0.4, 1.5 |
| 2.4 | A-14 | Reshape `setDoses`: concave stimulus (near-flat beyond about 20% VL), convex fatigue; name the outcome (strength/readiness) | — |
| 2.5 | A-22 | E3-style slow test (real `buildSideModel` + `SetTracker` + per-rep noise + adherence policies; 2–3 seeds); simulated users with their own hidden dose map and execution noise; app-style priors | 2.2 |
| 2.6 | A-31 | Prior centred on y₀ − ĥ(A, D); scale from the median of the first 2–3 days | — |

### Phase 3: model and controller (architectural; same EKF and receding-horizon skeleton)

| Step | Items | Change | Depends on |
|---|---|---|---|
| 3.1 | A-08 | Fast (1–2 d) plus slow (7–10 d) fatigue compartments, or a Busso variable gain; τ bank of exact linear Kalman filters weighted by marginal likelihood | Phases 1–2 (correct doses and R) |
| 3.2 | A-07 | Constrain predicted readiness drop vs rested prediction (observable) instead of kD·D | 3.1 |
| 3.3 | A-17 | Use `breachRisk` (joint Monte Carlo) as a chance constraint instead of the per-day 1.645σ bound | 3.2 |
| 3.4 | A-07, A-23 | Excitation: D-optimal learning phase (2 vs 4 sets, 48/72 h gaps) ending on a posterior criterion; bounded dose variation afterwards (dual control) | 3.2 |
| 3.5 | A-07 | Second fatigue-sensitive observation: within-session VL slope or last-set speed as an extra EKF measurement | 1.6 |
| 3.6 | A-19 | Model-free guardrails: in-session autoregulation on a large negative innovation; ≥ 48 h spacing; weekly cap against the planned trajectory; p0 uncertainty in the limit | 2.3 |
| 3.7 | A-13 (steps 4–5), A-26, A-34 | Model and planner in a Worker with incremental snapshot replay; DOM-free `TrainingSession` controller out of `main.ts`; ring-buffer event log; config and model hash on each set | 0.7 |
| 3.8 | A-24 | TypeScript is the runtime; Python is offline tooling; shared `schema/exercises.json` with parity tests, or move `rep_tracker.py`, `form_scoring.py` and `trainer_app.py` to `legacy/` | — |

### Phase 4: research and longer-term

- **R1. Ground-truth validation study (do this first, before any pose-model change).** 10–20 side-on curls (and later squats) recorded simultaneously with an IMU or LPT and a goniometer. Measure per-rep MCV agreement (Bland-Altman), between-day typical error (TE), CV and the smallest worthwhile change (SWC). Repeat at 30° and 45° yaw and at 15 vs 30 fps.
  - Pass criteria: side-on MCV CV ≤ 5%, and TE < SWC for readiness. This sets R and the minimum usable cutoff (about 3σ).
- **R2. Recovery time-course.** Retest velocity at the reference load at 24, 48 and 72 h after 10%, 25% and 40% VL sessions, on a few users, to fit τ_fast and τ_slow (Morán-Navarro 2017 protocol).
- **R3. Hierarchical population priors** on p0 (scaled), kA, kD and τ per exercise, once several users' logs exist. This is the largest information gain for kD.
- **R4. Post-set 3D re-analysis** (MotionBERT- or GVHMR-style lifting) for front-on footage, as a second pose source. RTMPose only if R1 shows side-on BlazePose 2D is the limiting error.
- **R5. e1RM and %1RM** as the primary progress readout and intensity axis (A-29), and a linear body-point velocity for multi-joint lifts (A-28).
- **R6. Fault-specific form scoring** from a labelled bad-rep dataset (A-30), plus a gravity-referenced trunk angle.
- **R7. Shared systemic fatigue plus local fatigue per muscle group** across exercises (A-35); IndexedDB storage (A-36).

### Dependencies

```
0.1 ─► 1.5 ─► 1.6 ─► 3.5
0.4 ─► 2.2, 2.3 ─► 3.6
1.1 ─► 1.3 ─► 1.4 ─► 2.2
2.1 ─► 2.2 ─► 2.5
Phases 1–2 ─► 3.1 ─► 3.2 ─► 3.3, 3.4
R1 ─► thresholds in 1.2/1.4/1.6 (provisional until R1)
R2 ─► τ values in 3.1
```

### What fits the current architecture vs what needs redesign

- **Fits now (local changes, mostly under 50 lines each):**
  - All of phase 0.
  - Phase 1 except the schema bump: timestamps, view gate, re-segmentation, robust baseline, thresholds, pinning.
  - Phase 2 steps 2.2 (the `repsAtCutoff` hook exists), 2.4 (one function) and 2.6.
  - Using `breachRisk` as a constraint (3.3; the code exists).
- **Needs a data-model change:**
  - History v2 with quality fields and a prescription record (1.5, 2.3).
  - The RIR field (2.1).
  - The migrations module.
- **Needs redesign, but no rewrite:**
  - Fatigue compartments or a τ bank (3.1).
  - An observable-readiness constraint and excitation (3.2, 3.4).
  - A second observation channel (3.5).
  - Model-free guardrails (3.6).
  - A Worker with incremental replay and the `TrainingSession` controller (3.7).
  - Scoping the Python code (3.8).
- **Not justified:** replacing the EKF with a UKF or particle filter (EST-F9), replacing the template MPC with a general optimiser (+1.9% at best, and only by exploiting a model error), adopting a UI framework, or swapping the pose model before R1.

### New measurements, models and data

| Kind | What | Why |
|---|---|---|
| Measurement (camera) | Per-rep yaw, observed/interpolated frame counts, mean confidence, fps, model variant, failed-rep events, ROM vs calibrated range | A-03, A-04, A-16 |
| Measurement (user) | Post-set RIR (one tap); required load entry; optional height; optional sleep/soreness 1–5 | A-05, A-16, A-28, A-29 |
| Measurement (record) | Prescription at session start; planned dose; predicted readiness ± sd | A-18 |
| Model | Fast + slow fatigue (or Busso gain); τ bank; AR(1) readiness offset; per-user R; per-user reps-to-cutoff and VL→RIR curve; concave stimulus | A-04, A-05, A-08, A-14 |
| Controller | Observable-readiness chance constraint; excitation / D-optimal learning; model-free autoregulation | A-07, A-17, A-19, A-23 |
| Data | Ground-truth IMU/LPT curls (R1); 24/48/72 h recovery retests (R2); multi-user logs for hierarchical priors (R3); labelled faulty reps (R6) | — |

### Testing and validation procedures

1. **Unit and regression tests** for every phase-0 item (each "Done when" above is a test).
2. **An E3-style closed-loop harness** (2.5) in the suite, with a small seed count. It should cover users with their own dose maps, per-rep camera noise of 3% and 8%, and four adherence policies (follow, fixed, miss 30%, overshoot). Track:
   - days under the limit (target ≥ 0.95 when following the plan, for users that match the model and users that don't)
   - peak fatigue as a fraction of the limit
   - adaptation as a fraction of the oracle's
   - lock-out frequency (target 0)
   - realised ÷ planned dose (target 1.0 ± 0.1)
3. **Filter consistency checks:** NIS mean in [0.5, 2], fraction of NIS above 3.84 near 5%, NEES near the state dimension on matched users, and 95% interval coverage of 90–97% on mismatched users with realistic R.
4. **Forecast skill against baselines:** 7-day RMSE against a dose-free local-level filter, on both fixed and varied schedules. The model must beat the baseline clearly on varied schedules and not lose on fixed ones.
5. **Measurement validation:** the R1 ground-truth study (Bland-Altman, TE, CV, SWC); fixture tests at several fps and yaw angles; and an asymmetric-tempo squat fixture.
6. **Performance budgets:** per-frame JS work ≤ 2 ms; no main-thread task over 50 ms at set end; `updatePlans` off the frame path; measured with `performance.mark` on a mid-range phone.
7. **Data safety:** fuzz `parseSets`/`addSets` with malformed and NaN records; never lose existing sets; migration round-trip tests.
8. **Parity tests** between Python and TypeScript on shared fixtures, if Python analytics is kept (3.8).

### Expected improvements and how to measure them

| Change | Expected gain | Metric |
|---|---|---|
| Phase 0 | No silent data loss or frame-loop death; the plan as shown is the plan applied; no 21-day rest lock-outs | Tests in phase 0; the e5 lock-out count goes from 1/6 to 0 |
| Side-on 2D + view gate + re-segmentation + timestamps | Per-rep MCV agreement across model variants from 2–3× (front-on) to about 7% (side-on, observed); single-rep 3–5× swings removed | R1 CV and TE; cross-variant MCV spread; per-set MCV CV on fixtures |
| Robust baseline + fitted VL | VL bias from +3.8 pt to about 0; early stops (> 5 pt) from 12% to a few percent at σ = 8% | The `vl` simulation from the biomechanics report |
| Quality-based R | Honest intervals: coverage close to nominal for users the model doesn't fit | NIS / coverage as in procedure 3 |
| Fitted reps-to-cutoff + RIR | Realised ÷ planned dose from 1.3× (1.1–1.9×) to about 1.0 | E3 harness |
| Fast fatigue + chance constraint + observable constraint | Adaptation from about 52% toward the oracle's at the same realised breach rate (upper bound about 2×; HYPOTHESIS); day-after bias of +11.7 deg/s removed | e5 / E3 oracle ratio; forecast bias by horizon |
| Excitation / D-optimal learning | kD Cramér-Rao sd from 0.63 to about 0.41 or better at 12 weeks | Fisher-information script (exp1 design) |
| A-13 fixes | 150–355 ms frame stall at set end to none; planner CPU about halved; model rebuild linear in history length | `performance.mark` timings |

---

## 11. Limits of this audit

- **No ground truth.** Vision accuracy statements are agreement between model variants, plus simulation. Absolute angle and velocity error is from the literature, not measured here.
- **No phone measurements.** Frame rate, inference time and thermal throttling were measured only on an Apple M2. Phone figures are estimates (3–5× slower).
- **No squat footage.** Squat findings come from synthetic reps and code tracing.
- **Small simulations.** Closed-loop simulations used small seed counts (3–6 users per arm), deliberately, to limit load on the machine. Directions and orders of magnitude are robust; exact percentages are not.
- **Python coverage not measured** (`pytest-cov` isn't installed).
- **Literature.** Citations were checked by the specialists against PubMed or publisher pages. The exceptions are flagged in the specialist reports: Banister 1991 (book chapter details) and Sánchez-Medina et al. 2010 ("Importance of the propulsive phase…") are cited from standard references, not re-fetched. Three DOIs the estimation specialist couldn't confirm were replaced with journal or PubMed IDs.
