# Computer vision and pose estimation audit

Scope: `web/src/pose.ts`, `tracking.ts`, `filters.ts`, `calibration.ts`, `poseTrack.ts`, `velocity.ts`, `exercises.ts`, `main.ts` (frame loop), `src/core/PoseEstimationModule.py`, `src/trainer_app.py`. Repo: `/Users/quintenlemoine/Developer/HandTrackingProj` @ `feat/velocity-training-planner`. Nothing in the repo was modified.

## Evidence base (what was run)

All scratch work is in `/tmp/hand-audit-cv/`. It used a separate venv there with mediapipe 1.0.1, the same version the repo pins, and the cached `.task` models.

| Script | What it does |
|---|---|
| `bench.py` | Runs PoseLandmarker in VIDEO mode, the same way as `PoseEstimationModule.poseDetector`. Records image landmarks (x, y, visibility, presence) and world landmarks for every frame, plus per-frame latency. Output: `lm_<video>_<variant>_gpu_<maxside>.json`. |
| `analyze.py` | Elbow angle range, jitter, bone-length stability and visibility for each variant. |
| `gaps.py` | Low-visibility gaps, implausible jumps, and frame-by-frame agreement between model variants. |
| `ref.py` | Offline reference: zero-phase 4 Hz Butterworth, reps segmented from extrema, mean velocity over 20–80% of each rep's own excursion. |
| `ts/run.ts` → `ts/run.mjs` (bundled with rolldown) | Drives the real `MotionTracker` and `repVelocity` with each variant's landmarks. Writes nothing to the repo. |
| `sim.py` | Camera-yaw projection error, One Euro lag, and how jitter propagates into mean concentric velocity (MCV). |

Videos used:
- `IMG_5970.mov`: side-on curl, 2160×3840 at 27.8 fps, 162 frames. This is the source of the `curl-side-right` fixture.
- `ScreenRecording…MP4`: front-on curls with both arms, 1290×2796 at 60 fps, 3974 frames, about 13 reps per arm.
- `form-trainer-demo.mp4`: an edited composite. It is excluded from accuracy numbers because its cuts make jitter meaningless.

### Inference speed (VERIFIED, Apple M2, Metal GPU delegate, median / p95 ms per frame)

| Model | Side curl 1280 px | Front curl 1280 px |
|---|---|---|
| lite | 4.75 / 6.75 | 4.46 / 6.37 |
| full | 5.75 / 7.22 | 5.60 / 7.96 |
| heavy | 11.77 / 13.75 | 11.05 / 14.83 |

- Down-scaling the input to 480 px left both latency (6.1 ms) and accuracy unchanged: same range of motion (ROM), same jitter. The landmark network sees a 256×256 crop of the region of interest (ROI) whatever the camera resolution, so capturing at 1280×720 buys almost nothing for pose accuracy.
- The CPU delegate aborts on macOS, as the code comment in `PoseEstimationModule.py:29-32` says.
- Phone numbers were not measured. As an order of magnitude, MediaPipe's web pose demo reaches about 30 fps for full on recent phones' WebGL. Heavy is about 2× full here, so on mid-range Android it will drop below 30 fps.

## Key quantitative results

### 1. 3D world-landmark angles depend heavily on the model in a frontal view; 2D angles do not (VERIFIED, `gaps.py`)

Frame-by-frame difference in elbow angle, frames where both models have visibility ≥ 0.6:

| Pair | 3D median abs diff | 3D p95 | 2D median abs diff | 2D p95 |
|---|---|---|---|---|
| Front, left arm, full vs heavy | 23° | 53° | 2.2° | 8° |
| Front, left arm, lite vs full | 7.0° | 24° | 4.1° | 14° |
| Front, right arm, full vs heavy | 5.6° | 18° | 3.8° | 10° |

The 3D ROM, p5–p95, on the same front video:

| Arm | lite | full | heavy |
|---|---|---|---|
| Left | 73–154° | 91–155° | 42–173° |
| Right | 84–148° | 78–150° | 96–162° |

Side-on, the variants roughly agree (full 49–174°, heavy 57–166°, lite 60–169°).

The world z axis is a learned prior, not a measurement. Its "depth under-read" is a property of the checkpoint, not of the person. The comment in `exercises.ts:72-74` ("82 degrees from the front") is true for full only.

### 2. Bone lengths in world coordinates are not stable (VERIFIED, `analyze.py`)

- Forearm length varies with a coefficient of variation (CV) of 8–27% within a clip. Upper-arm length varies with a CV of 4–18%.
- On a rigid segment, a 20% length change means roughly 20–35° of out-of-plane error at mid-range.
- Mean upper-arm length also changes by model, from 0.27 to 0.32 m for the same person.
- So the secondary `distalSpeed` figure in m/s (`velocity.ts:101-118`) is not a usable metric.

### 3. Jitter (VERIFIED)

Noise estimated from the second difference, in degrees per frame:

| Elbow angle | Side-on | Front-on |
|---|---|---|
| 3D world | 1.0–1.5 | 1.6–2.0 |
| 2D pixel | 0.55–0.63 | 0.6–2.5 (2D is poorly conditioned when the forearm points at the camera) |

Side-on, 3D is about 2× noisier than 2D.

### 4. Jitter alone is not what makes velocity unstable (VERIFIED, `sim.py`)

- With white noise of 1–2° per frame and the code's 120 ms moving average, per-rep MCV CV is only 1.4–3.2%. That is inside the 3.5% reliability bar used for velocity trackers.
- The real pipeline's MCV on the front clip, with steady reps from the same person (`ts/run.mjs`, full, left arm), was 40, 95, 25, 32, 26, 39, 32, 47 and 126 °/s.
- The same rep (t ≈ 34.8 s) read 95 °/s on full, 168 °/s on lite and 261 °/s on heavy.
- With heavy, the right arm logged 0 reps, because its visibility is below 0.4 on 28% of frames.
- Side-on, the single rep agreed across variants: 58 / 51 / 52 °/s, about ±7%.
- So the velocity error is systematic: model depth priors, window placement, and visibility thresholds that differ by model.

### 5. Out-of-plane rotation and 2D angles (VERIFIED, `sim.py`, sagittal curl, camera yawed off side-on)

| Camera yaw | Max 2D angle error | Mid-range angular velocity ratio |
|---|---|---|
| 15° | 1° | 1.03 |
| 30° | 4° | 1.11 |
| 45° | 10° | 1.27 |
| 60° | 19° | 1.56 |
| 75° | 36° | 2.12 |

- A fixed camera bias cancels in within-set velocity loss (VL), since VL is a ratio, if the camera and the person stay put.
- It does not cancel across days, against the load-velocity profile, or if the person turns between reps.
- Rotation also bends the angle–time curve non-linearly, so reps of different depth are distorted by different amounts.
- Keeping yaw within ±30° keeps the 2D velocity bias at ≤ 11%.

### 6. One Euro lag defines the rep window (VERIFIED, `sim.py`)

- The rep window starts when the filtered angle crosses 25%. With the filter at 1 Hz and beta 0.01, the raw angle is then already 31–50% of the way through, depending on rep speed. The lag is 67–100 ms at 30 fps.
- `repVelocity` measures from that sample. ROM is truncated more for fast reps.
- For a cosine-shaped profile the speed-dependent bias is small, about 3% of MCV. That is below the other errors, but it slightly inflates velocity loss.

## Findings

### CV-1: Velocity and ROM depend on model depth in frontal or oblique views
- **Where:** `tracking.ts` `SideTracker.update` L197 (`rawAngle` from `pose.world`); `poseTrack.ts` `frameFromPose` L121-130; `velocity.ts` `repVelocity` L70-119.
- **Current behaviour:** The tracked angle, the bar, rep counting and velocity all use BlazePose world-landmark 3D angles.
- **Problem:** World z is a regression prior. In the frontal view, full and heavy disagree by a median of 23° (p95 53°) frame by frame, and calibrated ranges came out as [144,100] versus [153,41]. Per-rep MCV for one rep was 95, 168 and 261 °/s across variants.
- **Consequence:** Velocity numbers depend on the camera view and the model. Velocity loss is noisy rep to rep: CV far above the 3.5% reliability bar and well above typical 10–20% VL stopping thresholds. The planner and EKF downstream ingest that noise as fatigue.
- **Fix:**
  1. Make side-on (sagittal) filming the supported mode for velocity work.
  2. In side-on mode, use the 2D pixel angle for the primary velocity signal (it is about 2× less noisy there), and keep 3D for view-independence checks.
  3. Gate velocity on a camera-view check, for example shoulder-width-to-torso-height ratio in the image, or world shoulder-axis yaw. Outside ±30° of sagittal, report "velocity unreliable from this angle" rather than a number.
  4. Pin the model variant used for velocity and record it in PoseTrack; it already has `source`.
- **Expected gain:** Removes the dominant error source. Variants agree within about 7% side-on, versus 2–3× frontally.
- **Severity / horizon:** High, Immediate.
- **Status:** VERIFIED.

### CV-2: No camera-view or yaw estimate anywhere
- **Where:** No such function exists. Related code: `main.ts` L143 ("propped-up phone filming side-on is the main use case"); `exercises.ts` comments.
- **Current behaviour:** The view is assumed. Calibration is reset when the camera flips, but nothing detects the person turning or the phone moving.
- **Problem:** Per the yaw table above, 2D velocity bias grows 1.03× → 1.27× → 1.56× at 15° / 45° / 60°. 3D depends on the model as described in CV-1.
- **Consequence:** Silent bias across sessions. The across-day load-velocity profile drifts with camera placement.
- **Fix:** Estimate yaw per rep, either from world `l_shoulder - r_shoulder` projected on the x–z plane or from the image shoulder-width ratio. Store it with the rep. Reject or flag reps whose yaw changed by more than about 15° within a set. Show a setup guide ("turn so your side faces the phone").
- **Expected gain:** Controls the largest remaining bias. Makes across-day comparison meaningful.
- **Severity / horizon:** High, Immediate.
- **Status:** VERIFIED (simulation and code trace).

### CV-3: Visibility thresholds are fixed but visibility scales differ by model
- **Where:** `tracking.ts` `DEFAULT_TRACKING_CONFIG` L41-53 (enter 0.6, exit 0.4); `SideTracker.update` L190-204.
- **Current behaviour:** A side is usable only when the minimum of its three joint visibilities clears 0.4 after the gate has opened at 0.6.
- **Problem:** On the same front clip, the right arm's visibility was below 0.4 on 6.9% of frames with full and 27.7% with heavy (p10 visibility 0.69 vs 0.20). Heavy counted 0 right-arm reps. Lite had 11 gaps; full had a single 134-frame gap. MediaPipe visibility is an uncalibrated score.
- **Consequence:** Rep counts and velocity coverage change if the default model is ever changed. A user who moves slightly can lose a whole arm.
- **Fix:** Tie thresholds to the model variant, or calibrate them per session from the rest-pose visibility distribution (e.g. exit at the per-session p5). Also use `presence`, which is currently ignored, and an angle-consistency check. Log visibility percentiles in PoseTrack headers.
- **Expected gain:** Reps no longer silently disappear when the model or lighting changes.
- **Severity / horizon:** Medium, Immediate.
- **Status:** VERIFIED.

### CV-4: Velocity window placed by the lagged One Euro signal; ROM measured on raw angles
- **Where:** `tracking.ts` L208-215 (filtered angle → `percent` → `RepTracker`); `velocity.ts` L76-90 (raw `frame.angles` plus a ±60 ms moving average).
- **Current behaviour:** The rep starts at the first frame where the filtered percent exceeds 25%. Velocity is then computed from raw angles starting at that frame.
- **Problem:** When the filtered signal crosses 25%, the raw angle is already 31–50% through the rep, depending on speed. That is a 67–100 ms lag, so the concentric window starts at a different point of each rep.
- **Consequence:** ROM per rep is truncated by different amounts: 21–37° measured on a roughly 44° calibrated range in the front clip. The MCV bias is about 3% from lag alone in simulation, but it compounds with the fragile 90%-of-peak end rule (see the integration specialist's finding).
- **Fix:** After a rep completes, re-segment it offline on the stored raw samples with a zero-phase smoother (a centred moving average or Savitzky–Golay is already near-free). Define the concentric phase on that rep's own extrema, e.g. 10% → 90% of its own excursion, independent of the live bar thresholds. Keep the One Euro filter for display and counting only.
- **Expected gain:** Removes speed-dependent window bias. In the offline reference (`ref.py`), concentric durations from the 2D signal agreed across variants within about 15–25%.
- **Severity / horizon:** Medium, Immediate.
- **Status:** VERIFIED.

### CV-5: Frame timestamps are callback time, not capture time
- **Where:** `main.ts` `onFrame` L668-695 (`now = performance.now()` passed to `detect` and `tracker.update`).
- **Current behaviour:** `requestVideoFrameCallback` is used, but its `metadata` argument (`captureTime`, `mediaTime`, `presentedFrames`) is ignored. `detectForVideo` runs synchronously on the main thread, along with drawing and HUD updates.
- **Problem:** Each timestamp includes main-thread scheduling jitter. Dropped frames are invisible, because `presentedFrames` is never checked. The integration specialist also found that `repVelocity` cannot see the frame rate.
- **Consequence:** Time-base noise goes straight into `concentricMs`, and so into MCV and VL. It is worst on phones that throttle during a set.
- **Fix:** Use `metadata.captureTime ?? metadata.mediaTime*1000` as the timestamp. Count `presentedFrames` gaps and store them in the rep. Optionally move inference to a Worker with `OffscreenCanvas` / `VideoFrame`.
- **Expected gain:** Removes timing jitter that is probably several percent of a 400–800 ms concentric phase. Makes dropped frames visible.
- **Severity / horizon:** Medium, Immediate.
- **Status:** HYPOTHESIS for the magnitude; VERIFIED in the code trace.

### CV-6: World bone lengths unstable, so the m/s `distalSpeed` figure is meaningless
- **Where:** `velocity.ts` L101-118.
- **Current behaviour:** Wrist path length in world metres is divided by concentric time.
- **Problem:** Forearm length CV is 8–27% within one clip, and mean segment length changes by model (0.27 vs 0.32 m).
- **Consequence:** Anyone who reads m/s as bar speed, or compares it with VBT literature, is misled.
- **Fix:** Drop it, or compute it in a body-scaled 2D sagittal frame. That means pixel displacement scaled by a per-session median upper-arm or forearm length, or by user-entered height (the `bodyProfile.boneLengths` slot already exists in the schema), and labelled as an estimate.
- **Expected gain:** Prevents misuse. A body-scaled linear velocity would become comparable with the literature.
- **Severity / horizon:** Low, Immediate.
- **Status:** VERIFIED.

### CV-7: Trunk lean measured against the image vertical, not gravity
- **Where:** `poseTrack.ts` `frameFromPose` L121-130 (`MEDIAPIPE_IMAGE_UP`); `posetrack.py` L69-75 and L110; `calibration.ts` `maxTorsoSwingDegrees` L33.
- **Current behaviour:** `up` is the image's −y. The schema already defines a `device_gravity` up source, but nothing implements it.
- **Problem:** A phone tilted by θ biases trunk lean by about θ. Swing detection uses a range within the rep, so it mostly survives the tilt, but absolute lean scoring and the golden-rep comparison do not.
- **Consequence:** Form scores shift with phone placement.
- **Fix:** On the web, read `DeviceOrientationEvent` or the Sensor API gravity vector at session start, rotate it into the camera frame, and set `up.source = "device_gravity"`.
- **Expected gain:** Removes phone-tilt bias from trunk lean.
- **Severity / horizon:** Low, Immediate.
- **Status:** VERIFIED in the code trace; magnitude is geometric.

### CV-8: Python path has no visibility gating and uses 2D angles, so the two implementations differ
- **Where:** `src/trainer_app.py` L72-79; `PoseEstimationModule.getPosition` L125-134 (integer pixels, visibility discarded) and `findAngle`.
- **Current behaviour:** Right side only, 2D angle, every frame used, including hallucinated limbs.
- **Problem:** The Python path counts reps from guessed landmarks when the arm is hidden. The far arm side-on has visibility around 0.07. Its angle ranges (150→50) are not comparable with the web's 3D (150→90). Integer rounding is negligible: about 0.3° on a 200 px forearm.
- **Consequence:** Any offline analysis done in Python disagrees with what the user saw live.
- **Fix:** Return visibility from `getPosition`, gate as `tracking.ts` does, or deprecate the live Python app in favour of `posetrack.py` as the shared reference.
- **Expected gain:** Consistency between the two paths.
- **Severity / horizon:** Low, Immediate.
- **Status:** VERIFIED.

### CV-9: Model choice not exposed or recorded per rep; heavy not used where it would help
- **Where:** `pose.ts` `PoseDetector.create(variant = "full")` L24; `main.ts` L191.
- **Current behaviour:** Always full. Heavy (about 2× latency) improved side-on jitter slightly (1.02 vs 1.19 °/frame) and gave a larger frontal ROM, but lost the right arm's visibility.
- **Problem:** There is no evidence yet for which variant is most accurate. Only consistency was measured here, not ground truth.
- **Consequence:** Tuning such as `maxAngularSpeed` and `ZERO_MATCH_DEGREES` is implicitly tied to full.
- **Fix:** Keep full live. Record the variant in every PoseTrack and saved set. Run a small ground-truth check: a goniometer- or IMU-instrumented curl, or the Physio2.2M-style comparison in Rode et al. 2025, before switching.
- **Expected gain:** Prevents silent recalibration drift.
- **Severity / horizon:** Low, Immediate.
- **Status:** VERIFIED.

### CV-10: Squat and other registry exercises are untested on this pipeline
- **Where:** `exercises.ts` squat entry L83-91.
- **Current behaviour:** The knee angle uses the same 3D pipeline, and `maxAngularSpeed` is a placeholder. There is no footage (the code says so).
- **Problem:** Knee valgus is a frontal-plane fault, but depth and tempo need a sagittal view. One phone cannot see both. Ankle visibility was 0.04–0.15 in the curl footage, with the feet at the frame edge.
- **Consequence:** Squat velocity would inherit CV-1 at its worst. Biomechanics already found that the squat "concentric" phase is actually the descent.
- **Fix:** Require a full-body sagittal view with the hip, knee and ankle all at visibility ≥ 0.6 for 1 s before the set starts. Use the 2D knee angle or hip vertical displacement, scaled by thigh length, as the velocity signal. Treat valgus as out of scope for single-view velocity.
- **Expected gain:** Prevents shipping squat velocity numbers that are wrong.
- **Severity / horizon:** Medium, Architectural.
- **Status:** HYPOTHESIS (no squat footage).

### CV-11: Smoothing design (One Euro live, no offline smoother) and jump rejection
- **Where:** `filters.ts` `OneEuroFilter` L5-39; `tracking.ts` `plausible` L158-173.
- **Current behaviour:**
  - The One Euro filter runs at 1 Hz minimum cutoff with beta 0.01. At about 300 °/s the cutoff only rises to about 4 Hz, which is heavy smoothing for a live bar.
  - The jump gate rejects changes above 650 °/s unless 3 consecutive frames confirm them. Full produced 25–41 such jumps per arm in about 66 s of front footage.
- **Problem:** The One Euro filter is the right tool for live display (Casiez et al. 2012), but it is causal, so it lags. Velocity should come from a zero-phase smoother over the completed rep. A constant-velocity Kalman or RTS smoother with a per-joint measurement noise taken from visibility would also give a principled uncertainty for the EKF. Today the EKF receives no measurement variance from vision.
- **Fix:**
  1. Keep the One Euro filter live, with beta raised to about 0.05–0.1 so the bar keeps up.
  2. Post-rep, apply Savitzky–Golay or RTS to the raw samples.
  3. Pass a per-rep MCV standard error to `sets.ts` and the EKF. Estimate it from residual jitter (`sim.py`: σ of 1–2° gives 1.4–3.2%), plus a view-dependent term from CV-2.
- **Expected gain:** Better-calibrated measurement noise for the fatigue model and less lag in the bar.
- **Severity / horizon:** Medium, Architectural.
- **Status:** VERIFIED for the lag; the noise-propagation design is a recommendation.

## Alternatives

Established figures are from the cited sources; the fit judgements are mine.

| Option | Accuracy evidence | Compute / phone-web fit | Verdict |
|---|---|---|---|
| **BlazePose (current), image landmarks + world landmarks** | 2D is good. Direct BlazePose 3D MPJPE was 121.7 mm versus 32 mm for a fine-tuned temporal lifter on lower-limb tasks (Wang et al., IJACSA 2025). Elbow MAE about 10° in a Physio2.2M-style evaluation (Rode et al., *Sci Rep* 2025, doi:10.1038/s41598-025-22626-7). Pipeline: Grishchenko et al. 2022, arXiv:2206.11678. | 4.5–12 ms on M2 here; runs in the browser via tasks-vision. | Keep. Rely on 2D side-on for velocity, and use world 3D only for view checks. |
| **RTMPose-s/m (2D)** | 72.2 / 75.8 AP COCO; RTMPose-s over 70 fps on Snapdragon 865 (Jiang et al. 2023, arXiv:2303.07399). | No first-party web runtime. ONNX Runtime Web or TF.js port, plus a detector (RTMDet). Moderate integration work. | Better 2D accuracy, but only worth it if 2D side-on error proves limiting. Longer-term. |
| **RTMW (whole-body, 2D/3D)** | 70.2 mAP COCO-WholeBody for RTMW-l (Jiang et al. 2024, arXiv:2407.08634). | The l/x sizes are heavy for phone browsers. | Overkill for curls and squats; adds hands and face. Not recommended. |
| **ViTPose** | Top COCO accuracy (Xu et al. 2022, arXiv:2204.12484). | ViT-B and larger are far too heavy for real-time phone web. | Offline or server only. |
| **MoveNet Lightning / Thunder** | 17 keypoints, 2D only, fast in TF.js (Google 2021). Generally less accurate than BlazePose full on fitness poses. | Very fast. | Fallback for low-end phones only; it loses the world landmarks. |
| **MotionBERT-style 2D→3D lifting** | 39.2 mm MPJPE on H36M from scratch, 37.5 mm fine-tuned (Zhu et al., ICCV 2023). Uses a 243-frame window. | Not real-time on a phone; acausal. | Post-set re-analysis is plausible. The schema already anticipates GVHMR "after the workout". This is the right place to fix the depth of frontal-view reps. Research. |
| **Multi-view (two phones)** | Triangulation removes the depth ambiguity. | Needs device sync and calibration; high UX cost. | Longer-term, for a lab or coach mode only. |
| **One Euro vs Kalman / RTS** | One Euro: Casiez et al., CHI 2012; tuned for low-lag interaction. Kalman/RTS gives an explicit variance. | Both trivial in compute. | One Euro live, RTS or Savitzky–Golay offline, with the variance passed downstream (CV-11). |

Context from velocity-based training (VBT) validation: smartphone video VBT apps reach MCV CV of about 3.8–13% depending on the lift (Metric app: Puppyn et al.), and 5.6–9.8% for iLOAD (Pérez-Castilla et al. 2021, *JSCR*). Renner et al. 2024 (*PLOS ONE*) found that two of three apps missed reps or were biased against Vicon. Those apps track a bar in a fixed plane. A joint-angle approach with frontal-view 3D, as here, is currently well outside that band. Side-on 2D could plausibly reach it.

## Fits the current architecture vs needs redesign

**Fits now (small, local changes):**
- CV-1: side-on 2D velocity signal plus a view gate.
- CV-2: yaw estimate.
- CV-3: thresholds per model and per session.
- CV-4: offline re-segmentation of each completed rep.
- CV-5: `rVFC` metadata timestamps and dropped-frame counts.
- CV-6 and CV-7: drop or scale `distalSpeed`; device-gravity up vector, which the schema already supports.
- CV-8 and CV-9: Python gating; record the model variant.

`PoseTrack` already stores raw angles, origin, confidence and `source`. Most of these fixes are new fields or post-processing on data already kept.

**Needs redesign:**
- A measurement-uncertainty channel from vision into `sets.ts` and the EKF (CV-11), instead of treating every MCV as exact.
- An exercise-specific "required view" contract in the registry: which plane, which joints must be visible, which signal is primary (CV-10).
- Post-set 3D lifting or GVHMR re-analysis as a second pose source for frontal footage.
- Multi-view or a stronger 2D backbone only if a ground-truth study shows side-on BlazePose 2D is the limiting error. That study (goniometer or IMU on 10–20 curls) is the cheapest next step and should come before any model swap.

## Not checked

- Phone-browser fps and thermal throttling (no device).
- Absolute accuracy against ground truth (no mocap or IMU data in the repo). All model comparisons here are agreement between variants, not truth.
- Squat (no footage).
- The NORM_RECT / IMAGE_DIMENSIONS warning seen from MediaPipe (also logged on the Python side; see google-ai-edge/mediapipe#5639). It is reported to misplace landmarks on non-square input in some setups. The side-on 1280 vs 480 runs gave identical results, and both use the same aspect ratio, so it was not isolated.
