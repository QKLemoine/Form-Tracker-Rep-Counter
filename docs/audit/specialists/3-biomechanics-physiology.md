# Biomechanics & exercise-physiology audit — HandTrackingProj (`feat/velocity-training-planner`)

Scope: `src/exercises.py`, `web/src/{exercises,angleScoring,formScoring,repTracker,velocity,sets,calibration,history}.ts`, `web/src/model/{fitnessFatigue,trainingModel,planner,simulate}.ts`. Read-only. Scratch checks are in `/tmp/hand-audit-biomech/t/*.test.ts` and were run with the repo's vitest (`npx vitest run --root /tmp/hand-audit-biomech --globals`). Their outputs are `plan.out`, `vl.out` and `squat.out`.

## 1. What the pipeline does, physiologically

1. **Rep**: a state machine on % of a per-side calibrated joint-angle range. Rest is ≤25%, top is ≥85%, each must hold for 2 frames, and a rep takes at least 400 ms (`repTracker.ts`).
2. **Velocity**: the mean angular velocity of the tracked joint (deg/s) from the frame the limb leaves the 25% band to the first frame within 90% of the rep's furthest point (`velocity.ts:70-119`). Peak velocity and the distal joint's speed (m/s on MediaPipe's scale) are secondary figures.
3. **Velocity loss (VL)**: `(best of first two reps − this rep) / best`. A stop cue shows after 2 reps in a row at or over the cutoff (default 25%) (`sets.ts:45-56, 124-134`).
4. **Dose**: each rep adds stimulus `0.5→1.0` (reaching 1.0 at VL 20%) and fatigue `0.4→1.6` (reaching 1.6 at VL 40%), times load/reference load (`sets.ts:85-94`), then ×0.5 (`DOSE_SCALE`).
5. **Model**: a Banister two-component model, `readiness = p0 + kA·A − kD·D` with τA = 42 d and τD = 7 d fixed, and p0, kA, kD learned by an EKF. Readiness is the best of the first two reps of the day's first working set, corrected to the reference load with a within-day load-velocity slope (`trainingModel.ts:100-123`).
6. **Planner**: a grid of 2-week schedules (sets × cutoff ∈ {10, 20, 30, 40}%). It keeps the fatigue effect's upper confidence bound under 15% of p0 and maximises the mean adaptation effect.

The overall design is sound VBT practice:
- Within-set VL against the fastest early rep follows established practice.
- Velocity against a fixed reference load is a recognised readiness marker. Sánchez-Medina & González-Badillo 2011 used velocity loss against the 1 m·s⁻¹ load.
- The documentation is honest that "adaptation" is a performance proxy, not hypertrophy.

The problems are in phase definitions, noise, the shape of the dose function, and the fatigue time constant.

## 2. Verified numbers

**Dose per set** (`prescriptionDose`, `t/doses.test.ts`):

| cutoff | reps (default) | stimulus | fatigue | F/S |
|---|---|---|---|---|
| 10% | 6 | 1.88 | 1.65 | 0.88 |
| 20% | 8 | 3.00 | 2.80 | 0.93 |
| 25% | 9 | 3.57 | 3.49 | 0.98 |
| 30% | 10 | 4.13 | 4.25 | 1.03 |
| 40% | 12 | 5.18 | 6.00 | 1.16 |

This matches the docstring's claims (0.88 at 10%, 1.16 at 40%). A VL40 set earns **1.73× the stimulus** of a VL20 set, while its fatigue per unit of stimulus is only 24% worse.

**Steady state of the learning prescription** (`t/plan.test.ts`): 8 weeks of 3×/wk, 3 sets stopped at 25% VL, with truth equal to the prior means.
- Fatigue effect: 26.6 deg/s, which is **13.3% of p0**. The threshold is 15%.
- Adaptation effect: 21.5 deg/s.
- Readiness: 195 deg/s, *below* the untrained baseline of 200.

What the planner then chooses:
- At threshold 0.10: rest 5 days, then 3×3 sets at 10% VL.
- At 0.15: 4 sets at 10% VL with a lighter first week.
- At 0.20: 6 sets at 10% VL.
- Only at 0.30 does it pick a 20% cutoff.

The impulse response turns net-positive only after **14.1 days** (ln(kD/kA)/(1/τD − 1/τA)).

**VL stop-cue noise** (`t/vl.test.ts`): simulated true VL falls 2.5% per rep, with Gaussian per-rep noise σ and 4000 sets per cell. The "early" column counts sets that stopped more than 5 points before the cutoff.

| σ (per-rep CV) | cutoff | true VL at stop | early stops (>5 pt) | VL bias at rep 3 |
|---|---|---|---|---|
| 0 | 20% | 22.5% | 0% | 0 |
| 3% | 20% | 23.5% | 0.1% | +0.7 pt |
| 8% (the app's own assumed noise) | 20% / 25% | 21.7% / 26.7% | **12.1% / 11.7%** | **+3.8 pt** |
| 20% (front-view scatter the repo reports) | 20% / 25% | 17.5% / 21.2% | **46.6% / 49.3%** | **+11.6 pt** |

**Squat phase direction** (`t/squat.test.ts`). With a 2000 ms descent, the reported value was the same whatever the ascent did:

| ascent | "concentricMs" | MCV reported |
|---|---|---|
| 700 ms | 1782 | 29.7 deg/s |
| 1400 ms (ascent twice as slow) | 1782 | 29.7 deg/s, unchanged |

What it reports is the descent.

## 3. Findings

**B1. Squat "concentric" phase is the descent.** VERIFIED. Severity High (Critical if squat leaves `experimental`). Horizon: Immediate.
- **Where**: `velocity.ts` `repVelocity` (l.81-90) together with `exercises.ts` squat `angleRange: [170, 90]` (l.86).
- **Now**: the concentric phase is defined as rest → peak of the angle range. For a squat, rest is standing (170°) and the "peak" is the bottom (90°), so `meanConcentricVelocity` is the **eccentric** (lowering) speed. The real concentric phase is reported as `eccentricMs`.
- **Why it matters**: lowering speed is volitional and is not the VBT fatigue signal. In the test, halving ascent speed (a big real fatigue signal) left MCV unchanged.
- **Consequence**: VL, the stop cue, the readiness measurement, the doses and the plan are all meaningless for squats, and for any eccentric-first lift (bench, push-up, RDL, pull-down done from the top).
- **Fix**: add a per-exercise `concentric: "towardPeak" | "fromPeak"` field and swap the phases in `repVelocity`. Add a test with an asymmetric squat.
- **Gain**: correct VBT for every exercise added later.

**B2. Stimulus model contradicts its own cited evidence.** VERIFIED numbers; the interpretation is ESTABLISHED. Severity High. Horizon: Immediate (reshape) / Research (fit).
- **Where**: `sets.ts` `setDoses` (l.58-94).
- **Now**: every rep adds at least 0.5 stimulus and at most 1.0, with no diminishing returns, so stimulus grows linearly with reps. Fatigue weight saturates at 1.6.
- **Why it matters**: the outcome the model fits is first-rep velocity, a strength/power proxy. For strength:
  - Pareja-Blanco et al. 2017 (squat, 8 wk): VL20 gave squat strength gains similar to VL40 and *greater* CMJ gains (9.5% vs 3.5%) with 40% fewer reps. VL40 gave more hypertrophy.
  - Pareja-Blanco et al. 2020 (VL0/10/20/40): no between-group difference in strength, jump or sprint gains despite very different volumes. VL20/VL40 maximised hypertrophy, and VL40 slowed muscle delay time and lowered early RFD.

  The code instead gives VL40 1.73× the per-set stimulus of VL20. Across 10–40% VL, its F/S ratio spans only 0.88–1.16.
- **Consequence**: the stimulus-to-fatigue trade-off the planner optimises is set by these weights, not by data. With the current τD (see B3), fatigue still dominates and pushes plans to 10%. With a corrected τD, the linear stimulus would push plans to long sets.
- **Fix**: make stimulus per set saturate in total reps or in VL. For a strength/readiness outcome, use a concave per-set stimulus that is near-flat beyond ~20% VL. Make fatigue convex in VL. Keep a separate "hypertrophy-oriented" mode only if the outcome variable changes. Name the outcome explicitly.
- **Gain**: plans that agree with the RCT evidence.

**B3. Fatigue time constant too slow for local neuromuscular fatigue measured as velocity at load.** VERIFIED by simulation; the physiology is ESTABLISHED; the specific fix is a HYPOTHESIS. Severity High. Horizon: Architectural.
- **Where**: `fitnessFatigue.ts` `DEFAULT_FITNESS_FATIGUE_CONFIG` τD = 7 (l.95). The time constants are fixed and not learnable (l.29-30).
- **Now**: 75% of a session's fatigue remains at 48 h and 65% at 72 h. At steady state, the learning prescription alone uses 13.3% of the 15% fatigue budget, and modelled readiness after 8 weeks is below baseline.
- **Why it matters**: Morán-Navarro et al. 2017 (bench press and squat) found recovery from non-failure protocols (3×5(10), 6×5(10)) was significantly faster between 24 and 48 h than from failure (3×10(10)), with failure slowing recovery by up to 24–48 h. Velocity at a fixed load is a fast-recovering local signal. τD = 7 d comes from whole-body endurance Banister fits (Banister et al. 1975; Banister 1991). Because τD can't be learned, the EKF can only absorb the mismatch by biasing kD and p0.
- **Consequence**: the planner is systematically over-cautious. It favours 10% cutoffs and inserts multi-day rests for a user who is in fact recovered.
- **Fix**, in order of cost:
  1. τD ≈ 2–3 d for "velocity at reference load" readiness.
  2. Two fatigue compartments: fast (τ ≈ 1–2 d, driven by VL/proximity to failure) and slow (τ ≈ 7–10 d, driven by volume).
  3. A Busso-style (2003) variable fatigue gain that rises with recent load. The MismatchedTrainee in `simulate.ts` already models this.

  Validate any of these with the simulator and, ideally, a 24/48/72 h retest of velocity at the reference load.
- **Gain**: plausible readiness forecasts and plans that are not stuck at 10% VL.

**B4. VL and stop cue too noisy for the camera's per-rep error; baseline biased upward.** VERIFIED (simulation). Severity High. Horizon: Immediate.
- **Where**: `sets.ts` `baselineVelocity`/`velocityLosses` (l.45-56) and `SetTracker.addRep` (l.124-134). `trainingModel.ts` `READINESS_NOISE = 0.08` (l.31).
- **Now**: the baseline is the maximum of two noisy reps (expected +0.56σ), so VL is inflated by about 3.8 points at σ = 8%. Each rep's VL comes from a single rep. The 8% noise figure is assumed: the repo has only *one* side-on rep in its fixtures (`velocity.test.ts` "toHaveLength(1)"), and the front-view fixture scatters about 20%, with the left arm reading 2–4× slower than the right.
- **Consequence**: at σ = 8%, about 12% of 20–25% sets stop more than 5 points early. At front-view noise, about half do. A 10% cutoff is inside the noise.
- **Fix**:
  - Baseline from the mean of the first two reps, or the intercept of a robust (Theil-Sen) line through the reps so far.
  - Compute VL from that fitted line (the reps-so-far slope) rather than the last rep.
  - Measure σ per user from the first sets and turn off cutoffs below about 3σ.
  - Require or verify a side-on view for VBT, using the pose's yaw.
  - Record σ in `SetRecord`.
- **Gain**: stop cues that track the real VL to within a few points.

**B5. The velocity metric is a mid-range angular velocity dependent on ROM, and failed reps vanish.** VERIFIED (trace). Severity Medium. Horizon: Immediate.
- **Where**: `velocity.ts` l.10-13 and 81-90; `repTracker.ts` l.60-67; `exercises.ts` curl `angleRange: [150, 90]`.
- **Now**: the metric is neither mean concentric velocity (MCV) nor mean propulsive velocity (MPV). It runs from 25% of the calibrated range to 90% of each rep's own furthest point. With the default curl range, "top" is 85% of 150→90, which is **99° elbow, about half a curl**. A rep that leaves rest but fails to reach 85% (a failed or grinding rep) is silently discarded (`lifting → rest`), so the most fatigued rep never enters VL.
- **Consequence**:
  - Uncalibrated users have half-reps counted as full reps.
  - Shortening ROM under fatigue partly hides VL, because both ROM and time shrink.
  - The set's terminal rep, the clearest sign of being near failure, is never recorded.
- **Fix**:
  - Emit a "failed rep" event that counts as VL = 100% / RIR 0 and ends the set.
  - Store ROM per rep against the calibrated full range and flag reps below about 90% of it.
  - Block VBT until calibration is done.
  - Document the metric as "mid-range mean angular velocity".
  - Optionally add MPV-style segmentation, cutting the deceleration phase at peak velocity (Sánchez-Medina et al. 2010, "Importance of the propulsive phase…", Int J Sports Med; cited from memory, not re-checked here).
- **Gain**: comparable reps and real proximity-to-failure data.

**B6. Angular versus linear velocity.** ESTABLISHED reasoning. Severity Medium. Horizon: Architectural.
- **Now**: velocity is in deg/s at the vertex joint.
- **For a curl**: hand speed = ω × forearm length, which is constant per person. So relative quantities (VL%, readiness trend, load-velocity slope) are valid within a person. Absolute literature thresholds (m·s⁻¹ minimum velocity thresholds, 1RM velocities, González-Badillo & Sánchez-Medina 2010's MPV–%1RM table, R² = 0.98) **cannot** be transferred.
- **For multi-joint lifts (squat)**: knee ω is not proportional to bar or centre-of-mass velocity, because the hip/knee strategy and trunk angle change it.
- **Fix**: for squat-type lifts, measure the vertical velocity of the shoulder or hip midpoint (a proxy for the bar), scaled to metres using the user's entered height. Keep everything relative unless validated.
- **Gain**: a physically meaningful velocity for multi-joint lifts.

**B7. Pose-estimation accuracy limits.** ESTABLISHED. Severity Medium. Horizon: Research.
- Rode et al. 2025 (IEEE ICORR, BlazePose vs marker-based capture, elbow flexion): MAE 10.5° and RMSE 14.7° even in the best orientation, with **non-constant** (angle-dependent) deviations on Bland-Altman analysis. Angle-dependent bias distorts ROM and angular velocity non-uniformly across the range.
- **Fix**: use the camera-orientation gating from B4. Prefer the distal point's 2D image-plane speed when side-on, because the sagittal motion is in the image plane. Test-retest reliability (CV, typical error, SWC) must be measured before velocity is used for readiness (Weakley et al. 2021 discuss the statistics).

**B8. No RIR/RPE or failure input; reps-to-cutoff is load-blind.** ESTABLISHED. Severity Medium-High. Horizon: Immediate.
- **Where**: `planner.ts` `defaultRepsAtCutoff = 4 + 20·c` (l.51). No RPE or RIR anywhere (grep-verified).
- **Why it matters**: Rodríguez-Rosell et al. 2020 found VL predicts the % of possible reps done well (R² 0.97 bench, 0.93 squat). The number of reps to failure at a given %1RM varies a lot between individuals (CV 15–22% bench, 26–34% squat), and the relationship is exercise-specific. Reps to a given VL fall as load rises. Zourdos et al. 2016 showed RIR-based RPE correlates inversely with velocity (r = −0.88 in experienced squatters). Helms et al. 2016 describe practical RIR-RPE use.
- **Fix**: one tap after each set ("reps left: 0/1/2/3/4+"). Use it to fit a per-user, per-exercise VL→RIR curve, and to replace `defaultRepsAtCutoff` with the user's own reps-to-cutoff by load. This also gives the doses a proximity-to-failure axis that doesn't depend on camera noise.
- **Gain**: the largest information gain per unit of user effort.

**B9. Load handling: volume-load, not relative intensity; no e1RM.** Severity Medium. Horizon: Architectural.
- **Where**: `sets.ts` l.86; `history.ts` `referenceLoad`; `trainingModel.ts` slope.
- **Now**: dose is linear in load/reference load. Sets with no load entered count as the reference (ratio 1) even when other sets have loads.
- **Why it matters**: what matters physiologically is %1RM and proximity to failure, not kg × reps. The within-day load-velocity slope already exists, so an estimated 1RM at a per-user angular minimum velocity threshold is one step away. That is an interpretable longitudinal outcome, and a better "adaptation" readout than kA·A.
- **Fix**: show e1RM with intervals as the primary progress metric. Express dose intensity as estimated %1RM.

**B10. Local vs systemic and cross-exercise fatigue ignored.** Severity Low now, Medium once more exercises are added. Horizon: Longer-term.
- **Now**: one model per exercise *and* per side. Bilateral simultaneous curls share systemic fatigue, and rows or pull-ups fatigue the elbow flexors, but nothing transfers.
- **Fix**: shared systemic fatigue plus per-muscle-group local fatigue, and record whether reps were bilateral or alternating.

**B11. Form scoring is a global similarity score, not specific faults.** Severity Medium. Horizon: Immediate / Architectural.
- **Where**: `angleScoring.ts`, `ZERO_MATCH_DEGREES = 15` (l.47).
- **Now**: the score is the DTW RMS distance to a golden rep across elbow, shoulder and trunk_lean. The 0% point is tuned only on good reps vs half reps. The repo's own comment says it has not been checked against swinging or elbow drift. `trunk_lean` is unsigned. Calibration rejects only torso swing above 20°, which is generous for a strict curl (a HYPOTHESIS: 8–10° would better separate strict from cheat curls).
- **Fix**: report per-variable faults with thresholds learned from labelled bad reps (from the table below): peak trunk excursion, shoulder flexion (elbow drift) in degrees, ROM % of calibrated range, concentric:eccentric tempo, and lockout at bottom. These are actionable cues, where "62% match" is not.

**B12. Python/web mismatch.** VERIFIED. Severity Low. Horizon: Immediate.
- The curl range is (150, 50) in `src/exercises.py:34` and [150, 90] in `exercises.ts:75`.
- Python counts a rep only on exactly 100% then exactly 0% (`rep_tracker.py:71-76`).
- Rep counts, and so volumes, differ between the two front ends for the same video.

**B13. Thresholds without data.** HYPOTHESIS. Severity Low.
- `maxAngularSpeed` of 650 deg/s may reject real light-load, intent-to-be-fast curls. The app should cue maximal concentric intent, which VBT assumes (Weakley et al. 2021).
- `setGapMs` of 25 s merges cluster or rest-pause sets.
- Inter-set rest (derivable from `startedAt`/`endedAt`) is never used, though it changes next-set VL.

## 4. Variable availability

| Variable | Camera: measurable | Estimable (assumptions or extra input) | Needs sensor / user input |
|---|---|---|---|
| Rep count, tempo (concentric/eccentric/hold), TUT | ✓ (side-on) | | |
| Joint ROM (elbow, knee, hip), depth | ✓ (±10–15° absolute; relative better) | | |
| Trunk swing / inclination | ✓ sagittal (side-on); poor front-on | | |
| Elbow drift (shoulder flexion) | ✓ side-on | | |
| Knee valgus, hip shift, stance width | ✓ front-on, from positions not angles | | |
| Heel lift, ankle dorsiflexion | partial (heel and foot-index landmarks are noisy) | | |
| Bilateral asymmetry | ✓ if both sides visible (front view; noisy depth) | | |
| Angular velocity (mean, peak), VL% | ✓ relative, within person | | |
| Linear bar / COM velocity (m/s) | | ✓ with a body-height scale; bar ≈ shoulder midpoint | barbell tracker / LPT for absolute |
| Load (kg) | | | user input (exists, optional) |
| %1RM, e1RM | | ✓ from the per-user load-velocity profile + load | load required |
| Joint moment / mechanical tension | | rough quasi-static moment = load × g × lever arm (needs load and segment lengths) | force plate / EMG for real tension |
| Proximity to failure (RIR) | failed-rep detection | ✓ from VL via a per-user curve | RIR/RPE tap to calibrate |
| Power | | ✓ load × linear velocity | load |
| Local fatigue / readiness | ✓ first-rep velocity at reference load | | |
| Soreness (DOMS), motivation, sleep, stress | | | questionnaire |
| HRV, resting HR | | | wearable |
| Other training of the same muscles | | | user input |
| Body mass, height, limb lengths | | limb ratios from pose | height for scale |

**Missing variables ranked by practical value** (value ÷ effort):
1. **Failed/partial-rep events and ROM per rep.** The camera data is already there (B5).
2. **Post-set RIR tap** (B8).
3. **Required load entry, then e1RM** (B9).
4. **A correct concentric phase per exercise** (B1).
5. **Camera orientation and per-user noise σ** (B4, B7).
6. **Inter-set rest**, already derivable.
7. **User height** for a metric velocity scale (B6).
8. **Short wellness check** (sleep/soreness 1–5), as covariates or noise inflation on R.
9. **Cross-training log** (B10).
10. **HRV.** Low value for *local* resistance fatigue; skip unless already worn.

## 5. Fits the current architecture vs needs redesign

**Fits as-is (Immediate):**
- B1: a per-exercise phase flag.
- B4: robust baseline, VL from the fitted line, σ estimate, side-on gating.
- B5: failed-rep event, ROM flag, block VBT until calibrated.
- B8: RIR tap and a learned reps-to-cutoff.
- B12: align Python and web.
- Reshape the `setDoses` curves (B2). This is one function, as its docstring intends.
- τD as a config value per readiness type (B3, simple form).

**Architectural:**
- Two-compartment or variable-gain fatigue, with time constants learnable within bounds (B3). Validate against `MismatchedTrainee`.
- A linear-velocity path for multi-joint lifts (B6).
- e1RM and %1RM as the intensity and outcome axes (B9).
- Muscle-group and systemic fatigue across exercises (B10).

**Research:**
- Reliability study of camera velocity (typical error, smallest worthwhile change) against an LPT/IMU.
- A labelled bad-rep dataset for fault thresholds.
- Fit dose-curve shapes to longitudinal user data before trusting the planner's trade-offs.

The planner (MPC) is defensible as a framework, but its choices are currently driven by unvalidated dose weights and τD. Fix B2 and B3 before tuning the planner.

## 6. References (verified via PubMed/publisher pages, Dec 2026)
- Banister EW, Calvert TW, Savage MV, Bach T. A systems model of training for athletic performance. *Aust J Sports Med* 1975;7(3):57-61.
- Banister EW. Modeling elite athletic performance. In: MacDougall, Wenger, Green (eds), *Physiological Testing of Elite Athletes*, Human Kinetics, 1991, pp. 403-424. (Book chapter; bibliographic details from standard citations, not re-fetched.)
- Busso T. Variable dose-response relationship between exercise training and performance. *Med Sci Sports Exerc* 2003;35(7):1188-1195. doi:10.1249/01.MSS.0000074465.13621.37
- González-Badillo JJ, Sánchez-Medina L. Movement velocity as a measure of loading intensity in resistance training. *Int J Sports Med* 2010;31(5):347-352. doi:10.1055/s-0030-1248333
- Sánchez-Medina L, González-Badillo JJ. Velocity loss as an indicator of neuromuscular fatigue during resistance training. *Med Sci Sports Exerc* 2011;43(9):1725-1734. doi:10.1249/MSS.0b013e318213f880. Findings: VL correlated with lactate (r = 0.93–0.97); VL, velocity-loss at the 1 m·s⁻¹ load and CMJ loss correlated with each other (r = 0.91–0.97).
- Pareja-Blanco F et al. Effects of velocity loss during resistance training on athletic performance, strength gains and muscle adaptations. *Scand J Med Sci Sports* 2017;27(7):724-735. doi:10.1111/sms.12678
- Pareja-Blanco F et al. Velocity loss as a critical variable determining the adaptations to strength training. *Med Sci Sports Exerc* 2020;52(8):1752-1762. doi:10.1249/MSS.0000000000002295
- Morán-Navarro R et al. Time course of recovery following resistance training leading or not to failure. *Eur J Appl Physiol* 2017;117(12):2387-2399. doi:10.1007/s00421-017-3725-7
- Rodríguez-Rosell D et al. Relationship between velocity loss and repetitions in reserve in the bench press and back squat exercises. *J Strength Cond Res* 2020;34(9):2537-2547.
- Weakley J et al. Velocity-based training: from theory to application. *Strength Cond J* 2021;43(2):31-49. doi:10.1519/SSC.0000000000000560
- Zourdos MC et al. Novel resistance training-specific RPE scale measuring repetitions in reserve. *J Strength Cond Res* 2016;30(1):267-275. doi:10.1519/JSC.0000000000001049
- Helms ER, Cronin J, Storey A, Zourdos MC. Application of the repetitions in reserve-based RPE scale for resistance training. *Strength Cond J* 2016;38(4):42-49. doi:10.1519/SSC.0000000000000218
- Rode D, Ceccarelli A, Esser A, Wolf P, Riener R. Accuracy of IMUs and monocular human pose estimation at measuring elbow flexion. *IEEE Int Conf Rehabil Robot* 2025:773-778. PMID 40644081.
- Not re-verified, cited from memory: Sánchez-Medina, Pérez, González-Badillo 2010, "Importance of the propulsive phase in strength assessment", *Int J Sports Med* 31(2):123-129.
