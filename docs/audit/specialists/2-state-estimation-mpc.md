# Estimation, prediction and planning audit (web/src/model)

Scope: `fitnessFatigue.ts`, `ekf.ts`, `linalg.ts`, `trainingModel.ts`, `simulate.ts`, `planner.ts`, and how `main.ts`/`history.ts` feed them (branch feat/velocity-training-planner, commit 84f4c12). Every experiment ran against byte-identical copies of the model files in `/tmp/hand-audit-estimation/src` (imports rewritten to `.ts`, `storage.ts` stubbed), using `node --experimental-transform-types`. The scripts are `exp1_jac_obs.ts` … `exp6_bridge.ts`; outputs are in `exp*.out` or reproduced below. The repo's own model tests pass (76/76, `npx vitest run src/model`).

## 1. The pipeline as it actually runs

**Observation.** Each training day yields one reading (`trainingModel.ts:modelDays`, l.100–123): readiness is the faster of the first two reps of the first working set, in deg/s, corrected to the reference load with a load-velocity slope fitted over 8 weeks. Its noise variance is R = (0.08·speed)², multiplied by 4 when the load is off-reference and no slope is known yet. Dose is `setDoses` (sets.ts l.85) summed over the day × DOSE_SCALE 0.5.

**Estimation.** `buildSideModel` (l.156–188) rebuilds the filter from scratch on every logged set (`main.ts:updatePlans`, l.331). It places the p0 prior at the first reading, optionally replays 42 days of described past training, then for each calendar day calls `observe` and then `stepDay`.

**Model.** The state is z = [A, D, p0, kA, kD]. Transition: A ← e^{−1/42}A + stimulus and D ← e^{−1/7}D + fatigue. Process noise on A and D is proportional to the dose, with a correlated A/D term plus a floor; p0, kA and kD follow random walks. Observation: y = p0 + kA·A − kD·D. This is linear in time, with one bilinear term in the observation. A Huber-style innovation gate sits at NIS 9 (Joseph-form update).

**Prediction and planning.** `planner.ts:plan` (l.375) clones the filter and runs it forward on prediction alone through 505 template schedules over 14 days. It rejects any schedule whose fatigue effect kD·D, as a one-sided 95% upper bound (z = 1.645), exceeds threshold·p̂0 on any day, unless leftover fatigue from resting is already higher. It also caps weekly fatigue dose growth at 1.2×. Of the remaining schedules it maximises the horizon mean of kA·A. It reports a Monte Carlo joint breach risk, acts on the first session only, and re-plans after every logged set.

**Feedback.** The only feedback is the next session's first-set speed. No observation exists on rest days or on days the plan says to rest.

## 2. Does it predict physiology or extrapolate measurements? (plain answer)

**It is a structured smoother of one noisy performance proxy, not an estimator of physiological state.**

- A and D are deterministic exponential filters of the app's own dose formula. They are not measured, and the separate "stimulus" and "fatigue" doses differ by only 0.88–1.16× (sets.ts comment, l.76). Nothing the model calls adaptation or fatigue is observed independently.
- **Steady routine:** on a fixed Mon/Wed/Fri plan, the 7-day-ahead forecast of true readiness beats a dose-free random-walk (local-level) Kalman filter by only about 6% (RMSE 6.11 vs 6.49 deg/s; exp3). Under a steady routine it is close to "extrapolate the smoothed recent level".
- **Varying sessions:** when session size and spacing vary, the dose structure does add real predictive value: 6.97 vs 9.22 deg/s for users built from the filter's own model, and 10.5 vs 17.9 deg/s for the deliberately mismatched users (−25 to −41%).
- **Where it fails:** its view of within-week recovery is wrong whenever fatigue has a fast component. The mismatched user's readiness on the day after a session is over-predicted by +11.7 deg/s (exp2, h = 1). Those days are never observed, because readings happen only at the start of training days.

**Conclusion:** the numbers it shows (fatigue effect, adaptation effect) are model-implied decompositions of a single speed signal. With the information available they are poorly identified (F2). They should not be presented as physiological state.

## 3. Findings

### F1. A non-positive kA estimate makes the planner rest indefinitely
- **Where:** `planner.ts:rollout` l.226 (objective = mean of `adaptation.mean` = kA·A), `choose` l.344–351, `plan` l.381; `fitnessFatigue.ts:adaptationEffect` l.269.
- **Now:** the objective is kA_mean × mean(A_t). When kA_mean ≤ 0, every training schedule scores ≤ the rest schedule, so "rest" wins. Readiness is only observed on training days, so the next plan has no new data and also rests. The model never recovers unless the user trains off-plan.
- **Evidence (VERIFIED):**
  - exp4: a model trained on data with true kA = 0 ends at kA = −0.004 ± 0.141 → chosen plan "rest", `next = null`. A model at kA = 0.034 → it trains, but with a lighter first week.
  - exp5 closed loop, 6 users per arm, 12 weeks, 20% limit: 1/6 typical users and 2/6 low responders (kA = 0.04) had kA_mean ≤ 0 on some planning day. 1/6 in each arm then went ≥21 consecutive days without training, finishing at 10–11% of the oracle's adaptation.
  - The file header itself (fitnessFatigue.ts l.44) notes kA can go negative.
- **Also:** with kA > 0, kA's magnitude cannot change which feasible schedule wins, because it is a positive scalar on the objective. Learning kA has no effect on the plan except through its sign. In exp5, the mismatched typical and low-responder arms produced identical summary statistics, which is consistent with this.
- **Fix:**
  - Optimise mean(A_t) (or mean stimulus discounted by e^{−t/τA}) directly. kA then only matters for display.
  - Alternatively, use E[max(kA, 0)] or a lower-truncated posterior.
  - Never let "no training" be the unique optimum purely because of the gain's sign. Add a minimum-exploration session when the plan is to rest and fatigue is under the limit.
- **Gain:** removes a lock-out failure seen in about 1 of 6 simulated users, and makes plans independent of the worst-identified sign.
- **Severity:** High. **Horizon:** Immediate.

### F2. The quantities the constraint uses (kD, D, p0) are weakly observable; the constraint is on a near-unidentifiable decomposition
- **Where:** `fitnessFatigue.ts:observe` l.226–242 (single scalar h), `planner.ts:judge` l.238–249, `fatigueLimit` l.340.
- **Now:** the only measurement is y = p0 + kA·A − kD·D, taken once per training day. The limit is kD·D ≤ threshold·p̂0.
- **Evidence (VERIFIED, exp1, Fisher information with A and D known, app R = 16²):**
  - Fixed Mon/Wed/Fri, 12 weeks: Cramér-Rao sd for kD = 0.63 (true 0.8, i.e. ±79%); kA 0.089 (±59%); p0 12.0 deg/s. corr(p0, kD) = 0.84, corr(kA, kD) = 0.78, condition number 2.9e5.
  - 26 weeks: kD sd is still 0.52.
  - Adding the past-training state (A0, D0) gives eigenvalues 6e-10 and 9e-5, i.e. effectively unobservable. That is the "preload".
  - The cause: on a regular schedule, D at each reading is almost periodic and constant, so it is collinear with the intercept p0.
  - Varying weekly dose 0.5–1.5× improves kD to 0.41 and decorrelates kA from p0 (0.03).
  - The filter's own posterior agrees: median kD sd/mean 0.50 after 12 weeks (exp2), and the planner tests say the same (planner.test.ts l.221 comment).
  - Literature: Banister fits are known to be ill-conditioned, with highly correlated parameters and wide CIs (Hellard et al. 2006, doi:10.1080/02640410500244697). Parameters also depend on starting values and estimation method (Vermeire et al. 2022, IJSPP 17(5):810).
- **Consequence:**
  - The slider's "fatigue as % of baseline" refers to the least identifiable part of the model.
  - The 95% bound is wide (median sd/mean of the 7-day fatigue forecast ≈ 0.31–0.52; exp3), so plans are very conservative (F3).
  - The headline numbers shown to the user ("fatigue effect", "adaptation effect") are not separately measurable.
- **Fix (keep the architecture):**
  - Constrain an observable quantity, e.g. predicted readiness drop relative to the rested prediction: (ŷ_rest,t − ŷ_plan,t) ≤ threshold·ŷ_rest,t. Or a chance constraint on readiness itself, which can be checked against measurements.
  - Add excitation on purpose: vary the planned dose and spacing within safe bounds (dual control; Mesbah 2018, doi:10.1016/j.arcontrol.2017.11.001; persistently exciting MPC, Marafioti et al. 2014, doi:10.1002/acs.2414).
  - Add a second observation that sees fatigue more directly: within-session velocity loss for a fixed prescription, last-set speed, or a readiness probe on the morning after.
- **Gain:** the bound tightens by a large factor where excitation is added (Cramér-Rao kD sd 0.63 → 0.41 with varied dose alone). Volume and adaptation could then be recovered (F3).
- **Severity:** High. **Horizon:** Architectural.

### F3. The plans are very conservative: about half the achievable adaptation is lost to uncertainty
- **Where:** `planner.ts:judge` l.239 (per-day z = 1.645 bound on kD·D, with the linearised sd including kD uncertainty), `DEFAULT_PLANNER_CONFIG.z`.
- **Evidence (VERIFIED, exp5, 6 users per arm, 12 weeks, 20% limit, users built from the filter's own model, noise 8% = R):**
  - **Adaptation:** final adaptation was a median 52% (min 11%) of an MPC that knows the true parameters. Low responders: 43% (min 10%).
  - **Fatigue headroom:** true peak fatigue from week 7 on reached only about 0.5 of the limit (median 0.51 / 0.49).
  - **Days under the limit:** median 100%, minimum 94%.
  - **Mismatched users:** peak about 0.59 of the limit; days under the limit median 92%, minimum 89%.
  - **Caveat:** the oracle skips the 6-session learning phase, so part of the gap is the fixed learning schedule. The peak-fatigue ratio isolates the conservatism.
  - **Bound coverage:** the 7-day fatigue upper bound covered the truth on 98.4–99.9% of forecasts (exp3), against a nominal 95%.
- **Problem:** the conservatism comes from kD's posterior width (F2), not from noise the user actually has. The product-of-Gaussians linearisation also drops the var(kD)·var(D) term (minor).
- **Fix:**
  - Constrain the joint, sampled risk directly (chance-constrained / scenario MPC; Farina, Giulioni & Scattolini 2016, J. Process Control 44; Mesbah 2016, doi:10.1109/MCS.2016.2602087). `breachRisk` (l.277) already does the Monte Carlo, so use it as the constraint (e.g. risk ≤ 10%) instead of the per-day 1.645σ bound plus a reported risk.
  - Combine this with F2's observable constraint and excitation.
- **Gain:** HYPOTHESIS. More volume at the same realised breach rate; the ×2 adaptation gap is the upper bound.
- **Severity:** Medium. **Horizon:** Immediate (constraint swap) / Architectural.

### F4. Calibration depends on an inflated, fixed R; with the true noise the filter is overconfident when the model is wrong
- **Where:** `trainingModel.ts` l.31 `READINESS_NOISE = 0.08`, l.115; `simulate.ts` noiseSd 6.
- **Evidence (VERIFIED, exp2/exp3, 150 users each):**
  - **Matched model, R matching the noise:** NIS mean 0.92 (the threshold of 3.84 was exceeded 4.0% of the time vs 5% ideal). NEES weeks 4–12 = 2.1 (ideal 5; parameters only 2.07 vs 3). Consistent and slightly conservative.
    - Correction to my earlier interim message: an NEES of about 23 printed by exp2 was my script's bug (truth sampled one day early). exp3 is the correct measurement.
  - **Matched model, true noise 6 deg/s with app R ≈ 16²:** NIS 0.14, so R is about 7× too large. 95% coverage is 100%.
  - **Mismatched users with the true R (36):** NIS 1.41 with 9.1% over the threshold. Latent-readiness 95% interval coverage is only 24–80% by horizon, with a bias of +11.4 deg/s at h = 1.
  - **Mismatched users with app R:** coverage 60–98%. The inflated R is what hides the model error, as the test comment in planner.test.ts l.278–281 itself admits.
  - **Measurement-dependent R:** R computed from the measured speed biases the inverse-variance level low by about 1.3% (197.4 vs 200; exp6).
  - **Literature:** published between-day typical error of mean velocity for good sensors is about 3–10% CV (Banyard et al. 2018, IJSPP, PMID 29140148; device review in Weakley et al. 2021, doi:10.1007/s40279-020-01382-w). Camera-measured angular velocity is unvalidated, so 8% is a guess either way.
- **Fix:**
  - Estimate R per user from data. The repo already has within-set rep-to-rep spread; first-rep vs second-rep differences give a direct estimate. Or use innovation-based adaptive estimation (Mehra 1972, doi:10.1109/TAC.1972.1100100) or variational-Bayes noise adaptation.
  - Base R on the predicted rather than the measured speed.
  - Represent model error explicitly with a day-to-day readiness offset state (AR(1), like `MismatchedTrainee.offset`) instead of R.
  - Monitor NIS online and show "model not fitting" when its running mean leaves [0.5, 2].
- **Gain:** honest intervals for real users. Today's coverage is right only by luck of the R choice.
- **Severity:** Medium. **Horizon:** Immediate (NIS monitor, predicted-speed R) / Architectural (offset state, adaptive R).

### F5. Circularity: the simulator shares the filter's dose model, planned dose equals received dose, and tests seed the true baseline
- **Where:** `simulate.ts` (BanisterTrainee l.194, MismatchedTrainee l.270: both consume the same `TrainingDose`), planner.test.ts `closedLoop` (`prescriptionDose(p)` fed to both filter and user; prior `p0.mean = user.baseline`).
- **Now:**
  - Even the "mismatched" user receives exactly the stimulus/fatigue doses the filter is told about. The dose function `setDoses` (an assumption, per sets.ts l.78–83) is therefore never tested.
  - Neither is execution error (the user stops at a different rep), nor `defaultRepsAtCutoff` being wrong.
  - The closed-loop tests start the filter at the user's true baseline, whereas the app starts it from the first reading. exp2 shows little difference in forecast RMSE (6.58 vs 6.62), but the tests should mirror the app.
  - Time constants: the matched user uses exactly τ = 42/7; the mismatched user varies τA over 28–60.
- **Consequence:** the reported safety (≥90–95% of days under the limit) is conditional on the dose model being right. The dose model is the least evidence-based part of the system.
- **Fix:**
  - Give simulated users their own hidden dose map (a different stimulus/fatigue curvature, a reps-to-cutoff that differs per user, ±20% execution noise, a load-ratio exponent).
  - Use the app-style prior in closed-loop tests.
  - Add a "realised vs planned dose" error to the planner tests.
- **Gain:** tests that can actually fail when the dose assumptions are wrong.
- **Severity:** Medium. **Horizon:** Immediate.

### F6. The first reading is counted twice, and the p0 prior ignores the replayed past training
- **Where:** `trainingModel.ts:buildSideModel` l.161–170.
- **Now:** p0 prior mean = days[0].readiness (sd 25%), then the same reading is observed again. With the replayed past training (A ≈ 18 deg/s adaptation, ≈ 23 deg/s fatigue), the prior predicts the first reading at 195.1 rather than the 200 it was centred on, a −4.9 deg/s offset (exp6). p0 should be centred on y₀ − kA·A + kD·D.
- **Consequence:** early p0 is over-certain and slightly mis-centred. The limit threshold·p̂0 inherits this. Effect is small after a few weeks (VERIFIED, exp6: 4-week fits converge near the truth).
- **Fix:** use a population prior for p0 in deg/s per exercise (the scale is set by `scale` anyway), or centre it at y₀ − ĥ(A, D) and skip the first observe.
- **Severity:** Low. **Horizon:** Immediate.

### F7. No fast-fatigue component, and readings never happen when fast fatigue is present
- **Where:** `fitnessFatigue.ts:stepDay` l.200–220 (two traces, τD = 7 fixed), observation timing (l.48–49).
- **Evidence (VERIFIED, exp2):**
  - Against a user with a 1–2-day fatigue component, forecasts for the day after a session are biased +11.7 deg/s, with 60% coverage under app R and 24% under true R.
  - Two-day-ahead forecasts (the next training day) look fine. The filter is calibrated only on the days it sees.
  - Busso's variable dose-response model (2003, doi:10.1249/01.MSS.0000074465.13621.37) and his three-time-constant form, which Kolossa et al. 2017 show is a linear time-varying state-space model (doi:10.1515/ijcss-2017-0010), address exactly this.
- **Consequence:** the planner may schedule consecutive days (allowed whenever the user ticks adjacent weekdays). A richer optimiser would exploit this: exp4's per-day local search improved the objective by splitting volume into 1-set sessions on consecutive days. The weekly templates are what prevent it.
- **Fix:**
  - Add a fast-fatigue state, or a Busso fatigue gain kD·(1 + β·recent load). Both stay linear-in-state for a Kalman filter given β on a grid.
  - Until then, forbid back-to-back sessions in candidate generation.
- **Severity:** Medium. **Horizon:** Architectural.

### F8. Time constants are fixed and there is no model selection
- **Where:** `DEFAULT_FITNESS_FATIGUE_CONFIG` l.93–111.
- **Now:** τA = 42 and τD = 7 for everyone. The comment justifies this by poor identifiability, which is correct for joint estimation (Stephens Hemingway et al. 2021, SportRxiv doi:10.31236/osf.io/dx7gm, document local optima).
- **Cheap alternative (HYPOTHESIS, not run):** given τ, A and D are known regressors, so the problem is linear in [p0, kA, kD]. Run a small bank of exact linear Kalman filters on a τ grid (e.g. τA ∈ {28, 42, 60} × τD ∈ {4, 7, 10}) and weight them by marginal likelihood (multiple-model / Bayesian model averaging). That costs nine 3-state filters per day, which is trivial. It also removes EKF linearisation altogether, since the only nonlinearity is kA·A with A known up to dose noise.
- **Severity:** Low–Medium. **Horizon:** Research.

### F9. The EKF itself is correct; UKF or particle filters are not the bottleneck
- **Where:** `ekf.ts` (whole file), `fitnessFatigue.ts` l.213–235.
- **Evidence (VERIFIED, exp1):** finite-difference vs analytic Jacobians agree to 9.7e-9 (F) and 2.7e-8 (H). Joseph form, symmetrisation and Cholesky skip paths work. Matched-model NIS and NEES are consistent (F4).
- **Implication:** a UKF (Julier & Uhlmann 2004, doi:10.1109/JPROC.2003.823141) or particle filter (Arulampalam et al. 2002, doi:10.1109/78.978374) would buy little here. The errors come from information content (F2) and model structure (F7), not linearisation. A particle filter becomes worth it only if hard positivity on kA and kD is needed (F1 can be solved more cheaply).
- **Minor issue:** the Huber gate inflates S by sqrt(NIS/9) but reports `nis` from the uninflated S, so downstream NIS statistics include gated outliers. That is fine for diagnostics; just document it.
- **Severity:** Low (informational). **Horizon:** none.

### F10. The planner search is adequate, but the work is recomputed on every logged set
- **Where:** `planner.ts:candidateSchedules` l.143, `plan`, `frontier` l.408; `main.ts:updatePlans` l.331–350.
- **Evidence (VERIFIED, exp4):**
  - 505 candidates (38 feasible in the test case), `plan` about 83 ms, `frontier` about 65 ms, and `breachRisk` with 400 samples (0.050 vs 0.053 at 20,000).
  - Per-day local search over sets 0–6 × 4 cutoffs found only +1.9% objective, via a schedule the model rates highly only because of F7.
  - `updatePlans` also replays the whole log twice (two sides) per set: O(days·candidates) work on the UI thread.
- **Fix:**
  - Cache the replayed filter by log hash and rebuild incrementally.
  - Move planning off the click path (idle callback or worker).
  - The mean dynamics are linear in dose, so a small MILP/LP would solve exactly if the template space is ever widened. Not needed today.
- **Severity:** Low. **Horizon:** Immediate (caching) / Longer-term.

### F11. The learning phase gives clean but uninformative data
- **Where:** `planner.ts:learningSchedule` l.368, `LEARNING_PRESCRIPTION`; `trainingModel.ts` `LEARNING_SESSIONS = 6`.
- **Now:** 6 identical sessions on spread weekdays. This is the worst design for separating p0, kA and kD (F2: identical dose → collinear D). Cramér-Rao after 2 weeks: kA sd 2.2 and kD sd 4.1, i.e. no information. Varying the dose doesn't help in 2 weeks either.
- **Fix:** use a deliberate design. Alternate the learning sessions between 2 and 4 sets, and include one 48 h and one 72 h gap, chosen by D-optimal design on the Fisher information computed in exp1. Learning would then end when a posterior criterion is met (e.g. kD sd/mean < 0.5), not after 6 sessions.
- **Severity:** Medium. **Horizon:** Immediate (design) / Research (stopping rule).

## 4. Comparison with established approaches

**Established (with citations):**
- **Banister impulse-response:** fits retrospectively, but its parameters are ill-conditioned and unstable (Hellard 2006). It predicts prospectively poorly. Reviews conclude it is not reliable for planning without better inputs or multivariate data (Imbach et al. 2022, Sports Med Open, PMC8894528).
- **Time-varying gains:** recursive least squares in Busso et al. 1997 (doi:10.1152/jappl.1997.82.5.1685); the variable dose-response model in Busso 2003. The repo's random-walk kA/kD is the Kalman analogue of RLS with forgetting.
- **Kalman on fitness-fatigue:** Kolossa et al. 2017 add Kalman feedback on the performance state. That is the closest prior art to this repo.
- **Bayesian:** Peng, Brodie, Swartz & Clarke (SFU, "Bayesian inference of the impulse-response model of athlete training and performance", https://www.sfu.ca/~tswartz/papers/impulse.pdf) show informative priors fix the precision problems. The natural extension is hierarchical: population priors per exercise, learned across users.
- **PerPot** (Perl 2001, doi:10.1080/17461390100071202): an antagonistic two-buffer model with overflow, which models overtraining collapse. Banister cannot do that because it is linear.
- **Robust/stochastic MPC:** chance constraints and scenario methods (Farina 2016; Mesbah 2016); dual control and active learning (Mesbah 2018).

**Hypotheses for this repo:**
- A hierarchical prior (once more than one user's data exists) is the single largest information gain available for kD. It attacks F2 directly.
- An observable readiness constraint plus a sampled joint chance constraint would beat the current per-day bound on both safety calibration and volume.

## 5. What fits the current architecture vs what needs redesign

**Fits now (small, local changes):**
- F1 objective fix.
- F3 risk-as-constraint (`breachRisk` exists).
- F4 NIS monitor and predicted-speed R.
- F5 simulator gets its own dose map and app-style priors.
- F6 prior centring.
- F7 interim ban on consecutive days.
- F10 caching.
- F11 varied learning sessions.

**Needs redesign (still the same EKF / receding-horizon skeleton):**
- Constraining observable readiness instead of kD·D.
- An excitation/dual-control term in the objective.
- A fast-fatigue or Busso state.
- A τ model bank (exact linear filters).
- A day-to-day offset state with adaptive R.
- Hierarchical population priors.
- A second fatigue-sensitive observation.

None of these needs a rewrite. The EKF, the snapshot/replay design and the template MPC are sound foundations. The weakness is what the single measurement can tell the model, and how the planner acts on that ignorance.

## 6. Experiment index
- `exp1_jac_obs.ts`: finite-difference Jacobians; Fisher information / Cramér-Rao / observability eigenvalues.
- `exp2_consistency.ts`: NIS and forecast skill/coverage by horizon, matched vs mismatched, R variants. Its NEES numbers are invalid (timing bug); use exp3.
- `exp3.ts`: correct NEES, per-component z², dose-free local-level baseline, fatigue-bound coverage.
- `exp4_planner.ts`: timing, optimality gap, kA-sign behaviour, `breachRisk` sampling error.
- `exp5_closed.ts`: closed loop vs oracle-parameter MPC (6 users per arm, 12 weeks), lock-out frequency.
- `exp6_bridge.ts`: preload/prior offset, flat-reading fit, R-from-measurement bias.
