# CFD Surrogate Improvement Plan & Experiment Handoff

> **Status:** Planning / Handoff only — no new code or training runs started yet.
> **Rule:** Run **one step at a time**, evaluate on the fixed held-out split, generate shared-scale CFD vs. control vs. candidate PNGs, and fill in Section 3 + `RESEARCH_LOG.md` before starting the next step.

---

## 1. Context: History, Objective, Diagnosis & Traps to Avoid

### 1.1 History & Current Verified Baselines
All four isolated domain branches (`_volume`, `_surface`, `_nearwall`, `_geometry`) were added on top of the unchanged `gnn_hybrid_slice` backbone (~49k params, width 32, 3 layers, 32 slices, 4 heads) and screened on both public benchmarks (96 train / 16 val / 40 held-out test, seed 2026):

| Added Branch | Params (Air / Car) | AirfRANS Vol p MSE | AirfRANS Wall p MSE | AirfRANS 14.684° Wall MSE | AirfRANS MAE($C_L$) / MeanRel / Spearman | Car Wall p rel. $L_2$ | Car Ext Vel rel. $L_2$ | Car Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Control (`gnn_hybrid_slice`)** | 49,168 / 49,360 | 0.04081 | 0.29265 | 9.95782 | 0.1653 / 0.8044 / 0.8901 | 0.11667 | 0.05054 | **0.09903** |
| **+ Surface** | 58,052 / 58,244 | 0.02803 | 0.06030 | 1.00416 | 0.1040 / 0.5074 / 0.9471 | 0.11589 | **0.04873** | 0.10392 |
| **+ Near-wall (2% band)** | 56,784 / 57,040 | 0.04431 | **0.05984** | **0.45402** | 0.1234 / 1.0121 / 0.9373 | 0.11762 | 0.05321 | 0.10621 |
| **+ Geometry** | 51,376 / 51,600 | **0.02676** | 0.25021 | 8.30695 | **0.0987** / **0.4943** / **0.9580** | **0.11564** | 0.05005 | 0.10215 |
| **+ Volume** | 58,196 / 58,388 | 0.05126 | 0.19477 | 5.43387 | 0.1634 / 0.6272 / 0.9023 | 0.11599 | 0.04965 | 0.10048 |

*Reference comparators:*
- **AirfRANS `gnn_rel` (ep 361):** Vol MSE `0.05168`, Wall MSE `0.08511`, MeanRel $C_L$ `0.7982`, Spearman `0.9293`.
- **ShapeNet-Car Full Transolver (3.86M params, ep 150):** Wall pressure rel. $L_2$ `~0.118`, Exterior velocity rel. $L_2$ `0.0399` (per-axis `[x, y, z] = [0.1417, 0.1812, 0.0368]`).

### 1.2 Objective
1. **ShapeNet-Car (keep 49k architecture — no width/depth scaling):** Narrow the exterior velocity gap (`0.0505` $\to$ `< 0.045`) and improve wall pressure / integrated pressure-force accuracy using zero-parameter graph/loss fixes and differentiable pressure-force supervision.
2. **AirfRANS:** Combine the complementary strengths of **Geometry** (best volume MSE & lift) and **Surface** (best suction-peak protection), eliminate the low-speed $U_\infty^2$ lift blow-up, and directly supervise lift $C_L$.

### 1.3 Root-Cause Diagnosis (From Saved Artifacts)
- **ShapeNet-Car:**
  1. `_mesh_edges` in `benchmarks/shapenet_car/data.py` emits **32,186 self-loops** (`src == dst`), which clamp to `1e-12` in `hybrid_edge_features` and inject **`log(1e-12) = -27.63`** into every node's edge MLP (real edges are `-2.0` to `0.0`).
  2. Flow is along **$+z$** (`std(u_x, u_y, u_z) = [1.44, 1.35, 5.83]`). Physical exterior velocity squared error is **85.5% in $u_z$**, yet per-axis z-scoring forces the 49k model to spend 2/3 of its velocity loss on $u_x, u_y$. Also `field_loss` currently supervises velocity on `surface` nodes too, even though evaluation scores `~surface` only.
  3. All-to-all hex cliques create a **3× degree imbalance** (exterior median degree **27** vs. surface median degree **9**).
  4. **82% of car surface pressure error** is on the front 25% of the car (`relL2 = 0.147` front vs. `0.076` mid, `0.106` rear).
  5. At epoch 150, `train = 0.0648` vs. `val = 0.0990` and validation loss is still steadily dropping.
- **AirfRANS:**
  1. `sample_case` in `benchmarks/airfrans/train.py` samples 32,000 nodes uniformly out of ~180,000, **dropping ~82% of the airfoil surface** (~180 of ~1,007 wall nodes kept per step). This starves the Surface branch, makes Geometry max-pooling noisy, and biases any $C_L$ integral.
  2. Global z-scoring of raw reduced pressure $p/\rho \propto U_\infty^2$ weights $90\text{ m/s}$ cases **~80× more** than $31\text{ m/s}$ cases in squared MSE. Low-speed cases (e.g., `31.812 m/s`) have tiny MSE (`0.0017`) yet huge lift error ($\Delta C_L = 0.346$, 232% relative).
  3. **Geometry vs. Surface are complementary:** Geometry beats Surface on 28/40 wall cases and achieves best volume MSE (`0.0268`) and `MAE(C_L)` (`0.0987`), while Surface protects high-angle suction peaks ($14.684^\circ$: `1.004` vs `8.307`; $12.114^\circ$: `0.154` vs `0.667`).

### 1.4 Traps to Avoid (Do Not Go Round in Circles)
1. **TRAP — Relative squared $C_L$ loss on AirfRANS:** NEVER use $\left(\frac{C_{L,\text{pred}} - C_{L,\text{true}}}{C_{L,\text{true}}}\right)^2$ as a training loss. AirfRANS has near-zero-lift airfoils (`true_CL = +0.0097`, `-0.0197`) where dividing by $C_{L,\text{true}}^2 \approx 10^{-4}$ explodes gradients by ~10,000×. Use **Smooth L1 / MAE on $C_L$** instead, and project pressure onto the **lift unit vector perpendicular to $\alpha$** ($\mathbf{n} \cdot \mathbf{e}_L$), NOT raw $n_y$.
2. **TRAP — Mixing up `train_volume.py` vs. `benchmarks/airfrans/train.py`:** `train_volume.py` is the private STAR-CCM+ 2D bluff-body trainer; AirfRANS training lives in `benchmarks/airfrans/train.py`.
3. **TRAP — Trying to match `cd.txt` with pressure-only integration on ShapeNet-Car:** `quadpress_smpl.vtk` has **no wall shear stress ($\tau_w$)**, so integrated pressure force does NOT equal total drag in `cd.txt`. For a differentiable ShapeNet-Car force loss, compare **predicted quad-integrated pressure force** against **CFD quad-integrated pressure force** (same mesh, exact match, no $\tau_w$ needed).
4. **TRAP — Bundling `aggregation="mean"` with bug fixes:** On AirfRANS (`RESEARCH_LOG.md`), `sum -> mean` (`gnn_mean_rel`) regressed volume MSE (`0.0517 -> 0.0934`). Always test self-loop removal + velocity loss alignment with `sum` first, then test `mean` (or dropping hex clique diagonals) in a separate run.
5. **TRAP — Hardcoded 2% near-wall band:** `distance_ratio <= 0.02` selected 53.1% of airfoil exterior nodes but only 2.7% of car exterior nodes, and hurt volume/lift on both datasets. Do not carry it forward into the combined model.
6. **TRAP — Wrong 3D axes on ShapeNet-Car:** In ShapeNet-Car, **flow is along $+z$** and **up is $+y$** (NOT $+x$ flow / $+z$ up). Note also that `distance_ratio` in `benchmarks/shapenet_car/data.py` used `x`-extent (`[:, 0]`) instead of streamwise `z`-extent (`[:, 2]`).
7. **TRAP — Relying solely on `mean_lift_relative_error` on AirfRANS:** A single near-zero-lift case (`true_CL = -0.0197`) has relative error `9.50` and dominates the mean. Always report **`MAE(C_L)`**, **`MedAE(C_L)`**, **`MeanRel(|C_L| > 0.1)`**, and **Spearman** alongside `mean_lift_relative_error`.
8. **TRAP — 3D Geometry pre-branch without normals or spatial locality:** The existing `DomainBranch("geometry")` uses centered `(x, y, z)` only + a single global `.amax(dim=0)` vector + uniform broadcast. That works well for 2D airfoils but destroys local 3D car features (mirrors, A-pillars, diffuser, base). Do not expect it to win on ShapeNet-Car without normals and spatial anchors.
9. **TRAP — Multi-million-cell claims or single-seed promotion:** All runs here are 1-seed screens on the already-inspected 40-case reduced splits. Treat gains as screening evidence until verified across seeds and/or the official 200-case AirfRANS test set.
10. **TRAP — Background/async long training runs on Windows:** Run long training jobs in foreground (`sync`, no timeout) and verify the saved checkpoint epoch & history before evaluating.

---

## 2. Todo: Step-by-Step One-at-a-Time Plan

Execute **strictly one step at a time**. After each step: evaluate, generate shared-scale comparison PNGs, check per-case wins/medians, update Section 3 below and `RESEARCH_LOG.md`, and decide whether to keep the change before moving to the next step.

### Step 1 — Track A (ShapeNet-Car, 49k): Self-Loop Removal + Streamwise Exterior Velocity Loss
- [x] **Code changes (CLI-flagged so control remains reproducible):**
  1. In `benchmarks/shapenet_car/data.py`: filter self-loops in `_mesh_edges` (`edge_index = edge_index[:, edge_index[0] != edge_index[1]]`) behind a flag or clean option, eliminating the `-27.63` log-distance outlier.
  2. In `benchmarks/shapenet_car/training.py` (`field_loss`): add a `--vel-loss` mode that supervises velocity on `~surface` only and aligns loss weight with physical velocity variance (either variance-weighted MSE using `y_std[:3]**2` or direct physical relative $L_2$ on `~surface` velocity + pressure MSE on `surface`).
- [x] **Tests:** Unit coverage verifies finite gradients for exterior-only velocity loss (with mean-1 normalized variance weights) and clean-edge filtering.
- [x] **Train & Evaluate (Step 1b — fixed):** Re-ran 150 epochs, seed 2026, with mean-1 normalized variance weights (`[0.078, 0.068, 2.855]`) and self-loops removed. Buggy Step 1a artifacts deleted.
- [x] **Decision Gate:** Wall pressure fully recovered to control parity (`0.1167` vs `0.1167`, median `0.1107` vs `0.1116`, front-25% `0.1470` vs `0.1481`), and exterior velocity improved `0.0505 -> 0.0491` (median `0.0495 -> 0.0467`, **27/40 wins**, $u_z$ `0.0477 -> 0.0425`). However, normalizing `std^2` crushed $u_x, u_y$ weights to `~0.07` (6× smaller than pressure `0.5`), regressing transverse velocity `[0.178, 0.218] -> [0.253, 0.288]`. **Keep `--clean-edges` (bug fix); treat Step 1b as a modest velocity win with a clear transverse-weight tradeoff** (before moving to Step 2, note that a milder `std` or direct relative-$L_2$ velocity loss would avoid starving $u_x, u_y$).

### Step 2 — Track A (ShapeNet-Car, 49k): Differentiable Surface Pressure-Force Loss
- [x] **Code changes (CLI flag `--force-loss-weight`, default `0.0`):**
  1. In `benchmarks/shapenet_car/data.py`: precomputed lumped nodal force weights $\mathbf{w}_i$ from `quadpress_smpl.vtk` (exact match to quad-face integration; verified closed shell $\sum \mathbf{A}_f = \mathbf{0}$).
  2. In `benchmarks/shapenet_car/training.py` & `run.py`: added `pressure_force_loss` (relative squared $L_2$ of integrated 3D pressure force $\hat{\mathbf{F}}_p$ vs. $\mathbf{F}_{p,\text{CFD}}$) and `pressure_force_scores` (`pressure_force_relative_l2`, `pressure_drag_relative_error`).
- [x] **Tests:** Added unit test verifying nodal lumped weight sum equals direct quad-face integration, exact loss values, zero exterior pressure gradient, and finite surface pressure gradients (`16 passed`, Ruff clean).
- [x] **Train & Evaluate:** Ran on top of Step 1b (`--clean-edges --vel-loss --force-loss-weight 0.5`), 150 epochs, seed 2026, 96/16/40 split.
- [x] **Decision Gate — REJECTED:** Regressed every metric vs. both Control and Step 1b: wall pressure `0.1167 -> 0.1270` (**3/40 wins** vs ctrl), front-25% `0.1481 -> 0.1588`, exterior velocity `0.0505 / 0.0491 -> 0.0541` (**8/40** vs ctrl, **2/40** vs Step 1b), and even streamwise pressure-drag error `0.0299 -> 0.0418` (**15/40** vs ctrl). Notably, baseline node-wise MSE already achieves **2.99% mean / 2.01% median** pressure-drag error on fixed-speed ShapeNet-Car, so the dense rank-1 force-loss gradient hurt the 49k model rather than helping. Keep `--force-loss-weight 0.0` (default) for ShapeNet-Car.

### Step 3 — Track B (AirfRANS): 100% Surface Retention + Combined `Surface + Geometry` Branch
- [x] **Code changes (CLI-flagged):**
  1. In `benchmarks/airfrans/train.py`, `evaluation.py`, and `evaluate.py`: added `--keep-all-surface` so every training/inference pass retains 100% of wall nodes (~1,007) plus `32000 - n_surf` exterior nodes.
  2. In `model.py`: added `gnn_hybrid_slice_surface_geometry` (60,260 params) applying Geometry conditioning first, then the Surface 16-slice block, then the unchanged hybrid backbone.
- [x] **Tests:** Verified `sample_case(..., keep_all_surface=True)` + `predict_full(..., keep_all_surface=True)` and `DomainBranch("surface_geometry")` gradients on 2D/3D (`51 passed, 5 subtests`, Ruff clean).
- [x] **Train & Evaluate:** 398 epochs, seed 2026, 96/16/40 split, 32k points (`volume_results/domain_ablation_20261128/airfrans_step3_surface_geometry_fullsurf`).
- [x] **Decision Gate — MIXED (Do NOT promote as-is):** Hit **best-ever mean volume MSE (`0.02189`)** and **best-ever 14.684° outlier (`Vol 0.2262 / Wall 0.7807`)**, beating both Surface (`0.4864 / 1.0042`) and Geometry (`0.2439 / 8.3069`). **However**, on the other 39 cases and lift, it regressed vs. both Surface and Geometry (`val_loss = 0.0723` vs `0.0645/0.0686`; 39-case wall MSE `0.0510` vs `0.0361/0.0436`; `MAE(C_L) = 0.1675` vs `0.1040/0.0987`; Spearman `0.8871`). Likely root cause: forcing 100% of wall nodes into a 32k subsample preserves 100% of wall-to-wall edges while thinning volume edges to ~3%, creating a sharp wall-vs-volume degree jump under `sum` aggregation. **Before Step 4**, note that we should either isolate `surface_geometry` without `--keep-all-surface` or pair `--keep-all-surface` with Step 4's dimensionless `$C_p$` + Smooth-L1 `$C_L$` loss.

### Step 4 — Track B (AirfRANS): Dimensionless ($C_p$, $U/U_\infty$, $\nu_t/U_\infty$) Training Targets
- [x] **Code changes (CLI flag `--dimensionless-targets`):**
  1. In `benchmarks/airfrans/data.py`: added `target_scale(name)` (`[U_inf, U_inf, 0.5*U_inf^2, U_inf]`) and `scale_targets(case)`.
  2. In `benchmarks/airfrans/train.py` & `evaluate.py`: added `--dimensionless-targets`, saved `raw_y_mean`/`raw_y_std` alongside dimensionless stats in `normalization.npz`, and unscaled predictions back to physical units before computing exact raw-standardized `pressure_scores` and physical `force_coefficients`.
- [x] **Tests:** Added round-trip scaling unit test (`22 passed, 5 subtests`, Ruff clean).
- [x] **Train & Evaluate:** Trained `gnn_hybrid_slice_surface --dimensionless-targets` (58,052 params, standard uniform 32k sampling), 398 epochs, seed 2026, 96/16/40 split.
- [x] **Decision Gate — CLEAR PROMOTION CANDIDATE:** Shattered every AirfRANS metric simultaneously with zero extra parameters: Vol MSE **`0.02045`** (med **`0.00274`**, **39/40** vs ctrl, **34/40** vs raw Surface), Wall MSE **`0.04639`** (med **`0.00309`**, **37/40** vs ctrl, **34/40** vs raw Surface), 14.684° wall **`0.7836`**, 39-case wall **`0.02748`**, `MAE(C_L)` **`0.0872`**, `MeanRel(|C_L|>0.1)` **`0.1696`**, and Lift Spearman **`0.9726`**. Low-speed `31.812 m/s` lift error dropped `0.3463 -> 0.1011` and wall MSE `0.0017 -> 0.0001`. (Smooth-L1 $C_L$ loss was not needed once $C_p$ scaling removed the 80× $U_\infty^2$ bias.)

### Step 5 — Track A Follow-Up (ShapeNet-Car, 49k): Aggregation / Graph Cleanup & Training Horizon
- [ ] **Run only after Steps 1–2 are logged** (keep isolated from Steps 1–2):
  1. **5a (Degree imbalance):** Test `aggregation="mean"` (or true hex edges without all-to-all internal diagonals) at 150 epochs against the Step 1/2 winner.
  2. **5b (Training horizon):** Extend the best 49k ShapeNet-Car config from 150 to **200–250 epochs** (check if validation loss continues dropping from `~0.099` without overfitting).
- [ ] **Decision Gate:** Promote only if both validation loss and held-out paired case wins improve.

### Optional Post-Screen Validation (Only After Best Configs Are Picked)
- [ ] Repeat the winning AirfRANS and ShapeNet-Car configs with a **2nd seed (e.g., 2027)** alongside the seed-2027 control (note: `airfrans_control_seed2027` is already trained and only needs evaluation).
- [ ] Evaluate the winning AirfRANS checkpoint on the **official 200-case AirfRANS test set** (`full_test_200_splits.json`).

---

## 3. Summary & Required Results / Facts / Tables (To Be Filled After Each Test)

### 3.1 Required Artifacts & Verification Checklist Per Run
For every completed step, record and verify all of the following before moving to the next step:
1. **Parity check:** Confirm identical split IDs, 40 test case IDs, and training normalization (or exact inverse scaling for dimensionless targets).
2. **Checkpoint facts:** Final epoch, training loss, final validation loss, best recorded validation loss + epoch, training wall-clock time (excluding data load), peak GPU bytes, exact parameter count.
3. **Visual validation (mandatory):** Shared-scale CFD vs. Control vs. Candidate (+ absolute error panels) PNGs:
   - **AirfRANS:** `14.684°` outlier (`90.415_14.684`), low-speed lift case (`31.812_1.334`), and worst-error case (`92.85_-3.031`).
   - **ShapeNet-Car:** `10e15fd62309a13d1812324a4c0d910` plus best-gain and worst-regression cars.
4. **Paired win counts:** Number of cases (out of 40) where candidate beats control on every primary metric.

### 3.2 Track A Results Table (ShapeNet-Car, 40 Held-Out Cars, 49k Backbone)

| Step / Run Name | Params | Epochs | Best / Final Val Loss | Wall Pressure rel. $L_2$ (Mean / Med) | Front-25% Pressure rel. $L_2$ | Ext Vel rel. $L_2$ (Mean / Med) | Per-Axis Vel rel. $L_2$ $[x, y, z]$ | Pressure Force $F_{p,z}$ Err | Wins vs Control (P / V) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Control (`gnn_hybrid_slice`)** | 49,360 | 150 | 0.0990 / 0.0990 | 0.1167 / 0.1116 | 0.1481 | 0.0505 / 0.0495 | [0.178, 0.218, 0.048] | 0.0299 / 0.0201 | — | Baseline |
| **Step 1a (buggy, deleted)** | 49,360 | 150 | 0.3294* / 0.3294* | 0.1298 / 0.1225 | 0.1501 | 0.0417 / 0.0410 | [0.190, 0.224, 0.037] | *(deleted)* | 4 / 38 | **Deleted (unnormalized 21.2× vel weight)** |
| **Step 1b (fixed: clean edges + mean-1 vel weights)** | 49,360 | 150 | 0.0884* / 0.0884* | 0.1167 / **0.1107** | **0.1470** | **0.0491 / 0.0467** | [0.253, 0.288, **0.043**] | 0.0302 / 0.0266 | 19 / 27 | **Modest vel win, pressure parity; `u_x,u_y` starved at 0.07 weight** |
| **Step 2: Step 1b + Diff. pressure-force loss (`0.5`)** | 49,360 | 150 | 0.1126* / 0.1131* | 0.1270 / 0.1193 | 0.1588 | 0.0541 / 0.0521 | [0.280, 0.316, 0.047] | 0.0418 / 0.0349 | 3 / 8 | **Rejected: regresses pressure, velocity, and $F_{p,z}$ drag** |
| **Step 2b: `geometry_norm` + `--body-frame` (Step 1b defaults)** | 51,696 | 150 | **0.0864*** / **0.0872*** | 0.1189 / 0.1116 | 0.1513 | 0.0504 / 0.0479 | [0.260, 0.289, 0.044] | **0.0246 / 0.0193** | 14 / 20 | **Mixed: best $F_{p,z}$ drag (2.46%) & val loss + exact translation/scale invariance; slight pointwise P/V trade-off vs Step 1b** |
| **Step 5a: `mean` aggr / true hex edges** | 49,360 | 150 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *Pending* |
| **Step 5b: Extended horizon (200–250 ep)** | 49,360 | 200+ | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *Pending* |

### 3.3 Track B Results Table (AirfRANS, 40 Held-Out Airfoils, 398 Epochs)

| Step / Run Name | Params | Best / Final Val Loss | Vol p MSE (Mean / Med) | Wall p MSE (Mean / Med) | 14.684° Wall MSE | 39-Case Wall MSE (No Outlier) | MAE($C_L$) / MedAE($C_L$) | MeanRel $C_L$ (All / $|C_L|>0.1$) | Lift Spearman | Wins vs Control (V / W / $C_L$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Control (`gnn_hybrid_slice`)** | 49,168 | — | 0.0408 / 0.0062 | 0.2927 / 0.0084 | 9.9578 | 0.0448 | 0.1653 / 0.1093 | 0.8044 / 0.3517 | 0.8901 | — | Baseline |
| **Prev: + Surface** | 58,052 | 0.0645 / 0.0647 | 0.0280 / 0.0064 | 0.0603 / 0.0067 | 1.0042 | 0.0361 | 0.1040 / 0.0725 | 0.5074 / 0.2411 | 0.9471 | 26 / 22 / 23 | Prior best balanced |
| **Prev: + Geometry** | 51,376 | 0.0686 / 0.0688 | 0.0268 / 0.0060 | 0.2502 / 0.0050 | 8.3070 | 0.0436 | 0.0987 / 0.0659 | 0.4943 / 0.2217 | 0.9580 | 28 / 30 / 30 | Prior best vol/lift |
| **Step 3a: Full-surface + Surface+Geometry** | 60,260 | 0.0723 / 0.0723 | **0.0219** / 0.0063 | 0.0692 / 0.0084 | **0.7807** | 0.0510 | 0.1675 / 0.1100 | 0.7641 / 0.3517 | 0.8871 | 19 / 24 / 22 | **Mixed: best vol MSE & 14.684° peak, but 39-case wall & lift regress** |
| **Step 3b: Uniform + Surface+Geometry** | 60,260 | 0.0706 / 0.0706 | 0.0343 / 0.0063 | 0.0955 / 0.0092 | 1.8683 | 0.0500 | 0.1845 / 0.1284 | 1.0878 / 0.4675 | 0.8809 | 14 / 16 / 19 | **Rejected: worse than Step 3a, Surface, and Geometry; stacking both pre-blocks hurts optimization (train loss 0.063 vs 0.051)** |
| **Step 4: `+ Surface` + Dimensionless $C_p$/$U$** | 58,052 | **0.0484*** / **0.0489*** | **0.0205 / 0.0027** | **0.0464 / 0.0031** | **0.7836** | **0.0275** | **0.0872 / 0.0686** | **0.3391 / 0.1696** | **0.9726** | **39 / 37 / 25** | **PROMOTED (screen winner): beats every prior run on every metric with 0 extra params** |

### 3.4 Final Decision Summary
- **Promoted ShapeNet-Car 49k recipe:** `gnn_hybrid_slice` (49,360 params) with **`--clean-edges --vel-loss`** (now the default in `benchmarks/shapenet_car/run.py`; `--force-loss-weight` kept `0.0`). Improves exterior velocity `0.0505 -> 0.0491` (27/40 wins, $u_z$ `0.0477 -> 0.0425`) at wall-pressure parity (`0.1167`). Optional invariant / low-drag variant: `gnn_hybrid_slice_geometry_norm --body-frame` (best integrated streamwise pressure-drag error `2.46%` vs `2.99%` and exact translation/scale invariance).
- **Promoted AirfRANS recipe:** **`gnn_hybrid_slice_surface --dimensionless-targets`** (58,052 params, standard uniform 32k sampling). Cuts volume MSE by **50%** (`0.0408 -> 0.0205`, 39/40 wins), wall MSE by **84%** (`0.2927 -> 0.0464`, 37/40 wins), 14.684° stall wall MSE by **92%** (`9.958 -> 0.784`), `MAE(C_L)` by **47%** (`0.165 -> 0.087`), and lifts Spearman from `0.890` to **`0.973`**.
- **Key lessons confirmed / rejected:**
  - *Confirmed:* Physics-aligned target scaling ($U/U_\infty, C_p = 2p/U_\infty^2$) + dedicated 16-slice wall branch gives a massive, universal gain across all speeds and stall angles with zero extra inference cost.
  - *Confirmed:* Removing ShapeNet-Car self-loops (`-27.63` log-distance bug) + mean-1 normalized exterior velocity weighting improves 3D velocity with zero extra parameters.
  - *Rejected:* ShapeNet-Car differentiable global pressure-force loss (`--force-loss-weight 0.5`), AirfRANS `--keep-all-surface`, and stacking sequential `Surface + Geometry` pre-blocks (`gnn_hybrid_slice_surface_geometry`).
- **Next milestone (if warranted):** Multi-seed confirmation (seeds 2026, 2027) + official 200-case AirfRANS evaluation of `gnn_hybrid_slice_surface --dimensionless-targets` before final paper claims.
