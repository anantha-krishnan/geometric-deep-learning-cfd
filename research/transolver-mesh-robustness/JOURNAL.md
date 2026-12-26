# Research journal: Transolver under mesh changes

## Current state - refresh at every session handoff

| Item | State |
| --- | --- |
| Project | New standalone research; not continuation of the old paper |
| Execution status | STARTED; Stage 8A `|dCd|` X-ray & 66s `on_surface` probe COMPLETE (E024–E025, D029); `x_le`, polyline, and `on_surface y_h` shrinkage all ruled out — ready for isolated **S2 (Buckingham-Pi dimensionless physics)** on top of S1+H3 |
| Current stage | Stage 8B Gate: Lock & run isolated **S2 (Buckingham-Pi dimensionless physics on top of S1+H3, `seed=43`)** |
| Last completed action | Ran 66s zero-training `on_surface` `y_h`-invariance counterfactual on frozen `s1_se2_h3_lvl07_seed43` (`val n=16` + `high_aoa n=10`): `wall_ds_match_07` (`0.00082->0.00081`, `0.00523->0.00548`), `wall_ds_fixed_const` (`0.00072 / 0.00489`), and `zero_wall_weight` (`0.00082 / 0.00509`, increasing L8–L10 drift) ruled out `on_surface` `y_h` shrinkage as main driver; clear path to Stage 8B isolated S2 (E025, D029) |
| Active jobs | None |
| Research data downloads | Pilot (`180.67 MB`) + Stage 3 study (`264` files, `1.167 GB`) + exploratory OOD (`33` cases, `99` files, `481.0 MB`) at pinned rev `bd26bb81374b828cc35bc5b18a1bd5165148c9f3` |
| Research implementation | Complete Stages 1-8A pipeline + `stage8a_surface_feature_audit.py`, `stage8a_dcd_xray.py`, `stage8a_wall_arc_probe.py`, `test_stage8a_dcd_xray.py` (`111/111` passing tests) |
| Experiments/checkpoints/results | Stage 4 baseline, Stage 5 (`val` & `test`), Stage 6 probes, Stage 7A–7E, Stage 8A S1+H3 (`eval_val/`, `eval_ood/`, `xray_dcd/`; `test` strictly untouched) |
| Starting dataset | Multi-fidelity Airfoil (`psetinek/multi-fidelity-airfoil`, rev `bd26bb81374b828cc35bc5b18a1bd5165148c9f3`, ODbL) |
| Split/levels/seeds | FROZEN (`configs/stage3_split_manifest.json` & `configs/stage3_eval_protocol.json`): triplet `("00", "07", "09")`, train `"07"`, fixed conditioning `0.7` (D010), `split_seed=202603`, `96/16/40` |
| Blockers | Awaiting user go-ahead to lock & launch Stage 8B isolated **S2 (Buckingham-Pi dimensionless inputs/targets on top of S1+H3, `seed=43`, `val` + 33 OOD screen)** |
| Next exact action | Upon user go-ahead: implement & unit-test isolated **S2** (`log(Re)` input replacing `|u_in|`; dimensionless wind-frame targets `u_wind/U_inf`, `C_p = p/(0.5 U_inf^2)`, `c_f = wss_wind/(0.5 U_inf^2)`), train `s2_dimless_s1_h3_lvl07_seed43` (`10,000` steps, ~105 min), evaluate on `val` + 33 OOD, and STOP at Stage 8B Gate |
| Approval boundary | Keep confirmatory `test` (`n=40`) strictly untouched until final candidate & multi-seed confirmation (`seeds 44, 45`) are locked |

This table is a mutable summary, not a replacement for the append-only history.
Update it after each material action and before ending a session.

## Recording rules

1. Follow [the persistent instructions](../../AGENTS.md) and [the plan](PLAN.md).
2. Append material events as they happen, including investigations that fail or
   produce no improvement. Record why a next action was chosen.
3. Distinguish user requirements, source-reported facts, local observations,
   hypotheses, decisions and unverified assumptions.
4. Root causes need evidence. If only suspected, label them suspected and state
   the check that could confirm or refute them.
5. Preserve old entries. Correct mistakes in a new linked entry; do not rewrite
   earlier measurements or turn a proposal into a retrospective success.
6. Record exact commands and evidence paths when work is performed. Examples
   and unexecuted commands must say "planned" and must not imply a result.
7. Log each decision's alternatives, scope, consequences and revisit condition.
8. Use local date/time with timezone for new events; do not invent exact times
   for retrospective summaries. IDs below are local to this new project.
9. Keep logs readable: summarize long console output and link its saved path.
   Keep machine-readable metrics/configuration with the eventual run artifacts.
10. Before the next stage or a session exit, refresh current state, record
    pending/running work and identify the next exact action and needed approvals.

## 2026-12-23 - E001: Initial documentation-only handoff

**Type:** user-directed planning and retrospective conversation summary.
**Timing:** created on the stated date; no exact earlier event times inferred.

### User requirements and context

- Treat this as new research. The user considers the existing paper unhelpful;
  do not plan additions to it or inherit its experimental agenda.
- Persist a complete research plan in this repository for cold-start sessions.
- Require future sessions to record events, decisions, failures, causes or
  suspected causes, attempted fixes and changes of direction.
- Do not begin the research yet. The user will start it in a fresh conversation.
- Prior discussions established limited compute, no user-generated CFD meshes,
  preference for a consistent 2D workflow and openness to physics beyond airflow.

### Prior discussion carried forward as context, not new measurements

- Public documentation was searched for already-solved paired mesh levels.
- Multi-fidelity Airfoil was proposed as the first candidate because it combines
  2D fields, native mesh information, several levels, varying shapes and loads
  with selective case/level downloads.
- MS-COFD-2DSL was retained as the strongest non-airfoil flow alternative.
- The suggested first comparison is medium-level training followed by evaluation
  on coarse/medium/finer levels of held-out cases.
- Point-density-aware aggregation, weighted losses and load-aware training are
  possible future hypotheses, NOT selected modifications or proven improvements.
- No binary dataset inspection, compute feasibility measurement, independent
  baseline reproduction or confirmed new research result has been established.

### Repository observations for the handoff

- Existing legacy handoff and research log already describe separate older work.
  They remain unchanged and are not this project's authoritative state.
- The initial worktree inspection reported no tracked or untracked changes.
- The existing project manifest uses uv with Ruff and ty development tools.
  No dependency or runtime changes are needed for this documentation handoff.
- New research documentation is isolated in this directory; the root agent
  instructions make the plan and journal discoverable to future conversations.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D001 | Establish independent research; preserve legacy work | Explicit user direction; continuing or rewriting the old paper was rejected | All new research; revisit only if the user changes scope |
| D002 | Documentation only in this session | User will start in a fresh conversation | No dataset download, research implementation or experiment until explicitly started |
| D003 | Use precomputed published solutions; prefer genuine 2D | Compute/meshing constraints and consistent workflow | Revisit only with user agreement; no assumed mesh-generation step |
| D004 | Begin by auditing Multi-fidelity Airfoil | Reported paired levels, field/load metadata and selective downloads | Provisional; switch or narrow claims if numerical settings, quality, access or resources fail a gate |
| D005 | Measure an unchanged baseline before designing a modification | Avoid assuming a weakness or confounding changes | Mandatory before claiming an architectural improvement |
| D006 | Keep a chronological failure-inclusive journal and current-state handoff | Conversation context is insufficient for end-to-end research | Mandatory throughout; append corrections instead of hiding history |
| D007 | Treat reduced counts and three selected levels as provisional | Hardware, valid pairing and grouping have not been verified | Freeze only after audit and pilot; do not inherit old case membership |
| D008 | Separate exploratory diagnosis from confirmatory testing | Repeated test-driven design invalidates an untouched-test claim | Freeze before comparison; disclose contamination and reserve a new test if needed |

### Risks and unresolved questions

- Does the candidate change only the mesh, or also wall treatment/numerics?
- Are fixed-iteration solutions converged sufficiently for the proposed claims?
- Can reference forces be reproduced from the clipped native export?
- Which original Transolver variant/output configuration is feasible and suitable?
- How much GPU memory, runtime and storage are actually available?
- How will shape identities, quadrature, common-domain interpolation and extreme
  geometry splits be defined without leakage or new confounds?
- Is a possible improvement already covered by existing work? The candidate
  already has a published Transolver/multi-fidelity baseline.

### Outcome and stop point

The handoff specifies Stages 1-9, their outputs and gates. Research execution
remains unstarted. There are no new numerical results or research failures to
report. The next session must obtain the user's start request and begin at the
dataset audit, not at training.

## 2026-12-23 - E002: Documentation validation and session stop

**Type:** documentation validation, not a research experiment.

- Added only the root agent instructions, this journal and the standalone plan.
  Existing paper, legacy plans/logs, source code and dependencies were untouched.
- A PowerShell check passed for all three new Markdown files: existing local
  link targets (8 links), Stages 1-9, balanced code fences, ASCII content,
  no trailing whitespace and final newlines. The command exited with code 0.
  Web links were preserved from prior source review, not revalidated in this
  documentation-only session.
- `git -C 'D:\Workspaces\github\geometric-deep-learning-cfd' --no-pager diff --check`
  passed. Because the files are new/untracked, their text hygiene was checked
  explicitly by PowerShell rather than relying on that Git check alone.
- `git -C 'D:\Workspaces\github\geometric-deep-learning-cfd' --no-pager status --short`
  showed only the new agent instructions and research directory as untracked.
- Python lint/type checks and runtime tests were not applicable: only Markdown
  documentation was added. No research command, download or training was run.
- No documentation failure or failed remedy occurred. No commit was created.
- **Decision:** stop after persisting the handoff, as requested (D002). Current
  state remains NOT STARTED; the next action requires the fresh start request.

## 2026-12-23 08:35 +05:30 - E003: Stage 1 Step 1 upstream audit, revision pinning, anomaly discovery and folder setup

**Type:** source review, metadata audit and workspace setup.
**Stage and linked decisions:** Stage 1 Step 1; establishes D009, D010, D011.

### Question and why this action

The user explicitly started the standalone research and instructed to begin with
the documented next action only: inspect and pin upstream dataset documentation,
paper, metadata, and baseline code, and log verified settings and unresolved
questions before selecting a small development download. The user also requested
separate folders for each family of Python files and datasets.

### Inputs and pinned provenance

All upstream artifacts were inspected read-only via public web/API endpoints; no
HDF5 binary files or model checkpoints were downloaded.

| Artifact | Verified pin / provenance | License & access |
| --- | --- | --- |
| HuggingFace dataset | `psetinek/multi-fidelity-airfoil`, `main` HEAD `bd26bb81374b828cc35bc5b18a1bd5165148c9f3` (last modified `2026-11-06T02:17:14Z`; 17,900 blobs = 107.222 GB / 99.858 GiB: 1,627 cases x 11 `.h5` files + `metadata.csv` + `README.md` + `.gitattributes`) | ODbL; public, ungated |
| Upstream code repo | `psetinek/multi-fidelity-neural-surrogates`, `main` HEAD `f5a5f77111aabb11cf93dbebbf87bf0d4d98742c` (committed `2026-10-14 05:17:16 UTC`, message `update arxiv link`) | MIT; public |
| Accompanying paper | `arXiv:2610.17221v1` (*Compute-optimal data scaling for neural surrogates via multi-fidelity training*, Setinek et al., NeurIPS 2026). Note: GitHub README badge text still says `2506.12007` (SIMSHIFT), but the link target and BibTeX point to `2610.17221`. | Public preprint |
| Local repository | `d:\Workspaces\github\geometric-deep-learning-cfd`, branch `main` at `8e37387`, clean worktree prior to this event. Legacy root modules (`model.py`, `dataset.py`, `physics.py`, `invariance.py`, `benchmarks/transolver/`) inspected read-only and left untouched. | Local repo |

### Verified facts from primary sources

1. **Physics and numerical isolation across levels `00`..`10` (source-verified in `pipeline.py`, `config_mf_dataset*.yaml`, `simulation_generator.py`, `fvSchemes`, `fvSolution`):**
   - **What changes across levels:** ONLY 6 structured C-grid `blockMesh` spacing/grading controls change, via geometric interpolation `v(t) = v_coarse * (v_fine / v_coarse)^t` with `t = (i/10)^2.3`:
     - `y_h`: `2.0e-5 -> 2.0e-6` m (first wall-normal cell height)
     - `y_hd`: `7.0e-3 -> 1.0e-4` m (wake centerline first cell height)
     - `x_h`: `1.5e-3 -> 1.0e-5` m (leading-edge chordwise spacing)
     - `y_exp`: `1.28 -> 1.075`, `x_exp`: `1.28 -> 1.025`, `x_expd`: `1.30 -> 1.075`
   - **What stays constant across all 11 levels of a case:**
     - Solver: OpenFOAM v2506 `simpleFoam` (steady incompressible 2D RANS, 16 MPI ranks), SIMPLEC (`consistent yes`), 3 non-orthogonal correctors, under-relaxation `p=0.3`, `U/k/omega=0.7`, PCG/DIC for `p` (`tol 1e-6`, `relTol 0`), PBiCGStab/DILU for `U/k/omega` (`tol 1e-8`, `relTol 0`).
     - Turbulence model & wall treatment: Menter `kOmegaSST` (overwrites template `SpalartAllmaras`); low-Re / wall-resolved BCs (`noSlip` U, `zeroGradient` p, `k=0`, `nutLowReWallFunction`, `omegaWallFunction` initialized with `6*nu/(0.075*y_h^2)`). Flat-plate cell-center `y+` estimate is `0.81-2.24` at level `00` down to `0.08-0.22` at level `10`.
     - Fluid & geometry: unit chord `c=1.0` m, leading edge `(0,0)`, trailing edge `(1,0)` (unrotated; inflow rotated by AoA), far-field radius `200c`, `rho=1.183931 kg/m^3`, `nu=1.549815e-5 m^2/s` (paper prose cites `1.56e-5`), `Re in [2.007e6, 5.996e6]`, `AoA in [-4.990, +14.628]` deg, 774 NACA 4-digit + 853 NACA 5-digit cases.
     - Fixed iteration budget (early stopping disabled via `residualControl 0`): 20,000 iterations for `|AoA| <= 10` deg, 40,000 for `|AoA| > 10` deg.
   - **Implication for primary claim:** Multi-fidelity Airfoil genuinely isolates mesh-discretization changes (with independently solved CFD fields) rather than confounding with turbulence-model or high-Re wall-function switches.

2. **Empirical mesh sizes and HDF5 blob sizes (`metadata.csv` + HF blob API across all 17,897 files):**
   - `00`: mean `7,581` nodes (`5,200-10,384`), mean `1.47 MB/file` (`2.39 GB` all 1,627 cases)
   - `05`: mean `10,783` nodes (`7,852-14,705`), mean `2.08 MB/file` (`3.39 GB`)
   - `07`: mean `18,027` nodes (`13,714-22,938`), mean `3.47 MB/file` (`5.65 GB`)
   - `08`: mean `27,433` nodes (`21,279-34,965`), mean `5.28 MB/file` (`8.59 GB`)
   - `09`: mean `52,079` nodes (`41,408-64,682`), mean `10.01 MB/file` (`16.28 GB`)
   - `10`: mean `180,059` nodes (`150,860-212,218`), mean `34.57 MB/file` (`56.24 GB`)
   - Mean total per case across all 11 levels: `65.90 MB`.

3. **HDF5 schema (verified from `postprocessing_parallel.py` and `airfoil.py`; binary verification pending Step 2):**
   - `data/fields`: `float64 (N, 13)` = `coords(0:2)`, `u_in(2:4)`, `sdf(4:5)`, `normals(5:7)`, `on_surface(7:8)`, `u(8:10)`, `p(10:11)`, `wss(11:13)`.
   - `channels/<name>`: `int64` index vectors.
   - `cond/fidelity_raw`: `float64` scalar `i / 10.0`.
   - `mesh/connectivity`: `int32 (T, 3)`; `data/edge_index`: `int64 (2, 2E)`.
   - Surface force arrays: `mesh/aero_line_connectivity (S,2)`, `mesh/aero_line_length (S,)`, `mesh/aero_line_normals (S,2)`, `mesh/aero_to_internal (A,)`.
   - Reference forces: `reference/cd_openfoam`, `reference/cl_openfoam` (`float64` scalars); attrs `metadata_json`, `coeff_ref_json`, `vtk_internal_path`.
   - Pressure `p` and wall shear `wss` are kinematic (`m^2/s^2`, `pRef=0`). Force integration in `airfoil_utils.py` uses `F_p = rho * sum(p_seg * n_seg * l_seg)` and `F_v = rho * sum((-wss_seg) * l_seg)`, where `rho` cancels against `0.5 * rho * U_inf^2`.

4. **Upstream Transolver baseline & prior-art boundary (`transolver.py`, `configs/*/airfoil.yaml`, `loss.py`, `trainer.py`, `airfoil_utils.py`):**
   - Adapted from `thuml/Transolver` (Wu et al., `arXiv:2402.02366`), not Transolver++, no `unified_pos`.
   - Config: `num_layers=12`, `transolver_base=256`, `num_heads=8`, `slice_base=256` per head, `mlp_ratio=4`, `cond_dim=16`, SiLU, LayerNorm, dropout `0`. Separate 128-dim sin/cos coordinate encoder (`scale=1000`) and 128-dim sin/cos `fidelity_raw` encoder (`scale=1000`) with DiT-style per-block AdaLN modulation.
   - Inputs: coords `(x,y)` + 6 node features `[u_in_x, u_in_y, sdf, normal_x, normal_y, on_surface]` + scalar `fidelity_raw`. Targets: 5 channels `[u_x, u_y, p, wss_x, wss_y]`.
   - Training: random uniform subsampling `min(N, 32000)` nodes per case per step (sorted back), `batch_size=2`, AdamW (`wd=1e-8`) + OneCycleLR (`max_lr=3e-4`), 100,000 steps; unweighted per-channel relative L2 loss summing volume `(u_x, u_y, p)` mean and wall `(p, wss_x, wss_y)` mean. Full-mesh validation/test.
   - **Prior art verified:** Paper compares HF-only vs mixed-fidelity training evaluated at level `10` only. No published experiment evaluates a single-level-trained airfoil Transolver across multiple independently solved test mesh levels with separated accuracy, cross-mesh consistency and CFD-reference difference metrics. No pretrained checkpoints are released in the repo.

### Anomalies, discrepancies and observed data-quality risks

1. **Critical data-quality bug in `metadata.csv` (verified):** `filter_metadata.py` checks `cd_rel_amp <= 0.05` ONLY on level `10` and `rel_l2_error <= 0.4` ONLY on level `00`. Consequently, intermediate levels can diverge while remaining `is_clean=True`:
   - 3 catastrophically diverged runs: `00260/09` (`Cd=-1.396`, mean `rel_l2=13.65`), `00616/09` (`Cd=-1.701`, `rel_l2=12.18`), `01343/08` (`Cd=-1.875`, `rel_l2=6.74`).
   - 4 additional negative-`Cd` intermediate runs: `00204/08`, `00628/06`, `01152/08`, `01346/08`.
2. **Non-monotonic node counts (verified):** `1,341 / 1,627` cases (82.4%) have at least one step `N(i+1) < N(i)` (especially `01 -> 02`, 56.8% of cases) due to flat `(i/10)^2.3` at low indices and integer truncation in `blockMesh` grading.
3. **Upstream split geometry overlap (verified):** Upstream 80/10/10 `sample_id` split (`1,301 / 163 / 163`) puts 91/163 test cases on NACA tags also present in train-eligible cases.
4. **Large `rel_l2_error_wss` in `metadata.csv` (verified anomaly, suspected cause):** Median `rel_l2_error_wss` is `0.8906` at level `00` and `0.5878` at level `09`, vs ~`0.1013` for 3-field volume (`u_x, u_y, p`). Suspected cause: `postprocessing_parallel_error_calculation.py` uses 3D VTK probing (`ref.sample(cand)`) where `wss` is zero off-wall, causing probe smearing across shifted coarse boundary nodes. Must be checked directly on HDF5 surface arrays in Step 2-6.
5. **Minor source discrepancies (verified):** `rel_residual` column is 100% blank; HF README states `x in [-2.6, 4.7], y in [-2.0, 1.9]` while writer uses `clip_box((-2, 4, -1.5, 1.5, 0, 1), crinkle=True)` (so outer extent can vary slightly by mesh coarseness); paper prose says `nu=1.56e-5` vs actual `1.549815e-5`; paper Appendix I.1-I.2 prose simplifies normalization and loss relative to actual code.

### Unresolved questions to verify in Stage 1 Steps 2-6 (small pilot HDF5 download)

- Actual OpenFOAM `yplus_min/avg/max` inside HDF5 `metadata_json` across separated levels.
- Exact surface node counts (`sum(on_surface)` vs `len(aero_line_connectivity)`) and whether `U_x == 0.0` ever flags non-wall nodes.
- Realized crinkled bounding box across coarse vs medium vs fine levels (to define the exact shared physical evaluation domain).
- Whether `wss` is non-zero strictly on `on_surface == 1`, and true surface arc-length `wss` agreement between levels vs the inflated 3D-probed `rel_l2_error_wss`.
- Exact ground-truth reintegration error comparing `airfoil_utils.py` polyline force integration on ground-truth HDF5 fields against `reference/{cd,cl}_openfoam` across coarse/medium/fine levels.

### Workspace actions executed

- Created isolated folder hierarchy under `research/transolver-mesh-robustness/`:
  - Python families: `src/data/`, `src/models/`, `src/physics/`, `src/train/`, `src/eval/`, `scripts/`, `tests/`
  - Configs & gitignored storage: `configs/`, `datasets/`, `artifacts/`
- Updated `.gitignore` to ignore `research/transolver-mesh-robustness/datasets/` and `research/transolver-mesh-robustness/artifacts/`.
- Legacy root code and files remain untouched.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D009 | Isolate all new research code, configs, datasets and artifacts in separated folders under `research/transolver-mesh-robustness/` (`src/{data,models,physics,train,eval}`, `scripts`, `tests`, `configs`, gitignored `datasets` and `artifacts`) | Meets user requirement for separated folders by Python family and dataset while keeping legacy root code untouched per D001 and PLAN §5. Rejected mixing new modules into root or legacy `benchmarks/`. | All new project files; revisit only if repo packaging requires a top-level package later |
| D010 | Separate mesh-transfer evaluation from fidelity conditioning: hold conditioning fixed at the training level (or omit fidelity conditioning for single-level training) in the primary cross-mesh study | Upstream Transolver injects `cond/fidelity_raw` via DiT AdaLN; changing that scalar on test meshes would confound unseen mesh resolution with an unseen conditioning token. Changing conditioning is a separate experiment if ever tested. | Primary Stage 4-5 baseline protocol; revisit only as an explicitly labeled secondary ablation |
| D011 | Screen all selected levels for CFD sanity (`cd_openfoam > 0`, bounded per-level `rel_l2_error`, finite fields) rather than trusting `is_clean=True` alone, and group Stage 3 splits by NACA geometry identity | `metadata.csv` audit proved 7 intermediate-level runs have negative/diverged `Cd` despite `is_clean=True`, and upstream splits leak NACA shapes across train/test. | All dataset selection and splitting in Stages 1-8; freeze exact screening thresholds in Stage 3 |

### Next exact action

Stage 1 Step 2: select 3-4 clean pilot cases (covering NACA 4-digit and 5-digit shapes, low/high Re, and moderate/high AoA) and 4 separated levels (e.g., `00`, `05`, `08`, `10`, ~130-180 MB total), download only those named HDF5 files and `metadata.csv` at pinned revision `bd26bb81374b828cc35bc5b18a1bd5165148c9f3` into `research/transolver-mesh-robustness/datasets/`, record checksums/bytes, and verify binary arrays, `y+`, crinkled domains, surface `wss`, and ground-truth force reintegration (Stage 1 Steps 3-6).

## 2026-12-23 09:05 +05:30 - E004: Stage 1 Steps 2-6 pilot download, binary/physics/force audit and Stage 1 gate PASS

**Type:** data download, implementation, binary data audit and stage gate review.
**Stage and linked decisions:** Stage 1 Steps 2-6; establishes D012, D013.

### Question and why this action

After user approval to proceed, execute Stage 1 Steps 2-6: implement modular
`src/data/` and `src/physics/` packages, download a small pinned pilot subset
(4 diverse cases x 4 separated levels), verify binary HDF5 arrays, `y+`,
crinkled domain bounds, triangle quadrature, wall-aligned `wss` errors, and
ground-truth force reintegration against OpenFOAM references.

### Inputs, downloads and provenance

- Dataset pin: `psetinek/multi-fidelity-airfoil`, revision `bd26bb81374b828cc35bc5b18a1bd5165148c9f3`.
- Full screening of `metadata.csv` (17,897 rows = 1,627 cases x 11 levels):
  **1,620 cases passed**, **7 cases excluded** for negative `cd_openfoam` on
  intermediate levels (`00204`, `00260`, `00616`, `00628`, `01152`, `01343`,
  `01346`; 3 of these also had `rel_l2_error > 1.0`).
- Selected 4 diverse pilot cases x levels `("00", "05", "08", "10")` (16 HDF5
  files = `175,706,200` bytes; 17 files including `metadata.csv` = `180,670,873` bytes):
  - `00829` (`mf_dataset828_naca1211_re2_591e6_aoam3p38`): NACA 1211, Re `2.591e6`, AoA `-3.385°`, 20k iters
  - `00560` (`mf_dataset559_naca3319_re4_004e6_aoa4p13`): NACA 3319, Re `4.004e6`, AoA `+4.129°`, 20k iters
  - `00410` (`mf_dataset409_naca17014_re5_365e6_aoa3p99`): NACA 17014, Re `5.365e6`, AoA `+3.991°`, 20k iters
  - `01875` (`mf_dataset_2_874_naca23114_re3_876e6_aoa11p04`): NACA 23114, Re `3.876e6`, AoA `+11.038°`, 40k iters
- SHA-256 manifest: `research/transolver-mesh-robustness/configs/stage1_pilot_manifest.json`.
- New Python modules and tests:
  - `src/__init__.py`, `src/data/__init__.py`, `src/data/download.py`, `src/data/hdf5_io.py`
  - `src/physics/__init__.py`, `src/physics/quadrature.py`, `src/physics/forces.py`
  - `scripts/stage1_download_pilot.py`, `scripts/stage1_audit_pilot.py`
  - `tests/test_physics.py`, `tests/test_data_io.py`

### Commands executed and verification outcomes

From `D:\Workspaces\github\geometric-deep-learning-cfd` (all final exit codes `0`):
- `uv run python research\transolver-mesh-robustness\scripts\stage1_download_pilot.py` -> exit `0` (17 files verified)
- `uv run python research\transolver-mesh-robustness\scripts\stage1_audit_pilot.py` -> exit `0` (JSON + 4 PNGs written)
- `uv run ruff check --fix` and `uv run ruff format` on all created Python files -> exit `0` (initial Ruff call failed with exit `2` due to an invalid cache option, fixed before final pass)
- `uv run ty check --extra-search-path research\transolver-mesh-robustness\src ...` on all created Python files -> exit `0` (0 diagnostics)
- `$env:PYTHONPATH = '...'; uv run --with pytest pytest -v research\transolver-mesh-robustness\tests` -> exit `0` (**7 passed**, including real-pilot HDF5 test)

### Observed evidence (`artifacts/stage1_audit/stage1_audit_report.json` & 4 PNGs)

1. **Binary schema & surface mapping (16/16 files):** Exact 18-dataset HDF5 schema matched; zero NaN/Inf. `sum(on_surface > 0.5) == len(aero_to_internal) == len(aero_line_connectivity)` in all 16 files (`132`–`1,061` surface nodes), with **zero** symmetric difference between `on_surface` and `aero_to_internal`. Wall `sdf == 0.0` exactly; minimum off-wall `sdf = 1.467e-6`. Off-wall `wss == 0.0` identically.
2. **Domain extent, body completeness & triangle quadrature:** Realized bounding-box intersection across all 16 files is `x in [-2.1581, 4.2258]`, `y in [-1.6158, 1.6141]` (bounding-box intersection; exact crinkled polygon overlap will be respected when building common evaluation grids). All 16 airfoils form complete closed unclipped wall loops (perimeters `2.0349–2.0887`). All `1,811,838` triangles across the 16 files are clockwise with zero degenerate triangles; fluid areas (`19.2033–23.3067`) are reproduced by nonnegative nodal area weights within `7.11e-15`.
3. **Solver metadata & `y+`:** All 16 HDF5 `metadata_json` attributes confirm incompressible `kOmegaSST` and matching configured/executed iteration budgets (`20,000` for `00829/00560/00410`; `40,000` for `01875`). Mean `y+` drops monotonically from `0.953–1.746` at level `00` to `0.127–0.220` at level `10`.
4. **Resolution of the `metadata.csv` `rel_l2_error_wss` anomaly:** Wall-aligned arc-length interpolation onto level `10` yields `p` rel L2 `0.292–3.792%` (vs `0.298–3.302%` in CSV) and `wss` magnitude rel L2 **`4.677–16.097%`** (vector `4.705–16.119%`), compared to **`54.854–87.574%`** in `metadata.csv` (`4.83–16.83x` smaller). Combined with exact off-wall zeros in `wss`, this confirms the CSV `rel_l2_error_wss` is inflated by 3D volume VTK probing across slightly shifted coarse walls and must NOT be used as a surface error metric.
5. **Ground-truth force reintegration (Step 6):** `normal_sign=+1.0, wss_sign=-1.0` gives the closest joint `Cd`/`Cl` match in 16/16 files (stored VTK normals point into the body). Gauge invariance holds to `<= 7.24e-10` (`Cd`) and `<= 6.81e-9` (`Cl`). At level `10`, max absolute error vs `reference/{cd,cl}_openfoam` is `1.24e-5` (`Cd`) and `3.75e-5` (`Cl`). On coarser meshes (`00`..`08`), reintegrated `Cd` is systematically higher by `3.10e-6` to `1.259e-3` (`0.033–7.98%`), shrinking monotonically with refinement — consistent with nodal polyline endpoint averaging vs OpenFOAM wall-face integration. Viscous drag accounts for ~50–75% of total drag at low/moderate AoA.
6. **Saved artifacts:** `artifacts/stage1_audit/stage1_audit_report.json`, `native_meshes_01875.png`, `reference_fields_00560.png`, `surface_curves_all_pilots.png`, `force_reintegration_audit.png`.

### Stage 1 gate evaluation

**PASS.** Paired multi-mesh data, kinematic units, surface/volume masks, triangle quadrature, and force conventions are verified on binary HDF5 files. Limitations explicitly carried forward: (i) HDF5 `metadata_json` does not serialize raw OpenFOAM `fvSchemes`/`fvSolution`/`0/` files, so matched schemes and wall-function settings are established from the pinned upstream generator code (`f5a5f771...`) rather than per-HDF5 solver dumps; (ii) coarse-mesh nodal polyline reintegration has a known, monotonically shrinking `Cd` discretization bias relative to OpenFOAM face forces (up to `1.26e-3` at level `00`), so model load predictions on each mesh level must be compared against both OpenFOAM references and reintegrated ground-truth forces on that mesh.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D012 | Permanently exclude pilot cases `00829`, `00560`, `00410`, `01875` from the confirmatory test partition | Enforces PLAN Stage 1/3 anti-leakage rule because these 4 cases were inspected during audit and visualization. | Stage 3 split manifest; permanent |
| D013 | Use wall-aligned arc-length metrics for cross-level surface `p`/`wss` comparisons, and report model `Cd`/`Cl` against both OpenFOAM `reference/{cd,cl}_openfoam` and nodal-reintegrated ground-truth forces on the same mesh | Resolves the `metadata.csv` 3D-probe `wss` artifact (`4.8-16.8x` inflation) and separates model error from coarse-mesh polyline-vs-face integration residual (`<= 1.26e-3` at level `00`, `<= 1.24e-5` at level `10`). | Stages 3-8 evaluation protocol |

### Next exact action

Stage 2: measure local hardware (CPU, GPU, VRAM, RAM, disk, PyTorch/CUDA versions), implement the minimal validated Transolver baseline loader/model path under `src/models/` and `src/train/`, benchmark memory and timing across candidate levels on the 4 pilot cases, and propose a bounded reduced-study budget and 3 separated levels before any larger downloads or training runs.

## 2026-12-23 09:24 +05:30 - E005: Stage 2 hardware probe, baseline implementation, unexpected system restart, VRAM safety remedy and measured resource budget

**Type:** implementation, failure/interruption diagnosis, GPU benchmark and stage-gate proposal.
**Stage and linked decisions:** Stage 2; establishes D014, D015.

### Question and why this action

Measure real local hardware, VRAM, latency, and storage costs for the upstream-faithful
Transolver baseline on the 4 pilot cases before downloading a larger subset or
freezing the 3 separated mesh levels and training budget.

### Measured hardware & software (`artifacts/stage2_budget/hardware_env.json`)

- **OS / Python:** Windows 11 (`10.0.26200`), Python `3.13.14`
- **CPU / RAM / Disk:** Intel Core Ultra 9 285HX (24 logical cores), `63.43 GB` RAM (`39.17 GB` available), `516.31 GB` free on `D:`
- **GPU / CUDA / PyTorch:** NVIDIA RTX PRO 4000 Blackwell Generation Laptop GPU (`15.92 GiB` VRAM total, `~14.6 GiB` free, compute capability `12.0`, `bf16=True`), PyTorch `2.14.1+cu130`, CUDA `13.0`, cuDNN `92400`

### Implemented modules & provenance

- `src/models/transolver.py` (`AirfoilTransolver`, `TransolverConfig`): MIT-credited adaptation of `psetinek/multi-fidelity-neural-surrogates@f5a5f77111aabb11cf93dbebbf87bf0d4d98742c` (`num_layers=12`, `hidden_dim=256`, `num_heads=8`, `slice_num=256`, `mlp_ratio=4`, `cond_dim=16`, `9,298,869` trainable params with `use_fidelity_cond=True`, `8,976,229` with `False`), with strict padding masking and block-level `gradient_checkpointing` (`use_reentrant=False`).
- `src/data/normalization.py` (`AirfoilNormalizer`), `src/data/dataset.py` (`AirfoilMeshDataset`, `collate_airfoil_batch`), `src/train/losses.py` (`AirfoilRelL2Loss`).
- `scripts/stage2_benchmark.py`, `tests/test_models.py`, `tests/test_normalization_and_loss.py`.

### Interruption & root-cause remedy

- **Observed failure:** During the initial run of `stage2_benchmark.py`, the host system unexpectedly restarted right after completing level `05` (`11,702` nodes) un-checkpointed training (`12.02 GiB` `fp32 bs=2`, `9.22 GiB` `bf16 bs=2`) and entering level `08` (`28,940` nodes) `fp32 bs=1` without gradient checkpointing.
- **Post-restart integrity check:** All 16 pilot HDF5 files matched their SHA-256 checksums (`16/16 OK`), all 17 existing unit tests passed, and `stage2_benchmark_report.json` was intact with `"status": "running"`.
- **Suspected cause:** Un-checkpointed level `08` `fp32 bs=1` scales linearly to `~15.25 GiB` (`0.527 GiB / 1k nodes`), exceeding `14.59 GiB` free VRAM and triggering Windows WDDM VRAM thrashing / GPU driver reset.
- **Remedy & verification:** Added `torch.cuda.set_per_process_memory_fraction(0.80)` (`12.74 GiB` hard cap) at startup, skipped un-checkpointed configs whose linear VRAM estimate exceeds `12 GiB` (logged as `skipped_vram_safety`), and wired block-level `gradient_checkpointing=True` (verified mathematically identical to un-checkpointed backprop to `< 1e-5` on outputs and parameter gradients in `tests/test_models.py`). Re-ran `stage2_benchmark.py` to clean completion (`exit 0`, `"status": "completed"`).

### Observed benchmark evidence (`artifacts/stage2_budget/stage2_benchmark_report.json`)

- **Full-mesh inference (`no_grad`, `bs=1`) — fits ALL levels without subsampling:**
  - `00` (`7,878` nodes): `34.2 ms / 0.23 GiB` (`fp32`), `23.9 ms / 0.23 GiB` (`bf16`)
  - `05` (`11,702` nodes): `52.2 ms / 0.31 GiB` (`fp32`), `35.2 ms / 0.30 GiB` (`bf16`)
  - `08` (`28,940` nodes): `126.4 ms / 0.65 GiB` (`fp32`), `91.1 ms / 0.62 GiB` (`bf16`)
  - `09` (`64,682` nodes, synthetic worst-case): `278.7 ms / 1.37 GiB` (`fp32`), `189.9 ms / 1.29 GiB` (`bf16`)
  - `10` (`186,967` nodes): `813.6 ms / 3.83 GiB` (`fp32`), `602.9 ms / 3.58 GiB` (`bf16`)
- **Full-mesh training (`bs=2`, `bf16`, `gradient_checkpointing=True`) — no node subsampling required:**
  - `05` (`11,702` nodes): `333.4 ms/step`, `1.53 GiB` VRAM (`ckpt=False`: `254.1 ms/step`, `9.22 GiB`)
  - `07` proxy (`18,027` nodes): `530.6 ms/step`, `2.27 GiB` VRAM
  - `08` (`28,940` nodes): `819.5 ms/step`, `3.53 GiB` VRAM (`fp32`: `1063.0 ms/step`, `3.85 GiB`)
- **20-step pilot check (`level 08`, `bf16`, `bs=2`, `ckpt=True`):** PASSED. Loss fell `1.9128 -> 1.7464` (`-8.70%`), all gradients finite (`L2 0.061-0.704`), peak VRAM `3.53 GiB`, checkpoint reload (`pilot_check.pt`, `111.9 MB`) exact (`|val_before - val_after| = 0.0`).
- **Reduced-study extrapolations (NOT completed runs; `96 train / 16 val / 40 test = 152 cases`, `1.25x` headroom):**
  - `(00, 05, 08)` train on `05`: `0.69 GB` download (264 files), `10k steps ≈ 53 min` (`ckpt=False`) / `70 min` (`ckpt=True`), `20k steps ≈ 106–139 min`. Caveat: `00 -> 05` is only `1.4x` node ratio.
  - `(00, 07, 09)` train on `07`: `1.17 GB` download (264 files), `10k steps ≈ 111 min` (`1.84 h`), `20k steps ≈ 221 min` (`3.69 h`) at `2.27 GiB` VRAM. Clean `2.4x -> 2.9x` geometric node separation (`7.6k / 18.0k / 52.1k`).
  - `(00, 08, 10)` train on `08`: `2.82 GB` download (264 files), `10k steps ≈ 171 min` (`2.85 h`), `20k steps ≈ 342 min` (`5.69 h`) at `3.53 GiB` VRAM. Widest `3.6x -> 6.6x` separation (`7.6k / 27.4k / 180.1k`).

### Verification commands (all exit `0`)

- `uv run python research\transolver-mesh-robustness\scripts\stage2_benchmark.py` -> exit `0`
- `uv run ruff check --fix` & `uv run ruff format` on all modified files -> exit `0`
- `uv run ty check --extra-search-path research\transolver-mesh-robustness\src ...` -> exit `0`
- `PYTHONPATH=research\transolver-mesh-robustness\src uv run --with pytest pytest -v research\transolver-mesh-robustness\tests` -> **18 passed**, exit `0`

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D014 | Enforce `torch.cuda.set_per_process_memory_fraction(0.80)` (`~12.7 GiB` cap) and use `bf16` autocast + `gradient_checkpointing=True` for training on the local Windows laptop GPU | Prevents WDDM VRAM thrashing/restarts observed on un-checkpointed level `08`; `gradient_checkpointing=True` is mathematically identical (`< 1e-5` verified) and cuts training VRAM by ~6x, allowing full-mesh training with zero node subsampling. | All local GPU training scripts; revisit only if hardware changes |
| D015 | Propose `(00, 07, 09)` (train on `07`, `96/16/40` cases, `10k-20k` steps) as the recommended primary triplet for user sign-off, with `(00, 08, 10)` as the wider/slower alternative | Balances clean geometric mesh separation (`7.6k / 18.0k / 52.1k`, ~`2.4x` and `2.9x`), modest storage (`1.17 GB`), low VRAM (`2.27 GiB`), and ~1.8-3.7 h single-seed training; avoids the small `1.4x` gap of `00->05`. | Pending user Stage 2 Gate approval |

### Next exact action

Obtain user approval on the Stage 2 Gate (3-level triplet, `96/16/40` split scale, and training step budget), then proceed to Stage 3 (deterministic NACA-grouped split manifest, subset download, and frozen `src/eval/` protocol).

## 2026-12-23 09:45 +05:30 - E006: Stage 2 Gate sign-off, Stage 3 NACA-grouped split, 264-file download and frozen evaluation protocol (Stage 3 PASS)

**Type:** split construction, data download, evaluation implementation and stage gate review.
**Stage and linked decisions:** Stage 2 Gate -> Stage 3 PASS; establishes D016.

### User Stage 2 Gate sign-off

- Approved triplet: **`("00", "07", "09")`** (`Coarse = 00`, `Medium/Train = 07`, `Finer = 09`).
- Approved split scale: **`96 train / 16 val / 40 test = 152 physical cases`**.
- Approved baseline training budget: **`10,000` optimizer steps** (`~208` full-mesh epochs at `bs=2`, `bf16`, `gradient_checkpointing=True`, `~1.8 h` estimated, `~2.27 GiB` VRAM).

### Split construction & subset download (`configs/stage3_split_manifest.json`)

- Implemented `src/data/splits.py`, `scripts/stage3_build_split_and_download.py`, and `tests/test_splits.py`.
- Deterministic split (`split_seed = 202603`) selected **152 distinct NACA shapes** from 999 eligible clean shapes (1 case per distinct `naca_code`), guaranteeing **zero case overlap, zero NACA-shape overlap, and zero pilot case/shape overlap** across `train`, `val`, and `test`:
  - `train`: 96 cases (46 4-digit / 50 5-digit), `Re 2.02-5.83M`, `AoA -4.54°..+13.99°`, `14` high-AoA (`>10°`).
  - `val`: 16 cases (8 / 8), `Re 2.35-5.80M`, `AoA -4.47°..+11.96°`, `3` high-AoA.
  - `test`: 40 cases (19 / 21), `Re 2.25-5.99M`, `AoA -4.61°..+13.49°`, `5` high-AoA.
- Downloaded and verified **264 / 264 HDF5 files** (`96 x {07}` + `56 x {00, 07, 09}` = `1,167,122,328` bytes = `1.167 GB`) at pinned rev `bd26bb81374b828cc35bc5b18a1bd5165148c9f3`. Every file opened cleanly via `load_airfoil_hdf5` with zero NaN/Inf, matching `on_surface` vs `aero_to_internal`, and valid `reference/{cd,cl}_openfoam`. Cached rerun reproduced `configs/stage3_split_manifest.json` byte-for-byte.

### Evaluation suite & frozen protocol (`src/eval/`, `configs/stage3_eval_protocol.json`)

- Implemented `src/eval/remapping.py` (CCW triangle orientation enforcement, native-triangulation `LinearTriInterpolator` onto `240x120` common fluid grid `[-1.9, 3.9] x [-1.4, 1.4]` masking exterior & airfoil hole, periodic surface arc-length interpolation onto `512` uniform points, and round-trip error diagnostics) and `src/eval/metrics.py` (fixed chord-scaled region masks `near_wall`, `wake`, `far_field`, Metric A native accuracy + loads, Metric B/C common-domain pairwise comparisons, and case-level aggregation).
- Real-pilot remapping & Metric C calibration on `00560`:
  - Identity remapping (`00560/00`): `100%` valid fraction, volume max abs err `1.455e-11` (`rel_l2 = 1.644e-15`), surface max abs err `0.0`.
  - CFD reference differences (Metric C, `28,573-28,574` shared fluid points): `00 vs 08`: `vol_rel_l2 = 1.709%`, `surf_rel_l2 = 1.651%`, `|dCd| = 9.46e-4`, `|dCl| = 1.16e-2`; `08 vs 10`: `vol_rel_l2 = 0.363%`, `surf_rel_l2 = 0.381%`, `|dCd| = 1.27e-4`, `|dCl| = 1.73e-3`.
- Froze complete protocol in `configs/stage3_eval_protocol.json`.

### Verification commands (all exit `0`)

- `uv run python research\transolver-mesh-robustness\scripts\stage3_build_split_and_download.py` -> exit `0` (264/264 verified; cached rerun byte-identical)
- `uv run ruff check --fix` & `uv run ruff format` on all Stage 3 files -> exit `0`
- `uv run ty check --extra-search-path research\transolver-mesh-robustness\src ...` -> exit `0`
- `PYTHONPATH=research\transolver-mesh-robustness\src uv run --with pytest pytest -v research\transolver-mesh-robustness\tests` -> **34 passed in 23.92s**, exit `0`

### Stage 3 gate evaluation

**PASS.** Zero case leakage, zero NACA-shape leakage, pilot cases/shapes permanently excluded, all 264 HDF5 files verified with SHA-256 checksums, normalization rule frozen to train level `07` only, and A/B/C metrics + tolerances frozen before training.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D016 | Freeze Stage 3 split (`split_seed=202603`, `96/16/40` across `152` distinct NACA shapes, triplet `(00, 07, 09)`, train level `07`, fixed conditioning `0.7`) and evaluation protocol (`configs/stage3_eval_protocol.json`) | Locks all data partitions, common query grids, physical masks, and primary/secondary metrics before any model training or candidate selection per PLAN Stage 3 Gate. | Stages 4-7; revisit only with explicit journal amendment and fresh holdout |

### Next exact action

Stage 4: implement `src/train/trainer.py` (with resume-safe periodic checkpointing, `OneCycleLR`, validation every 500 steps, best-val checkpoint selection, and machine-readable run record) and `scripts/stage4_train_baseline.py`, verify with unit tests, and execute the 10,000-step baseline training run on level `07` (`~1.8 h` estimated, `~2.27 GiB` VRAM).

## 2026-12-23 09:53 +05:30 - E007: Stage 4 baseline trainer implemented, startup bug fixed, and 10,000-step baseline run launched

**Type:** implementation, startup failure/remedy and experiment launch.
**Stage and linked decisions:** Stage 4; follows D010, D014, D016.

### Implementation & verification

- Created `src/train/trainer.py`, `scripts/stage4_train_baseline.py`, `tests/test_trainer.py`; updated `src/train/__init__.py`.
- Features: train-only `AirfoilNormalizer` fit (`normalizer.json`), `0.80` CUDA VRAM cap (D014), `bf16` autocast + `gradient_checkpointing=True`, `AdamW(wd=1e-8)` + `OneCycleLR(max_lr=3e-4, pct_start=0.05, div_factor=25, final_div_factor=1000)`, gradient clip `1.0`, full-mesh validation every `500` steps on `16` level-`07` val cases, atomic `latest_checkpoint.pt` + `best_checkpoint.pt` saves with `--resume` support, nonfinite fail-fast, automatic post-training best-checkpoint reload verification, and machine-readable `run_record.json` + `history.jsonl`.
- Verification: `uv run ruff check --fix`, `uv run ruff format`, `uv run ty check`, and `pytest` (`39/39` passed, including resume continuity, exact CPU same-budget replay, reload verification, and nonfinite handling) all exited `0`.

### Startup failure & remedy

- **Observed failure:** First launch (`stage4-baseline-seed43`) exited `1` at `trainer.py:395` with `ValueError: Expected a torch.device with a specified index or an integer, but got:cuda` inside `torch.cuda.set_per_process_memory_fraction`.
- **Remedy & verification:** Resolved unindexed CUDA devices to `torch.device("cuda", torch.cuda.current_device())` before CUDA memory calls; re-ran `ruff`, `ty`, and `test_trainer.py` (`5/5` passed, exit `0`); cleared incomplete pre-start directory (`normalizer.json` only) and relaunched as `stage4-baseline-seed43-r3`.

### Active training run

- **Command:** `uv run python research\transolver-mesh-robustness\scripts\stage4_train_baseline.py --run-id baseline_lvl07_seed43 --seed 43 --total-steps 10000 --eval-every 500 --log-every 100`
- **Status:** RUNNING (`shellId: stage4-baseline-seed43-r3`). Confirmed loaded 96 train / 16 val level-`07` meshes and reached `[train] step 100/10000 loss=1.95718` within ~70s.
- **Output directory:** `research/transolver-mesh-robustness/artifacts/stage4_baseline/baseline_lvl07_seed43/`.

### Next exact action

Prepare `scripts/stage5_evaluate_baseline.py` while `baseline_lvl07_seed43` trains; upon completion, inspect `run_record.json` / validation curve / reload verification, log Stage 4 completion, and run Stage 5 A/B/C evaluation (validation first, then confirmatory test).

## 2026-12-23 11:45 +05:30 - E008: Stage 4 baseline completed and Stage 5 A/B/C evaluation establishes reproducible cross-mesh sensitivity (Stages 4 & 5 PASS)

**Type:** completed experiment, evaluation and stage gate review.
**Stage and linked decisions:** Stage 4 PASS & Stage 5 PASS; establishes D017.

### Stage 4 baseline run record (`baseline_lvl07_seed43`)

- **Provenance:** git commit `d67a788d55d6658ce839c43fc1ea5aa36e95cc8b` (dirty worktree with Stage 4 trainer/script), dataset `psetinek/multi-fidelity-airfoil@bd26bb81374b828cc35bc5b18a1bd5165148c9f3`, `split_manifest_sha256=413a77aa...`, `eval_protocol_sha256=f34080ee...`, `seed=43`.
- **Setup:** Unchanged `AirfoilTransolver` (`9,298,869` params, `num_layers=12`, `hidden_dim=256`, `num_heads=8`, `slice_num=256`, `use_fidelity_cond=True`), trained on `96` level-`07` meshes (`fixed_fidelity=0.7`), `bs=2`, `bf16`, `gradient_checkpointing=True`, `0.80` VRAM cap, `AdamW` + `OneCycleLR(max_lr=3e-4)`, `10,000` steps.
- **Outcome:** `status="completed"`, `wall_clock_seconds=5643.6s` (`94.1 min`), `peak_vram_gib=2.622 GiB`, `best_step=10000`, `best_val_loss=0.288831` (smooth monotonic drop from `1.2469` at step 500), `reloaded_val_total_loss=0.288831` (`reload_abs_diff=0.0`).
- **Artifacts:** `artifacts/stage4_baseline/baseline_lvl07_seed43/{best_checkpoint.pt,latest_checkpoint.pt,normalizer.json,history.jsonl,run_record.json}`.

### Stage 5 evaluation pipeline & verification

- Implemented `scripts/stage5_evaluate_baseline.py` and CPU-only end-to-end test `tests/test_stage5_eval_script.py` (`ruff`, `ty`, `pytest` exit `0`; `40/40` tests passing across repo).
- Executed frozen evaluation (`fixed_fidelity=0.7`, train-level-07 `normalizer.json`, no retraining/renormalization):
  - `val` (`n=16` unseen NACA shapes x 3 levels): `169.2s`, exit `0`, saved to `artifacts/stage5_eval/baseline_lvl07_seed43/val/`.
  - `test` (`n=40` unseen NACA shapes x 3 levels): `791.7s`, exit `0`, saved to `artifacts/stage5_eval/baseline_lvl07_seed43/test/`.

### Observed Stage 5 evidence (case medians across unseen NACA shapes)

#### Metric A: Native-Reference Accuracy (each prediction vs CFD on its own mesh)

| Partition & Level | Vol (area-wt) rel L2 | Vol (unwt) rel L2 | Surf (arc-wt) rel L2 | Surf `wss_x` rel L2 | Near-wall | Wake | Far-field | `|dCd|` vs OF (`vs GT reint`) | `|dCl|` vs OF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val` `00` (coarse) | `0.3395` | `0.1738` | `0.0694` | `0.0860` | `0.1238` | `0.4331` | `0.3507` | `0.00412` (`0.00384`) | `0.0154` |
| `val` **`07` (train)** | **`0.2760`** | `0.1747` | **`0.0551`** | **`0.0471`** | **`0.1004`** | **`0.3983`** | **`0.2897`** | **`0.00141`** (`0.00145`) | `0.0242` |
| `val` `09` (finer) | `0.3348` | `0.2385` | `0.1001` | `0.0748` | `0.1406` | `0.4880` | `0.3490` | `0.00287` (`0.00291`) | `0.0369` |
| `test` `00` (coarse) | `0.2960` | `0.1840` | `0.0893` | `0.0900` | `0.1481` | `0.3856` | `0.3146` | `0.00597` (`0.00523`) | `0.0342` |
| `test` **`07` (train)** | **`0.2816`** | **`0.1767`** | **`0.0624`** | **`0.0537`** | **`0.1106`** | `0.4290` | **`0.2986`** | **`0.00285`** (`0.00304`) | **`0.0182`** |
| `test` `09` (finer) | `0.3172` | `0.2105` | `0.0782` | `0.0703` | `0.1455` | `0.5146` | `0.3218` | `0.00437` (`0.00434`) | `0.0237` |

#### Metric B (Pred Cross-Mesh Diff) vs Metric C (CFD Reference Floor) on Common Domain

| Partition & Pair | B Vol rel L2 (`p` / `u_x`) | C Vol rel L2 (`p` / `u_x`) | B/C Vol Ratio | B Surf rel L2 | C Surf rel L2 | B `|dCd|` / C `|dCd|` | B `|dCl|` / C `|dCl|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val` `00 vs 07` | `0.2334` (`0.2446` / `0.0135`) | `0.0097` (`0.0128` / `0.0017`) | **24.0x** | `0.0616` | `0.0139` | `0.00286` / `0.00079` | `0.0322` / `0.0035` |
| `val` `07 vs 09` | `0.1696` (`0.1770` / `0.0109`) | `0.0033` (`0.0039` / `0.0006`) | **52.0x** | `0.0434` | `0.0036` | `0.00202` / `0.00010` | `0.0145` / `0.0012` |
| `val` `00 vs 09` | `0.3107` (`0.3651` / `0.0179`) | `0.0121` (`0.0155` / `0.0021`) | **25.7x** | `0.0940` | `0.0169` | `0.00487` / `0.00064` | `0.0368` / `0.0043` |
| `test` `00 vs 07` | `0.2009` (`0.2205` / `0.0139`) | `0.0106` (`0.0132` / `0.0016`) | **19.0x** | `0.0626` | `0.0142` | `0.00480` / `0.00073` | `0.0282` / `0.0041` |
| `test` `07 vs 09` | `0.1517` (`0.1587` / `0.0112`) | `0.0034` (`0.0037` / `0.0006`) | **44.9x** | `0.0380` | `0.0040` | `0.00258` / `0.00012` | `0.0169` / `0.0011` |
| `test` `00 vs 09` | `0.2712` (`0.2909` / `0.0178`) | `0.0127` (`0.0165` / `0.0020`) | **21.4x** | `0.0855` | `0.0178` | `0.00688` / `0.00087` | `0.0407` / `0.0047` |

- **Separate `vs_finer_ref_09` (`test` medians):** `Pred 00 vs CFD 09` = `0.2574` vol / `0.0864` surf; `Pred 07 vs CFD 09` = `0.2579` vol / `0.0602` surf; `Pred 09 vs CFD 09` = `0.2970` vol / `0.0778` surf — querying on the finer `09` mesh actively worsens agreement with `CFD 09` compared to querying on `07`!

### Interpretation & Stage 5 Gate evaluation

**PASS — reproducible, bidirectional cross-mesh weakness established.**
1. Both `val` (`n=16`) and confirmatory `test` (`n=40`) show a consistent V-shaped native accuracy degradation away from training mesh `07` (`07 -> 00` AND `07 -> 09`).
2. Cross-mesh prediction inconsistency (`Metric B`) exceeds the CFD reference floor (`Metric C`) by **19x–52x** in volume fields (dominated by pressure `p`: `15.9–36.5%` vs `0.4–1.6%` in CFD), **4.4x–12x** on the surface, and **6.6x–22x** in `|dCd|` / `|dCl|`.
3. Integrated loads (`|dCd|` 1.53x–2.09x worse on `test`, 2.04x–2.92x worse on `val`, matching against both OpenFOAM and same-mesh reintegrated GT) degrade significantly more than unweighted volume field errors suggest.
4. Representative error plots show global banding and pressure shifts across meshes, consistent with unweighted point-average slice pooling in `PhysicsAttention` shifting when node-density distribution changes across levels (`near_wall` holds ~53–58% of nodes on only `0.48%` of fluid area).

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D017 | Advance to Stage 6 (select one isolated evidence-driven hypothesis) based on the reproducible Stage 5 baseline weakness; keep `test` (`n=40`) reserved strictly for confirmatory evaluation of the frozen Stage 7 candidate while using `val` (`n=16`) for screening | Stage 5 established a 19x-52x B/C inconsistency gap and 1.5x-2.9x load degradation across meshes on both `val` and `test` with zero pipeline bugs. | Stage 6-7 protocol |

### Next exact action

Stage 6: confirm ONE isolated evidence-driven intervention (top candidate from Stage 5 evidence: **H1 — geometry-derived nodal area-quadrature weighting in `PhysicsAttention` slice pooling**, vs **H2 — physically area-weighted training loss**), lock its falsification test and acceptance criteria on `val`, and proceed to Stage 7.

## 2026-12-25 08:31 +05:30 - E009: Stage 6 zero-training causal probes isolate two root causes on validation (`n=16`, zero `test` exposure)

**Type:** causal diagnostic probing (zero retraining) and hypothesis narrowing.
**Stage and linked decisions:** Stage 6; preserves `test` isolation per D008/D017.

### Question and why this action

Before retraining any candidate architecture, mathematically decompose and
causally isolate which mechanism(s) inside the frozen Stage 4 baseline
(`baseline_lvl07_seed43`) drive the 19x-52x cross-mesh inconsistency (`Metric B/C`)
and 1.5x-2.9x load degradation observed in Stage 5.

### Method & verification

- Created `scripts/stage6_diagnostic_probes.py` and CPU unit tests `tests/test_stage6_probes.py`.
- Executed on CUDA (`bf16`, fixed `fidelity_raw=0.7`, train-07 normalizer unchanged, `val` `n=16` ONLY; runtime `179.92s`, peak `1.116 GiB` allocated).
- Exact sanity checks: `07` tracing and `07` self-injection reproduced baseline physical outputs with **max abs diff = 0.0** across all 16 cases; baseline A/B numbers matched Stage 5 `val` identically.
- Tool exit codes: CUDA probe run `0`, `ruff check --fix` `0`, `ruff format` `0`, `ty check` `0`, `pytest` (`3 passed`) `0`.
- Artifacts: `artifacts/stage6_probes/{stage6_probe_report.json, stage6_probe_summary.md, probe1_frozen_slice_counterfactual.png, probe2_3_slice_drift_and_density.png, probe5_pressure_dc_and_coord_sensitivity.png}`.

### Quantitative findings (case medians across 16 `val` cases)

1. **Probe 1 (Frozen-Slice Counterfactual — injecting `att_07` at all 12 layers into `00` and `09`):**
   - **Metric B reductions:**
     - `|dCd|`: `-92.3%` (`00_vs_07`: `0.00286 -> 0.00022`, below CFD floor `0.00079`), `-91.4%` (`07_vs_09`: `0.00202 -> 0.00017`), `-97.4%` (`00_vs_09`: `0.00487 -> 0.00013`).
     - `|dCl|`: `-96.7%` (`00_vs_07`), `-94.8%` (`07_vs_09`), `-94.3%` (`00_vs_09`: `0.0368 -> 0.0021`).
     - Surface rel L2: `-69.8%` (`00_vs_07`), `-66.4%` (`07_vs_09`), `-79.0%` (`00_vs_09`: `0.0940 -> 0.0198`, near CFD floor `0.0169`).
     - Volume rel L2: `-44.6%` (`00_vs_07`: `0.2334 -> 0.1293`), `-41.0%` (`07_vs_09`: `0.1696 -> 0.1001`), `-55.5%` (`00_vs_09`: `0.3107 -> 0.1383`).
   - **Metric A V-shape completely eliminated:**
     - `00` native vol rel L2: `0.3395 -> 0.2733` (vs `07` `0.2760`); surf: `0.0694 -> 0.0558`; `|dCd|`: `0.00412 -> 0.00127` (`3.25x` better).
     - `09` native vol rel L2: `0.3348 -> 0.2737` (vs `07` `0.2760`); surf: `0.1001 -> 0.0561`; `|dCd|`: `0.00287 -> 0.00161` (vs `07` `0.00141`).
2. **Probe 2 (Node-Density Shift & Layer-by-Layer Slice Drift):**
   - `near_wall` node fraction shifts monotonically (`52.5% -> 55.4% -> 58.3%` on only `0.53%` of fluid area); `wake` drops (`21.8% -> 19.8% -> 16.5%`); `on_surface` drops (`1.71% -> 1.18% -> 0.78%`); median `sdf` halves (`0.0389 -> 0.0288 -> 0.0202`).
   - Post-SDPA slice drift starts at Layer 0 (`0.172` for `00`, `0.095` for `09`) and compounds ~2.5x-3.5x through depth (peaking at Layer 8 `0.605` / Layer 11 `0.428` for `00`, and `0.280` / `0.267` for `09`).
3. **Probe 3 (Raw Node Count `N` vs Spatial Density `rho_M(x)` on `09 -> N_07`):**
   - `09_full` (`52k`) vs `09_uniform` (`18k = N_07`, same `rho_09`): virtually identical (`0.0721` vs `0.0731` vol rel L2; Layer-11 drift `0.1720` vs `0.1721`) -> **raw node count `N` ruled out**.
   - `09_density_matched` (`18k`, matched `rho_07`): cuts Layer-11 slice drift by `-44%` (`0.1721 -> 0.0964`) and mean vol diff by `-30%` (`0.0923 -> 0.0646`).
   - `09_nearest_to_07` (`18k`, median spacing `0.0020` chord): cuts Layer-11 drift by `-92%` (`0.1721 -> 0.0135`) and vol diff by `-57%` (`0.0731 -> 0.0316`).
4. **Probe 4 (Outer Crinkled Bounding Box):**
   - **Ruled out:** only `0.68%` of `00` nodes (`0.0%` of `09`) fall outside `train-07`'s normalization box; clipping `00` to `07`'s box slightly increased `00_vs_07` vol rel L2 (`0.2334 -> 0.2350`).
5. **Probe 5 (Pressure DC Offset, Coordinate Sensitivity & Loss Bias):**
   - **DC pressure offset:** systematic monotonic bias across levels (`00: -2.9 -> 07: +3.3 -> 09: +8.5 m^2/s^2`), explaining `10.7-21.5%` of cross-mesh squared pressure error (partial contributor; ~80% is spatially varying).
   - **High-frequency coordinate sensitivity (`coord_scale=1000`):** perturbing `07` coords by `sigma=0.005` chord (smaller than actual `07<->09` median nearest-node spacing of `0.0065` in wake and `0.0094` in far-field) produces `11.7%` vol / `13.4%` pressure / `21.1%` surface rel L2 (`sigma=0.01`: `21.0%` vol / `22.5%` pressure). Explains the ~10-14% residual volume Metric B left even after freezing slices!
   - **Loss-weighting bias on `07`:** `near_wall` receives `55.4%` of unweighted training-loss nodes on `0.53%` of fluid area, leaving `wake` (`0.713` pressure rel L2) and `far_field` (`0.374`) under-weighted.

### Causal synthesis & proposed Stage 7 direction

- **Primary Root Cause #1 (Slice-Pooling Density Shift):** Proven by Probes 1–3 to cause 100% of the Metric A cross-mesh V-shape, 91–97% of load inconsistency, 66–79% of surface inconsistency, and 41–55% of volume inconsistency. Directly targeted by **H1: Geometry-derived nodal area-quadrature weighting in `PhysicsAttention` slice pooling** (`zero` extra parameters, negligible overhead).
- **Secondary Root Cause #2 (High-Frequency Coordinate Aliasing at `coord_scale=1000`):** Proven by Probes 1 & 5b to cause the remaining ~10–14% volume Metric B in wake/far-field where mesh spacing is `0.006–0.01` chord. Retained as isolated follow-up **H2 (`coord_scale` reduction)** if H1 leaves volume Metric B elevated.

### Next exact action

Obtain user confirmation on Stage 6 Gate to lock **H1** (isolated nodal area-quadrature weighting in `PhysicsAttention` slice pooling, with predeclared validation acceptance criteria) and proceed to Stage 7 implementation & matched training (`seed=43`, `10,000` steps, level `07`).

## 2026-12-25 08:52 +05:30 - E010: Stage 6 Gate LOCKED for isolated H1 with `fp32` precision guardrail, `07` non-regression guardrails and sequential Stage 7A–9 roadmap

**Type:** protocol lock and stage gate decision (documentation only; no code or training run yet).
**Stage and linked decisions:** Stage 6 Gate PASS -> Stage 7A ready; establishes D018.

### Locked isolated intervention (H1)

- **Single change:** In `TransolverAttention` slice pooling, replace unweighted node averaging with geometry-derived nodal area-quadrature weighting using `nodal_area_weights(coords, connectivity)` (normalized per mesh to sum to `1.0`), guarded behind `TransolverConfig.use_area_quadrature: bool = False` so the unchanged Stage 4 baseline remains 100% reproducible:
  `s_g = sum_i(a_i * w_{i,g} * phi(h_i)) / (sum_i(a_i * w_{i,g}) + eps)`
  with deslicing (`einsum(att, slice_weights, ...)`) unchanged.
- **Numerical precision guardrail:** Because C-grid nodal areas span 6–8 orders of magnitude from `y_h ~ 1e-6 m` at the wall to far-field cells (normalized wall-node areas reach `~5e-12` to `6e-11`), accumulate both pooling numerator and denominator strictly in **`fp32`** using `denom.clamp_min(1e-15)` (updated from `1e-8`, which would damp localized wall slices) before casting `slice_att` back to working dtype (`bf16`). Precompute and cache normalized nodal areas on CPU dataset load (`0.0` on padded nodes).
- **Stage 7A `val` checklist:** Report all three Metric B pairs (`00_vs_07`, `07_vs_09`, `00_vs_09`) and include `07 |dCl|_of` (`0.0242`) alongside `|dCd|_of` in the `>10%` non-regression check.
- **Everything else held strictly frozen to Stage 4 baseline (`baseline_lvl07_seed43`):** `coord_scale=1000`, `AirfoilRelL2Loss`, `96` train / `16` val level-`07` meshes, `fixed_fidelity=0.7`, `bs=2`, `bf16` autocast, `gradient_checkpointing=True`, `0.80` VRAM cap, `AdamW + OneCycleLR(max_lr=3e-4)`, `10,000` steps, `seed=43`.

### Predeclared Stage 7A `val` (`n=16`) acceptance & non-regression guardrails

Anchored to Stage 5 `val` medians of `baseline_lvl07_seed43` and Probe 1 counterfactual bounds:

1. **Cross-mesh robustness targets (`val` medians):**
   - `Metric B` (`00_vs_09` & `07_vs_09`): `>= 50%` reduction on loads (`|dCd|`, `|dCl|`) and surface rel L2; `>= 30%` reduction on volume rel L2 (realistic expectation `~0.10–0.14` since `coord_scale=1000` remains unchanged).
   - `Metric A` V-shape: substantial flattening/removal of native accuracy degradation on `00` and `09` relative to `07`.
2. **In-distribution `07` non-regression guardrails (`val` medians):**
   - Baseline `07` anchors: `vol_w = 0.2760`, `near_wall = 0.1004`, `surf_w = 0.0551`, `wss_x = 0.0471`, `|dCd|_of = 0.00141`, `|dCl|_of = 0.0242`.
   - Flag any **`> +10%` regression** on `07` (`vol_w`, `near_wall`, `surf_w`, `wss_x`, or `|dCd|_of`) as an explicit **accuracy-vs-consistency trade-off** (testing the physical risk that shifting `near_wall` pooling weight from `55.4%` node fraction to `0.53%` area fraction starves wall-layer capacity).
3. **Confirmatory `test` (`n=40`) isolation:** Strictly untouched during Stage 7A and all screening/branching.

### Sequential Stage 7A -> Stage 9 execution roadmap

1. **Stage 7A (Single-seed H1 screen, `val` only):** Implement H1 + unit tests (quadrature invariance under triangle splitting, `fp32` precision across 1e-7..1e0 areas, padding isolation, gradient finiteness, baseline parity) -> pass `ruff`, `ty`, `pytest` -> train `h1_quadrature_lvl07_seed43` (`10,000` steps, ~95 min) -> evaluate **ONLY on `val` (`n=16`)** -> **STOP at Decision Gate**.
2. **Stage 7A Decision Gate (strictly driven by `val` results):**
   - **Branch A (Clean pass):** Decide between testing isolated **H2 (`coord_scale` reduction, `H1 + H2`, `seed=43`, `val` only)** to attack residual ~10–14% volume Metric B, OR proceeding directly to Step 3.
   - **Branch B (Mixed trade-off — Metric B improves, `07` `near_wall`/`wss`/`|dCd|` regresses `>10%`):** Stop, log honestly, run zero-training `val` diagnostic on H1 checkpoint to inspect slice allocation before proposing any targeted remedy (e.g., separate surface/volume weighting or standalone H2).
   - **Branch C (Negative/collapse):** Stop, log honestly, diagnose `history.jsonl` / slice drift / area dynamic range on `val`.
3. **Stage 7B (Multi-seed `val` confirmation — only after Branch A locks):** Train 2 additional independent seeds (`44`, `45`) of the winning frozen configuration under matched protocol, confirm reproducibility on `val` (`n=16`), then **freeze completely**.
4. **Stage 7C (Single confirmatory `test` evaluation):** Run the frozen winning candidate across all confirmed seeds **once** on reserved `test` (`n=40`) against `baseline_lvl07_seed43`.
5. **Stage 8 (Bounded extensions, only if justified by Stage 7C & budget):** Alternate training level (`00` or `09`), high-AoA/geometry extremes, or separate compute-matched comparators (area-weighted loss / multi-mesh training).
6. **Stage 9 (Final research package):** Standalone report, reproducible manifests/checkpoints, per-case metrics, compute accounting, and honest record of negative/mixed findings.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D018 | Lock Stage 6 Gate on isolated H1 (`use_area_quadrature=True` with `fp32` normalized-area pooling) with predeclared `val` acceptance targets, `07` `>10%` non-regression guardrails, and mandatory STOP-and-branch gate after single-seed `val` screen (`seed=43`) | Enforces one-variable-at-a-time causal clarity, protects against `bf16` underflow on tiny near-wall cells, explicitly guards against the `55.4% -> 0.53%` near-wall capacity trade-off, and preserves untouched `test` (`n=40`) until multi-seed `val` confirmation completes. | Stage 7A–7C execution; branch after 7A `val` evidence |

### Next exact action

Upon user go-ahead, execute **Stage 7A**: implement isolated H1 + unit tests via parallel subagents, pass `ruff`/`ty`/`pytest`, train `h1_quadrature_lvl07_seed43` (`10,000` steps, ~95 min), evaluate ONLY on `val` (`n=16`), and stop at the Branch A/B/C decision gate.

## 2026-12-25 09:11 +05:30 - E011: Stage 7A isolated H1 implemented, verified (`51/51` tests) and single-seed training launched (`h1_quadrature_lvl07_seed43`)

**Type:** implementation, verification and experiment launch.
**Stage and linked decisions:** Stage 7A; executes D018 (with `quadrature_eps=1e-15` precision fix).

### Implementation & verification

- **Model (`src/models/transolver.py`, `tests/test_models.py`):** Added `use_area_quadrature: bool = False` and `quadrature_eps: float = 1e-15` to `TransolverConfig` and `TransolverAttention` (`9,298,869` trainable params exact — 0 extra params). When enabled, accumulates slice-pooling numerator and denominator strictly in `fp32` using `denom.clamp_min(1e-15)` with strict padding masking, keeping deslicing and baseline (`False`) path bit-for-bit untouched. Verified in unit tests: `fp32` vs `fp64` match down to `a_i = 1e-12` alongside `1e-2`, exact invariance under 4x element splitting (`< 1e-5`), `0.0` padding safety against `1e9` padded weights, and `gradient_checkpointing=True` parity.
- **Data, trainer & eval plumbing (`src/data/dataset.py`, `src/train/trainer.py`, `scripts/stage4_train_baseline.py`, `scripts/stage5_evaluate_baseline.py`, `scripts/stage6_diagnostic_probes.py`):** Precomputed/cached normalized CPU `area_weights` (`0.0` on padded nodes), wired `--use-area-quadrature` / `--quadrature-eps` CLI flags, auto-detected `use_area_quadrature` in Stage 5 evaluator while preserving full legacy Stage 4 checkpoint compatibility, and updated `_traced_attention` signature in Stage 6 probe script.
- **Verification:** `uv run ruff check --fix`, `uv run ruff format`, `uv run ty check`, and full `pytest` suite (**51/51 passed**) all exited `0`.

### Active training run

- **Command:** `uv run python research\transolver-mesh-robustness\scripts\stage4_train_baseline.py --run-id h1_quadrature_lvl07_seed43 --seed 43 --total-steps 10000 --eval-every 500 --log-every 100 --use-area-quadrature --quadrature-eps 1e-15 --out-dir research\transolver-mesh-robustness\artifacts\stage7_h1\h1_quadrature_lvl07_seed43`
- **Status:** RUNNING (`shellId: stage7a-h1-seed43`). Confirmed clean GPU startup (`[train] step 100/10000 loss=1.95735`, matching baseline initial scale).
- **Output directory:** `research/transolver-mesh-robustness/artifacts/stage7_h1/h1_quadrature_lvl07_seed43/`.

### Next exact action

Wait for `stage7a-h1-seed43` completion (~95 min), verify `run_record.json` & reload check, evaluate **ONLY on `val` (`n=16`)** across `(00, 07, 09)`, compare against `baseline_lvl07_seed43` on all 3 Metric B pairs and `07` non-regression guardrails, and STOP at the Branch A/B/C decision gate.

## 2026-12-25 10:55 +05:30 - E012: Stage 7A isolated H1 completed -> Branch C (NEGATIVE RESULT) on `val` (`n=16`, zero `test` exposure)

**Type:** completed experiment, negative result and stage gate STOP.
**Stage and linked decisions:** Stage 7A Branch C STOP; establishes D019.

### Run record (`h1_quadrature_lvl07_seed43`)

- **Provenance:** git commit `d3bf68e43a0c70b27ba11b1e7a27e026a495b97b` (dirty with Stage 7A H1), matched `split_manifest_sha256=413a77aa...`, `eval_protocol_sha256=f34080ee...`, `seed=43`, `use_area_quadrature=True`, `quadrature_eps=1e-15`, `9,298,869` params (0 extra).
- **Training outcome:** `status="completed"`, `wall_clock_seconds=6220.2s` (`103.7 min`), `peak_vram_gib=2.622 GiB`, `best_step=10000`, `best_val_loss=0.445729` (vs baseline `0.288831`, `+54.3%`), `reload_abs_diff=0.0`.
- **Evaluation:** Executed `stage5_evaluate_baseline.py` **ONLY on `val` (`n=16`)** (`202.0s`, exit `0`) -> `artifacts/stage7_h1/h1_quadrature_lvl07_seed43/eval_val/`. Confirmatory `test` (`n=40`) remains strictly untouched.

### Observed Stage 7A `val` (`n=16`) results vs. `baseline_lvl07_seed43` (case medians)

#### Metric A (Native-Reference Accuracy)

| Level | `vol_w` (Base -> H1) | `surf_w` (Base -> H1) | `wss_x` (Base -> H1) | `near_wall` (Base -> H1) | `wake` (Base -> H1) | `|dCd|_of` (Base -> H1) | `|dCl|_of` (Base -> H1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `00` | `0.3395 -> 0.6779` (`+99.6%`) | `0.0694 -> 0.2040` (`+193.7%`) | `0.0860 -> 0.1594` (`+85.4%`) | `0.1238 -> 0.3361` (`+171.4%`) | `0.4331 -> 0.8962` (`+106.9%`) | `0.00412 -> 0.00376` (`-8.9%`) | `0.0154 -> 0.0721` (`+367.6%`) |
| **`07`** | `0.2760 -> 0.4918` (`+78.2%`) | `0.0551 -> 0.0909` (`+65.1%`) | `0.0471 -> 0.0727` (`+54.2%`) | `0.1004 -> 0.1554` (`+54.8%`) | `0.3983 -> 0.5551` (`+39.4%`) | `0.00141 -> 0.00284` (`+102.1%`) | `0.0242 -> 0.0393` (`+62.4%`) |
| `09` | `0.3348 -> 0.5383` (`+60.8%`) | `0.1001 -> 0.2649` (`+164.6%`) | `0.0748 -> 0.1496` (`+99.9%`) | `0.1406 -> 0.2496` (`+77.5%`) | `0.4880 -> 0.6715` (`+37.6%`) | `0.00287 -> 0.00604` (`+110.4%`) | `0.0369 -> 0.0787` (`+113.4%`) |

#### Metric B (Cross-Mesh Prediction Consistency) vs. Metric C (CFD Reference Floor)

| Pair | `vol` (Base -> H1) [CFD C] | `p` (Base -> H1) | `u_x` (Base -> H1) | `surf` (Base -> H1) [CFD C] | `|dCd|` (Base -> H1) [CFD C] | `|dCl|` (Base -> H1) [CFD C] |
| --- | --- | --- | --- | --- | --- | --- |
| `00_vs_07` | `0.2334 -> 0.5353` (`+129.4%`) [`0.0097`] | `0.2446 -> 0.6974` (`+185.2%`) | `0.0135 -> 0.0542` (`+301.6%`) | `0.0616 -> 0.2217` (`+259.8%`) [`0.0139`] | `0.00286 -> 0.00323` (`+13.0%`) [`0.00079`] | `0.0322 -> 0.0944` (`+193.1%`) [`0.0035`] |
| `07_vs_09` | `0.1697 -> 0.3773` (`+122.4%`) [`0.0033`] | `0.1770 -> 0.4153` (`+134.6%`) | `0.0109 -> 0.0339` (`+211.6%`) | `0.0434 -> 0.2022` (`+366.2%`) [`0.0036`] | `0.00202 -> 0.00522` (`+158.4%`) [`0.00010`] | `0.0145 -> 0.0674` (`+363.8%`) [`0.0012`] |
| `00_vs_09` | `0.3107 -> 0.4185` (`+34.7%`) [`0.0121`] | `0.3651 -> 0.4766` (`+30.6%`) | `0.0179 -> 0.0572` (`+219.9%`) | `0.0940 -> 0.1510` (`+60.7%`) [`0.0169`] | `0.00487 -> 0.00324` (`-33.5%`) [`0.00064`] | `0.0368 -> 0.0763` (`+107.2%`) [`0.0043`] |

### Suspected causes (to verify on `val` before any new training run)

1. **`10^8x` area dynamic range starves boundary-layer slice formation and gradients:** Near-wall nodes carry `0.53%` of fluid area (`a_i ~ 1e-11`), while far-field cells carry `84.1%` of fluid area (`a_i ~ 1e-2`). At initialization when `slice_weights` are nearly uniform, ~100 largest far-field cells dominate every slice token and starve near-wall/surface nodes of slice representation and gradient signal (consistent with `+54%` to `+102%` degradation across every `07` metric).
2. **Crinkled outer-boundary area shift (`19.93 -> 17.96 -> 16.62 m^2` across `00/07/09`):** Because `postprocessing_parallel.py` used `crinkle=True`, the largest cells in the entire mesh sit on the outer boundary whose realized total area varies by ~20% across levels. Under unweighted pooling those cells are only `0.68%` of nodes (Probe 4), whereas under raw area-quadrature pooling they carry ~15–20% of the entire global slice mass — amplifying cross-mesh slice drift instead of reducing it!

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D019 | Classify raw physical area-quadrature slice pooling (H1) as a **Branch C negative result** and STOP (no multi-seed `44, 45`, no `test` evaluation) | Failed both cross-mesh Metric B (`+35%` to `+366%` worse on nearly every metric) and `07` non-regression guardrails (`+54%` to `+102%` worse). Preserves compute budget and untouched `test` (`n=40`) per D018. | H1 rejected as formulated; diagnose on `val` before selecting next isolated intervention |

### Next exact action

Present Branch C results and suspected failure mechanisms to the user; await decision between (a) fast zero-training `val` diagnostic on `h1_quadrature_lvl07_seed43` to confirm the outer-crinkled-area + near-wall-starvation causes, (b) isolated H2 (`coord_scale` reduction on unchanged baseline `use_area_quadrature=False`), or (c) pause/merge.

## 2026-12-25 11:16 +05:30 - E013: Stage 7A Branch C zero-training `val` diagnostic & Fourier wavelength audit

**Type:** causal failure diagnosis and analytical parameter audit (zero training, `val` `n=16` only, zero `test` exposure).
**Stage and linked decisions:** Stage 7A Branch C diagnosis (follows D019).

### Scripts, artifacts & verification

- Created `scripts/stage7a_diagnose_h1.py`, `tests/test_stage7a_diag.py`, and `scripts/stage7a_fourier_and_quadrature_audit.py`.
- Artifacts: `artifacts/stage7_h1/h1_quadrature_lvl07_seed43/diag_val/{h1_diagnostic_report.json, h1_diagnostic_summary.md, fourier_and_quadrature_math.json}`.
- Verification (all exit `0`): CUDA diagnostic (`227.68s`), CPU audit (`0.70s`), `ruff check --fix`, `ruff format`, `ty check` (with explicit search paths), `pytest` (`3 passed`, including H1 hook parity in `fp32` and `bf16`).

### Proven findings on H1 failure (`val` `n=16`, case medians)

1. **Area concentration & Kish effective sample size (`gamma = 1.0`):**
   - `Kish N_eff / N`: `5.66%` (`00`: `439 / 7,690`), `6.67%` (`07`: `1,206 / 18,119`), `5.97%` (`09`: `3,112 / 52,286`).
   - Dynamic range `max(a_i)/min(a_i)`: `3.46e7` (`00`), `1.44e8` (`07`), `1.28e9` (`09`).
   - `on_surface` area share: `8.60e-7` (`00`), `3.78e-7` (`07`), `1.69e-7` (`09`); `near_wall`: `0.48%–0.55%`; `far_field`: `83.6%–85.4%`; `outer_fringe_nominal` (outside `[-2,4]x[-1.5,1.5]`): `21.24%` (`00`) -> `15.09%` (`07`) -> `9.99%` (`09`).
2. **PROVEN TRUE CAUSE — Layer-0 worked (12x drift drop), but `10^8x` area imbalance caused catastrophic deep-layer slice collapse (`7–13` nodes/slice):**
   - **Layer 0 post-SDPA slice drift:** Baseline `0.1720` (`00_vs_07`) / `0.0945` (`09_vs_07`) -> **H1 `0.0149` (-91%) / `0.0072` (-92%)**. Area quadrature eliminated input-layer density drift by 12x as mathematically predicted!
   - **Deep layers (L3–L11) slice collapse:** Under raw `gamma=1.0`, H1 directed **`87.43%`** of layer-mean pooling mass on `07` to `far_field` (vs `18.33%` baseline), starving `near_wall` (`7.02%` vs `72.35%`; only `3.41%` of slices `>50%` near-wall vs `84.65%` baseline) and `on_surface` (`7.5e-5` vs `1.69%`). To fight far-field dominance against the unweighted wall/volume loss, `slice_proj` collapsed onto razor-sharp subsets of **`6.8` (`00`), `13.5` (`07`), `23.6` (`09`) effective nodes per slice at Layer 6** (vs `4,840 / 10,962 / 31,206` in baseline!), causing high-variance sampling instability that exploded post-SDPA slice drift from `0.015` (L0) to **`1.15–1.19` (L6)** and **`0.64–0.74` (L11)**!
3. **DISPROVED SUSPECT — Outer crinkled boundary masking did NOT fix H1:**
   - Masking out `outer_fringe_nominal` (`[-2,4]x[-1.5,1.5]`) at inference left H1's Metric B volume rel L2 essentially unchanged (`00_vs_07`: `0.533 -> 0.560`, `07_vs_09`: `0.375 -> 0.396`, `00_vs_09`: `0.413 -> 0.400`), proving the damage is internal deep-layer slice collapse rather than outer-fringe inference mismatch.

### Analytical Fourier spectrum & bounded quadrature audit (`normalizer.json`: `L_x = 7.078`, `L_y = 3.699` chord)

1. **`ContinuousSincosEmbed` physical wavelengths (`32` bands/axis, `max_wavelength=10000`):**
   - `coord_scale = 1000` (baseline): `lambda_min = 0.0222` (`x`) / `0.0116` (`y`) chord -> `y` has aliased bands (`< 0.013 / 0.0188` chord), with max phase jumps of **`3.52 rad` (wake `dx=0.0065`) and `5.08 rad` (far-field `dx=0.0094`)** (> `pi`, full phase aliasing!).
   - `coord_scale = 20`: `lambda_min = 1.11` (`x`) / `0.58` (`y`) chord -> **far too coarse** for `~0.01–0.02` chord leading-edge geometry (eliminates `20` as a naive guess!).
   - **`coord_scale = 250–500` (physical Nyquist sweet spot):** `250` gives `lambda_min = 0.089` (`x`) / `0.046` (`y`), `0` aliased bands, max phase jump `0.88–1.27 rad`; `500` gives `lambda_min = 0.044` (`x`) / `0.023` (`y`) (resolving `0.011` chord half-wavelength), `0` aliased bands, max phase jump `1.76–2.54 rad`.
2. **Bounded quadrature alternatives (no `10^8x` collapse):**
   - Power-law `gamma = 0.25`: `Kish N_eff/N = 54.4%`, `near_wall = 22.6%`, `wake = 25.6%`, `far_field = 52.0%`, `00<->09` drift `5.0%` (modest).
   - **Region-balanced pooling** (equal `1/3` weight per physical region `near_wall / wake / far_field`, uniform within region): **`0.00%` regional weight-share drift** across `00/07/09` AND **`Kish N_eff/N = 82.7%`** (zero node starvation, zero outer-crinkle distortion).

### Next exact action

Present verified E013 findings to the user and obtain approval for the next isolated Stage 7 candidate (`seed=43`, `val`-only `n=16` screen): either **H2 (`coord_scale = 250` or `350` on unchanged baseline)** or **H3 (region-balanced `1/3` slice pooling achieving `0.00%` regional drift at `Kish = 82.7%`)**.

## 2026-12-25 14:57 +05:30 - E014: Approach A/B/C Layer-0 measure audit (`val` CPU) & Stage 7B isolated H2 (`coord_scale=250.0`) launched

**Type:** analytical/Layer-0 measure comparison, CLI plumbing and experiment launch.
**Stage and linked decisions:** Stage 7B; establishes D020.

### Approach A vs B vs C measure comparison (`val` `n=16`, CPU `float32`, zero `test` exposure)

- Created and ran `scripts/stage7b_measure_comparison.py` (`22.0s`, exit `0`, `ruff`/`ty` exit `0`) -> `artifacts/stage7_h1/h1_quadrature_lvl07_seed43/diag_val/measure_comparison_val.json`.
- Evaluated 21 slice-pooling measures on `00/07/09` and measured zero-training Layer-0 post-SDPA slice drift on frozen `baseline_lvl07_seed43` (case medians, Level `07` stats):

| Measure | `Neff/N` (`07`) | DynRng (`07`) | `NW` % | `on_surface` | `Fringe` % | `L0 Drift 00v07` | `L0 Drift 09v07` | `L0 Neff_g` (`07`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`1/N`) | `1.000` | `1.00e+00` | `55.38` | `1.18e-2` | `2.34` | `0.1858` | `0.0953` | `1073.7` |
| H1 (raw `a_i`) | `0.067` | `1.44e+08` | `0.53` | `3.78e-7` | `15.09` | `0.1017` | `0.0607` | `172.5` |
| Approach B (`a^0.25`) | `0.544` | `1.09e+02` | `22.56` | `1.50e-3` | `6.23` | `0.1334` | `0.0718` | `875.0` |
| Approach C (region `1/3`) | `0.827` | `2.80e+00` | `33.33` | `7.07e-3` | `3.32` | `0.1802` | `0.0957` | `1061.3` |
| **Approach A (`beta=1.0, delta=1e-4`)** | **`0.325`** | **`7.33e+03`** | **`37.97`** | **`2.36e-3`** | **`4.00`** | **`0.0391`** | **`0.0183`** | **`835.7`** |
| **Approach A (`beta=1.25, delta=5e-3`)** | **`0.319`** | `8.44e+04` | **`37.56`** | `1.58e-4` | **`2.90`** | **`0.0309`** | **`0.0139`** | `600.1` |

- **Key mathematical finding:** Approach C (`region 1/3`) fails Layer-0 slice invariance (`0.1802 / 0.0957`, virtually identical to baseline) because intra-region wall-normal grading remains unweighted; Approach B (`a^0.25`) only partially reduces drift (`0.1334 / 0.0718`) because it is nonlinear in `dA`. **Approach A (`a_i (sdf_i + 1e-4)^-1.0`)** retains exact continuum-measure linearity in `dA` while cutting dynamic range by `20,000x`, restoring `near_wall` (`38.0%`) and `on_surface` (`2.36e-3`) mass, preserving `L0 Neff_g = 835.7`, and cutting Layer-0 drift **5x** vs baseline.

### Stage 7B isolated H2 (`coord_scale = 250.0`) plumbing & launch

- Exposed `coord_scale: float = 1000.0` in `src/train/trainer.py` and `--coord-scale` in `scripts/stage4_train_baseline.py`; verified `stage5_evaluate_baseline.py` restores `coord_scale` from `best_checkpoint.pt`; added tests in `tests/test_trainer.py` (`12/12` passed, `ruff`/`ty` exit `0`).
- **Command:** `uv run python research\transolver-mesh-robustness\scripts\stage4_train_baseline.py --run-id h2_coordscale250_lvl07_seed43 --seed 43 --total-steps 10000 --eval-every 500 --log-every 100 --coord-scale 250.0 --out-dir research\transolver-mesh-robustness\artifacts\stage7_h2\h2_coordscale250_lvl07_seed43`
- **Status:** RUNNING (`shellId: stage7b-h2-seed43`), `use_area_quadrature=False`, all other hyperparameters identical to `baseline_lvl07_seed43`.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D020 | Run isolated **H2 (`coord_scale = 250.0`, `use_area_quadrature=False`, `seed=43`, `val`-only screen)** now, and lock **Approach A (`a_i (sdf_i + 1e-4)^-1.0`)** as the mathematically selected H3 candidate (eliminating Approaches B and C) | E013 proved `coord_scale=250` sits cleanly in the unaliased Nyquist window with zero slice-collapse risk; E014 proved Approach A cuts L0 drift 5x while keeping `DynRng=7.3e3` and `NW=38%`, whereas B & C fail L0 invariance. | Stage 7B (`H2`) -> `val` screen gate -> decide whether to test isolated `H3` or `H2 + H3` |

### Next exact action

Wait for `stage7b-h2-seed43` completion (~95 min), verify `run_record.json` & reload check, evaluate **ONLY on `val` (`n=16`)** across `(00, 07, 09)`, compare against `baseline_lvl07_seed43`, and STOP at the decision gate before any H3, multi-seed, or `test` run.

## 2026-12-25 16:40 +05:30 - E015: Stage 7B isolated H2 (`coord_scale=250.0`) completed -> Branch B (MIXED RESULT) on `val` (`n=16`, zero `test` exposure)

**Type:** completed experiment, mixed trade-off result and stage gate STOP.
**Stage and linked decisions:** Stage 7B Branch B STOP; establishes D021.

### Run record (`h2_coordscale250_lvl07_seed43`)

- **Provenance:** git commit `26d08f070b88d971a09e56a9c660b7e9aee2745c` (dirty with `--coord-scale`), matched `split_manifest_sha256=413a77aa...`, `eval_protocol_sha256=f34080ee...`, `seed=43`, `coord_scale=250.0`, `use_area_quadrature=False`, `9,298,869` params (0 extra).
- **Training outcome:** `status="completed"`, `wall_clock_seconds=5807.4s` (`96.8 min`), `peak_vram_gib=2.622 GiB`, `best_step=10000`, `best_val_loss=0.290786` (vs baseline `0.288831`, `+0.68%`), `reload_abs_diff=0.0`.
- **Evaluation:** Executed `stage5_evaluate_baseline.py` **ONLY on `val` (`n=16`)** (`189.3s`, exit `0`) -> `artifacts/stage7_h2/h2_coordscale250_lvl07_seed43/eval_val/`. Confirmatory `test` (`n=40`) remains strictly untouched.

### Observed Stage 7B `val` (`n=16`) results vs. `baseline_lvl07_seed43` (case medians)

#### Metric A (Native-Reference Accuracy)

| Level | `vol_w` (Base -> H2) | `surf_w` (Base -> H2) | `wss_x` (Base -> H2) | `near_wall` (Base -> H2) | `wake` (Base -> H2) | `|dCd|_of` (Base -> H2) | `|dCl|_of` (Base -> H2) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `00` | `0.3395 -> 0.3125` (`-8.0%`) | `0.0694 -> 0.1012` (`+45.8%`) | `0.0860 -> 0.0895` (`+4.1%`) | `0.1238 -> 0.1395` (`+12.6%`) | `0.4331 -> 0.4192` (`-3.2%`) | `0.00412 -> 0.00568` (`+37.9%`) | `0.0154 -> 0.0207` (`+34.1%`) |
| **`07`** | `0.2760 -> 0.2913` (`+5.5%`) | `0.0551 -> 0.0609` (`+10.6%`) | `0.0471 -> 0.0490` (`+4.0%`) | `0.1004 -> 0.1073` (`+6.9%`) | `0.3983 -> 0.4859` (`+22.0%`) | `0.00141 -> 0.00168` (`+19.4%`) | `0.0242 -> 0.0230` (`-4.9%`) |
| `09` | `0.3348 -> 0.3165` (`-5.5%`) | `0.1001 -> 0.0820` (`-18.0%`) | `0.0748 -> 0.0705` (`-5.8%`) | `0.1406 -> 0.1332` (`-5.3%`) | `0.4880 -> 0.4898` (`+0.4%`) | `0.00287 -> 0.00630` (`+119.4%`) | `0.0369 -> 0.0263` (`-28.6%`) |

#### Metric B (Cross-Mesh Prediction Consistency) vs. Metric C (CFD Floor)

| Pair | `vol` (Base -> H2) [CFD C] | `p` (Base -> H2) | `u_x` (Base -> H2) | `surf` (Base -> H2) [CFD C] | `|dCd|` (Base -> H2) [CFD C] | `|dCl|` (Base -> H2) [CFD C] |
| --- | --- | --- | --- | --- | --- | --- |
| `00_vs_07` | `0.2334 -> 0.1767` (`-24.3%`) [`0.0097`] | `0.2446 -> 0.2115` (`-13.5%`) | `0.0135 -> 0.0196` (`+45.5%`) | `0.0616 -> 0.0800` (`+29.8%`) [`0.0139`] | `0.00286 -> 0.00536` (`+87.5%`) [`0.00079`] | `0.0322 -> 0.0292` (`-9.4%`) [`0.0035`] |
| `07_vs_09` | `0.1697 -> 0.1260` (`-25.7%`) [`0.0033`] | `0.1770 -> 0.1457` (`-17.7%`) | `0.0109 -> 0.0170` (`+56.5%`) | `0.0434 -> 0.0465` (`+7.2%`) [`0.0036`] | `0.00202 -> 0.00420` (`+108.1%`) [`0.00010`] | `0.0145 -> 0.0102` (`-29.9%`) [`0.0012`] |
| `00_vs_09` | `0.3107 -> 0.2314` (`-25.5%`) [`0.0121`] | `0.3651 -> 0.2700` (`-26.0%`) | `0.0179 -> 0.0335` (`+87.0%`) | `0.0940 -> 0.1160` (`+23.4%`) [`0.0169`] | `0.00487 -> 0.01049` (`+115.4%`) [`0.00064`] | `0.0368 -> 0.0276` (`-25.2%`) [`0.0043`] |

### Interpretation

- **Confirmed causal mechanism:** Removing `coord_scale=1000` Fourier aliasing cleanly cuts cross-mesh **volume** inconsistency by **-24% to -26%** across all 3 pairs and cuts `|dCl|` inconsistency by **-9% to -30%**, while improving `00`/`09` native volume accuracy (`-8.0%` / `-5.5%`).
- **Why it is Branch B (mixed, not standalone pass):** Two factors: (i) `coord_scale=250` leaves non-local `PhysicsAttention` slice-pooling density drift untouched (which Probe 1 proved drives 91–97% of load and 66–79% of surface inconsistency); and (ii) `coord_scale=250` has `lambda_min_x = 0.089` chord (0 bands `<= 0.04` chord), slightly blunting leading-edge pressure-drag cancellation (`07 surf_w +10.6%`, `07 |dCd|_of +19.4%`, `|dCd|` Metric B `+88%..+115%`).

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D021 | Classify isolated H2 (`coord_scale=250.0`) as a **Branch B mixed result** and STOP before multi-seed or `test`; retain `coord_scale=1000` (or test `500` later) while prioritizing isolated **H3 (`a_i (sdf_i + 1e-4)^-1.0`)** to address Root Cause #1 (slice-pooling density drift) | H2 proved the -25% volume anti-aliasing gain predicted by Probe 5b, but crossed `07` `>10%` guardrails on `surf_w` (`+10.6%`) and `|dCd|_of` (`+19.4%`) and worsened `|dCd|` Metric B because slice-density drift remains unaddressed. | Stage 7B closed; awaiting user approval to launch isolated H3 (`beta=1.0, delta=1e-4`) |

### Next exact action

Obtain user approval to implement and screen isolated **H3 (`mu_i = a_i * (sdf_i + 1e-4)^-1.0` in `PhysicsAttention`, `coord_scale=1000`, `seed=43`, `val`-only `n=16` screen)** — or pause to review/merge first.

## 2026-12-25 18:24 +05:30 - E016: Stage 7C Gate LOCKED for isolated H3 (Approach A `sdf`-compensated area quadrature)

**Type:** protocol lock and stage gate decision (clean git baseline `bd4a5c1`).
**Stage and linked decisions:** Stage 7C Gate PASS -> Stage 7C implementation; establishes D022.

### Locked isolated intervention (H3 — Approach A)

- **Single change:** In `PhysicsAttention` slice pooling (`use_area_quadrature=True`, `quadrature_eps=1e-15`, `fp32` numerator/denominator accumulation, unchanged deslicing), replace raw area weights `a_i` with the mesh-independent change-of-measure weights selected in E014:
  `mu_i = a_i * (max(sdf_i, 0.0) + delta)^(-beta)` with `beta = 1.0`, `delta = 1e-4`, normalized per mesh in `float64` to `sum(mu_i) = 1.0` and cached on CPU (`0.0` on padded nodes).
- **Backwards compatibility:** Controlled via `quadrature_sdf_beta: float = 0.0` and `quadrature_sdf_delta: float = 1e-4` (default `beta=0.0` preserves Stage 4 baseline, H1, and H2 checkpoints bit-for-bit).
- **Everything else strictly frozen to Stage 4 baseline (`baseline_lvl07_seed43`):** `coord_scale = 1000.0`, `AirfoilRelL2Loss`, `96` train / `16` val level-`07` meshes, `fixed_fidelity = 0.7`, `bs = 2`, `bf16` autocast, `gradient_checkpointing = True`, `0.80` VRAM cap, `AdamW + OneCycleLR(max_lr=3e-4)`, `10,000` steps, `seed = 43`.
- **Predeclared `val` (`n=16`) acceptance & `>10%` `07` non-regression guardrails:** Same as D018 (all 3 Metric B pairs `00_vs_07`, `07_vs_09`, `00_vs_09`; `07` anchors `vol_w=0.2760`, `near_wall=0.1004`, `surf_w=0.0551`, `wss_x=0.0471`, `|dCd|_of=0.00141`, `|dCl|_of=0.0242`). Confirmatory `test` (`n=40`) stays strictly untouched; hard STOP at Branch A/B/C gate after single-seed `val` screen.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D022 | Lock Stage 7C Gate on isolated **H3 (`mu_i = a_i * (sdf_i + 1e-4)^-1.0`, `coord_scale=1000.0`, `seed=43`, `val`-only screen)** | E014 proved Approach A cuts Layer-0 drift 5x vs baseline (`0.1858->0.0391`) while restoring `near_wall` (`38.0%`) / `on_surface` (`2.36e-3`) and reducing dynamic range 20,000x vs H1 (`7.33e3`), eliminating deep-layer collapse risk without heuristic region boxes. | Stage 7C single-seed `val` screen -> STOP at Branch A/B/C gate |

### Next exact action

Implement and unit-test H3 via parallel subagents (`ruff`, `ty`, full `pytest`), train `h3_sdf_quadrature_lvl07_seed43` (`10,000` steps, ~95 min), evaluate ONLY on `val` (`n=16`), and stop at the Branch A/B/C gate.

## 2026-12-25 18:33 +05:30 - E017: Stage 7C isolated H3 implemented, verified (`70/70` tests) and single-seed training launched (`h3_sdf_quadrature_lvl07_seed43`)

**Type:** implementation, verification and experiment launch.
**Stage and linked decisions:** Stage 7C; executes D022.

### Implementation & verification

- **Physics & dataset (`src/physics/quadrature.py`, `src/physics/__init__.py`, `src/data/dataset.py`):** Added `sdf_compensated_area_weights(coords, connectivity, sdf, beta=1.0, delta=1e-4)` (`beta=0.0` fast path returns `nodal_area_weights`), cached `float64`-normalized `float32` CPU `node_weights` in `AirfoilMeshDataset` with `0.0` padding.
- **Trainer & eval (`src/train/trainer.py`, `scripts/stage4_train_baseline.py`, `scripts/stage5_evaluate_baseline.py`):** Added `quadrature_sdf_beta: float = 0.0` and `quadrature_sdf_delta: float = 1e-4` with strict validation (`beta > 0` requires `use_area_quadrature=True`), CLI flags `--quadrature-sdf-beta` / `--quadrature-sdf-delta`, checkpoint persistence, and automatic Stage 5 detection & provenance logging (preserving Stage 4/H1/H2 checkpoint compatibility).
- **Verification:** `uv run ruff check --fix`, `uv run ruff format`, `uv run ty check`, and full `pytest` suite (**70/70 passed**, including element-splitting invariance at shared `sdf`, `fp32` vs `fp64` accuracy with `clamp_min(1e-15)`, padding isolation, and Stage 5 end-to-end smoke test) all exited `0`.

### Active training run

- **Command:** `uv run python research\transolver-mesh-robustness\scripts\stage4_train_baseline.py --run-id h3_sdf_quadrature_lvl07_seed43 --seed 43 --total-steps 10000 --eval-every 500 --log-every 100 --coord-scale 1000.0 --use-area-quadrature --quadrature-eps 1e-15 --quadrature-sdf-beta 1.0 --quadrature-sdf-delta 1e-4 --out-dir research\transolver-mesh-robustness\artifacts\stage7_h3\h3_sdf_quadrature_lvl07_seed43`
- **Status:** RUNNING (`shellId: stage7c-h3-seed43`). Confirmed clean CUDA startup (`[train] step 100/10000 loss=1.95731`).
- **Output directory:** `research/transolver-mesh-robustness/artifacts/stage7_h3/h3_sdf_quadrature_lvl07_seed43/`.

### Next exact action

Wait for `stage7c-h3-seed43` completion (~95-100 min), inspect `run_record.json` & reload check, evaluate **ONLY on `val` (`n=16`)** across `(00, 07, 09)`, compare against `baseline_lvl07_seed43` on all 3 Metric B pairs and `07` non-regression guardrails, and STOP at the Branch A/B/C decision gate.

## 2026-12-25 20:25 +05:30 - E018: Stage 7C isolated H3 (`sdf`-compensated quadrature) completed -> **Branch A PASS** on `val` (`n=16`, zero `test` exposure)

**Type:** completed experiment, major positive result and stage gate review.
**Stage and linked decisions:** Stage 7C Branch A PASS; establishes D023.

### Run record (`h3_sdf_quadrature_lvl07_seed43`)

- **Provenance:** git commit `bd4a5c1b77491c99d6928a54fc3e35c5264dc01a` (dirty with Stage 7C H3), matched `split_manifest_sha256=413a77aa...`, `eval_protocol_sha256=f34080ee...`, `seed=43`, `coord_scale=1000.0`, `use_area_quadrature=True`, `quadrature_eps=1e-15`, `quadrature_sdf_beta=1.0`, `quadrature_sdf_delta=1e-4`, `9,298,869` params (0 extra).
- **Training outcome:** `status="completed"`, `wall_clock_seconds=6331.1s` (`105.5 min`), `peak_vram_gib=2.622 GiB`, `best_step=10000`, `best_val_loss=0.296524` (vs baseline `0.288831`, `+2.66%`; vs H1 collapsed `0.445729`), `reload_abs_diff=0.0`.
- **Evaluation:** Executed `stage5_evaluate_baseline.py` **ONLY on `val` (`n=16`)** (`263.4s`, exit `0`) -> `artifacts/stage7_h3/h3_sdf_quadrature_lvl07_seed43/eval_val/`. Confirmatory `test` (`n=40`) remains strictly untouched.

### Observed Stage 7C `val` (`n=16`) results vs. `baseline_lvl07_seed43` (case medians)

#### Metric A (Native-Reference Accuracy — cross-mesh V-shape completely eliminated)

| Level | `vol_w` (Base -> H3) | `surf_w` (Base -> H3) | `wss_x` (Base -> H3) | `near_wall` (Base -> H3) | `wake` (Base -> H3) | `|dCd|_of` (Base -> H3) | `|dCl|_of` (Base -> H3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `00` | `0.3395 -> 0.2924` (**`-13.9%`**) | `0.0694 -> 0.0686` (`-1.3%`) | `0.0860 -> 0.0627` (**`-27.1%`**) | `0.1238 -> 0.1064` (**`-14.1%`**) | `0.4331 -> 0.4750` (`+9.7%`) | `0.00412 -> 0.00176` (**`-57.2%`**) | `0.0154 -> 0.0187` (`+21.0%`) |
| **`07`** | `0.2760 -> 0.2952` (`+7.0%`, PASS) | `0.0551 -> 0.0652` (`+18.3%`, flagged) | `0.0471 -> 0.0465` (`-1.4%`, PASS) | `0.1004 -> 0.1029` (`+2.5%`, PASS) | `0.3983 -> 0.4766` (`+19.7%`) | `0.00141 -> 0.00154` (`+9.3%`, PASS) | `0.0242 -> 0.0180` (**`-25.6%`**, PASS) |
| `09` | `0.3348 -> 0.2970` (**`-11.3%`**) | `0.1001 -> 0.0603` (**`-39.7%`**) | `0.0748 -> 0.0575` (**`-23.2%`**) | `0.1406 -> 0.1022` (**`-27.3%`**) | `0.4880 -> 0.4863` (`-0.4%`) | `0.00287 -> 0.00172` (**`-40.2%`**) | `0.0369 -> 0.0202` (**`-45.2%`**) |

#### Metric B (Cross-Mesh Prediction Consistency — matches Probe 1 oracle bound!)

| Pair | `vol` (Base -> H3) [CFD C] | `p` (Base -> H3) | `surf` (Base -> H3) [CFD C] | `wss_x` (Base -> H3) | `|dCd|` (Base -> H3) [CFD C] | `|dCl|` (Base -> H3) [CFD C] |
| --- | --- | --- | --- | --- | --- | --- |
| `00_vs_07` | `0.2334 -> 0.1248` (**`-46.5%`**) [`0.0097`] | `-47.9%` | `0.0616 -> 0.0244` (**`-60.4%`**) [`0.0139`] | **`-70.7%`** | `0.00286 -> 0.00069` (**`-75.9%`**) [`0.00079`] | `0.0322 -> 0.00585` (**`-81.8%`**) [`0.0035`] |
| `07_vs_09` | `0.1697 -> 0.0997` (**`-41.2%`**) [`0.0033`] | `-42.3%` | `0.0434 -> 0.0167` (**`-61.5%`**) [`0.0036`] | **`-66.5%`** | `0.00202 -> 0.00025` (**`-87.5%`**) [`0.00010`] | `0.0145 -> 0.00232` (**`-84.1%`**) [`0.0012`] |
| `00_vs_09` | `0.3107 -> 0.1354` (**`-56.4%`**) [`0.0121`] | `-61.9%` | `0.0940 -> 0.0266` (**`-71.7%`**) [`0.0169`] | **`-78.1%`** | `0.00487 -> 0.00065` (**`-86.7%`**) [`0.00064`] | `0.0368 -> 0.00633` (**`-82.8%`**) [`0.0043`] |

- **`vs_finer_ref_09` (`val` medians):** `Pred 09 vs CFD 09` improved `-10.1%` vol (`0.3136 -> 0.2818`) and `-40.2%` surf (`0.0998 -> 0.0596`); `Pred 00 vs CFD 09` improved `-11.4%` vol.

### Interpretation & guardrail accounting

- **Every predeclared cross-mesh target was exceeded:** Volume Metric B (`-41.2%` to `-56.4%`, hitting `0.0997–0.1354`, matching Probe 1's frozen-slice oracle `0.1001–0.1383`!), Surface Metric B (`-60.4%` to `-71.7%`), and Load Metric B (`-75.9%` to `-87.5%`, bringing `|dCd|` consistency to the CFD reference floor `0.00065 vs 0.00064`!).
- **Metric A V-shape completely eliminated:** `vol_w` (`0.2924 / 0.2952 / 0.2970`), `near_wall` (`0.1064 / 0.1029 / 0.1022`), and `|dCd|_of` (`0.00176 / 0.00154 / 0.00172`) are now flat across `00 / 07 / 09`.
- **Non-regression guardrails on `07`:** 5 of 6 passed (`vol_w +7.0%`, `near_wall +2.5%`, `wss_x -1.4%`, `|dCd|_of +9.3%`, `|dCl|_of -25.6%`). `07 surf_w` (`0.0551 -> 0.0652`, `+18.3%`) is honestly flagged (note `09 surf_w = 0.0603` is lower than `07`, indicating single-seed variance on `n=16` should be checked in multi-seed confirmation).

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D023 | Classify isolated **H3 (`mu_i = a_i * (sdf_i + 1e-4)^-1.0`, `coord_scale=1000.0`)** as **Branch A PASS** on `val` (`n=16`), stopping before multi-seed or confirmatory `test` per D018/D022 | Achieved oracle-level cross-mesh consistency (`-41%..-88%` across all Metric B channels, reaching CFD floor on `|dCd|`), flattened the Metric A V-shape across `00/07/09`, and avoided H1's deep-layer collapse with zero extra parameters. | Awaiting user choice between multi-seed confirmation of H3 (`seeds 44, 45`) vs testing `H3 + coord_scale=500` on `val` first |

### Next exact action

Present E018 Branch A results to the user and obtain decision: (1) multi-seed `val` confirmation of isolated H3 (`seeds 44, 45`) -> freeze -> single confirmatory `test` (`n=40`), (2) single-seed `val` screen of `H3 + coord_scale=500`, or (3) pause to review H3 plots and commit/merge E016–E018.

## 2026-12-25 21:18 +05:30 - E019: Post-H3 zero-training validation X-ray, symmetric-alias audit and 33-case exploratory OOD evaluation (consolidated)

**Type:** zero-training validation diagnostics, split-integrity audit and exploratory OOD cohort evaluation (consolidates post-commit `791e218` diagnostics; zero new training, zero H3 `test` evaluation).
**Stage and linked decisions:** Post-Stage 7C exploratory diagnostics; establishes D024.

### Boundaries & verified provenance

- User deferred H3 seeds `44, 45` and confirmatory `test` (`n=40`) evaluation, treating `h3_sdf_quadrature_lvl07_seed43` (`best_checkpoint.pt` SHA-256 `debda5778709791b6d8f90b6325811d037906156405803689c9c19f40668b6bc`) as the frozen working checkpoint for zero-training diagnostics toward geometry and operating-condition generalization.
- Core frozen SHA-256s unchanged: `metadata.csv` (`ba82969e...`), `stage3_split_manifest.json` (`413a77aa...`), `stage3_eval_protocol.json` (`f34080ee...`), `normalizer.json` (`de4762d3...`, byte-identical between Baseline and H3).
- Scripts & tests added (all passing `ruff`, `ty`, and `pytest`): `scripts/{stage7c_xray_h3.py, stage7c_surface_arcs.py, stage7c_slice_map.py, stage7c_continuation.py, screen_exploratory_cfd.py, evaluate_exploratory_ood.py}` and matching `tests/test_*.py`.

### 1. H3 Validation X-Ray (`n=16`, `00/07/09`, `xray_h3_seed43.json` & `slice_map_07_09_top10_seed43_continued.json`)

- **Mixed-unit metric critique:** Because kinematic `p` is ~100x numerically larger than `wss`, the upstream-style mixed-unit `surf_w` score was `>=99.95%` pressure. On paired nondimensional wall pressure (`RMSE / (0.5 * U_inf^2)`), H3 improved **10/16** `val` cases (`paired median -0.00198`, while marginal median shifted `0.02750 -> 0.03549`) and improved both `wss_x` (`0.04713 -> 0.04647`) and `wss_y` (`0.07988 -> 0.07172`).
- **Residual cross-mesh pressure error is 99%+ spatial:** `07_vs_09` DC pressure share is only `0.215%` (volume) and `1.050%` (surface arc) (`xray_replay_detail_seed43_continued.json`, SHA-256 `ec8157ff...`).
- **Full Layer `0..11` post-SDPA slice drift & Kish `N_eff` (`val` case medians ? zero deep-layer collapse):**

| Layer | `00_vs_07` Drift | `09_vs_07` Drift | Kish `00 / 07 / 09` | `07` Mass `nw / wake / far` | `on_surface` (`00 / 07 / 09`) |
| --- | ---: | ---: | --- | --- | --- |
| **L0** | `0.0572` | `0.0242` | `271 / 708 / 2313` | `82.6% / 1.2% / 16.1%` | `1.75% / 0.72% / 0.30%` |
| **L1** | `0.0099` | `0.0054` | `1108 / 3186 / 9763` | `52.9% / 6.0% / 41.3%` | `1.75% / 0.76% / 0.33%` |
| **L2** | `0.0108` | `0.0085` | `1945 / 5441 / 16213` | `40.3% / 9.3% / 50.4%` | `0.63% / 0.26% / 0.11%` |
| **L3** | `0.0160` | `0.0078` | `332 / 1029 / 3598` | `87.4% / 0.8% / 11.7%` | `1.35% / 0.54% / 0.22%` |
| **L4** | `0.0270` | `0.0116` | `388 / 1324 / 4675` | `82.4% / 1.1% / 16.6%` | `1.01% / 0.39% / 0.16%` |
| **L5** | `0.0614` | `0.0205` | `355 / 1540 / 5808` | `92.2% / 0.7% / 7.1%` | `2.89% / 1.09% / 0.44%` |
| **L6** | `0.0482` | `0.0138` | `713 / 2287 / 7713` | `79.3% / 2.5% / 18.2%` | `3.41% / 1.35% / 0.56%` |
| **L7** | `0.0531` | `0.0173` | `456 / 1679 / 5946` | `93.0% / 0.6% / 6.4%` | `3.42% / 1.42% / 0.60%` |
| **L8** | `0.0344` | `0.0157` | `894 / 2665 / 9126` | `69.3% / 2.4% / 28.2%` | `1.07% / 0.42% / 0.17%` |
| **L9** | `0.0256` | `0.0123` | `1166 / 3326 / 10956` | `62.2% / 3.2% / 34.6%` | `0.95% / 0.38% / 0.16%` |
| **L10** | `0.0313` | `0.0126` | `804 / 2336 / 7712` | `76.7% / 1.3% / 22.0%` | `1.35% / 0.53% / 0.22%` |
| **L11** | `0.0663` | `0.0273` | `1045 / 3085 / 10055` | `67.6% / 3.4% / 29.1%` | `1.27% / 0.51% / 0.21%` |
| **Mean** | **`0.0415`** | **`0.0153`** | **`773 / 2312 / 7600`** | **`73.4% / 2.8% / 23.9%`** | **`2.12% / 0.85% / 0.35%`** |

- **Top-10 worst-drifting slices (`07_vs_09`, `slice_map_07_09_top10_seed43_continued.json`, SHA-256 `edeff7bd...`):**
  - Pooled medians across 160 top-10 slots: **L0** (`24.9%` of layer sq drift) sits at forward near-wall `c07=(+0.153, +0.015)`, `nw=96.8%, wake=0.0%, far=3.2%, surf=0.54%->0.22%`; **L6** (`2.1%` of drift) sits at `c07=(+0.231, -0.015)`, `nw=99.7%, surf=2.01%->0.83%`; **L11** (`27.1%` of drift) concentrates in **Head 0 leading-edge/surface slices** (`c07=(+0.122, -0.005)`, `nw=92.4%`, with recurring surface-heavy slices `H0 S0/S175/S218/S198/S197` at `x=0.001..0.065` carrying `22%?56%` `on_surface` mass that halves from `07 -> 09` because `a_i * delta^-1` shrinks with wall-normal cell height `y_h`).

### 2. Symmetric-Profile Alias Discovery in Frozen Stage 3 Split

- Zero-prefix NACA 4-/5-digit codes with zero camber produce **identical** airfoil polylines in the upstream generator (`0.0` float64 boundary distance, identical undirected wall segments on `07`). Four canonical aliases cross frozen partitions (`0` test HDF5s read):
  - `symmetric:10`: train `00708` (`07010`) <-> `val` **`00246`** (`0410`)
  - `symmetric:11`: train `00428` (`06111`), `01179` (`0411`) <-> `test` **`01718`** (`04111`)
  - `symmetric:12`: train `00477` (`04012`) <-> `val` **`00076`** (`0212`)
  - `symmetric:16`: train `01382` (`07116`) <-> `val` **`01278`** (`04016`)
- Excluding the 3 `val` aliases (`n=13`): H3's cross-mesh gains remain equally strong, and `07` native surface marginal median flips to an improvement (`0.07881 -> 0.07025`). Future confirmatory unseen-shape claims should group by canonical geometry, not raw NACA string.

### 3. Complete 5-Cohort Exploratory OOD Evaluation (`n=33`, `99` files, `481.0 MB`, `exploratory_ood_seed43_v1_continuation/summary.json`, SHA-256 `c640bf41...`)

- Selected 33 shape-disjoint unused cases (excluding all train/val/test/pilot shapes and 3 symmetric aliases) from `1,371` eligible unused cases (`Re/U_inf ? 64523?64525`, so Re and `U_inf` are collinear): `controls` (`n=6`, 0 flagged), `high_aoa` (`>12.25?`, `n=10`, 4 CFD-flagged: `00919, 01867, 00478, 01723`), `high_re` (`>5.71M`, `n=5`, 0 flagged), `low_re` (`<2.14M`, `n=4`, 0 flagged), `thick` (`>=19%`, `n=8`, 2 flagged: `00085, 00652`).
- High-C CFD flag criteria (`07_vs_09`): `vol_rel_l2 >= 0.05`, `surf_rel_l2 >= 0.05`, `|dCd| >= 0.005`, or `|dCl| >= 0.05`.
- All values below are **case medians** of nondimensional RMSE (`u / U_inf`, `p / (0.5 U_inf^2)`, `wss / (0.5 U_inf^2)`) and OpenFOAM `|dCd|, |dCl|`, formatted `Base -> H3` (`improved/n` in parentheses):

#### Metric A on Level `07` (Native Accuracy)

| Cohort (`n`) | `vol u_x` | `vol u_y` | `vol p` | `surf p` | `wss_x` | `wss_y` | `\|dCd\|` | `\|dCl\|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `controls` (6) | `.0251 -> .0281` (1/6) | `.0150 -> .0144` (2/6) | `.0293 -> .0265` (4/6) | `.0301 -> .0300` (3/6) | `.00018 -> .00019` (2/6) | `.00011 -> .00013` (3/6) | `.00104 -> .00301` (1/6) | `.0154 -> .0115` (3/6) |
| `high_aoa all` (10) | `.0494 -> .0511` (3/10) | `.0410 -> .0413` (5/10) | `.0701 -> .0761` (3/10) | `.0992 -> .1059` (2/10) | `.00034 -> .00033` (6/10) | `.00039 -> .00033` (7/10) | `.00875 -> .00481` (4/10) | `.0604 -> .0885` (4/10) |
| `high_aoa unflg` (6) | `.0486 -> .0503` (1/6) | `.0397 -> .0408` (1/6) | `.0669 -> .0710` (1/6) | `.0699 -> .0779` (1/6) | `.00034 -> .00031` (4/6) | `.00035 -> .00030` (4/6) | `.00875 -> .00813` (3/6) | `.0473 -> .0623` (3/6) |
| `high_re` (5) | `.0329 -> .0306` (1/5) | `.0264 -> .0275` (2/5) | `.0461 -> .0476` (1/5) | `.0790 -> .0928` (3/5) | `.00024 -> .00026` (3/5) | `.00037 -> .00040` (4/5) | `.01119 -> .01506` (2/5) | `.0640 -> .0302` (3/5) |
| `low_re` (4) | `.0290 -> .0450` (0/4) | `.0139 -> .0159` (0/4) | `.0207 -> .0212` (2/4) | `.0359 -> .0382` (2/4) | `.00037 -> .00044` (0/4) | `.00020 -> .00018` (2/4) | `.00255 -> .00170` (2/4) | `.0072 -> .0284` (1/4) |
| `thick all` (8) | `.0251 -> .0279` (0/8) | `.0174 -> .0165` (3/8) | `.0278 -> .0270` (3/8) | `.0449 -> .0460` (5/8) | `.00024 -> .00025` (4/8) | `.00013 -> .00014` (5/8) | `.00303 -> .00281` (3/8) | `.0290 -> .0239` (3/8) |
| `thick unflg` (6) | `.0251 -> .0279` (0/6) | `.0166 -> .0162` (2/6) | `.0273 -> .0261` (3/6) | `.0443 -> .0431` (4/6) | `.00024 -> .00024` (3/6) | `.00013 -> .00011` (4/6) | `.00083 -> .00272` (2/6) | `.0283 -> .0206` (3/6) |

#### Metric B (`07_vs_09` Cross-Mesh Consistency) vs. CFD Floor `[C]` ? H3 improves **33/33** cases on `u_y, p, surf p, wss_x, wss_y`

| Cohort (`n`) | `vol u_x` `[C]` | `vol u_y` `[C]` | `vol p` `[C]` | `surf p` `[C]` | `wss_x` `[C]` | `\|dCd\|` `[C]` | `\|dCl\|` `[C]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `controls` (6) | `.0112 -> .0115` `[.0005]` | `.0084 -> .0046` `[.0002]` | `.0112 -> .0100` `[.0003]` | `.0138 -> .0073` `[.0015]` | `.00009 -> .00004` `[.00021]` | `.00171 -> .00027` `[.00010]` | `.0113 -> .0014` `[.0014]` |
| `high_aoa` (10) | `.0162 -> .0130` `[.0028]` | `.0174 -> .0107` `[.0008]` | `.0431 -> .0247` `[.0014]` | `.0732 -> .0256` `[.0106]` | `.00034 -> .00011` `[.00025]` | `.00410 -> .00097` `[.00058]` | `.0416 -> .0041` `[.0072]` |
| `high_re` (5) | `.0119 -> .0092` `[.0008]` | `.0124 -> .0068` `[.0003]` | `.0231 -> .0147` `[.0004]` | `.0407 -> .0149` `[.0027]` | `.00016 -> .00006` `[.00022]` | `.00381 -> .00045` `[.00017]` | `.0230 -> .0016` `[.0013]` |
| `low_re` (4) | `.0148 -> .0193` `[.0004]` | `.0083 -> .0062` `[.0001]` | `.0174 -> .0095` `[.0002]` | `.0277 -> .0060` `[.0011]` | `.00018 -> .00004` `[.00020]` | `.00230 -> .00021` `[.00001]` | `.0283 -> .0022` `[.0006]` |
| `thick` (8) | `.0107 -> .0114` `[.0016]` | `.0093 -> .0053` `[.0010]` | `.0143 -> .0098` `[.0014]` | `.0200 -> .0094` `[.0040]` | `.00012 -> .00005` `[.00024]` | `.00413 -> .00044` `[.00027]` | `.0132 -> .0032` `[.0031]` |

*(On `00_vs_09`, H3 similarly slashes `surf p`, `|dCd|`, and `|dCl|` by `65%?95%` across all 5 cohorts, bringing `|dCd|` and `|dCl|` consistency to or below the CFD floor on every cohort.)*

### Decision

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D024 | Freeze `h3_sdf_quadrature_lvl07_seed43` as the provisional working checkpoint for zero-training OOD diagnostics, defer seeds `44, 45`, and keep H3 confirmatory `test` (`n=40`) strictly untouched | Follows user direction; cleanly separates exploratory OOD root-cause discovery from multi-seed confirmation and final confirmatory testing. | Revisit freeze & confirmatory `test` once S1/S2 direction and multi-seed confirmation are scheduled |

## 2026-12-26 09:20 +05:30 - E020: Complete zero-training error quantification, ranked 6-cohort scoreboard, H3 counterfactual, `U_inf` scaling & wake-routing audit (Stages 7D?7E)

**Type:** zero-training CUDA & CPU causal error quantification (`val` `n=16` + 33 exploratory OOD cases ONLY; zero `test` exposure, zero training).
**Stage and linked decisions:** Stages 7D?7E root-cause quantification; establishes D025.

### Execution & verification

- Created `scripts/stage7d_ood_flowzone_and_slice_xray.py` (`95.23s`, exit `0`, 3/3 pytest), `scripts/stage7e_error_quantification.py` (`35.39s` CUDA, peak `2.009 GiB`, exit `0`, 4/4 pytest), and matching unit tests (`tests/test_stage7d_ood_xray.py`, `tests/test_stage7e_error_quant.py`). All `ruff`, `ty`, and `pytest` checks exited `0`.
- Exact `0.0` tracing and `07` self-injection parity verified across both Baseline and H3 on `val` and OOD cases.
- Artifacts: `artifacts/exploratory_ood_seed43_v1_continuation/flowzone_slice_xray/{ood_flowzone_slice_xray.json, ood_flowzone_slice_xray_summary.md}` and `artifacts/stage7e_error_quant/{error_quantification.json, error_quantification_summary.md}`.

### 1. Ranked 6-Cohort Error Scoreboard (Metric A on `07` vs. `controls` & CFD `07_vs_09` Floor)

*All values are case medians of nondimensional RMSE (`u/U_inf`, `p/(0.5 U_inf^2)`, `wss/(0.5 U_inf^2)`) and OpenFOAM `|dCd|, |dCl|`. Ratios in parentheses are `H3_cohort / H3_controls`.*

| Rank & Cohort (`n`) | H3 `vol u_x` | H3 `vol u_y` | H3 `vol p` | H3 `surf p` | H3 `wss_x` | H3 `\|dCd\|` | H3 `\|dCl\|` | CFD `07v09` `[vol p / surf p / \|dCd\|]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **#1 `high_aoa all` (10)** | `.0511` (**1.82x**) | `.0413` (**2.87x**) | `.0761` (**2.87x**) | `.1059` (**3.53x**) | `.00033` (1.79x) | `.00481` (1.60x) | `.0885` (**7.72x**) | `[.0014 / .0106 / .00044]` |
| `high_aoa unflg` (6) | `.0503` (1.79x) | `.0408` (2.84x) | `.0710` (2.68x) | `.0779` (2.59x) | `.00031` (1.67x) | `.00813` (2.70x) | `.0623` (5.43x) | `[.0012 / .0067 / .00025]` |
| **#2 `high_re` (5)** | `.0306` (1.09x) | `.0275` (**1.91x**) | `.0476` (**1.79x**) | `.0928` (**3.09x**) | `.00026` (1.41x) | `.01506` (**4.99x**) | `.0302` (**2.63x**) | `[.0004 / .0027 / .00002]` |
| **#3 `low_re` (4)** | `.0450` (**1.60x**) | `.0159` (1.11x) | `.0212` (0.80x) | `.0382` (1.27x) | `.00044` (**2.36x**) | `.00170` (0.56x) | `.0284` (**2.48x**) | `[.0002 / .0011 / .00005]` |
| `thick all` (8) | `.0279` (0.99x) | `.0165` (1.15x) | `.0270` (1.02x) | `.0460` (1.53x) | `.00025` (1.35x) | `.00281` (0.93x) | `.0239` (2.08x) | `[.0014 / .0040 / .00017]` |
| `val clean` (13) | `.0288` (1.02x) | `.0183` (1.27x) | `.0278` (1.05x) | `.0421` (1.40x) | `.00020` (1.06x) | `.00157` (0.52x) | `.0226` (1.97x) | `[.0003 / .0019 / .00011]` |
| `controls` (6) | `.0281` (1.00x) | `.0144` (1.00x) | `.0265` (1.00x) | `.0300` (1.00x) | `.00019` (1.00x) | `.00301` (1.00x) | `.0115` (1.00x) | `[.0003 / .0015 / .00011]` |

- **CFD floor check:** On `07_vs_09`, CFD Metric C is **10x?100x smaller** than H3's Metric A across every cohort (except `wss_x`, where CFD `~0.00020?0.00025` approaches H3 `0.00019?0.00044`). Thus `high_aoa` (#1) and `high_re` (#2) are genuine **model failures**, not CFD reference noise. (On `00_vs_07`, coarse-mesh CFD `high_aoa surf p` is `0.090`.)

### 2. Orthogonal Decomposition of H3's Remaining `val` Metric B (`n=16`, Frozen-`07` Slice Counterfactual)

*Injecting native `07` post-SDPA slice tokens at all 12 layers into `00` and `09` on frozen H3 (`case medians`, `Slice share = E_slice^2 / (E_slice^2 + E_rem^2)`):*

| Pair | Channel | Total B | `E_slice_drift` | `E_remaining` | Reduction % | Slice Share | Remaining Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `07_vs_09` | `vol rel_l2` | `0.1006` | `0.0129` | `0.1001` | `0.37%` | **`1.0%`** | **`99.0%`** |
| `07_vs_09` | `vol rel_l2_p` | `0.1035` | `0.0138` | `0.1025` | `0.37%` | **`1.0%`** | **`99.0%`** |
| `07_vs_09` | `surf rel_l2_p` | `0.0167` | `0.0058` | `0.0146` | `4.86%` | `11.5%` | `88.5%` |
| `07_vs_09` | `\|dCd\|` / `\|dCl\|` | `.00025 / .00232` | `.00021 / .00151` | `.00013 / .00113` | `58.3% / 57.0%` | `73.5% / 85.0%` | `26.5% / 15.0%` |
| `00_vs_09` | `vol rel_l2` | `0.1354` | `0.0186` | `0.1344` | `0.49%` | **`1.1%`** | **`98.9%`** |
| `00_vs_09` | `surf rel_l2_p` | `0.0266` | `0.0128` | `0.0218` | `11.34%` | `22.6%` | `77.4%` |
| `00_vs_09` | `\|dCd\|` / `\|dCl\|` | `.00065 / .00633` | `.00045 / .00630` | `.00037 / .00231` | `48.6% / 60.0%` | `68.7% / 88.8%` | `31.3% / 11.2%` |

- **Proven conclusion:** H3 eliminated **99.0%** of volume slice-pooling drift (`Bucket 2` is solved!). Practically **100%** of H3's remaining `0.100 / 0.135` volume Metric B sits in `Bucket 3` (pointwise/`coord_scale=1000` & routing). Residual load drift (`|dCd| = 0.00025?0.00065`) is already at the CFD floor.
- **Regional `val` Metric B:** H3 cut `near_wall` nondimensional RMSE by **-57%** (`07_vs_09`: `0.0403 -> 0.0173`) and **-73%** (`00_vs_09`: `0.1006 -> 0.0276`), and cut `wake`/`far_field` `p` rel L2 by **-41% to -72%**.

### 3. Six-Channel Speed-Scaling Power-Law Audit (`low_re + controls + high_re`, `n=15`, Level `07`)

*OLS log-log fit `RMSE_dim ~ U_inf^(b_dim)` and `RMSE_nd ~ U_inf^(b_nd)` (`b_nd = b_dim - k`; ideal dynamic similarity: `b_nd = 0`; pure additive floor: `b_nd = -k`):*

| Channel (`k`) | Baseline `b_dim / b_nd` (`R^2 nd`) | H3 `b_dim / b_nd` (`R^2 nd`) | H3 `low_re` (`31.2 m/s`) dim / nd | H3 `controls` (`60.5`) dim / nd | H3 `high_re` (`92.9`) dim / nd |
| --- | ---: | ---: | ---: | ---: | ---: |
| `u_x` (`k=1`) | `0.924 / -0.076` (`0.030`) | **`0.554 / -0.446`** (**`0.520`**) | `1.40 m/s` / `.0450` | `1.66 m/s` / `.0281` | `2.84 m/s` / `.0306` |
| `u_y` (`k=1`) | `1.170 / +0.170` (`0.034`) | `1.089 / +0.089` (`0.009`) | `0.50 m/s` / `.0159` | `0.98 m/s` / `.0144` | `2.55 m/s` / `.0275` |
| `p` (`k=2`) | `2.298 / +0.298` (`0.086`) | `2.338 / +0.338` (`0.101`) | `10.3` / `.0212` | `42.6` / `.0265` | `205.2` / `.0476` |
| `wall_p` (`k=2`) | `2.414 / +0.414` (`0.053`) | `2.355 / +0.355` (`0.049`) | `18.6` / `.0382` | `54.3` / `.0300` | **`399.7`** / **`.0928`** |
| `wss_x` (`k=2`) | `1.726 / -0.274` (`0.061`) | `1.557 / -0.443` (`0.158`) | `0.21` / `.00044` | `0.36` / `.00019` | `1.13` / `.00026` |
| `wss_y` (`k=2`) | `2.183 / +0.183` (`0.010`) | `2.041 / +0.041` (`0.000`) | `0.09` / `.00018` | `0.24` / `.00013` | `1.74` / `.00040` |

- **Proven nuance:** No channel is a pure additive floor (`b_dim=0`). Instead, dimensional training creates a **two-sided scaling distortion**: (i) H3 `u_x` has a partial sub-linear floor (`b_nd = -0.446, R^2 = 0.520`, hurting `low_re`), while (ii) `p` and `wall_p` scale **super-quadratically** (`b_dim = 2.34?2.36`), causing **`high_re` (#2 error)** to reach `wall_p = 399.7 m^2/s^2` (`C_p = 0.0928`, `|dCd| = 0.0151`, `5.0x` controls).

### 4. High-AoA Spatial Error Budget & Layer `0..11` Wake Slice-Routing Discovery (`high_aoa` vs `controls`, Level `07`)

- **Disjoint 4-region area-weighted MSE budget (closes to 100.0%):**
  - On `high_aoa` (H3), `far_field` holds `74.5%` (`u_x`) / `89.3%` (`u_y`) / `89.4%` (`p`) of total area-weighted MSE; `wake_wind` holds `21.0%` (`u_x`) / `9.7%` (`u_y`, up from `5.7%` in Baseline; `RMSE_nd 0.0212 -> 0.0329`) / `8.4%` (`p`); `LE_upper_BL` has the **highest local error intensity** (`RMSE_nd u_x = 0.150, p = 0.171`, `3x?4x` far-field) and drives the surface regression (`LE wall_p +0.0283`, `mid_upper +0.0230`, while `mid_lower` & `TE` improve `-0.0011`).
- **Wake-to-slice routing discovery (`S_nw / S_wake / S_far` across all `2,048` tokens/layer):**
  - **H3 has `0 / 2,048` wake-dominant tokens (`S_wake = 0`) at every layer `L0..L11`** (vs Baseline `3?18` at L0/L1/L7?L11); `87%?91%` of wake nodes route into `S_far` slices on H3.
  - Tilted-only wake `S_far` routing **did not increase** at high AoA (`91.22%` on `controls` -> `90.33%` on `high_aoa` for H3; Baseline `+1.66 pp`). Thus `high_aoa` (#1 error, `2x?7.7x` controls for *both* Baseline and H3) is **not** a tilted-wake misrouting glitch alone ? it is a **global lab-frame `SE(2)` / AoA circulation & suction-peak extrapolation failure**, compounded on H3 by `0` dedicated wake tokens (`2.91%` vs `9.95%` wake mass).
- **`thick` (`n=8`) confirmed non-priority:** H3 improves `near_wall u_x/u_y` and `LE wall_p` (`-0.0150`) on `thick`; volume errors match `controls` (`0.99?1.15x`).
- **Input/Normalizer audit (`normalizer.json` SHA-256 `de4762d3...`, `val` HDF5s `00488/07.h5`, `00076/07.h5`):** `normals == (0, 0)` identically on 100% of off-surface nodes (`max = 0`), unit norm on `on_surface == 1`, `target_mean=[45.52, 4.75, -148.70, -0.057, -0.044]`, `target_std=[27.34, 21.19, 1736.98, 1.005, 1.896]`.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D025 | Establish the verified Stage 8 priority order on top of frozen H3: **#1 `high_aoa` (`1.8x?7.7x`) + H3's `99%` pointwise volume Metric B residual -> S1 ($SE(2)$ wind-aligned setup-relative coordinates + log-stretched body distances)**; **#2 `high_re` (`|dCd| 5.0x`, `surf p 3.1x`) + #3 `low_re` (`u_x b_nd=-0.45`, `wss_x 2.4x`) -> S2 (Buckingham-Pi dimensionless scaling)**. Test **S1** and **S2** strictly one at a time (`seed=43`, `val` + 33 OOD screen, keeping `test` untouched). | Quantified scoreboard proved `high_aoa` is the single largest error (10x?100x above `07v09` CFD floor), `high_re` is #2 (`wall_p = 399.7 m^2/s^2`), and `99%` of H3's remaining volume Metric B is pointwise/coordinate-encoding rather than slice drift. | Awaiting user selection of whether to launch isolated **S1** or isolated **S2** first |

### Next exact action

Present the complete Stage 7E error scoreboard and causal decomposition to the user, and obtain approval to lock either isolated **S1 ($SE(2)$ wind-aligned setup-relative inputs + log-stretched body distances)** or isolated **S2 (Buckingham-Pi dimensionless inputs/targets)** on top of frozen H3 (`seed=43`, `val` + OOD screen only, `test` untouched).

## 2026-12-26 09:34 +05:30 - E021: Stage 8A Gate LOCKED for isolated S1 ($SE(2)$ wind-aligned setup-relative geometry on top of frozen H3)

**Type:** protocol lock and stage gate decision.
**Stage and linked decisions:** Stage 8A Gate PASS; establishes D026.

### Locked isolated intervention (S1 on top of frozen H3)

- **Single change (`use_se2_features=True`):**
  1. Replace raw lab `(x, y)` + `ContinuousSincosEmbed(coord_scale=1000)` and lab `u_in` with **17 strictly $SE(2)$-invariant wind-aligned features** anchored to mesh-intrinsic `TE`/`LE` and exact closest-surface-polyline projection:
     - `(s_par, s_perp)`: wind-aligned coordinates relative to `LE` (`2` ch)
     - `log1p(r_LE / 0.01)`, `log1p(r_TE / 0.01)`, `log1p(sdf / 1e-4)`: multi-scale log-stretched body distances preserving nose/wall sharpness without Fourier aliasing (`3` ch)
     - Wind-aligned unit directions from `LE` (`2` ch), from `TE` (`2` ch), and outward closest-surface-polyline unit displacement (`2` ch, zero on wall)
     - Wind-aligned surface normals (`2` ch, unit on wall, zero off-wall)
     - Wind-aligned chord orientation `(c_hat · e_par, c_hat · e_perp)` (`2` ch), scalar speed `|u_in|` (`1` ch), and `on_surface` (`1` ch).
  2. Predict vector targets `(u_par, u_perp, p, wss_par, wss_perp)` in the wind frame (standardized with train-07 wind-frame `mean/std`) and deterministically rotate `(u, wss)` back to lab `(x, y)` via `Q_alpha^T` before the unchanged physical-unit `AirfoilRelL2Loss` — achieving **exact $SE(2)$ equivariance** while keeping **S2 (dimensional scaling)** 100% isolated for the next step.
- **Everything else strictly frozen to H3 (`h3_sdf_quadrature_lvl07_seed43`):** H3 `sdf`-compensated quadrature (`beta=1.0, delta=1e-4, eps=1e-15, fp32`), `AirfoilRelL2Loss`, `96/16` level-`07` split, `fixed_fidelity=0.7`, `bs=2`, `bf16`, `gradient_checkpointing=True`, `0.80` VRAM cap, `10,000` steps, `seed=43`. Confirmatory `test` (`n=40`) remains strictly untouched.

### Predeclared Stage 8A `val` + 33 OOD targets & guardrails (vs. frozen H3 `seed=43`)

1. **Primary #1 target (`high_aoa` `n=10` & unflagged `n=6`, Metric A `07`):** Meaningful reduction in `high_aoa` `|dCl|` (`0.0885` / `0.0623`), `surf p` (`0.1059` / `0.0779`), and `vol p / u_y / u_x`.
2. **Primary #2 target (`val` `n=16` Metric B volume residual):** Substantial reduction in H3's `0.100 / 0.135` (`07_vs_09` / `00_vs_09`) volume Metric B (removing `coord_scale=1000` aliasing) while preserving H3's CFD-floor load consistency (`|dCd| <= 0.0007`).
3. **Nose-sharpness non-regression guardrail (`07` `val` & `controls`):** No H2-style leading-edge blunting (`07` `|dCd|` and `surf p` must not regress `>10%` vs H3).

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D026 | Lock Stage 8A on isolated **S1 ($SE(2)$ wind-aligned setup-relative geometry + log-stretched body distances on top of H3, `seed=43`)**, verified via a 30s `val` feature-invariance audit before training, keeping S2 and `test` (`n=40`) untouched | Targets the E020-verified #1 bottleneck (`high_aoa` `1.8x–7.7x`) and H3's `99%` pointwise volume Metric B residual simultaneously while preserving strict single-variable isolation from S2. | Stage 8A `val` + 33 OOD screen -> STOP at gate before S2 |

### Next exact action

Run Phase A parallel subagents (`src/physics/se2_features.py` + 30s `val` feature audit; `src/models/transolver.py` S1 mode), wire dataset/trainer/eval plumbing, pass `ruff`/`ty`/full `pytest`, train `s1_se2_h3_lvl07_seed43` (`10,000` steps), evaluate on `val` + 33 OOD, and stop at the Stage 8A Gate.

## 2026-12-26 09:50 +05:30 - E022: Stage 8A isolated S1 implemented, 30s `val` feature audit passed, `107/107` tests verified and training launched (`s1_se2_h3_lvl07_seed43`)

**Type:** implementation, feature-invariance audit and experiment launch.
**Stage and linked decisions:** Stage 8A; executes D026.

### Implementation & 30-second `val` feature audit (`artifacts/stage8_s1/s1_feature_audit_val.json`)

- **Feature module (`src/physics/se2_features.py`, `tests/test_se2_features.py`, `scripts/stage8a_audit_se2_features.py`):** Implemented 17-channel $SE(2)$-invariant wind-aligned features + `SE2FeatureNormalizer` (`9/9` unit tests pass, exact rigid rotation `37° / -115°` + translation invariance `< 1e-5`).
  - Audited all `16` `val` cases (`48` meshes, `23.50 s`, median `23.2 ms/mesh`): `max ||x_te - (1,0)|| = 0.0`, `max ||x_le - x_min|| = 1.80e-4` (`07v09` LE drift `5.77e-5`), `max | ||d_surf|| - sdf | = 4.44e-16`, `0` NaN/Inf, `07v09` cross-mesh feature diff `max_median_rel_l2 = 0.173%` (`s_par/s_perp <= 4.57e-8`).
- **Model & plumbing (`src/models/transolver.py`, `src/data/dataset.py`, `src/train/losses.py`, `src/train/trainer.py`, `scripts/stage4_train_baseline.py`, `scripts/stage5_evaluate_baseline.py`):** Added `use_se2_features: bool = False` (`9,286,069` params — `12,800` fewer than H3; bit-identical legacy `state_dict` parity verified), `AirfoilRelL2Loss.forward_physical`, `--use-se2-features` CLI flag, and automatic Stage 5 detection.
- **Verification:** `uv run ruff check --fix`, `uv run ruff format`, `uv run ty check`, and full `pytest` (**107 passed, 5 subtests passed**, incl. end-to-end $SE(2)$ model equivariance `< 1e-4` & `reload_abs_diff = 0.0`) all exited `0`.

### Active training run

- **Command:** `uv run python research\transolver-mesh-robustness\scripts\stage4_train_baseline.py --run-id s1_se2_h3_lvl07_seed43 --seed 43 --total-steps 10000 --eval-every 500 --log-every 100 --use-se2-features --use-area-quadrature --quadrature-eps 1e-15 --quadrature-sdf-beta 1.0 --quadrature-sdf-delta 1e-4 --out-dir research\transolver-mesh-robustness\artifacts\stage8_s1\s1_se2_h3_lvl07_seed43`
- **Status:** RUNNING (`shellId: stage8a-s1-seed43`). Confirmed clean CUDA startup (`[train] step 100/10000 loss=1.87557`).
- **Output directory:** `research/transolver-mesh-robustness/artifacts/stage8_s1/s1_se2_h3_lvl07_seed43/`.

### Next exact action

Wait for `stage8a-s1-seed43` completion (~100 min), inspect `run_record.json` & reload check, run `val` (`n=16`) + 33-case exploratory OOD screen (`00/07/09`, zero `test` access), compare against frozen H3 (`seed=43`), and STOP at the Stage 8A Gate before S2.

## 2026-12-26 11:55 +05:30 - E023: Stage 8A isolated S1+H3 (`s1_se2_h3_lvl07_seed43`) completed — major `val` & OOD volume/high-AoA/high-Re breakthrough with isolated `|dCd|` Metric B catch

**Type:** completed experiment, `val` + 33-case OOD evaluation and stage gate review (zero `test` exposure).
**Stage and linked decisions:** Stage 8A Gate; establishes D027.

### Run record & evaluation provenance (`s1_se2_h3_lvl07_seed43`)

- **Setup:** `use_se2_features=True` (`17` SE(2)-invariant wind-aligned + log-stretched body distance channels, `ContinuousSincosEmbed(1000)` removed, `9,286,069` params — `12,800` fewer than H3) + frozen H3 quadrature (`beta=1.0, delta=1e-4, eps=1e-15`), `seed=43`, `10,000` steps on level `07`.
- **Training outcome:** `status="completed"`, `wall_clock_seconds=6558.0s` (`109.3 min`), `peak_vram_gib=2.411 GiB`, `best_step=10000`, **`best_val_loss=0.146400`** (`-50.6%` vs H3 `0.296524`, `-49.3%` vs Baseline `0.288831`), `reload_abs_diff=0.0`.
- **Evaluations (all exit `0`, zero `test` access):**
  - `val` (`n=16`, `00/07/09`, `209.0s`): `artifacts/stage8_s1/s1_se2_h3_lvl07_seed43/eval_val/stage5_summary.json`
  - Exploratory OOD (`n=33`, `99` meshes, `scripts/stage8a_evaluate_s1_ood.py`, `ruff`/`ty` exit `0`): `artifacts/stage8_s1/s1_se2_h3_lvl07_seed43/eval_ood/{s1_ood_summary.json, s1_ood_summary.md}`.

### 1. Validation (`n=16`) Results: Baseline -> H3 -> S1+H3 (Case Medians)

- **Metric A (Native Accuracy — massive gains across all 3 levels, zero H2-style nose blunting):**
  - `vol_w` (`00 / 07 / 09`): `0.340 / 0.276 / 0.335` -> `0.292 / 0.295 / 0.297` -> **`0.178 / 0.167 / 0.174`** (`-39%..-43%` vs H3, `-39%..-48%` vs Base)
  - `vol_unw` (`00 / 07 / 09`): `0.174 / 0.175 / 0.238` -> `0.154 / 0.173 / 0.197` -> **`0.078 / 0.059 / 0.058`** (`-49%..-71%` vs H3)
  - `wake` (`00 / 07 / 09`): `0.433 / 0.398 / 0.488` -> `0.475 / 0.477 / 0.486` -> **`0.201 / 0.210 / 0.208`** (`-56%..-58%` vs H3)
  - `near_wall` (`00 / 07 / 09`): `0.124 / 0.100 / 0.141` -> `0.106 / 0.103 / 0.102` -> **`0.079 / 0.074 / 0.076`** (`-26%..-28%` vs H3)
  - `07 surf_w`: `0.0551` (Base) -> `0.0652` (H3) -> **`0.0580`** (`-10.9%` vs H3, fixing H3's `07` surface regression); `07 |dCd|_of`: `0.00154 -> 0.00154` (`+0.5%`, exact parity); `07 |dCl|_of`: `0.0242 -> 0.0180 -> 0.0194`.
- **Metric B (Cross-Mesh Volume Consistency — 99% pointwise residual eliminated):**
  - `07_vs_09` `vol`: `0.1697 -> 0.0997 ->` **`0.0176`** (**`-82.4%`** vs H3, **`-89.6%`** vs Base); `u_x`: `0.0113 ->` **`0.00197`** (`-82.6%`); `surf`: `0.0167 ->` **`0.0117`** (`-30.1%`).
  - `00_vs_07` `vol`: `0.2334 -> 0.1248 ->` **`0.0390`** (`-68.8%` vs H3); `00_vs_09` `vol`: `0.3107 -> 0.1354 ->` **`0.0484`** (`-64.3%` vs H3).

### 2. Exploratory OOD (`n=33`) Results: Baseline -> H3 -> S1+H3 (Case Medians)

- **Volume Metric B improved on `33/33` cases for both `07_vs_09` and `00_vs_09` across all 3 channels (`u_x, u_y, C_p`):**
  - `high_aoa` `07_vs_09` `vol C_p`: `0.0431 -> 0.0247 ->` **`0.00279`** (`-88.7%`, ~2x CFD floor `0.00139`); `00_vs_09`: `0.0937 -> 0.0350 ->` **`0.00838`** (below CFD floor `0.0139`).
- **Native `07` Accuracy (`Metric A`, S1 improved vs H3 in parentheses):**
  - **#1 `high_aoa all` (10):** `vol u_x .0511 -> .0265` (`10/10`, `-48%`), `vol u_y .0413 -> .0186` (`10/10`, `-55%`), `vol C_p .0761 -> .0464` (`10/10`, `-39%`), **`|dCl| .0885 -> .0498`** (`8/10`, `-44%`; unflg `.0623 -> .0317`, `-49%`), `surf C_p .1059 -> .1067` (flat), `|dCd| .00481 -> .01131` (unflg improved `.00813 -> .00667`).
  - **#2 `high_re` (5):** `vol u_y .0275 -> .0105` (`5/5`, `-62%`), `vol C_p .0476 -> .0228` (`4/5`, `-52%`), `surf C_p .0928 -> .0689` (`4/5`, `-26%`), **`|dCd| .01506 -> .00503`** (`-67%`!), `|dCl| .0302 -> .0253`.
  - **#3 `low_re` (4):** `|dCd| .00170 -> .00082` (`4/4`, `-52%`), `|dCl| .0284 -> .0086` (`4/4`, `-70%`), `wss_x .000438 -> .000335` (`3/4`, `-24%`), while `vol u_x` remains `.0427` (`2.16x` controls).
  - **`controls` (6) & `thick` (8):** `6/6` and `8/8` improved on `vol u_y, C_p` (`-22%..-57%`).
- **Speed-scaling power-law (`n=15`, level `07`):** Pressure scaling moved to near-exact quadratic dynamic similarity (`vol C_p b_dim=2.058, b_nd=+0.058, R^2_nd=0.006`; `surf C_p b_dim=2.112, b_nd=+0.112`), whereas **`vol u_x`** still exhibits strong sub-linear scaling (**`b_dim=0.388, b_nd=-0.612, R^2_nd=0.475`**) — directly isolating **S2 (Buckingham-Pi dimensionless scaling)** as the remaining speed fix!
- **Honest catch flagged at Gate:** Cross-mesh drag consistency (`|dCd|` Metric B) regressed vs H3 on `30/33` (`07_vs_09`) and `32/33` (`00_vs_09`) OOD cases (e.g., `val 07v09 .00025 -> .00082`, `high_aoa 07v09 .00097 -> .00523`, though still better than Baseline on `controls/high_re/low_re/thick`). Suspected cause: `x_le` discrete vertex jump across `00/07/09` (`~1.8e-4` chord) perturbing `log1p(r_LE/0.01)` and `r_LE` unit vectors right at the leading-edge pressure-drag cancellation zone.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D027 | Retain **S1 + H3** as the new leading candidate (halving `val` loss, slashing volume Metric B by `-64%..-89%` on `33/33` OOD cases, and cutting `high_aoa` volume/`|dCl|` by `-39%..-55%` and `high_re |dCd|` by `-67%`), while explicitly flagging `|dCd|` Metric B regression (`30/33` vs H3) and remaining `low_re u_x` (`b_nd=-0.612`) before locking Stage 8B (**S2** vs quick `|dCd|` LE-anchor diagnostic) | Clear breakthrough on primary volume & OOD targets with 12,800 fewer params, while honest gate accounting prevents hiding the `|dCd|` Metric B trade-off. | Stage 8A closed; awaiting user choice of Stage 8B next step |

### Next exact action

Present Stage 8A (`S1+H3`) `val` + 33 OOD results to the user and choose Stage 8B: (1) fast (~2 min) zero-training diagnostic on why `|dCd|` Metric B rose (`0.00025 -> 0.00082`) under S1+H3 (testing `x_le` anchor shift vs `surf C_p` pressure-drag cancellation), (2) lock & run isolated **S2 (Buckingham-Pi dimensionless inputs/targets)** on top of S1+H3 (`seed=43`) targeting `low_re u_x` (`b_nd=-0.612`), or (3) pause to review & commit E019–E023.

## 2026-12-26 17:15 +05:30 - E024: Stage 8A surgical `|dCd|` Metric B causal X-ray — `x_le` anchor & polyline geometry ruled out; non-local slice drift (`L8–L10`) proven as culprit

**Type:** zero-training causal diagnostic X-ray (`val n=16`, `high_aoa n=10` & unflagged `n=6`, `controls n=6`, `low_re n=4`; zero `test` exposure, zero training).
**Stage and linked decisions:** Stage 8A Gate X-ray (clean git baseline `9449599`); establishes D028.

### Execution & verification

- Created `scripts/stage8a_surface_feature_audit.py` (CPU, `4.88s`, exit `0`), `scripts/stage8a_dcd_xray.py` (CUDA `bf16`, `98.49s`, exact `0.0` tracing/self-injection parity across 36 cases, exit `0`), and `tests/test_stage8a_dcd_xray.py` (`4 passed`, exit `0`). All `ruff`, `ty`, and `pytest` checks exited `0`.
- Artifacts: `artifacts/stage8_s1/s1_se2_h3_lvl07_seed43/xray_dcd/{surface_feature_audit.json, s1_dcd_xray.json, s1_dcd_xray_summary.md, dcd_force_arc_breakdown.png, dcd_counterfactuals_and_slices.png}`.

### Key quantitative findings (`07_vs_09` case medians)

1. **Force & Arc Decomposition (`Cd_p` dominates ~99%; `Cd_f <= 3.4e-5`):**
   - On `high_aoa`, S1+H3 exhibits a **10/10 systematic positive pressure-drag drift** (`09 > 07` by `+0.00526` on `07_vs_09`, `+0.01355` on `00_vs_09`), split across **LE (`+0.00170`)** and **mid_upper (`+0.00220`)** despite cutting `mid_upper C_p RMSE` by `2.6x` (`0.0231 -> 0.0088`).
2. **Two Suspects Cleanly RULED OUT:**
   - **Polyline-geometry discretization:** Pure polyline-geometry contribution to `|dCd|` is tiny (`0.000088` on `val`, `0.000163` on `high_aoa`, matching CFD's `0.00009 / 0.00008`), vs. pure predicted-field drift (`0.000756` on `val`, `0.005355` on `high_aoa`).
   - **`x_le` discrete anchor shift:** `||d_TE|| = 0.0` everywhere; `||d_LE||` median is `0.000` (`val`) and `4.91e-5` (`high_aoa`). Pinning `x_le` to `07` or `(0, 0)` left `|dCd|` Metric B unchanged (`val`: `0.000820 -> 0.000807 / 0.000826`; `high_aoa`: `0.005234 -> 0.005488 / 0.004840`). Surface-channel `07_vs_09` drift across all 17 normalized S1 channels is `<= 0.0015` RMSE even on `LE`.
3. **PROVEN CULPRIT — Non-local Slice Drift (`E_slice_drift`) in `S1+H3` (`L8–L10`):**
   - Replaying frozen `07` post-SDPA slices (`L0..L11`) into `00` and `09` on `S1+H3` eliminated **88.5% (`val`)** and **93.2% (`high_aoa`)** of `|dCd|` Metric B (and **95.1%** on `high_aoa 00_vs_09`):
     - `val 07_vs_09`: `0.000820 -> 0.000105` (`E_slice_drift = 0.000705`, **`98.3%` slice squared share**, matching CFD floor `0.00010`).
     - `high_aoa 07_vs_09`: `0.005234 -> 0.000385` (`E_slice_drift = 0.005198`, **`99.6%` slice squared share**, below CFD floor `0.00058`).
     - `val 07_vs_09` `vol rel_l2` also dropped a further **-55.7%** (`0.0176 -> 0.0077`).
   - **Mechanism inside Layers `0..11`:** In `S1+H3`, `L8` concentrates `99.1%` of tokens (`2,030.5 / 2,048`) into `S_nw` (`Kish` dips to `1,001` on `07`), where `07_vs_09` post-SDPA slice drift spikes to `0.0417` (`L8`), `0.0312` (`L9`), `0.0267` (`L10`) — ~2.5x higher than H3's `0.012–0.016` at `L8–L10` — likely amplified by `on_surface` node area weights `a_i * delta^-1` shrinking ~2.4x with wall cell height `y_h` from `07` to `09`.
   - **Positive routing finding:** Unlike H3 (`S_wake = 0` everywhere), `S1+H3` organically developed wake-dominant slice tokens (`S_wake > 0` in `27/72` `controls`, `23/120` `high_aoa`, `15/48` `low_re` case-layers; e.g., `37` tokens at `L0` on `high_aoa`, `72–93` at `L2–L3` on `low_re`).

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D028 | Do NOT waste a training run patching `x_le` anchors; present verified E024 X-ray to user to choose Stage 8B: (a) proceed directly to isolated **S2 (Buckingham-Pi dimensionless inputs/targets)** on top of S1+H3 targeting `low_re u_x` (`b_nd=-0.612`) and dimensionless target balance, OR (b) test a surface-node `y_h`-invariant quadrature adjustment for `on_surface` nodes (`L8–L10` `|dCd|` slice drift) | E024 disproved `x_le` pinning (`0%` effect) and polyline discretization (`<3%` effect), proving `|dCd|` Metric B (`0.00082` val, still 2.5x better than Baseline `0.00202`) comes from `L8–L10` slice drift. | Stage 8A X-ray closed; awaiting user Stage 8B choice |

### Next exact action

Stop and present E024 X-ray findings to the user to select Stage 8B: (1) lock & run isolated **S2 (Buckingham-Pi dimensionless physics)** on top of S1+H3 (`seed=43`, `val` + 33 OOD screen), or (2) investigate/fix `on_surface` `y_h` quadrature scaling in `L8–L10` first.

## 2026-12-26 17:27 +05:30 - E025: 66s zero-training `on_surface` `y_h`-invariance counterfactual rules out strict wall-mass shrinkage

**Type:** zero-training CUDA inference counterfactual (`val n=16` + `high_aoa n=10` & unflagged `n=6`; zero `test` exposure, zero training).
**Stage and linked decisions:** Stage 8A Gate closure; establishes D029.

### Execution & observed evidence (`scripts/stage8a_wall_arc_probe.py`, `66.22s`, `ruff`/`ty`/CUDA exit `0`)

Artifacts: `artifacts/stage8_s1/s1_se2_h3_lvl07_seed43/xray_dcd/{wall_arc_probe.json, wall_arc_probe_summary.md}`.

| Variant | `07_vs_09` `\|dCd\|` (`val / high_aoa / unflg`) | `00_vs_09` `\|dCd\|` (`val / high_aoa / unflg`) |
| --- | --- | --- |
| `native` | `.000820 / .005234 / .005399` | `.002744 / .013441 / .014808` |
| `wall_ds_match_07` | `.000813 / .005484 / .005570` | `.002658 / .014738 / .016542` |
| `wall_ds_fixed_const` (`0.0085`) | `.000721 / .004888 / .005060` | `.002551 / .013958 / .015386` |
| `zero_wall_weight` | `.000817 / .005094 / .005094` | `.002622 / .014742 / .016490` |

- **Interpretation:** Holding `on_surface == 1` mass `y_h`-invariant via boundary arc length (`ds_i`) had negligible impact (`<12%`), and zeroing wall weights *increased* L8–L10 slice drift in every cohort. Thus strict `on_surface` `y_h` shrinkage is ruled out; we do NOT spend a 110-min run on a wall-arc weight patch.

### Decisions

| ID | Decision | Rationale and alternatives | Scope / revisit condition |
| --- | --- | --- | --- |
| D029 | Close Stage 8A diagnostics (ruling out `x_le`, polyline, and `on_surface y_h` shrinkage) and recommend proceeding straight to **Stage 8B: isolated S2 (Buckingham-Pi dimensionless inputs & targets on top of S1+H3, `seed=43`, `val` + 33 OOD screen)** | S2 directly targets the last verified OOD flaw (`low_re u_x b_nd=-0.612`) and normalizes `u/U_inf`, `C_p`, `c_f` into balanced dimensionless units while keeping `test` (`n=40`) untouched. | Awaiting user go-ahead to launch Stage 8B isolated S2 |

### Next exact action

Upon user approval: implement, unit-test, and train **Stage 8B isolated S2 (`s2_dimless_s1_h3_lvl07_seed43`, `10,000` steps, `val` + 33 OOD screen, zero `test` access)** on top of S1+H3.

## Templates for future entries - not executed events

### Event template

```text
YYYY-MM-DD HH:MM timezone - E###: Short title
Type: source review / data audit / implementation / experiment / failure / handoff
Stage and linked hypothesis/decision/run:
Question and why this action:
Inputs and provenance: source/data/code/config/split revisions; case IDs and levels
Action: exact executed command(s), environment, times, status/exit code
Observed evidence: inspected outputs, metrics, resource use, artifact paths
Interpretation: what is supported; assumptions; what remains unknown
Failure or unexpected result: symptom and scope; observed vs suspected cause
Remedy: attempted change and verification; failed remedies retained
Decision: selected option, alternatives, rationale, trade-offs, revisit condition
Next exact action:
Current-state table updated:
```

### Experiment record checklist

```text
Run ID / parent baseline / hypothesis:
Status: planned / running / completed / failed / interrupted / excluded
Dataset, code, dirty-patch, split and configuration provenance:
Case/geometry IDs; mesh levels; train/validation/test role:
Seeds; architecture; inputs/targets; normalization; loss; physical weights:
Optimizer; schedule; stopping rule; checkpoint-selection rule:
Exact command; environment; hardware; timestamps:
Expected budget vs actual completed steps/time/memory/storage:
Checkpoint, history, per-case metrics, predictions and figure paths:
Correctness checks and actual outcomes:
Primary and secondary results; regressions; seed variability:
Test exposure / contamination:
Decision and rationale; limitations; next action:
```

### Session-end checklist

```text
Completed and verified:
Changed files and artifact locations:
Unsuccessful attempts, suspected causes and remaining blockers:
Running jobs: IDs, purpose, output paths and continuation/stop instructions:
New/superseded decisions:
Current protocol/split/config revisions:
Next exact action and any user approval needed:
Current-state table refreshed; history appended; plan amendments linked:
```
