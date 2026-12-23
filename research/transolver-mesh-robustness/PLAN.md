# Standalone research: Transolver under mesh changes

## 0. Cold start: read this first

**Created:** 2026-12-23.
**Status:** documentation handoff only; research execution has NOT started.
**Authority:** the user's new research direction, not the existing paper.

This project investigates whether Transolver's field and engineering predictions
remain accurate when the discretization of a physical case changes. Improvements
will be proposed only after a reproducible weakness has been established.

The user explicitly abandoned the existing paper as the basis for this work.
Do not frame the outcome as adding to that paper, inherit its conclusions, or
continue its unfinished experiments. Leave legacy files and results untouched.
A future report or paper, if wanted, is a new deliverable.

### Instructions for the next conversation

1. Read the root [agent instructions](../../AGENTS.md), this plan and the
   [journal](JOURNAL.md), especially its current state and latest entries.
2. Determine whether the user has explicitly started the research. Until then,
   do documentation only: no dataset downloads, research implementation or runs.
3. If started, begin at Stage 1. Do not jump to training or architecture changes.
4. Inspect the worktree and existing processes before editing or starting jobs.
   Do not overwrite another session's changes or duplicate an active run.
5. Append evidence and decisions to the journal and refresh its current state
   before stopping. The journal, not chat history, is the continuity record.

Suggested fresh-conversation request:

> Start the standalone research in research/transolver-mesh-robustness. Read
> AGENTS.md, PLAN.md and JOURNAL.md. Begin with the documented next action only,
> and maintain the research record, including failures and decisions.

### User constraints

- Compute is limited. Do not assume a GPU model, available memory or feasible
  training time; measure them before selecting the experiment size.
- Use published, precomputed data. The user cannot generate reliable meshes.
- No new CFD/FEM solves or mesh generation are part of the agreed plan.
- Prefer one coherent 2D workflow. A slice of a general 3D solution is not a
  genuinely 2D physical benchmark.
- A reduced dataset is acceptable; full-dataset training is not the default.
- The physics need not be aerodynamics. Airfoils are the starting candidate,
  not a requirement that overrides evidence or feasibility.
- Document the complete research process, including setbacks, reasoning and
  changes of direction, so a cold-start conversation can continue it.

## 1. Research questions and limits

### Primary question

For held-out physical cases with unchanged geometry and operating conditions,
how do Transolver's accuracy and cross-mesh consistency change across published
discretizations, when it is trained on one discretization level?

### Secondary questions

1. Do mesh changes disproportionately affect near-wall or wake predictions?
2. Do they affect integrated lift and drag more than domain field metrics suggest?
3. If a weakness is reproducible, can one targeted change improve the relevant
   metrics without an unacceptable accuracy or compute trade-off?
4. Later, if resources permit, does the result transfer to another training mesh
   and to a deliberately defined set of extreme, unseen geometries?

These are questions, not established limitations or promised improvements.
If the unchanged baseline is robust within this reduced benchmark, that is a
valid finding. Do not manufacture a failure or keep searching test cases for one.

### Distinctions that govern the claims

| Study type | What changes | Supported interpretation |
| --- | --- | --- |
| Point subsampling | Retained points of one solution | Sampling sensitivity |
| Reinterpolation | Representation of one solution | Representation/discretization sensitivity, including interpolation error |
| Independently solved mesh levels | Mesh and its numerical CFD solution | Cross-discretization performance, with numerical-reference differences |
| Changed numerical scheme or wall treatment | Discretization method and possibly mesh | Numerical-fidelity transfer, not isolated mesh sensitivity |
| Changed turbulence/physics model | Governing closure or model | Model-fidelity transfer, not isolated mesh sensitivity |
| New airfoil shape | Geometry | Shape generalization |
| New velocity, Reynolds number or angle | Operating conditions | Condition generalization |

Accepting variable point counts does not establish mesh robustness. Conversely,
cross-mesh disagreement is not automatically a model error: CFD references can
legitimately disagree. The finest available solution is a reference, not truth.
Training on coarse labels can learn coarse-solution bias; finer query points do
not automatically turn that predictor into a fine-CFD predictor.

## 2. Dataset choice and evidence status

### Initial candidate: Multi-fidelity Airfoil

- [Published dataset and metadata](https://huggingface.co/datasets/psetinek/multi-fidelity-airfoil).
- [Dataset documentation](https://huggingface.co/datasets/psetinek/multi-fidelity-airfoil/raw/main/README.md).
- [Accompanying paper](https://arxiv.org/abs/2610.17221).
- [Code and existing Transolver baseline](https://github.com/psetinek/multi-fidelity-neural-surrogates).

Prior conversation research inspected public pages and documentation, not binary
arrays or locally reproduced runs. Treat the following as source-reported leads
to verify and pin, NOT as completed Stage 1 checks:

- 1,627 2D RANS cases, each with 11 separately solved fidelity levels.
- Varying NACA shapes, inlet velocities and angles of attack.
- Approximately 107 GB overall, with separate HDF5 files per case and level.
- Documentation gives typical levels around 7,600 to 180,000 nodes; the displayed
  metadata spans roughly 5,200 to 212,000. Use actual selected-file counts.
- Fields reportedly include coordinates, freestream inputs, distance to wall,
  normals, surface mask, velocity, pressure and wall shear.
- Triangle connectivity, surface segments/lengths/normals, and lift/drag
  references are reportedly supplied.
- Pressure and wall shear are kinematic quantities. The stored domain is clipped.
  Verify pressure reference, coordinate scale, stress sign and force conventions.
- The documentation says discretization and meshing strategy were modified.
  Check exactly what varies, including wall treatment and solver settings.
- Source descriptions indicate fixed iteration budgets, with a different budget
  for higher angles. A clean/stable flag is not proof of mesh-independent or
  fully converged fields. Inspect the filtering and available histories.

Individual case/level selection is attractive under the compute constraint.
No exact subset, download volume or hardware feasibility has been established.
Do not conflate this 11-level release with the earlier 611-pair airfoil study
whose levels also differ in near-wall treatment.

### Alternatives retained from the broad search

This is not an exhaustive catalog. Sizes below are approximate source-reported
repository totals, not RAM/VRAM requirements or guaranteed minimum downloads.

| Candidate | Why retain it | Main caveat |
| --- | --- | --- |
| [MS-COFD-2DSL](https://huggingface.co/datasets/asaydam/ms-cofd-2dsl) | 4,500 steady 2D obstacle flows; four second-order mesh levels, forces and OOD splits | Processed fields are resampled grids; fifth configuration changes convection order; about 104 GB |
| [MS-COFD-2DSL raw cases](https://huggingface.co/datasets/asaydam/ms-cofd-2dsl-raw) | Original meshes/solutions, individual case/run archives | About 1.56 TB overall; selected archives require preprocessing |
| [MegaFlow2D](https://huggingface.co/datasets/cmudrc/MegaFlow2D) | 3,000 transient 2D configurations; paired solved resolutions | About 118 GB split archive; subset extraction and time alignment need checking |
| [Rounded wedge, fixed](https://huggingface.co/datasets/sahni-lab/multi-res-rounded-wedge-cfd-database) | 184 matched conditions at two meshes; about 8.13 GB | Fixed shape; one-cell-thick slab; gated access |
| [Rounded wedge, adapted](https://huggingface.co/datasets/sahni-lab/multi-res-rounded-wedge-adapted-cfd-database) | 220 good cases with four cycles; about 10.6 GB | Fixed shape; 41 additional bad cases; gated access |
| [Wedge duct](https://huggingface.co/datasets/sahni-lab/multi-res-wedge-duct-cfd-database) | 295 conditions, four cycles; about 2.5 GB | Fixed shape, inviscid slab, adaptive rather than uniform refinement; gated |
| [Compression ramp](https://huggingface.co/datasets/sahni-lab/multi-res-ramp-cfd-database) | 304 conditions, four cycles; about 2.9 GB | Same fixed-shape/inviscid/slab/adaptation/access limitations |
| [CEV](https://huggingface.co/datasets/sahni-lab/multi-res-cev-cfd-database) | 164 conditions, four adapted meshes; about 42.7 GB | 3D, fixed geometry, gated; outside preferred first workflow |
| [AhmedML validation](https://huggingface.co/datasets/neashton/ahmedml/tree/main/validation) | Four solved meshes of one baseline geometry | 3D; about 88.6 GB validation folder; not a multi-shape mesh study |
| [FlowBench](https://huggingface.co/datasets/BGLab/FlowBench) | Flow and heat transfer with varied geometry | Published multiple resolutions include subsampled solutions, not independent solves |
| [PLAID AirfRANS remeshed](https://huggingface.co/datasets/PLAID-datasets/AirfRANS_remeshed) | Small representation-sensitivity option | Not established as independently re-solved after remeshing |
| [Double-notch elasticity](https://huggingface.co/datasets/HaomingLuo/AgentFEM-DoubleNotch-Elasticity-2D) | Small precomputed 2D mechanics dataset | Matched multi-mesh field release not established |
| [Multi-source heat](https://huggingface.co/datasets/HaomingLuo/AgentFEM-MultiSource-Heat-2D) | Small precomputed 2D thermal dataset | Matched multi-mesh field release not established |
| [Layered thermoelasticity](https://huggingface.co/datasets/HaomingLuo/AgentFEM-Layered-Thermoelastic-Bending-2D) | Small precomputed coupled-mechanics dataset | Refinement audits do not establish release of paired full fields |
| [Thick-cylinder elasticity](https://huggingface.co/datasets/HaomingLuo/AgentFEM-ThickCylinder-Elasticity) | Small axisymmetric verification data with analytical reference | Not established as a paired-mesh challenge; analytically simple |

Do not equate public documentation with unrestricted file access, a peer-reviewed
publication, or verified data quality. Recheck licenses and access conditions.
Never accept conditions sharing the user's account information without approval.

## 3. End-to-end execution plan

Stages are sequential gates. Record evidence and the continue/change/stop decision
before moving on. If a gate fails, diagnose it rather than silently relaxing it.

### Stage 1 - Verify the dataset and physical quantities

After the user starts the research:

1. Inspect upstream documentation, paper, metadata and baseline implementation.
   Pin dataset and code revisions and record licenses.
2. Select a few development cases and separated levels; download only named
   necessary files. Record IDs, paths, checksums and bytes. Never clone all data
   as the default. Keep inspected pilot cases out of the confirmatory test.
3. Inspect array shapes, channels, units, finite values, surface mapping,
   connectivity, geometry, conditions and common domain across levels.
4. Determine whether solver, closure, numerical scheme, wall treatment,
   convergence criteria and stopping budgets remain matched.
5. Plot native meshes and reference fields. Check surface normals, lengths,
   triangle orientation/areas, masks and coordinate alignment.
6. Recompute reference pressure forces and, if possible, shear contributions.
   Compare with supplied coefficients using recorded conventions and tolerances.
   Verify that the clipped export includes the required entire body boundary.

**Deliverable:** dataset audit with verified facts, discrepancies, exact selected
files and unresolved limitations.
**Gate:** usable paired data, understood units and defensible study interpretation.
If only combined numerical-fidelity transfer is supported, obtain agreement on
the revised claim or consider a fallback; do not retain the old claim.

### Stage 2 - Establish a measured resource budget

1. Record hardware, available RAM/VRAM/disk, OS, Python/PyTorch/CUDA and upstream
   dependencies. Check existing repository code before choosing what to reuse.
2. Implement only the minimal validated loader/baseline path needed for a pilot.
   Do not modify legacy trainers or silently substitute a small hybrid GNN.
3. Time loading, preprocessing, forward/backward steps, a short training segment
   and validation. Inspect memory peaks and save evidence.
4. Estimate reduced-study runtime/storage with headroom. Treat extrapolations as
   estimates, not measured completed-run costs.
5. Choose three meaningfully separated, feasible levels by actual node counts,
   density distribution and numerical settings, not just level labels.

**Deliverable:** hardware/pilot report and a bounded proposed run budget.
**Gate:** the user accepts any material resource/scope trade-off before long runs.
Do not promise that the finest level fits. Do not split global-attention inference
into arbitrary chunks and call it equivalent full-mesh prediction.
If sampling is unavoidable, record a protocol amendment: it introduces an
additional representation factor that must be controlled and reported.

### Stage 3 - Freeze splits and evaluation before model selection

1. Construct deterministic case and geometry identities from metadata.
2. Start from a provisional budget of 96 training / 16 validation / 40 test
   physical cases. These counts are not inherited case IDs or a final commitment.
3. Keep every level of a case in one partition. Group identical airfoil shapes
   across operating conditions when claiming unseen-shape generalization.
4. Exclude inspected pilot cases from confirmatory testing. Use training and
   validation cases for exploratory diagnosis and candidate selection.
5. Reserve any geometry-extreme/OOD test separately, with train-defined thresholds
   and a clear statement of which geometry/condition variables differ.
6. Freeze split seed, case IDs, geometry IDs, levels, preprocessing, masks,
   primary/secondary metrics and checkpoint criterion. Fit normalization on
   training cases at the training level only; reuse it for all evaluation levels.
7. Record metric tolerances, acceptable regressions and resource ceilings before
   candidate evaluation. Set values from development evidence, not desired test
   outcomes. There is no agreed numerical success threshold yet.

**Deliverable:** versioned split/config manifests and a written evaluation protocol.
**Gate:** no case/shape leakage, no test-selected normalization or thresholds.

### Stage 4 - Establish the unchanged Transolver baseline

1. Pin and understand the authors' actual Transolver implementation/configuration.
   Record all deviations needed for the loader, outputs or resource budget.
2. Add focused correctness checks before training: feature/target separation,
   normalization round trip, case isolation, quadrature, force conventions,
   checkpoint reload and finite forward/backward behaviour.
3. Train on the medium selected level only, with bounded epochs/steps and
   validation-selected checkpoints. Targets are fields, not another CFD solution
   supplied as an input.
4. Save full configuration, environment, normalization, histories, checkpoint,
   seed, revisions, command and actual resource use.
5. Inspect checkpoint/history and a reload evaluation before declaring success.

**Deliverable:** reproducible single-level baseline and validated evaluation path.
**Gate:** correct pipeline and interpretable optimization. A short capacity or
single-case fitting check can diagnose implementation, but is not generalization.

### Stage 5 - Measure accuracy, consistency and reference differences

Use the frozen baseline on development cases first, then the reserved test only
when the baseline protocol is fixed. Evaluate all three levels of each held-out
case; do not retrain or renormalize for each target level.

- **A: Native-reference accuracy.** Compare each prediction to the CFD solution
  on its own mesh.
- **B: Cross-mesh prediction differences.** Compare at common physical locations
  in the overlapping fluid domain, with geometry masks and a pinned interpolation
  method. Use existing data/queries; this is not new CFD mesh generation.
- **C: CFD-reference differences.** Apply the same comparison to the CFD fields.
  Quantify remapping error using identity/round-trip and development checks.
- Optionally compare all predictions to the finest selected reference as a
  separate measure of reference fidelity. Label it distinctly from A and B.
- For loads, integrate on native body surfaces using their own quadrature.
  Report field, surface and load metrics, per-case results and spatial plots.

**Deliverable:** tables/plots separating A, B and C, with paired case-level changes.
**Gate:** evidence of a reproducible weakness, evidence of robustness, or an
explicit unresolved confound. Do not treat consistency alone as accuracy.

### Stage 6 - Select one evidence-driven hypothesis

Choose the next experiment on training/validation evidence, not by optimizing the
confirmatory test. Examples, not commitments:

| Observation after pipeline checks | Candidate explanation | Isolated candidate |
| --- | --- | --- |
| Predictions vary with point-density distribution | Learned slices overrepresent densely sampled regions | Geometry-derived quadrature in slice aggregation |
| Training accuracy is concentrated in dense regions | Point-average loss mismatches physical measure | Physically weighted training loss |
| Small field errors coexist with poor loads | Surface errors/integration or cancellation dominate | First fix integration; then consider load-aware training |
| Only extreme shapes fail | Geometry extrapolation rather than a mesh effect | Separate geometry conditioning/OOD experiment |

Rule out bugs, invalid units, mapping errors, undertraining, changing numerical
schemes and poor CFD convergence before attributing failure to architecture.
Do not feed solution-derived shock flags or gradients as geometry-only inputs.
Document if adapted mesh placement itself encodes information from a prior solve.

**Deliverable:** hypothesis, causal rationale, alternatives, falsification test,
expected metrics, cost and acceptance criteria fixed before execution.
**Gate:** plausible, testable explanation within budget and reviewed prior art.

### Stage 7 - Implement and test one modification

1. Preserve an unchanged baseline path and checkpoint compatibility where feasible.
2. Implement one intervention. Do not bundle weighted aggregation, a new loss,
   extra geometry features and training changes into one claimed contribution.
3. Validate numerical correctness and gradients. Run focused tests and required
   Ruff/ty checks on changed Python files; log commands, outcomes and failures.
4. Use matched splits, training level, seeds and model-selection protocol.
   Document parameter/FLOP/memory/time differences and tuning budgets.
5. Screen on validation. Confirm promising changes with matched independent
   seeds as budget permits; three is a possible target, not a completed promise.
6. Freeze the candidate before confirmatory test comparison. Save per-case and
   per-seed outcomes, not only the best run.

**Deliverable:** baseline/candidate comparison with reproducible artifacts.
**Gate:** meets the predeclared accuracy/robustness/trade-off criteria. Otherwise
record a negative or mixed result. If test findings drive another design cycle,
reclassify that test as exploratory and obtain a fresh confirmatory holdout.

### Stage 8 - Bounded extensions, only if justified

Prioritize according to evidence and remaining budget:

1. Repeat with another training mesh level.
2. Test deliberately held-out geometry extremes.
3. Check transfer of field improvements to integrated loads.
4. Consider multi-mesh training as a separate comparator with matched data/compute
   accounting. It is not the same intervention as changing architecture.
5. Consider a second physics/dataset only if needed for a broader claim.

Each extension needs its own journal decision, budget, split/selection policy and
success criterion. Do not expand automatically into full-split or 3D training.

### Stage 9 - Finish as a standalone research package

- Consolidate the verified question, related work, methods, results and limits.
- Include negative results, seed variability, per-case metrics and compute costs.
- Distinguish reduced-data findings from full-benchmark or universal claims.
- Verify documented commands can locate the pinned configurations and artifacts.
- Package reusable data processing, split manifests, code, evaluation, checkpoints
  where distributable, and a new standalone final report.
- State whether the contribution is a benchmark finding, validated method
  improvement, negative result, or an inconclusive study with remaining blockers.
- Do not claim novelty from using this dataset, Transolver or multi-fidelity
  training alone: an existing upstream Transolver/multi-fidelity study is known.

Completion requires persistent evidence and a reproducible account, not merely a
trained checkpoint, a favorable plot or a manuscript outline.

## 4. Measurement specification to finalize during Stages 1-3

### Fields

Use physical quadrature as a common evaluation standard across methods even if
the baseline's original training loss is an ordinary point mean:

`weighted_RMSE = sqrt(sum_i w_i * ||prediction_i - reference_i||^2 / sum_i w_i)`.

Weights must represent fluid area (or boundary length for surface fields) and
match whether fields are nodal or cell-based. Check topology, nonnegative weights
and their summed measure; do not include solid nodes in a fluid-area metric.
Report relative L2 only with a documented stable denominator convention; absolute
errors remain necessary for near-zero reference quantities.

Aggregate per physical case first. Do not pool all points or treat 11 levels of
one case as 11 independent cases. Report mean, median, spread and paired changes.
Define near-wall/wake masks in fixed physical or chord-scaled coordinates before
candidate comparison, not as a fraction of whichever nodes a mesh contains.

### Loads

Pressure force per unit span is `F_p = -integral_body (p - p_ref) * n ds`.
Total force additionally needs the correctly oriented wall-shear contribution.
For kinematic pressure/shear, dimensional forces require density; coefficient
normalization may cancel density if applied consistently. Verify rather than
guess the stored conventions.

Project into lift/drag directions defined by the freestream and use documented
reference length/area, density and speed. Check closed-boundary normal balance,
pressure-gauge invariance and agreement with supplied references. Report absolute
coefficient error; do not rely on relative lift/drag error near zero.
Pressure-only drag must never be labelled total drag.

### Evidence and visuals

Keep per-case/level/seed metrics and geometry/condition metadata. Use shared color
limits for reference/baseline/candidate fields and common limits for error plots.
Include surface pressure curves and representative wall/wake views. Choose
illustrative cases by a documented rule, not only the best-looking examples.

## 5. Reproducibility and research-record contract

The mandatory rule is in [AGENTS.md](../../AGENTS.md). The operational templates
and current-state record are in [JOURNAL.md](JOURNAL.md).

When implementation begins, choose minimal isolated source/test/output locations
consistent with repository patterns and record them. Do not create placeholder
packages or large output directories during this handoff. Large data and
checkpoints stay outside versioned documentation; record their resolved paths,
revisions and checksums, and ignore only the specific new output locations.

Each experiment must eventually have a persistent run ID and machine-readable
record containing:

- Hypothesis, status, timestamps/timezone, command and actual exit outcome.
- Dataset revision, file/case/level manifests, split revision/checksum.
- Source commit plus dirty-diff/patch provenance if uncommitted.
- Environment, hardware, seeds, architecture, outputs, losses and normalization.
- Optimizer, schedule, stopping/checkpoint criterion and actual completed steps.
- Metrics, resource use, histories, checkpoint and figure paths.
- Failures, exclusions, deviations, limitations and the journal decision.

Never erase a failed run to make the record look clean. Preserve enough evidence
to diagnose it; document any approved storage cleanup and what was retained.

### Not decided yet

Hardware/budget; exact case IDs, counts and levels; upstream configuration;
field-output support; admissible numerical-setting differences; quadrature and
remapping implementation; metric tolerances and primary endpoint; final holdouts;
number of seeds; any architectural change; and any final publication venue.

These require evidence after the fresh start. They are intentionally not filled
with guessed values.
