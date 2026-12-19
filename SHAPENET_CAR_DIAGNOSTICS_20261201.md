# ShapeNet-Car: Comprehensive Saved-Run Diagnosis

Date: 2026-12-01. Scope: the ShapeNet-Car volume-field training pipeline and its wall-pressure output, not the separate private STAR-CCM+ surface trainer. No training, model inference, checkpoint promotion, or training-code changes were performed for this analysis.

## Executive Findings

1. **The full upstream Transolver remains the strongest saved exterior-velocity model.** Its mean relative L2 is 0.03823 versus 0.04873 for the best GNN branch on this metric. Newly computed pressure-drag error is 2.402%, slightly below the body-frame GNN's 2.460%; the previous claim that 2.46% was best across all ShapeNet runs was not supported because reference-model drag had not been computed.
2. **The four branch ablations produce small trade-offs, not an established winner.** Geometry has the lowest historical pressure mean, Surface the lowest GNN velocity mean, and normalized geometry/body-frame the lowest GNN pressure-drag mean. Nearwall and the tested force-loss weight are not supported.
3. **The underbody concern is supported as a spatial association, not a causal explanation.** Relative to Step 1b, body-frame increases pooled underbody pressure RMSE 8.586 -> 9.209 (+7.3%) and area-weighted RMSE 8.937 -> 10.046 (+12.4%). Upper-body RMSE improves slightly, 5.594 -> 5.551. Body-frame and a new geometry branch changed together; actual ground clearance is not verified.
4. **The proposed 70-80% wake concentration is not observed under the measured definitions.** The car-width/height downstream wake box contains 36.7% of Step 1b velocity squared error and 34.6% of body-frame error, with 9.03% of exterior nodes. The entire downstream half-space contains 54.3% and 51.8%, respectively. These are node-weighted, not volume-weighted, shares.
5. **Lower drag error partly hides cancellation, rather than uniformly better pressure.** Body-frame beats Step 1b on drag for 27/40 cars, pressure for 17/40, and velocity for 13/40. Mean two-sign-group cancellation increases 21.1% -> 34.4%, while the absolute face-error budget slightly worsens. Upstream-facing force error improves; downstream-facing error worsens. A rear-only remedy is not justified.
6. **A newly verified data/geometry issue affects interpretation of previous ablations.** Each surface file contains 3,682 points, but only 3,586 are referenced by the 3,584 car quads. The other 96 points extend beyond the actual car. They contribute 17.7% of Step 1b's historical wall-pressure squared error and contaminate bounding-box-based body dimensions if not excluded.
7. **No clear SUV-versus-sedan failure rule emerges.** Worst cars span multiple aspect ratios; velocity error has weak, non-significant associations with height/length and the rear-roof proxy. Explicit vehicle classes and reliable CAD slant angles are unavailable.
8. **The last 50 epochs are not simply flat, but the end is nearly flat.** Step 1b decreases from 0.10242 at epoch 101 to 0.08836 at 150; its last nine-epoch improvement is only 0.21%. Body-frame's best recorded validation checkpoint is epoch 121, not 150. Existing training uses OneCycleLR, not cosine. A longer cosine run would change both budget and schedule, not offer demonstrated free performance.

## Evidence and Reproduction

- [Complete numerical tables](volume_results/shapenet_diagnostics_shell_20261201/tables.md): all full-run means/medians, spatial errors, force decomposition, convergence, paired wins, top five outliers per metric/run, and pilot inventory.
- [All 400 car/model rows](volume_results/shapenet_diagnostics_shell_20261201/all_cases.csv).
- [150 ranked-outlier rows](volume_results/shapenet_diagnostics_shell_20261201/ranked_outliers.csv): five worst cars per full model for velocity, pressure drag, and historical pressure, including morphology proxies.
- [Detailed audit JSON](volume_results/shapenet_diagnostics_shell_20261201/diagnostics.json): all regional numerators/denominators, signed force components, histories, configurations, pairwise results and correlations.
- [Fleet heatmap](volume_results/shapenet_diagnostics_shell_20261201/fleet_error_heatmap.png) and [validation tails](volume_results/shapenet_diagnostics_shell_20261201/validation_tails.png).
- [Reproducible diagnostic implementation](benchmarks/shapenet_car/diagnose.py).

From the project root, choose a new output directory:

```powershell
uv run python -m benchmarks.shapenet_car.diagnose --output volume_results/shapenet_diagnostics_new
```

The command reads saved predictions/checkpoint histories and original surface meshes. It does not construct or execute a neural network. It checks all 40 case IDs against the manifest; all corresponding positions, masks and CFD arrays match exactly across ten full runs. Recomputed historical field means match saved metrics within numerical tolerance. Face-based and nodal-lumped pressure forces agree, and saved force weights match recomputed weights where present. Split metadata is checked where saved; upstream training identities/seed cannot independently be proved from endpoint logs.

## 1. Which Runs Were Included?

Ten completed, full-budget models have saved predictions for the same 40 held-out cars. All were trained for 150 epochs using the reduced 96-training/16-validation protocol. These are final-checkpoint evaluations, not a new best-validation evaluation.

| Run | Parameters | Historical pressure mean / median | Exterior velocity mean / median | Pressure-drag error mean / median (%) |
| --- | ---: | ---: | ---: | ---: |
| Full upstream Transolver | 3,860,804 | 0.11794 / 0.11753 | **0.03823 / 0.03516** | **2.402 / 1.923** |
| Small upstream Transolver | 26,736 | 0.14884 / 0.13976 | 0.06005 / 0.06003 | 3.491 / 2.737 |
| Hybrid slice control | 49,360 | 0.11667 / 0.11163 | 0.05054 / 0.04949 | 2.986 / 2.013 |
| + Geometry | 51,600 | **0.11564** / 0.10752 | 0.05005 / 0.05035 | 2.626 / 2.194 |
| + Surface | 58,244 | 0.11589 / 0.10650 | 0.04873 / 0.04727 | 2.920 / 2.338 |
| + Nearwall | 57,040 | 0.11762 / 0.11042 | 0.05321 / 0.05201 | 3.668 / 3.265 |
| + Volume | 58,388 | 0.11599 / **0.10484** | 0.04965 / 0.04745 | 3.148 / 2.848 |
| Step 1b: clean edges + corrected velocity loss | 49,360 | 0.11669 / 0.11068 | 0.04914 / 0.04673 | 3.021 / 2.664 |
| Step 2: Step 1b + force loss, weight 0.5 | 49,360 | 0.12703 / 0.11933 | 0.05412 / 0.05211 | 4.182 / 3.495 |
| Geometry_norm + body-frame, Step 1b loss | 51,696 | 0.11886 / 0.11161 | 0.05038 / 0.04791 | 2.460 / 1.929 |

Pressure/velocity are means or medians of per-car relative L2, not percentages of squared error. Pressure drag is the per-car absolute error in quad-integrated pressure force along z, divided by the absolute CFD pressure-force component. It excludes shear and is not the supplied total-drag coefficient.

Seven additional saved evaluations are one-epoch pilots with 2/1/1 train/validation/test cases: two initial hybrid pilots and five domain-branch pilots (control, Geometry, Surface, Nearwall, Volume). Their saved metrics and checkpoint epochs were inspected and are listed in the full tables; they are pipeline checks, not accuracy/ranking evidence. The two identical control/final-pilot scores must not be interpreted as independent corroboration.

The buggy **Step 1a** run was also considered, but its artifacts were deliberately deleted before this session. Its logged pressure/velocity means, 0.12984/0.04174, are historical claims only and were not recomputed. Its velocity term was multiplied by an unintended factor of about 21.245. It is not a valid matched-loss ablation. The initial one-/ten-car upstream runtime probes were timing checks, not converged training experiments, and have no comparable 40-car prediction set.

No saved trained `gnn`-only or `local_transolver` ShapeNet evaluation was found. Implemented model options are not evidence of completed training. The original hybrid ZIP is not counted as another experiment alongside its extracted result.

## 2. What the Code Actually Trains

The requested top-level files were checked, but their roles differ:

- [model.py](model.py): shared message-passing backbone, optional latent or slice global mixer, and additive domain branches. ShapeNet uses three width-32 local blocks followed by 32-slice/four-head global blocks, with an optional single pre-backbone domain branch. Branches are alternatives, not successive stages of one combined model.
- [physics.py](physics.py) and [train.py](train.py): private STAR-CCM+ surface pressure/shear and x-drag training. These do not define ShapeNet z-drag or ShapeNet volume training.
- [train_volume.py](train_volume.py): private STAR-CCM+ cell-centred volume-pressure experiments, with area/near-body loss and AdamW/cosine. Its near-body bands and schedule are not the ShapeNet training protocol.
- [ShapeNet runner](benchmarks/shapenet_car/run.py), [training adapter](benchmarks/shapenet_car/training.py), and [loader](benchmarks/shapenet_car/data.py): the controlling ShapeNet path. It predicts three velocity components and one pressure output on full point graphs, uses Adam/OneCycleLR, and evaluates pressure on the surface-file mask and velocity on its complement. Exterior pressure placeholders are not valid targets for a whole-domain pressure assessment.

Historical hybrid/branch losses use all-node standardized velocity MSE plus 0.5 standardized masked-pressure MSE. Step 1b uses exterior velocity only and mean-one component weights proportional to training target variance. Relative to the historical control, it changes edge self-loops, velocity support and component weighting together; it is not an isolated self-loop experiment. Step 2 adds relative squared 3D pressure-force error with weight 0.5. Body-frame adds normalized positions/distances and a new geometry/normals branch on top of Step 1b.

The component weights approximately `[0.078, 0.068, 2.855]` improve physical streamwise velocity but reduce attention to transverse components. Pooled per-axis relative L2 moves from control `[0.1781, 0.2179, 0.0477]` to Step 1b `[0.2531, 0.2884, 0.0425]`, and body-frame `[0.2598, 0.2893, 0.0435]`. The physical z-error share falls from 85.5% to about 71.5%, partly because x/y errors increase. A scalar velocity score alone hides this trade-off.

### Geometry and Invariance Caveats

The current loader and geometry branches use all surface-file points when computing centres and extents. They therefore include the 96 unreferenced points. The resulting `L_ref` is not verified to be actual car-body length. Normalizing this point set is not the same operation as normalizing the connected car shell.

Furthermore, the complete body-frame model is **not established to be exactly scale invariant**: its edge features still use raw positions, including `log(distance)` and absolute displacement. Unit tests for a normalized branch/input do not prove invariance of the entire network. Its targets remain dimensional. The Nearwall branch also uses a distance ratio computed with the all-point x extent, not the actual connected-car streamwise length. This is another reason not to interpret its label as a physically calibrated boundary layer.

These are code/data audit findings, not new training ablations. No training implementation was changed here.

## 3. Spatial Error Distribution

All physical bounds below come from vertices referenced by the car surface quads, not all points in the surface file. Positions and pressure are reported in dataset units; metre/Pa conventions were not independently certified for this audit. The requested 0.15 band is applied in the saved coordinate units.

- Underbody: connected-shell points with `y < shell_y_min + 0.15`.
- Upper body: the remainder of the connected shell. These two masks are disjoint and cover the car shell.
- Front/rear halves: connected-shell points below/above the midpoint of the shell z extent. These overlap the underbody/upper partition and must not be added as independent zones.
- All downstream: exterior points with `z > shell_z_max`.
- Wake box: all-downstream points additionally within the car's x and y bounds, extending to the available downstream sampling limit. This is a geometric box, not a detected recirculation region.

| Full-budget model | Underbody RMSE | Upper-body RMSE | Front RMSE | Rear RMSE | Wake-box share of exterior velocity SSE (%) | All downstream share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Transolver | 8.987 | 5.619 | 9.229 | 2.913 | 44.77 | 64.74 |
| Small Transolver | 10.423 | 7.707 | 11.584 | 3.934 | 33.57 | 50.45 |
| Hybrid control | 8.719 | 5.633 | 9.030 | 3.070 | 37.48 | 55.50 |
| + Geometry | 8.670 | 5.519 | 8.889 | 3.104 | 35.34 | 53.64 |
| + Surface | 8.718 | 5.474 | 8.903 | 3.036 | 35.84 | 53.62 |
| + Nearwall | 8.441 | 5.784 | 8.943 | 3.233 | 36.79 | 53.30 |
| + Volume | 8.765 | 5.552 | 8.965 | 3.131 | 37.05 | 55.28 |
| Step 1b | 8.586 | 5.594 | 8.916 | 3.072 | 36.71 | 54.31 |
| Step 2 force | 9.281 | 6.373 | 9.857 | 3.524 | 35.87 | 52.23 |
| Geometry_norm + body-frame | 9.209 | 5.551 | 9.261 | 3.050 | 34.60 | 51.78 |

These pressure RMSEs pool squared errors over nodes. They are not mean-per-car relative L2 and should not be compared numerically with the fleet table. Wake shares pool node-wise velocity-vector squared error; a 36.7% SSE share is not 36.7% of the value 0.04914. No volume quadrature is available in these saved evaluation arrays, so this is not a volume-integrated energy-error result.

### Underbody Interpretation

Body-frame improves nodal underbody RMSE on only 13/40 cars and area-weighted underbody RMSE on 15/40; upper-body nodal RMSE improves on 25/40. The underbody share of car-shell pressure SSE rises from 50.7% to 54.6%. This is genuinely more localized than a uniform wall regression.

However, it does **not** mathematically prove lost ground clearance: architecture, parameter count and node frame changed together; existing body bounds include unreferenced points during training; the actual ground plane is not established by the exported sample bounds. Connected-shell `y_min` ranges from 0.055 to 0.333, but includes the geometry's lowest points and must not automatically be called floor-pan ground clearance. No ground clearance from a documented ground boundary or validated wheel/floor geometry was available.

### Front and Wake Interpretation

The front half contributes 89.2% of connected-shell pressure SSE for Step 1b and 90.1% for body-frame. This contradicts a blanket claim that only rear pressure remains difficult. Some of this is pressure-amplitude and sampling-density weighting; a front/rear RMSE comparison is not a comparison of normalized local aerodynamic difficulty.

The wake is error-dense: 9.03% of exterior nodes hold 34.6-36.7% of velocity SSE for the two focus models. But roughly two-thirds of their velocity SSE remains outside the bounded box. Reducing the wake percentage can also mean larger errors elsewhere; it is not itself an improvement score. The full Transolver has a larger wake fraction while having much lower total velocity error.

Example [CFD / Step 1b / body-frame velocity and matched error maps](volume_results/shapenet_diagnostics_shell_20261201/1a56d596c77ad5936fa87a658faf1d26_velocity.png) show concentrated errors downstream and around the roof-flow transition, not only in a compact rear bubble. This is a projected central slab, not a resolved recirculation/streamline diagnosis.

## 4. Surface-File Points That Are Not Car Faces

For every held-out car, there are 3,682 points in the surface-file mask, 3,586 quad-referenced car vertices, and 96 unused points. The 96 are 2.61% of the historical pressure metric's points but account for 17.70% of Step 1b pressure SSE, 17.12% for body-frame, and 15.17% for full Transolver. They have no surface-face area and do not enter quad-integrated pressure drag.

Mean per-car pressure relative L2 restricted to the connected shell is 0.10605 for Step 1b, 0.10810 for body-frame, 0.10468 for Geometry, 0.10536 for Surface, and 0.10908 for full Transolver. The Step 1b/body-frame pressure ordering remains the same after removing the 96 points; they are not the entire explanation of that regression.

These points also extend the apparent car box. For the first case, all-point y_min is -0.1812 but connected-shell y_min is 0.1469. For the worst Step 1b velocity case, all-point length is 7.356 while actual connected-shell length is 4.212. Treating these outer points as body geometry would misplace underbody zones, overestimate car dimensions and incorrectly report that the saved exterior domain has no wake. Their intended dataset semantics need checking before changing the training loader; this audit identifies topology and metric effects, not their original purpose.

The three recurrent worst-pressure cars remain difficult on the connected shell: for Step 1b, `13d090...` has all-point/shell relative L2 0.2128/0.2089, `1c490b...` 0.2125/0.2063, and `1724ae...` 0.2033/0.1893. Therefore these shared failures are not simply isolated-point metric artifacts.

## 5. Pressure-Drag Decomposition and Cancellation

Flow is +z and up is +y. Signed enclosed volumes are positive for all 40 quad shells, consistent with outward face winding. With outward normals, upstream-facing/front surfaces mostly have `n_z < 0`, not `n_z > 0`. Physical pressure traction on the body is `-p n`; the historical diagnostic uses `sum(p A_z)`. A common sign reversal changes neither absolute relative drag errors nor cancellation fractions.

Exact quad integration uses the same face-average nodal pressure convention as the existing lumped force metric. Faces are partitioned by the sign of their own area vector, not averaged nodal normals. Sign groups are orientation groups, not exactly geographic halves or a pure base patch.

| Model | Mean net pressure-drag error (%) | Mean abs. upstream-facing component error / CFD net drag (%) | Downstream-facing equivalent (%) | Mean two-group cancellation (%) | Integral absolute face error / CFD net drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Transolver | 2.402 | 2.112 | 1.349 | 24.0 | 14.831 |
| Small Transolver | 3.491 | 2.682 | 1.869 | 25.2 | 19.890 |
| Hybrid control | 2.986 | 2.365 | 1.590 | 25.1 | 14.535 |
| + Geometry | 2.626 | 2.068 | 1.566 | 30.1 | 14.080 |
| + Surface | 2.920 | 2.481 | 1.747 | 31.1 | 14.326 |
| + Nearwall | 3.668 | 2.741 | 2.038 | 19.9 | 15.144 |
| + Volume | 3.148 | 1.898 | 2.137 | 22.5 | 14.636 |
| Step 1b | 3.021 | 2.653 | 1.388 | 21.1 | 14.475 |
| Step 2 force | 4.182 | 3.190 | 2.118 | 21.9 | 16.824 |
| Geometry_norm + body-frame | 2.460 | 2.161 | 1.777 | 34.4 | 14.685 |

For each car, two-group cancellation is `1 - abs(e_negative + e_positive) / (abs(e_negative) + abs(e_positive))`; the table averages that fraction. Component errors use the **same CFD total-drag denominator**, avoiding unstable normalization by a small signed component. The component absolute errors do not sum to the net error because of cancellation. Within each sign group, additional spatial cancellation is possible; the absolute face-error integral detects it.

Body-frame reduces net drag error by 18.6% versus Step 1b, but upstream-facing component error falls 18.5% while downstream-facing error rises 28.0%. The absolute face-error budget rises 14.475% -> 14.685%. Thus the lower net scalar error does not establish a uniformly better car pressure field or better base suction. The hypothesis that 90% of remaining drag error comes exclusively from rear base pressure is not supported by this decomposition.

## 6. Paired Wins and Robustness

| Candidate versus historical hybrid control | Pressure wins / 40 | Velocity wins / 40 | Pressure-drag wins / 40 |
| --- | ---: | ---: | ---: |
| Full Transolver | 16 | 38 | 20 |
| Small Transolver | 2 | 3 | 16 |
| + Geometry | 23 | 21 | 20 |
| + Surface | 28 | 27 | 20 |
| + Nearwall | 18 | 11 | 15 |
| + Volume | 23 | 26 | 20 |
| Step 1b | 19 | 27 | 15 |
| Step 2 force | 3 | 8 | 15 |
| Geometry_norm + body-frame | 14 | 20 | 21 |

Body-frame versus Step 1b wins 27/40 pressure-drag cases, so the mean improvement is not just a single lucky car. Its median paired drag-error reduction is 0.00462 (0.462 percentage points). Removing any single car preserves a negative mean difference, from -0.742 to -0.419 percentage points. Nevertheless the paired Wilcoxon p-value is 0.100: this is limited one-run screening evidence, not a demonstrated repeat-seed advantage.

Its pressure/velocity wins against Step 1b are only 17/40 and 13/40. Paired p-values are 0.314 and 0.0436 respectively. All p-values in the JSON are exploratory, uncorrected for multiple comparisons, and concern cases for fixed trained networks, not independent training seeds. Do not select architectures or declare population significance from this repeated test set.

Against full Transolver, body-frame wins only 18/40 pressure-drag cases; the mean difference is +0.0583 percentage points and paired p = 0.942. They are effectively unresolved on this scalar under this protocol, while full Transolver clearly has lower velocity error. Surface has the lowest mean 3D pressure-force relative L2 (0.13996), compared with full Transolver 0.14157 and body-frame 0.14628; this is yet another metric with a different ordering.

## 7. Which Car Shapes Fail?

All five worst cases per model/metric, with full IDs and connected-shell morphology, are in the [outlier table](volume_results/shapenet_diagnostics_shell_20261201/tables.md) and [sortable CSV](volume_results/shapenet_diagnostics_shell_20261201/ranked_outliers.csv). The following focus-model examples answer the original top-three question directly.

| Run / metric | Rank | Case ID | Error | H/L | Rear-roof proxy (deg) |
| --- | ---: | --- | ---: | ---: | ---: |
| Step 1b velocity | 1 | 1a56d596c77ad5936fa87a658faf1d26 | 0.07483 | 0.319 | 26.82 |
| Step 1b velocity | 2 | 1d0a46cfc2799eefdeea60824a43a0b | 0.06867 | 0.265 | 16.31 |
| Step 1b velocity | 3 | 1736b8494abf38ba4eb766e5a46fceab | 0.06645 | 0.296 | 12.43 |
| Body-frame velocity | 1 | 1a56d596c77ad5936fa87a658faf1d26 | 0.07538 | 0.319 | 26.82 |
| Body-frame velocity | 2 | 1d0a46cfc2799eefdeea60824a43a0b | 0.06771 | 0.265 | 16.31 |
| Body-frame velocity | 3 | 158a95b4da25aa1fa37f3fc191551700 | 0.06449 | 0.262 | 14.62 |
| Step 1b pressure drag | 1 | 1cd50bde9a3e711637b0898eccd7168 | 8.660% | 0.253 | 17.90 |
| Step 1b pressure drag | 2 | 1c1bd2dcbb13aa5a6b652ed61c4ad126 | 7.783% | 0.276 | 15.48 |
| Step 1b pressure drag | 3 | 139718b631cbca546a36136419d55d5c | 7.069% | 0.240 | 16.90 |
| Body-frame pressure drag | 1 | 1aef0af3cdafb118c6a40bdf315062da | 9.178% | 0.239 | 10.70 |
| Body-frame pressure drag | 2 | 1c66dbe15a6be89a7bfe055aeab68431 | 8.242% | 0.258 | 11.56 |
| Body-frame pressure drag | 3 | 1acfbda4ce0ec524bedced414fad522f | 6.918% | 0.256 | 13.79 |

The rear-roof proxy fits the 95th-percentile y envelope of central-width surface points over eight bins in the last 40% of car length, then reports the signed downward angle of the fitted slope. It is sensitive to roof/trunk transitions and is **not** a labelled fastback angle or a reliable square-back classifier. Height/length, width/length and y_min are geometric measurements, not semantic vehicle classes.

For Step 1b, velocity error versus H/L has Spearman rho 0.173, p = 0.285; versus the roof proxy rho 0.200, p = 0.216. For body-frame the corresponding values are 0.117 (p = 0.472) and 0.209 (p = 0.195). These weak relationships do not support an SUV/van-specific failure hypothesis. The top velocity car is a relatively tall, short-body example, but the next cases are lower/longer; drag outliers include low H/L shapes. Do not infer a fleet-wide archetype from one attractive visual example.

Among the 23 cars on which Step 1b has better historical pressure than body-frame, median H/L is 0.2661 versus 0.2619 for the other 17; median shell y_min is 0.1487 versus 0.1469. Mann-Whitney p-values are 0.511 for H/L, 0.763 for W/L, 0.622 for y_min, and 0.338 for the roof proxy. No clear shared geometric discriminator was established. These are uncorrected exploratory checks, not evidence that geometry is irrelevant.

## 8. Convergence, Checkpoint Choice and Schedule

Only six validation observations are recorded between epochs 100 and 150: 101, 111, 121, 131, 141, 150. Endpoint upstream logs do not contain curves, so no reference-model tail slope can be recovered without missing training logs. No claim is made about their convergence.

| Run | Best recorded epoch | Best / final validation loss | Epoch 141 -> 150 change |
| --- | ---: | ---: | ---: |
| Hybrid control | 150 | 0.09903 / 0.09903 | -0.19% |
| + Geometry | 150 | 0.10215 / 0.10215 | -0.69% |
| + Surface | 150 | 0.10392 / 0.10392 | -0.59% |
| + Nearwall | 141 | 0.10607 / 0.10621 | +0.13% |
| + Volume | 150 | 0.10048 / 0.10048 | -0.39% |
| Step 1b | 150 | 0.08836 / 0.08836 | -0.21% |
| Step 2 force | 141 | 0.11264 / 0.11306 | +0.37% |
| Geometry_norm + body-frame | 121 | 0.08637 / 0.08717 | +0.16% |

All eight GNN least-squares slopes over epochs 101-150 are negative, but that does not establish a negative endpoint derivative. Body-frame improved sharply by 121 and then fluctuated above that minimum; its final validation loss is 0.92% worse than best. The other nearly flat last intervals also do not demonstrate that a 200-250-epoch run would improve held-out metrics.

The full/small upstream logged objectives swap pressure and velocity weights; GNN control/branches, Step 1b/body-frame, and Step 2 also optimize different objectives. Their raw validation values must not be ranked as a common score. Full/small values recomputed earlier under the intended unweighted objective were 0.08532/0.13845, but no new validation inference was done here.

The cheapest next checkpoint investigation would be a separately authorized inference-only evaluation of retained best-validation checkpoints, especially body-frame epoch 121, under a predeclared common set of field/force metrics. This was not performed because this report is restricted to existing predictions. Training longer remains a possible experiment, not a conclusion; changing OneCycleLR to cosine should be a separate controlled schedule test.

## 9. Per-Ablation Conclusions

- **Full versus small Transolver:** the large model's much lower velocity error is not matched by any saved GNN; width/depth/capacity/initialization differ jointly. No efficiency claim is justified from runs on differing hardware.
- **Hybrid versus small Transolver:** the hybrid meaningfully improves both pressure and velocity at unequal parameter count and architecture. It does not isolate a mesh-message-passing mechanism.
- **Geometry branch:** best historical mean pressure and a lower pressure-drag mean than control, but only 20/40 drag wins. Small pressure gains persist on the connected shell. The geometry branch consumes unreferenced points too.
- **Surface branch:** strongest saved GNN mean velocity and lowest 3D pressure-force error. Its pressure-drag mean slightly improves control, but only 20/40 cases win; this is not a uniform force improvement.
- **Nearwall branch:** slightly lower underbody RMSE does not rescue worse upper-body, overall velocity and integrated drag. More near-wall compute did not produce a balanced improvement with this band/branch definition.
- **Volume branch:** lowest historical pressure median, but pressure-drag mean/median worsen. A better pressure median is not a drag guarantee.
- **Step 1a:** invalid velocity/pressure balance due to a fixed implementation bug; artifacts unavailable. Do not select it despite its low velocity scalar.
- **Step 1b:** preserves pressure while improving overall/streamwise velocity modestly, at the cost of transverse components. Edge cleanup and loss changes are bundled. Keep it as a clearly specified comparator, not a proven architecture improvement.
- **Step 2:** all three main field/drag means regress versus Step 1b; both orientation-group force errors worsen. Reject this tested weight, not every possible physics/force regularizer.
- **Geometry_norm/body-frame:** lower net pressure-drag error is associated with a worse underbody, more cancellation, and worse velocity for most cars. Do not promote it as a universal field improvement or exact invariant model.
- **Pilots:** execution evidence only. They are excluded from full-budget rankings and statistical comparisons.

## 10. Decisions Before Any New Training

1. **First audit the 96 unreferenced points' intended semantics.** Preserve historical metrics, but report connected-shell pressure and documented sampling-box geometry separately. Revisit surface normals, distance calculations and geometry-branch bounds only in an explicitly tested follow-up; this report changes none of them.
2. **Use a metric dashboard, not one winning scalar:** body-only and historical pressure, floor/upper/front/rear errors, x/y/z velocity, wake/non-wake SSE, net pressure drag, signed-group errors and cancellation. Keep total drag and pressure-only drag distinct.
3. **Separate hypotheses in future ablations:** geometry_norm without body-frame, body-frame without the new branch, and retention of documented ground/domain cues if a true ground boundary is established. Do not bundle these with longer training or a scheduler change.
4. **Resolve checkpoint selection before duration tuning:** existing final-versus-best-validation differences are measurable without retraining, but require new inference and have not been evaluated here.
5. **Reserve independent tests and repeat seeds before claims.** All 40 cars have already been repeatedly examined. Cross-car paired tests do not replace training replicates, and this 96/16/40 screen is not the published full benchmark.

## Verification

- All 21 ShapeNet-specific unit tests passed, including signed cancellation, validation-tail interpretation and connected-shell bounding-box regression tests.
- Ruff lint/format and ty checks passed on the diagnostic and modified tests; tracked-file whitespace checks passed.
- All 400 car/model pairs passed independent regional-SSE and signed-force accounting assertions. All 21 local links checked across the report, guide and supersession notice resolve; 32 diagnostic PNGs were generated.
- No LaTeX compiler is installed, so the updated paper source was not compiled. No training or new inference was run.

## Analysis Problems, Corrections and Limits

Initial report generation exposed an empty-region aggregate and a NumPy scalar serialization issue; both were fixed. A focused regression test subsequently exposed the more important all-surface-point bounding-box mistake. Preliminary directories with `shapenet_diagnostics_complete`, `shapenet_diagnostics_all`, or `shapenet_diagnostics_20261201` in their names are superseded; only `shapenet_diagnostics_shell_20261201` is authoritative. The earlier preliminary conclusion that no wake points existed was wrong because it used the outer unreferenced points as the car box. The earlier sparse-underbody/three-car-area interpretation was wrong for the same reason. Neither is used in this report.

The connected-shell patch passed a synthetic test with an outlying unreferenced point, and the corrected 400-pair analysis completed. Historical results and checkpoints were not overwritten. New figures use common CFD pressure/speed scales; velocity error maps share a 99th-percentile limit, explicitly labelled, and projected points may overlap. Saved units, true ground location, semantic vehicle labels, CAD slant angles, volume-weighted errors, time-resolved wake dynamics, shear drag, independent seeds and unbiased final testing remain unavailable or unverified. No causal mechanism or production promotion follows from this post-processing alone.