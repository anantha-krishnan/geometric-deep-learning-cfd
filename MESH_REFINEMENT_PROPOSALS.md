# Improving Inference Under Mesh Refinement: Diagnosis and Proposals

*Written 2026-12-14. Sources: the 2026-11-24 refinement test (`volume_results/refinement_20261124/`), the AirfRANS sampling-density check, and new inference-free mesh measurements made for this note (section 2). No model was trained or rerun.*

## 1. What was observed

`refine_volume.py` splits every held-out cell into one quad per vertex. It predicts on the refined mesh, area-averages the child predictions back onto each parent, and compares the result with the CFD and with the prediction on the original mesh. "Consistency" is the RMSE between the refined-mesh prediction (parent-averaged) and the original-mesh prediction.

| Model | RMSE, original → refined [Pa] | Near-wall RMSE, original → refined [Pa] | Consistency [Pa] |
|---|---|---|---|
| Geometry inputs, sum | 2.41 → 2.43 | 6.84 → 8.80 | 2.13 |
| Continuous inputs, sum | 1.42 → 1.97 | **4.02 → 8.20** | 2.06 |
| Continuous inputs, mean | 1.91 → 3.06 | 4.90 → 7.72 | 2.67 |

The visual pattern on continuous Design_3:

* a smooth offset of about +5–10 Pa upstream and about −5 Pa downstream (low-frequency, far-field);
* suction peaks at the shoulders about 20–25 Pa deeper (high-frequency, at the wall).

AirfRANS shows a related effect. The sum-aggregation GNN's volume MSE is 0.055 at 16k nodes per pass, 0.056 at 32k and **0.062** at 64k.

## 2. Root cause: new measurements

I compared the inputs the network sees on the original and refined meshes for Design_1, Design_3 and Design_26. Training ranges come from the 24 outer-training designs.

### Finding A: the mesh is polygonal, and refinement turns every cell into a degree-4 quad

| Region (Design_3) | Quad share of cells | Mean neighbour count, original → refined | Change in summed messages |
|---|---|---|---|
| Prism layer, d ≤ 5 mm | 100% | 3.90 → 4 | ×1.03 |
| 5–50 mm | 20% | 5.50 → 4 | **×0.73** |
| Core mesh, d > 50 mm | 0.5% | 5.88 → 4 | **×0.68** |

* Cells have 5.0–5.4 vertices on average, so the refined mesh has 5.1–5.5× as many cells, not 4×. Afterwards about 98% of cells have exactly 4 neighbours.
* The log's assumption that interior quad degree is about 4 on both meshes is **wrong** for this mesh.
* With sum aggregation, the summed messages in the polygonal core shrink by about 30%. The network has never seen this. It acts as a smooth bias across the whole far field, which matches the upstream/downstream offsets.
* The 64k AirfRANS degradation is the same mechanism in reverse: denser sampling keeps more neighbours, so sums grow.

### Finding B: the refined mesh is not uniformly refined, so global averages shift

* Prism quads get 4 children each, while 6–8-sided core polygons get 6–8.
* On Design_3, cells within 5 mm of the wall fall from **30.5% to 23.4%** of the cell count.
* Every count-weighted global operation therefore moves toward the far field: the latent-token read (a softmax over cells), the graph mean in every block, and Transolver slice averages.
* The log assumed "uniform splitting preserves cell-count proportions". That is not true here.

### Finding C: spacing features shift while staying inside the training range

* **Continuous variant.** The median edge feature log(|Δx|/L_ref) shifts by **−0.99**, not the expected −0.69, because changing polygons into quads also changes centroid spacing. Yet **0% of refined edges are outside the training range** (3.8% for the finest design).
* In training, spacing is tied to position: the mesh is graded toward the wall, and small bodies have fine meshes. The network can therefore use spacing as a cue for "near the wall" or "small body". Refinement feeds it a plausible but wrong cue. A range check cannot detect this, because the values are in range but in the wrong context.
* **Geometry variant.** Its edge features (spacing / local cell size, log area ratio) are nearly unchanged: medians 1.07 → 1.00 and 0 → 0. The leaks are the node **cell area**, of which 6–12% falls outside the training range, and the neighbour count. This explains why its whole-domain RMSE barely moved while its near-wall error still grew.

### Finding D: near-wall error has a different cause from far-field error

* In the prism layer the neighbour count is unchanged (×1.03), yet near-wall error grows the most (continuous: 4.0 → 8.2 Pa).
* What does change there is the spacing: the first-cell height halves.
* **Hypothesis:** the edge MLP has learned stencil-like differences tuned to the training spacing. Halving the spacing without the network accounting for it changes the implied gradients, which matches the deeper suction peaks.
* The three message-passing hops also cover only half the physical distance after refinement.

### Refuted or unresolved hypotheses

* **"Refined near-wall cells are thinner than anything seen in training": refuted for wall distance.** 0% of refined wall distances fall outside the training range.
* **Mean aggregation:** it removes Finding A but not Findings B–D. It also discards degree and boundary information, and it was already worse on the original mesh (1.91 vs 1.42 Pa). This explains why it does not help.
* **Untested gaps:**
  * The current leading model (Transolver, and now `gnn_hybrid_slice_surface`) has **never** been refinement-tested.
  * No CFD exists on a refined mesh, so the test cannot separate model error from genuine discretisation change.
  * The synthetic test changes cell type (polygon → quad) together with cell size, so it confounds the two.

## 3. Proposals, in recommended order

### P0. Attribute the 2.1 Pa before changing the model (inference only, about 1 day)

1. **Degree-corrected inference.** On the refined mesh, multiply each cell's summed messages by (parent neighbour count / child neighbour count). Any improvement is the share caused by Finding A.
2. **Feature-frozen inference.** Feed each child its parent's spacing and area features. This measures the share caused by Finding C.
3. **Separate cell type from cell size.** Refine only the quad prism layer, which changes size but not type. Then refine only the core, which changes both.
4. **Test the models that now matter:** run `refine_volume.py` on the Transolver checkpoint, and run a refinement or sampling-density test on `gnn_hybrid_slice_surface`.
5. **Build a real reference** (STAR-CCM+). Re-mesh 2–3 outer designs at base size ×0.5 and ×2, keeping the same prism settings, and solve them. This is the only ground truth: a real re-mesh also changes prism-layer growth and cell shapes, which the synthetic split does not.

### P1. Make aggregation a quadrature, not a count (targets Findings A and B)

Replace `Σ_j m_ij` with a finite-volume-consistent face sum normalised by cell size:

  a_i = (1/A_i) Σ_f l_f · m_ij, optionally using the face normal: (1/A_i) Σ_f l_f n_f ⊗ m_ij (Green–Gauss form).

Why this should work:

* It converges to a continuous operator (a divergence or gradient) as the mesh is refined, instead of scaling with the number of faces.
* Unlike mean aggregation, it keeps boundary information, provided wall, inlet and outlet faces are added as boundary messages with a type embedding.
* Face lengths are already parsed in the loader. This is the "option (b) face-length weights" that the 2026-11-24 entry deferred.
* The earlier area weighting used **neighbour cell areas** and **log-area attention keys**. Neither is the correct quadrature for a flux operator, which may explain the mixed results.

For global reads (latent tokens, graph mean, Transolver slices), weight cells by area and test **under local refinement**, which is where count weighting breaks. Do not rely only on uniform refinement. The earlier fixed-β log-area attention keys failed on accuracy, so use a learned per-head β, initialised at 0.

### P2. Remove the spacing "shortcut" from the inputs (targets Findings C and D)

* Node inputs should be geometry-only: position (two-scale) and wall distance. Drop cell area, which the continuous variant already does.
* Edge inputs should carry direction only, or direction with spacing entering **only as a stencil denominator**: messages of the form W·(h_j − h_i)/|Δx|. This is the "differential kernel" construction of Liu-Schiaffini et al. (2024). It gives a learned directional derivative that converges under refinement, instead of an MLP that reads log|Δx| as a location feature.
* Pair this with P1. Without P1 the neighbour-count shift remains.

### P3. Train for resolution consistency (direct, cheap, and the labels are exact)

* **Parent-averaged supervision.** A finite-volume cell value is the cell average, so Σ_c A_c ŷ_c / A_parent compared with y_parent is an *exact* label on a refined mesh. Train on a mixture of native meshes, one level of refinement and agglomerated (coarsened) meshes. This avoids the piecewise-constant labels that naive child labelling would produce.
* **Label-free consistency loss.** Add λ·‖P(f(refined)) − f(original)‖², where P is the parent-averaging operator. This optimises the measured consistency metric directly.
* **Random node dropout or subgraph sampling,** as on AirfRANS. AirfRANS trains on random 32k-node subsets in which 42% of sampled nodes are isolated, which plausibly explains why it is stable between 16k and 32k nodes. The private-data runs always train on the full native graph, so they never see degree variation.

### P4. Make the receptive field physical rather than hop-based (targets Finding D and the elliptic far field)

* **Option 1: radius-graph kernel integrals with quadrature weights.** This is the graph neural operator (GNO/GINO) approach: Σ_{j∈B(x_i,r)} κ(x_i, x_j) v_j A_j / Σ A_j. A fixed physical radius means refinement adds quadrature points but does not shrink the stencil.
* **Option 2: multi-scale processing with a geometry-defined coarse level.** For example, use a fixed background grid or latent points as in GINO or X-MeshGraphNet. The coarse graph is then identical for every refinement, and only the fine-to-coarse and coarse-to-fine maps see the mesh.

### P5. Separate the field representation from the mesh (end state; matches the AB-UPT direction already taken)

* Encode the geometry plus a **fixed number of anchor points sampled with area-proportional probability**. Decode the field at arbitrary query coordinates using no mesh edges.
* Refinement then only changes the query set, so the model is invariant by construction.
* The cost is losing topological near-wall structure. AB-UPT recovers it with separate surface and volume anchor branches, as in this project's surface-branch result.

### P6. Make refinement a standard metric

For every promoted model, report alongside accuracy:

* consistency RMSE under uniform refinement;
* consistency RMSE under **local** refinement of the wake or near-wall band;
* consistency RMSE under coarsening;
* accuracy on the real re-mesh from P0.5.

Separate near-wall from far-field results, because Findings A and D act in different regions.

| Order | Proposal | Targets | Effort | Expected impact |
|---|---|---|---|---|
| 1 | P0 attribution + Transolver test + real re-mesh | all | Low | Decides which of P1–P3 matters |
| 2 | P3 parent-averaged + consistency training | A–D | Low–medium | High; directly optimises the metric |
| 3 | P1 face-quadrature aggregation + area-weighted global reads | A, B | Medium | High for far-field offsets |
| 4 | P2 differential-stencil edges | C, D | Medium | High near walls (hypothesis) |
| 5 | P4 physical-radius or multi-scale | D, far field | High | Structural fix |
| 6 | P5 anchor/query architecture | all | High | Invariance by design |

## 4. Reading list

**Discretisation invariance: theory and definitions**

* Kovachki et al., *Neural Operator: Learning Maps Between Function Spaces*, JMLR 2023, [arXiv:2108.08481](https://arxiv.org/abs/2108.08481). Formal definition of discretisation invariance, plus GNO kernel integrals with quadrature weights.
* Bartolucci et al., *Representation Equivalent Neural Operators: a Framework for Alias-free Operator Learning*, NeurIPS 2023, [arXiv:2305.19913](https://arxiv.org/abs/2305.19913). Explains why many "resolution-invariant" models alias across resolutions, and how to test for it.

**Convergent local operators (P1, P2)**

* Liu-Schiaffini et al., *Neural Operators with Localized Integral and Differential Kernels*, ICML 2024, [arXiv:2402.16845](https://arxiv.org/abs/2402.16845). Stencils scaled by 1/h that converge to derivatives, and local integral kernels that converge to integrals. **The most directly relevant paper for Findings C and D.**
* Li et al., *Finite Volume Graph Network (FVGN)*, Physics of Fluids 2024, [arXiv:2309.10050](https://arxiv.org/abs/2309.10050). Message passing built on finite-volume faces and fluxes for incompressible flow on unstructured meshes.
* Horie et al., *IsoGCN*, ICLR 2021, and *Physics-Embedded Neural Networks*, NeurIPS 2022. Discrete gradient and Laplacian operators on meshes inside a GNN.
* Trask, Huang & Hu, *Enforcing exact physics in scientific machine learning: a data-driven exterior calculus on graphs*, JCP 2022. Structure-preserving discrete operators.

**Multi-scale and physical receptive field (P4)**

* Fortunato et al., *MultiScale MeshGraphNets*, 2022, [arXiv:2210.00612](https://arxiv.org/abs/2210.00612). A coarse mesh level for long-range effects, including a study of resolution effects.
* Cao et al., *Efficient Learning of Mesh-Based Physical Simulation with BSMS-GNN*, ICML 2023, [arXiv:2210.02573](https://arxiv.org/abs/2210.02573). Bi-stride pooling hierarchy built without hand-made coarse meshes.
* Nabian et al., *X-MeshGraphNet*, 2024, [arXiv:2411.17164](https://arxiv.org/abs/2411.17164). Multi-scale GNN that builds graphs directly from geometry (point clouds) rather than the simulation mesh.
* Li et al., *Geometry-Informed Neural Operator (GINO) for Large-Scale 3D PDEs*, NeurIPS 2023, [arXiv:2309.00583](https://arxiv.org/abs/2309.00583). GNO maps from mesh to latent grid and back; evaluated across discretisations on car aerodynamics.

**Mesh-free / anchor-query architectures (P5)**

* Alkin et al., *AB-UPT: Anchored-Branched Universal Physics Transformers*, 2025, [arXiv:2502.09692](https://arxiv.org/abs/2502.09692). Anchor-token architecture already used here as inspiration; the decoupling of anchors from query points is the relevant part.
* Alkin et al., *Universal Physics Transformers*, NeurIPS 2024. The original anchor/latent formulation.
* Wu et al., *Transolver*, ICML 2024, and Luo et al., *Transolver++*, ICML 2025. Slice attention: read its averaging with Finding B in mind.

**Training across resolutions (P3)**

* de Avila Belbute-Peres et al., *Combining Differentiable PDE Solvers and Graph Neural Networks for Fluid Flow Prediction* (CFD-GCN), ICML 2020, [arXiv:2007.04439](https://arxiv.org/abs/2007.04439). Coarse-solver/fine-mesh coupling with explicit interpolation between meshes of different resolution.

## 5. Caveats

* All measurements in section 2 describe inputs only.
* The mechanisms linking Findings A–D to the error pattern are strongly suggested by region and sign, but they are not proven until the P0 attribution runs are done.
* All results come from one seed, on six previously inspected designs, using a synthetic refinement.
