# Geometric Deep Learning Surrogates for CFD — Project Write-Up

## 1. Goal

Build a fast neural surrogate (reduced-order model) that predicts steady CFD flow fields directly on the unstructured simulation mesh, for unseen geometries and inflow conditions. The motivating workflow is Siemens STAR-CCM+ PhysicsAI, which uses a transformer operator. The project asks whether a **mesh-native graph neural network (GNN)**, with optional global attention, can match or beat that kind of model, especially near walls where loads are decided. The project is run as a research diary ([RESEARCH_LOG.md](RESEARCH_LOG.md)) and an IEEE-style report ([paper/main.tex](paper/main.tex)). Every change is motivated, measured on a fixed split and checked visually against CFD on a shared colour scale.

## 2. Inputs

| Dataset | What it is | Model inputs |
|---|---|---|
| **Private STAR-CCM+ bluff body** (main study) | 30 designs of a 2D body in a 3 × 1 m channel, θ = (P_D1, P_D2, V_in). 279,177 fluid cells and 1.4 M directed edges, read from `.simh` (HDF5) exports. | **Nodes = finite-volume cells.** Centroid position, cell area (rebuilt from closed face loops with the shoelace formula; agrees with an independent calculation to ≈6e-8) and wall distance. The design vector θ is copied to every node. **Edges = shared faces**: unit direction, spacing / local cell size and log area ratio. Later versions add body- and domain-scaled ("two-scale") coordinates, blockage and a Reynolds proxy. |
| **AirfRANS** (public 2D RANS airfoils) | Reduced split: 96 train / 16 validation / 40 test cases, plus the official 200-case test set. | 7 features per mesh node: x, y, inlet velocity (u∞, v∞), wall distance and wall normal. **Hybrid edges**: [unit direction, log distance, dx, dy]. 32k nodes are sampled per training step. |
| **ShapeNet-Car** (public 3D) | Same 96/16/40 reduced split. | Position, distance to the surface and normal/direction. An optional *body frame* uses (pos − centre)/L_ref. Edges come from the mesh (self-loops removed) and carry 7 features. |

All features and targets are standardised using **training-split statistics only**.

## 3. Outputs

* **Private dataset:** cell pressure, predicted as the pressure coefficient C_p = p / (½ρV²) and converted back to pascals for every metric. An earlier surface-only model predicted wall pressure and shear and integrated them into drag.
* **AirfRANS:** u, v, p and ν_t at every node. The final recipe predicts **dimensionless** U/U∞, C_p and ν_t/U∞. Lift is then integrated from the predicted surface fields.
* **ShapeNet-Car:** velocity on exterior nodes and pressure on the car surface. Pressure drag is integrated using quad-lumped area weights.

## 4. Neural architecture

The main model is `Milestone1_GNN` in [model.py](model.py). It follows the MeshGraphNets **encode–process–decode** pattern. Diagrams are in [NETWORK_DIAGRAM.md](NETWORK_DIAGRAM.md).

1. **Encoder**: a 2-layer MLP that maps [node features, design parameters] to a hidden vector of width d (32 by default).
2. **Processor**: L = 3 stages. Each stage has two parts:
   * **Local message passing** (`MessagePassingBlock`). An edge MLP computes m_ji = φ_e(h_j, h_i, e_ji). Messages are summed (or optionally averaged, or combined with a GATv2-style edge-aware attention). A residual node MLP then updates h_i ← h_i + φ_n(h_i, Σm, graph-mean). Both MLPs are Linear–LayerNorm–act–Linear.
   * **Global mixer** (optional; this is what turns the GNN into a hybrid):
     * `LatentGlobalAttention`: M = 32 learned tokens. Cells write to the tokens by cross-attention, the tokens attend to each other, and the tokens write back to the cells. Cost is O(NM + M²) instead of O(N²).
     * `SliceGlobalAttention`: a Transolver "physics-attention" block. Cells are softly assigned to 32 learned slices, attention runs over the slices, and the result is mapped back to the cells.
     * Attention runs **separately for each design**, so information never leaks between graphs in a batch.
3. **Decoder**: an MLP that maps the hidden state to the output fields.
4. **Domain branch** (optional, inspired by AB-UPT). One extra module runs before the backbone:
   * `surface`: a 16-slice Transolver over wall nodes only.
   * `volume`: an extra Transolver over exterior nodes only.
   * `nearwall`: message passing restricted to a thin band near the wall.
   * `geometry` / `geometry_norm`: a PointNet-style max-pool over the wall points, which conditions every node.

   The branch's output is added locally to its own nodes, and its mean is passed to every node.

**Leading configuration:** `gnn_hybrid_slice_surface` with dimensionless targets on AirfRANS (58k parameters), and `gnn_hybrid_slice` on ShapeNet-Car (49k parameters). The authors' Transolver has 3.9–6.0 M parameters.

## 5. Key decisions and why

| Decision | Reason / evidence |
|---|---|
| Build the graph from FV cells and faces, not a point cloud | Uses the solver's own connectivity and works natively on unstructured meshes of any size. The reconstructed areas allow area-weighted losses and true-cell plots. |
| **Predict C_p rather than raw pressure** | Removes the leading V² dependence so the network only has to learn the effect of shape. Five-fold CV: mean RMSE 6.62 → 5.71 Pa (−13.8%). This is the most robust result in the project. |
| **Near-body-balanced loss** (50% whole-domain area average + 50% near-wall area average, per design) | The region within 0.05 m of the wall holds 67.6% of the cells but only 1.73% of the area, so a pure area loss almost ignores the wall. On one fold, near-body RMSE fell 29.6 → 14.7 Pa for an 8% whole-domain cost. Membership depends only on geometry, so no target information leaks. |
| Single-design overfit test first | Separates capacity from generalisation. The network can fit one design to 0.24 Pa RMSE, so the weak results are a generalisation problem. |
| **Latent-token global attention instead of full attention** | Pressure is elliptic (global), while 3 message-passing hops are local. Full N² attention would need 2.5e9 pairs per head at 50k cells. 32 tokens give every cell a global path at about 3e6 pairs. This was a deliberate compromise, deferred rather than rejected on accuracy grounds. |
| Parameter-matched controls, nested inner-validation selection, explicit regret ranking | The first attention result was confounded by its 3.7× larger parameter count. A matched plain GNN recovered most of the gap, so part of the effect was capacity. |
| tanh activations (tested as an option) | Same parameter count and same initial weights, so it is a clean comparison. The latent model improved to 2.92 Pa mean / 9.35 Pa near-body, versus 4.97 / 19.93 Pa for the original GNN. |
| Two-scale inputs and a stratified split; body-length-only scaling rejected | Body length varies 12.7× inside a fixed channel. Scaling only by body length pushed small bodies far outside the training input range, and they regressed. The flow is confined, so blockage is a missing dimensionless group. The two-scale fix cut RMSE by 28%. |
| Continuous inputs (raw cell size dropped from nodes) | Latent GNN: 2.41 → 1.42 Pa. A 2× mesh-refinement test still showed **no resolution stability**, which remains an open problem. |
| **Move to public benchmarks** (AirfRANS, ShapeNet-Car) | 30 private designs with one reused fold cannot support architecture claims. On the private data the Transolver won (1.11–1.39 Pa), which prompted head-to-head tests on public data. |
| Hybrid edges [direction, log length, dx, dy] | Combines scale-free relative geometry with absolute orientation. The relative-only variant gave the lowest pressure MSE on the 200-case test, but the hybrid gave the best medians and lift (Spearman 0.971). |
| Transolver slices instead of latent tokens | Fewer parameters (49k vs 92k) and better volume MSE (0.067 → 0.041), but the surface got worse. This motivated a dedicated surface branch. |
| **Surface domain branch** | Gives the wall its own global operator. AirfRANS wall MSE fell 0.293 → 0.060, and the 14.7° high-angle outlier fell 9.96 → 1.00. Stacking it with the geometry branch hurt optimisation, so that combination was rejected. |
| **Dimensionless targets** (U/U∞, C_p, ν_t/U∞) | Applies the private-data C_p lesson to all AirfRANS outputs. Clear win: volume MSE 0.0205 (39/40 cases better than control), wall MSE 0.046, lift Spearman 0.973. |
| Rejected: force loss on cars; area-weighted attention; all-surface sampling; mean aggregation | Each was measured and either regressed or gave no consistent improvement. All of these are recorded in the log, not deleted. |

## 6. Results snapshot

* **Private bluff body:** Transolver is best (1.11 Pa mean, 2.02 Pa near-wall on GPU). The best GNN reaches 1.42 Pa. The hypothesis that face-based message passing wins near walls was **not supported** on this dataset.
* **AirfRANS (reduced data):** the 92k-parameter latent GNN beat the authors' 6M-parameter Transolver on pressure (volume MSE 0.085 → 0.056, surface MSE 0.69 → 0.14). The final hybrid-slice + surface + dimensionless recipe roughly halves those GNN errors again.
* **ShapeNet-Car:** the 49k hybrid matches the full 3.9M Transolver on surface pressure (relative L2 0.117 vs 0.118) and pressure drag (≈2.4–3.0%), but trails it on velocity (0.049 vs 0.038).

## 7. Limitations and next steps

Every architecture result rests on **one seed** and on test cases that have been inspected repeatedly. The private data has only 30 designs, and its hardest designs are parametric extrapolations (P_D1 ≈ 0.05 is absent from the inner training set). The models are not yet stable under mesh refinement. Learning-rate schedules and checkpoints differ between some comparisons. Next steps:

* Multi-seed runs and the official AirfRANS 200-case evaluation of the promoted recipe.
* Space-filling splits that report interpolation and extrapolation separately.
* Conservation (continuity/momentum) residual losses.
* FLOP, memory and runtime accounting.
* Larger 3D benchmarks (DrivAerNet, Ahmed body).
