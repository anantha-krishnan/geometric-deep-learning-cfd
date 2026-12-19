# Network Diagram: `Milestone1_GNN` (hybrid GNN), from [model.py](model.py)

## 1. Overview (encode – process – decode)

```mermaid
flowchart TD
    subgraph INPUTS["Inputs: one mesh = one graph"]
        X["Node features x_i<br/>position, wall distance,<br/>wall normal, inlet velocity"]
        TH["Design parameters θ<br/>copied to every node"]
        EA["Edge features e_ij<br/>unit direction, log length, dx, dy"]
    end

    X --> CAT(["concat"])
    TH --> CAT
    CAT --> ENC["Encoder MLP<br/>Linear → ReLU/tanh → Linear<br/>hidden h_i, width 32"]

    ENC --> DB{{"Optional domain branch, runs once<br/>surface / volume / near-wall / geometry"}}

    subgraph PROC["Processor: repeated L = 3 times"]
        direction TB
        MP["1 · Local message passing<br/>exchange with mesh neighbours"]
        GM["2 · Global mixer<br/>latent tokens OR Transolver slices<br/>every node can reach every node"]
        MP --> GM
    end

    DB --> MP
    EA --> MP
    GM -.->|"next layer, ×3"| MP

    GM --> DEC["Decoder MLP<br/>Linear → ReLU/tanh → Linear"]
    DEC --> OUT["Per-node outputs<br/>AirfRANS: U/U∞, V/U∞, C_p, ν_t/U∞<br/>Private 2D: C_p · Car: velocity + surface p"]
    OUT --> POST["Post-processing<br/>integrate wall pressure / shear → lift, drag"]

    classDef opt stroke-dasharray: 5 5
    class DB opt
```

Why two kinds of layer: message passing is accurate locally, but 3 layers reach only 3 mesh hops. Pressure depends on the whole domain, so a global mixer follows each local layer.

## 2. Local message-passing block (`MessagePassingBlock`)

```mermaid
flowchart LR
    HJ["h_j<br/>neighbour"] --> C1(["concat"])
    HI["h_i<br/>this node"] --> C1
    E["e_ji<br/>edge features"] --> C1
    C1 --> PE["Edge MLP φ_e<br/>Linear → LayerNorm → act → Linear"]
    PE --> M["message m_ji"]
    M --> AGG["Aggregate over neighbours j<br/>sum (default)<br/>or mean / edge-attention"]
    AGG --> C2(["concat"])
    HI --> C2
    GMEAN["graph mean of h<br/>uniform global context"] --> C2
    C2 --> PN["Node MLP φ_n<br/>Linear → LayerNorm → act → Linear"]
    PN --> ADD(("+"))
    HI -->|"residual"| ADD
    ADD --> HO["h_i updated"]
```

## 3. Global mixer: two interchangeable options

```mermaid
flowchart LR
    subgraph LAT["Option A · Latent-token attention (32 learned tokens)"]
        direction TB
        A1["N cell states"] -->|"cross-attention:<br/>cells write to tokens"| A2["32 tokens"]
        A2 -->|"self-attention + FFN<br/>tokens talk to each other"| A3["updated tokens"]
        A3 -->|"cross-attention:<br/>cells read from tokens"| A4["N cell states<br/>+ residual + FFN"]
    end

    subgraph SL["Option B · Transolver slice attention (32 slices)"]
        direction TB
        B1["N cell states"] -->|"softmax: soft-assign<br/>each cell to slices"| B2["32 slice tokens<br/>weighted averages of cells"]
        B2 -->|"self-attention<br/>among slices"| B3["updated slices"]
        B3 -->|"de-slice: same weights<br/>back to cells"| B4["N cell states<br/>+ residual + MLP"]
    end
```

Cost is O(N·M + M²) rather than O(N²). At 50k cells that is about 3 million attention pairs instead of 2.5 billion. Attention runs separately for each design, so information never leaks between graphs in a batch.

## 4. Optional domain branch (`DomainBranch`, one kind per model)

```mermaid
flowchart TD
    H["h after encoder, all nodes"] --> SEL{"branch kind"}
    SEL -->|"surface"| SB["Transolver, 16 slices<br/>wall nodes only"]
    SEL -->|"volume"| VB["Transolver, 32 slices<br/>exterior nodes only"]
    SEL -->|"near-wall"| NB["1 message-passing layer<br/>wall + nodes with d ≤ 0.02 L"]
    SEL -->|"geometry"| GB["MLP on centred wall points<br/>→ max-pool → shape vector"]

    SB --> D["Δ = update − h<br/>on the selected subset"]
    VB --> D
    NB --> D
    D --> LOC["subset nodes: h + Δ"]
    D --> BC["all nodes: + Linear(mean Δ)"]
    GB --> BC2["all nodes: + Linear(shape vector)"]
```

## Leading configurations

| Dataset | Model | Global mixer | Branch | Targets | Parameters |
|---|---|---|---|---|---|
| AirfRANS | `gnn_hybrid_slice_surface` | Transolver slices | surface | dimensionless (U/U∞, C_p, ν_t/U∞) | 58k |
| ShapeNet-Car | `gnn_hybrid_slice` | Transolver slices | none | velocity, surface p | 49k |
| Private 2D bluff body | `latent_attention32_tanh` | latent tokens | none | C_p | 92k |

For comparison, the authors' Transolver has 3.9–6.0 M parameters.
