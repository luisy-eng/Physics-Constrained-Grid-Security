# Model artifacts and architecture inventory

These are experimental artifacts, not deployment-ready detectors. Use corresponding notebook code to reconstruct preprocessing, architecture and scoring. A weight file alone is not a complete model.

| Model | Representation | Stored artifacts | Notebook |
|---|---|---|---|
| M1-A | 132 electrical features → supervised MLP | [state](M1-A/model_state.pt) | [05](../notebooks/05_IEEE14_Supervised_Baseline.ipynb) |
| M2 | 132 features → normal-only autoencoder | [state](M2/model_state.pt) | [06](../notebooks/06_IEEE14_Normal_Only_Baseline.ipynb) |
| M3-A | Nonlinear state estimation | No qualified detector artifact | [07B](../notebooks/07B_IEEE14_Physics_Based_Solver_Experiments.ipynb) |
| M3-B | Fixed AC consistency projection | [NPZ](M3-B/projection_model.npz), [config](M3-B/config.json) | [07C](../notebooks/07C_IEEE14_Non_Iterative_Physics_Baseline.ipynb) |
| M4-A | Adaptive mathematical references | [base](M4-A/), [extended](M4-A/extended/) | [09A2](../notebooks/09A2_IEEE14_M4A_Extended_Analysis.ipynb) |
| M4-B | 33 → 64 → 64 → 26 encoder, learned or explicit AC decoder | [seeded weights and physical config](M4-B/), [residual config](M4-B/residual/config.json) | [09B](../notebooks/09B_IEEE14_M4B_Physics_Constrained_Neural_Detector.ipynb), [09B2](../notebooks/09B2_IEEE14_M4B_Residual_Decomposition.ipynb) |
| M4-C | 99 historical inputs, forecast 33 target measurements | [seeded weights](M4-C/), [temporal predictors](M4-C/temporal/) | [09C](../notebooks/09C_IEEE14_M4C_Predictive_Physics_Architecture.ipynb), [09C2](../notebooks/09C2_IEEE14_M4C_Temporal_Consistency_Analysis.ipynb) |

## Physical mechanism

The AC operator maps 27 state coordinates (14 voltage magnitudes and 13 relative angles) to 33 active-power measurements. The local Jacobian has numerical rank 26 at relative tolerance 1e-8 in the studied references, yielding seven left-nullspace consistency dimensions. M3-B uses a fixed reference; M4-A chooses from a library; M4-B constructs references from observations; M4-C forecasts references from history. Residual projection separates local tangent and orthogonal components. Rank and feasibility are local properties, not guarantees of global state identifiability. Bus 8 voltage fixing in neural state models is a regularization convention.

B0 uses a learned decoder; B1 uses a fixed AC decoder; B2 adds state supervision. C0 persistence and C1 ridge are predictive controls; C2 predicts measurements directly and C3 uses a physical decoder. Seeds 42–44 are retained for the neural variants. 09B2 reuses frozen weights, not retraining. 09D compares A, B1 and C3 independently with a fixed physical control; score target and thresholds differ from earlier multi-snapshot experiments.

## Loading and provenance

Use each model's configuration, matching source archive and notebook scaler/feature order. Some original model-folder configs omit later optional labeled evaluation or new trajectories; use the reproduction archives where appropriate. Do not treat an original archive and reproduction as byte-identical. Load only trusted PyTorch/joblib artifacts; avoid arbitrary pickle execution. NPZ arrays can be read with `allow_pickle=False` when supported by the file. See [archives](../data/archives/README.md) and [results](../results/README.md).
