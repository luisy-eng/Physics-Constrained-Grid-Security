# IEEE14 — Organized full CAPIN experiment

## Aim
Run the user's existing original `capinn.py` **without editing it** on the full `IEEE14.csv` (500,000 rows), using the pre-existing `train_ieee14_original_capin.py` adapter. The organizing script only launches that trainer, captures its output, and prepares summaries/figures; it **does not change** the model or predictions.

**Original CAPIN core:** XGBoost, Random Forest, Extra Trees, neural network (MLP), model/sample weighting, validation ensemble-weight optimization and threshold selection. The **IEEE14-specific feature adapter** must be used because the dataset does not have the original four-relay phasor channels. This is an architecture-preserving CAPIN adaptation, **not** identical physics feature engineering.

## Setup (Terminal)

Assumes your previous package `IEEE14_Original_CAPIN_Minimal_Adaptation.zip` is already extracted and you have:
- `~/Research/CAPIN/capinn.py`
- `~/Research/CAPIN/train_ieee14_original_capin.py`
- `~/Research/CAPIN/data_external/IEEE14/IEEE14.csv`

Download `run_ieee14_capin_organized.py` into `~/Downloads`, then:

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
cp ~/Downloads/run_ieee14_capin_organized.py ./

# Confirm all sources are present:
ls -lh capinn.py train_ieee14_original_capin.py run_ieee14_capin_organized.py data_external/IEEE14/IEEE14.csv

# Validate the IEEE14 physical-feature adapter without training:
python run_ieee14_capin_organized.py --check-only
```

Expected: `SELF-TEST PASSED: incidence signs, injection balance, isolation and constraint outputs`.

## Main command — train all 500,000 rows and save organized output

```bash
python -u run_ieee14_capin_organized.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --capin-module ./capinn.py \
  --physics-mode ieee14 \
  --normalization as-written \
  --split chronological \
  --seed 2026
```

No `--max-rows` means the full dataset. The script creates a unique timestamped folder under `results/ieee14_capin_organized/`, preventing overwrite of any previous run.

### Folder structure

```
results/ieee14_capin_organized/capin_ieee14_YYYYMMDD_HHMMSS/
  terminal_log.txt                   Complete raw original training log
  RESULTS_SUMMARY.md                Human-readable organized research report
  model_comparison.csv              Overall accuracy/AUC/recall/FPR/false negatives
  per_attack_class_rates.csv        Original class 0-30 alarm rates
  attack_class_labeled.csv          Class ID + attack family/behavior/target
  attack_behavior_summary.csv       Step/ramp/pulse/random/replay grouped detection
  attack_family_summary.csv         Additive/deductive/combined grouped detection
  experiment_manifest.json          CAPIN weights/threshold/dataset/split details
  run_metadata.json                 Exact executable arguments and duration
  capin_ieee14_trained_models.joblib Trained model bundle
  charts/
    attack_detection_by_behavior.png
```

The PNG chart is generated when matplotlib is installed (`pip install matplotlib` if it is not). The trained model bundle is enabled by default; add `--no-save-model` to suppress it.

The Terminal automatically displays clearly separated sections after training:
1. Overall metrics
2. Detection by attack behavior
3. Detection by attack family
4. Model details and learned ensemble weights
5. Saved output files

### Read the report afterward

```bash
cd ~/Research/CAPIN
ls -td results/ieee14_capin_organized/capin_ieee14_* | head -1
```

Set the path from that result into a variable and open it:

```bash
RUN_DIR=$(ls -td results/ieee14_capin_organized/capin_ieee14_* | head -1)
cat "$RUN_DIR/RESULTS_SUMMARY.md"
open "$RUN_DIR/"
```

## Optional: additional tests (separate timestamped folders)

To run the original feature generator as a control, which cannot find original relay measurements in IEEE14 and thus generates no original physics features:

```bash
python -u run_ieee14_capin_organized.py \
  --physics-mode original-relay \
  --normalization as-written \
  --no-save-model
```

For a **more defensible leakage-safe evaluation**, rerun with `--normalization train-only`. That changes only constraint feature normalization, not ensemble training. Do not conflate the two as exactly equivalent CAPIN implementations.

For **unseen replay-behavior holdout** (different experimental question), add:

```bash
python -u run_ieee14_capin_organized.py \
  --physics-mode ieee14 \
  --normalization train-only \
  --holdout-labels 5,10,15,20,25,30
```

The holdout adapter excludes current and previous-three-step replay-labeled windows from training and validation. These results are **not** directly identical to the earlier Extra Trees holdout.

## Scientific caveats
- `--normalization as-written` reproduces the existing `CapinModel` behavior, including constraint percentiles derived from the entire dataset. This risks unlabeled test-set leakage; the train-only run is a necessary independent validation for publication.
- The IEEE14 adapter uses power flows/injections and candidate signed bus-balance features. Their directions, measurement units and AC line-loss assumptions still need physical validation.
- A chronological test split is not equivalent to a previously unseen attack-category test. Review per-class replay detection and run a separate replay holdout when needed.
- The helper prints *measured* results after running on your Mac; the code's small synthetic self-test is not a substitute for research results on IEEE14.csv.
- The trained bundle is a model archive, but the original CAPIN and adapter source are still required to rebuild identical inference inputs and preprocessing.
