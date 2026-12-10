# IEEE14 — Extend Replay Detection Beyond Three Previous Steps

## Purpose

Use the *same IEEE14 dataset*, but let the replay detector consult up to **200 previous one-minute observations** instead of the provided `t-1`, `t-2`, `t-3` fields alone. The script is a **separate binary normal-vs-replay Extra Trees benchmark**; it does not edit or replace `capinn.py`, and it does **not** claim the original CAPIN ensemble has been retrained with these features.

Your previous IEEE14 forensic investigation found **27,254 / 59,772 (45.60%) replay observations** with an *identical earlier complete 33-channel snapshot* within 200 steps, and zero exact earlier matches among normal observations. In the chronologically last 15%, that earlier descriptive lookup found 3,884 / 9,043 replay observations (42.95%). These descriptive figures were obtained after inspecting the whole dataset; the follow-up experiment is exploratory, not a new external blind test.

## How the extension works

Every IEEE14 row includes 33 current (`t-0`) measurements and 99 stored historical (`t-1`, `t-2`, `t-3`) measurements. Since the rows are ordered by minute, the script can reconstruct additional history from the preceding *actual timeline rows*. To avoid approximately 6,600 raw input columns for 200 steps, it adds:

- **Long-term context:** differences between the current 33-channel snapshot and previous rolling means over 10, 30, 60, 120, and 200 steps. Flow/injection summary deviations at all scales and channel-level deviations at selected scales.
- **Exact prior-snapshot matching:** causal indicators for whether all **33 current channels** exactly equal a previously observed complete snapshot within the last 3, 10, 30, 60, 120, or 200 steps, plus the age of the most recent eligible match. Exact matching is computed on `float64` readings to avoid false matches caused by float32 rounding.
- **Four matched training configurations:** four-step history baseline; four-step + long-term context; four-step + exact matching; four-step + both.
- **Separate deterministic rule:** alert if an identical prior 33-channel snapshot appeared within the last 200 steps. This is *not* a trained CAPIN model.

No attack labels or future observations are used in feature generation. For simulated online use, the test sequence can access earlier observed measurements, including measurements from the earlier train/validation periods; **only past measurements** are used, never earlier labels. The model itself is trained using labels 0 (normal) and 5, 10, 15, 20, 25, 30 (replay). Other attack measurements stay in the historical observation stream but aren't supervised training/evaluation examples.

**Important:** A past match may be an earlier spoofed reading rather than an authentic clean source. The match demonstrates repeated values, not authentic provenance. Also, a no-match does not establish that no replay took place. This dataset's synthetic measurement precision and label-generation rules may make exact-match lookup unusually effective relative to real noisy PMUs.

## Install in your Mac's existing project

1. Download `IEEE14_Long_History_Replay_Package.zip` into `~/Downloads`.
2. Open Terminal:

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
unzip -n ~/Downloads/IEEE14_Long_History_Replay_Package.zip
python ieee14_long_history_replay.py --self-test
```

Expected `SELF-TEST PASSED: causal matching, windowed summaries, split, history flags`.

## Optional small test (check code and output first)

```bash
mkdir -p results/ieee14_long_history_smoke
python -u ieee14_long_history_replay.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --max-rows 12000 \
  --lookback 200 \
  --n-estimators 6 \
  --workers 2 \
  --out-dir ./results/ieee14_long_history_smoke \
  2>&1 | tee ./results/ieee14_long_history_smoke/terminal_log.txt
```

This is for debugging only, **not** a fair full-dataset performance estimate.

## Full 500,000-row benchmark (recommended)

```bash
mkdir -p results/ieee14_long_history_replay
python -u ieee14_long_history_replay.py \
  --data ./data_external/IEEE14/IEEE14.csv \
  --lookback 200 \
  --windows 10,30,60,120,200 \
  --n-estimators 60 \
  --workers 4 \
  --seed 2026 \
  --target-fpr 0.05 \
  --out-dir ./results/ieee14_long_history_replay \
  2>&1 | tee ./results/ieee14_long_history_replay/terminal_log.txt
```

All ML variants are trained with the same chronological split and model settings. Classifier thresholds use **only normal validation scores** at the selected FPR target. The deterministic exact-match rule uses a direct match/no-match decision and is not threshold-tuned. A lookback of 200 is exploratory because the range was identified from earlier inspection of this same dataset; use fresh data for later confirmation.

## Files written

```
results/ieee14_long_history_replay/
  model_comparison.csv           # ROC-AUC, replay recall, precision, FPR, TP, FN, FP
  replay_by_class.csv            # Replay recall for labels 5,10,15,20,25,30
  exact_match_by_lookback.csv    # 3/10/30/60/120/200-step rule at each horizon
  test_scores.csv                # Probabilities for held-out chronological examples
  experiment_manifest.json      # Dataset, splits, settings, limitations
  RESULTS_SUMMARY.md            # Easy-to-read overview
  terminal_log.txt               # Run output (when tee command used)
  charts/
    01_roc_auc.png
    02_replay_recall.png
    03_detection_vs_lookback.png
    04_replay_by_class.png
```

To inspect:

```bash
cat results/ieee14_long_history_replay/RESULTS_SUMMARY.md
open results/ieee14_long_history_replay/charts
```

## How to interpret results

Compare **recall and false-positive rate together**, not recall alone. The old supervised normal-versus-replay benchmark was near chance, with roughly 5% replay recall at ~5% FPR. A long-history exact-match rule may recover ~43% of replay samples on the late test period at 0% normal FPR (based on previous forensic analysis); the new full model must be trained on your Mac to learn its actual comparative ROC-AUC, recall, and false alarm rate.

The long-window *statistical features* and the long-window *exact matching* answer different questions. If statistical context remains near chance while exact matching helps, the benefit is principally **historical reuse recognition**, not stronger enforcement of AC grid physics.

This experiment is also **not** a direct evaluation of the original CAPIN ensemble with 200-step history. If the improvement holds, the next step is to add these extra input features to our IEEE14 CAPIN adapter while keeping `capinn.py` unchanged, then evaluate the original XGBoost + Random Forest + Extra Trees + MLP ensemble under the same split.
