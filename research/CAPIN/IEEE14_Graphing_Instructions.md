# Plotting all IEEE14 CAPIN experiments

This Python script reads the result CSV files you already generated. It **does not** read `IEEE14.csv`, change any models, or retrain anything.

## Install

Download `plot_ieee14_experiments.py` and place it in the folder containing `capinn.py`:

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
cp ~/Downloads/plot_ieee14_experiments.py ./
python -m pip install pandas numpy matplotlib
```

## Generate the complete graph collection

```bash
cd ~/Research/CAPIN
source .venv/bin/activate
python plot_ieee14_experiments.py \
  --results-root ./results \
  --out-dir ./results/ieee14_all_graphs \
  --show
```

`--show` opens the output folder in Finder after the graphs are saved. To run without opening Finder, remove `--show`.

## Where the script looks

It automatically searches the `results` folder for `model_comparison.csv` and, where available, `per_attack_class_rates.csv`. The folders from your previous commands include:

```text
results/
  ieee14_retrain/                          Extra Trees; combined attack holdout (21–30)
  ieee14_replay_holdout/                   Extra Trees; replay behavior holdout (5,10,15,20,25,30)
  ieee14_capin_organized/
    capin_ieee14_YYYYMMDD_HHMMSS/         Original CAPIN four-learner architecture
  ieee14_all_graphs/                       New graphs (created automatically)
```

If you have not finished the original full-CAPIN run, it will simply not appear until its result CSV has been saved.

If a completed experiment is stored elsewhere, include it with `--extra-dir`:

```bash
python plot_ieee14_experiments.py \
  --results-root ./results \
  --extra-dir ~/Research/Other_IEEE14_Run \
  --out-dir ./results/ieee14_all_graphs
```

Small functionality/smoke runs are excluded by default. To graph them too, add `--include-smoke`. Do **not** treat their scores as full-dataset experimental results.

## Generated outputs

```text
results/ieee14_all_graphs/
  00_all_experiments_roc_auc.png        Overall comparison across finished studies
  ALL_IEEE14_METRICS.csv                Combined metrics with architecture and holdout labels
  RESULTS_GRAPH_INDEX.md               Readable tables and links to every figure
  attack_detection_by_behavior.csv      Weighted recall for step/ramp/pulse/random/replay
  attack_detection_by_family.csv        Weighted recall for additive/deductive/combined
  01_ieee14_replay_holdout/
    01_roc_auc.png
    02_balanced_accuracy.png
    03_recall.png
    05_known_vs_heldout_roc_auc.png
    06_known_vs_heldout_recall.png
    07_replay_recall_zoom.png
  02_ieee14_retrain/
    01_roc_auc.png
    02_balanced_accuracy.png
    03_recall.png
    04_missed_attacks_and_false_alarms.png
    05_known_vs_heldout_roc_auc.png
    06_known_vs_heldout_recall.png
    08_attack_detection_by_behavior.png
    09_attack_detection_by_family.png
    10_attack_class_heatmap.png
    11_replay_detection_by_model_zoom.png
  XX_capin_ieee14_.../                 Full CAPIN charts, if that experiment is finished
```

Actual numbered folders may differ if additional experiments are present. Every chart is saved as a high-resolution PNG.

## How to interpret the charts

- **ROC-AUC:** How well attack and normal observations are ranked by a classifier (higher is better). It is not the same as accuracy.
- **Balanced accuracy:** Mean of sensitivity and specificity. Useful when attack and normal counts differ.
- **Recall:** Fraction of actual attacks correctly flagged. The **held-out replay recall** deserves special attention.
- **False-positive rate (FPR):** Fraction of normal observations incorrectly flagged as attacks.
- **Behavior chart:** Weighted detection over the five temporal behaviors, derived from `per_attack_class_rates.csv`.
- **Class heatmap:** Detection rate for each attack class 1–30. An asterisk on a class ID indicates that class was withheld from training.
- **Zoomed replay chart:** The y-axis is deliberately enlarged because replay recall is near zero. Do not mistake the zoomed scale for a 0–100% graph.

**Do not conflate the adapted Extra Trees experiments with the original CAPIN ensemble.** The original CAPIN ensemble is a separate architecture with its own input adaptation. Likewise, the candidate IEEE14 bus-balance features depend on unverified measurement-sign and unit assumptions. The script labels experiments separately and does not manufacture unavailable results.

## What if the script finds no results?

Run:

```bash
find ./results -name model_comparison.csv -print
find ./results -name per_attack_class_rates.csv -print
```

Check that your experiments finished and wrote these files. You do not need to upload or process the 826 MB raw dataset just to make the graphs.
