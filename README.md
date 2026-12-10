# Maritime Energy Performance Assessment

Reproducible computational experiments for the technical evidence dimension of the academic spin-off / digital twin / sustainable energy framework. This is an offline predictive-component evaluation, not a deployed digital twin or a validation of institutional or commercialization mechanisms.

## Repository structure

| Directory | Contents |
|---|---|
| `data/` | Dataset access instructions; original data excluded |
| `src/` | Data preprocessing, forecasting, sensitivity analysis, validation and plotting |
| `experiments/` | Reproduction script and final experiment report |
| `results/` | Final summary tables, file manifest and run metadata |
| `figures/` | Final aggregate figures in PDF and PNG format |
| `paper/` | Manuscript information |
| `tests/` | Preprocessing and temporal-split unit tests |

## Main Results

The six boats provide 8,423,634 raw measurements and 12,770 held-out forecast targets after causal reconstruction and chronological splitting.

| Model | Macro MAE (kWh) | Macro RMSE (kWh) | Pooled MAE (kWh) | Pooled RMSE (kWh) |
|---|---:|---:|---:|---:|
| Persistence | 0.1057 | 0.4693 | 0.1144 | 0.5558 |
| Historical Median | 0.1838 | 0.5895 | 0.2093 | 0.6421 |
| Ridge Regression | 0.1434 | 0.4027 | 0.1588 | 0.4739 |
| Histogram Gradient Boosting | 0.1185 | 0.4067 | 0.1194 | 0.4564 |

See [the experiment report](experiments/EXPERIMENT_REPORT.md) for the full results, including controlled input dropout and observation-age sensitivity.

## Data provenance

Tepe, B.; Jablonski, S.; Hesse, H.; Jossen, A. **Lithium-ion battery utilization in various modes of e-transportation**. *eTransportation* **18** (2023), 100274. https://doi.org/10.1016/j.etran.2023.100274

Dataset: https://doi.org/10.14459/2023mp1709192 (Technical University of Munich, 2023). From the repository's download interface, navigate to `Open Data/e-Boat/6 Boats - CSVs of Time, SOC, Connected batteries, PackVoltage, Power, Temperature` and download only the six raw CSVs (not the entire 111 GB archive). Place the original files without renaming under `data/raw/`. The `results/raw_file_manifest.csv` provides original filenames, sizes and SHA-256 checksums. The raw files are deliberately excluded from this package. The original source column-name file and MATLAB preprocessing script establish that columns are time, SOC fraction, connected battery count, maximum pack voltage, signed battery power in kW (positive charging), minimum and maximum cell temperature. Nominal capacity and vessel numbering follow the original authors' analysis script and Table A1.

## Reproduction

Tested with Python 3.12 and pinned dependencies in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python src/run_experiments.py
python src/validate_results.py
```

The run writes summary tables, held-out predictions, provenance metadata and PDF/PNG figures. The six input files total approximately 543 MB. No model selection or hyperparameter tuning uses the held-out test sets. The test dates, purged sample counts, raw-data exclusions and sample counts are recorded by vessel.

## Protocol

1. Parse UTC timestamps; restrict to the documented measurement year 2021 (104 erroneous timestamps removed, matching source-author notes for two boats). Sort observations; collapse identical duplicates and invalidate conflicting timestamp groups. Require finite values, SOC in [0,1], positive connected battery count and voltage, and ordered cell temperatures. These are validity screening rules, not certified operating limits. Missing telemetry is not replaced by zero.
2. Reconstruct a causal five-second grid using the last observation at or before each grid tick, only if at most 30 seconds old. A full 15-minute window requires all 180 ticks to pass these restrictions. Reconstruct discharge energy as `sum(max(-P,0))*5/3600` kWh. This is a measurement-derived energy estimate, not a direct energy-meter reading; battery output is not necessarily propulsion energy or grid electricity use.
3. Predict the following 15-minute energy using four contiguous historical windows (one hour). Inputs include their discharge energies, latest-window charging energy, end-of-window SOC, pack voltage, connected count, signed power, cell temperatures, and cyclical time-of-day. The target is a separate, fully reconstructable future interval. Time-based intensity corresponds to energy divided by 0.25 hours; the absolute intensity error is the energy error divided by 0.25 (kW).
4. Split each vessel's eligible sequence chronologically at its 70% sample boundary. Purge training forecast origins within 75 minutes before the first test-origin time to avoid overlap of training targets and test input histories (23 samples purged). Fit separate models for each vessel. Persistence uses the most recent window. Historical median uses the target median for the training time-of-day slot, falling back to training global median. Ridge uses training-only standardization and alpha=1; HGB uses 100 iterations, 15 leaves, minimum leaf 30 and seed 42, without early stopping. Learned forecasts are clipped at zero. No test-set tuning.
5. Report MAE, RMSE, signed bias, and 90th percentile absolute error. Vessel-macro metrics weight all six boats equally; pooled metrics weight eligible test samples equally. A descriptive higher-discharge subset uses each vessel's training target 75th percentile, strictly exceeded in test observations; it is not an operating-mode label or acceptance threshold. Day-cluster bootstrap intervals (2,000 replicates, resampling test UTC days) estimate the paired MAE difference versus persistence per vessel. They are exploratory, not multiplicity-corrected or guarantees of independence.
6. Stress-test loss of the last 1, 3 or 5 minutes of latest input telemetry. Keep the exact same test targets and trained models; recompute input-window energy and charging estimates by extrapolating the observed prefix mean to 15 minutes; use the last valid prefix sensor state. This is controlled input masking, not a claim that outages occurred at those times. Test metrics use unchanged target windows. Historical median is unaffected by design because it depends on time of day only.
7. Sensitivity to maximum observation age (15, 30 and 60 seconds): retrain with each rule using the same clock-time split, evaluate policy-specific valid windows, and also compare identical held-out timestamps common to all rules using the primary 30-second reference target. Neither age rule nor stress duration is claimed to be an industrial requirement.

## Files

- `src/run_experiments.py`: data cleaning, aggregation, temporal splits, modeling, stress and sensitivity analyses, plotting.
- `src/validate_results.py`: independent tabular consistency checks.
- `tests/test_preprocessing.py`: synthetic unit tests only; synthetic inputs never enter the reported experiments.
- `results/dataset_quality.csv`, `per_vessel_metrics.csv`, `aggregate_metrics.csv`: main summary tables.
- `results/missing_input_stress.csv`, `missing_input_summary.csv`: per-vessel and aggregate controlled masking.
- `results/gap_sensitivity.csv`, `gap_sensitivity_common_targets.csv`: age-rule analyses, the latter on a common target cohort.
- `results/holdout_predictions.csv.gz`: derived held-out predictions and reference energy estimates (generated locally; not included in the repository).
- `results/raw_file_manifest.csv`, `run_metadata.json`: provenance, dependency and protocol metadata.
- `figures/`: reproducible vector PDFs plus PNG previews.
- `experiments/EXPERIMENT_REPORT.md`: interpretation of the results and limits of claims.

No raw third-party data or copied source code from the dataset authors is included. Only aggregate statistics and aggregate figures are distributed. Observation-level predictions and their scatter plot are generated locally and excluded from version control. The original source dataset is subject to its own terms.
