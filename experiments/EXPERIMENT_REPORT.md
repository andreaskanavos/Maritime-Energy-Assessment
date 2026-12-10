# Experimental Results and Interpretation

## Scope

The study tests short-horizon battery discharge prediction, data availability, and sensitivity to missing inputs using actual measurements from six boats in the TUM 2023 dataset. This assesses the evidence available for an offline digital-twin-relevant predictive component. It does not evaluate commercialization success, pilot authorization, live digital twin synchronization, energy savings, or emissions reductions.

## Dataset and split

| Boat | Nominal Capacity (kWh) | Raw Rows | Complete 15-min Windows (%) | Eligible Samples | Training | Testing |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 160 | 2,247,573 | 46.95 | 11,924 | 8,342 | 3,578 |
| 2 | 120 | 3,300,483 | 86.29 | 17,619 | 12,329 | 5,286 |
| 3 | 80 | 1,281,944 | 74.85 | 6,602 | 4,617 | 1,981 |
| 4 | 30 | 418,855 | 13.22 | 969 | 674 | 291 |
| 5 | 40 | 457,173 | 14.52 | 2,362 | 1,649 | 709 |
| 6 | 40 | 717,606 | 21.53 | 3,083 | 2,155 | 925 |
| Total | — | 8,423,634 | 43.08 (pooled) | 42,559 | 29,766 | 12,770 |

Twenty-three eligible samples were purged around chronological boundaries so training target windows and test input histories do not overlap. Data coverage is calculated over the interval from first to last valid-year timestamp for each boat; missing calendar time may include periods when the boat was inactive, so it is not an estimate of telemetry failure during voyages. A total of 45,331 of 105,229 candidate 15-minute calendar windows were reconstructable at the 30-second maximum observation-age rule. The 42,559 forecast samples additionally require four complete contiguous input windows and a complete target window.

## Main results

| Model | Macro MAE (kWh) | Macro RMSE (kWh) | Pooled MAE (kWh) | Pooled RMSE (kWh) | Macro MAE for time-based intensity (kW) |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.1057 | 0.4693 | 0.1144 | 0.5558 | 0.4226 |
| Historical Median | 0.1838 | 0.5895 | 0.2093 | 0.6421 | 0.7353 |
| Ridge Regression | 0.1434 | 0.4027 | 0.1588 | 0.4739 | 0.5737 |
| Histogram Gradient Boosting (HGB) | 0.1185 | 0.4067 | 0.1194 | 0.4564 | 0.4739 |

Macro metrics equally weight boats; pooled metrics equally weight test samples. The seemingly different rankings for RMSE reflect this distinction. Persistence has the lowest macro and pooled MAE; Ridge has the lowest macro RMSE (14.2% below persistence), whereas HGB has the lowest pooled RMSE (17.9% below persistence). Higher-demand interval results are reported separately because many windows have small discharge: among the 2,746 holdout targets above their vessel's training 75th-percentile cutoff, Ridge has macro MAE 0.3796 kWh, compared with persistence 0.4146, HGB 0.4519, and historical median 0.6296. The cutoff is an analysis stratum, not an operating-mode label; only 11 such intervals occur for Boat 5, so subgroup results deserve caution.

| Boat | Persistence MAE | Historical Median MAE | Ridge MAE | HGB MAE |
|---|---:|---:|---:|---:|
| 1 | 0.0547 | 0.0603 | 0.1846 | 0.0902 |
| 2 | 0.1714 | 0.3492 | 0.1695 | 0.1470 |
| 3 | 0.1164 | 0.1988 | 0.1451 | 0.1165 |
| 4 | 0.2214 | 0.3769 | 0.2304 | 0.2075 |
| 5 | 0.0036 | 0.0053 | 0.0200 | 0.0224 |
| 6 | 0.0665 | 0.1124 | 0.1108 | 0.1274 |

All MAEs are kWh per 15-minute interval. HGB is lowest on Boats 2 and 4; persistence is lowest on Boats 1, 3, 5 and 6. Paired day-cluster bootstrap 95% intervals for HGB minus persistence MAE: Boat 2, [-0.0346, -0.0148] kWh; Boat 4, [-0.0581, 0.0278] kWh. Thus Boat 4's point estimate is favorable but its interval includes zero. These are exploratory intervals within each boat and not corrected for multiple comparisons.

## Controlled input telemetry loss

The last portion of the latest input window is withheld, with fixed test targets, other historical windows, and trained models. Energy for the masked input window is estimated by extrapolating the prefix mean and latest values are taken at the last available prefix tick.

| Missing Minutes | Persistence MAE | Historical Median MAE | Ridge MAE | HGB MAE |
|---|---:|---:|---:|---:|
| 0 | 0.1057 | 0.1838 | 0.1434 | 0.1185 |
| 1 | 0.1083 | 0.1838 | 0.1458 | 0.1200 |
| 3 | 0.1136 | 0.1838 | 0.1503 | 0.1264 |
| 5 | 0.1180 | 0.1838 | 0.1550 | 0.1313 |

Macro MAE rises 11.7% (persistence), 8.1% (Ridge) and 10.8% (HGB) after withholding five minutes. Historical median is unaffected by definition. This demonstrates sensitivity of the tested forecasting procedures to recent information loss. It does not establish real-world outage frequencies, field energy savings, or universal data-quality limits.

## Observation-age sensitivity

The common target cohort contains 12,673 identical test timestamps across 15-, 30-, and 60-second policies; its reference energy comes from the primary 30-second reconstruction. Refit models use their respective age rules, with identical chronological split times. Persistence MAE is 0.0992 kWh on the common cohort for all three age rules, while HGB macro MAE is 0.1203, 0.1123, and 0.1191 kWh, respectively. A different age rule can change both predictions and the eligible sample set; this analysis separates those effects. The main 12,770-sample results use the prespecified 30-second primary rule; sensitivity outcomes should not be used retrospectively to optimize reporting.

## Relevance to Framework Operationalization and Assessment

The quantitative evidence concerns the technical/validation dimension only. The reconstructed battery discharge energy can provide a time-normalized intensity indicator, with a service denominator equal to one 15-minute interval (0.25 h). For an hour-normalized indicator, the absolute deviation defined in Section 5 equals the absolute energy forecast error divided by 0.25. An ASO can use the estimated prediction errors, data coverage and uncertainty when evaluating a separately agreed acceptance criterion. No stakeholder tolerance or contractual acceptance threshold is available in this source; consequently the experiments cannot establish a Satisfied or Unsatisfied status for an actual pilot-readiness criterion. The model-level evidence is recorded, while a genuine acceptance decision remains undetermined until the applicable criterion and environment are specified. The offline protocol cannot establish live digital-twin integration or real-world deployment readiness. No distance, service payload, grid electricity/carbon factors, counterfactual intervention, or ASO institutional records are available for this experiment, so no energy savings, emissions or whole-framework validation is claimed.

## Validation and packaging

The six preprocessing/split and tabular consistency checks were run: five unit tests passed, and the independent tabular validator passed (sample reconciliation, keys, nonnegative predictions, equal holdout targets, recalculated errors and fixed sensitivity cohorts). The primary run was repeated after refining the common-target sensitivity comparison; main aggregate values were identical in both runs. The code creates all figures and tables; source raw data is excluded from delivery and must be obtained from the cited research repository.
