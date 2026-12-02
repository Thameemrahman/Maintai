# MaintAI — Data Audit Report (auto-generated)

_Every value below is computed from the current raw file by `scripts/run_audit.py`._

## 1. Dataset identity
- Source used: **fallback-mirror** (official: **False**)
- URL: `https://raw.githubusercontent.com/lingchenlijing/AI4I-2020-Predictive-Maintenance-Dataset/master/data/ai4i2020.csv`
- Retrieved (UTC): 2026-11-24T05:29:35+00:00
- File: `ai4i2020.csv`, 512,047 bytes, SHA-256 `59db4f1d9c34c58136d89e5a006ec190dcea19e9dbea74f6b3b0c6f22a44d183`
- Shape: 10000 rows x 14 columns; licence CC BY 4.0, DOI 10.24432/C5HS5C

## 2. Schema and quality
- Missing values (total): **0**
- Exact duplicate rows: **0**; duplicate UDI: **0**; duplicate Product ID: **0**
- UDI is exactly 1..N in file order: **True**
- Constant columns: none
- Product ID prefix always equals Type: **True**
- Type counts: {'L': 6000, 'M': 2997, 'H': 1003} ({'L': 60.0, 'M': 29.97, 'H': 10.03} %) — official page states 50/30/20 for L/M/H
- Negative values per numeric feature: {'Air temperature [K]': 0, 'Process temperature [K]': 0, 'Rotational speed [rpm]': 0, 'Torque [Nm]': 0, 'Tool wear [min]': 0}
- Rows with tool wear = 0: 120

### Numeric summary
| feature | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|
| Air temperature [K] | 300.005 | 2.0 | 295.3 | 298.3 | 300.1 | 301.5 | 304.5 |
| Process temperature [K] | 310.006 | 1.484 | 305.7 | 308.8 | 310.1 | 311.1 | 313.8 |
| Rotational speed [rpm] | 1538.776 | 179.284 | 1168.0 | 1423.0 | 1503.0 | 1612.0 | 2886.0 |
| Torque [Nm] | 39.987 | 9.969 | 3.8 | 33.2 | 40.1 | 46.8 | 76.6 |
| Tool wear [min] | 107.951 | 63.654 | 0.0 | 53.0 | 108.0 | 162.0 | 253.0 |

## 3. Target and class imbalance
- Positive class: `Machine failure == 1 (failure)`
- Failures: **339** / 10000 = **3.39 %**; imbalance ratio 28.5:1
- Majority-class baseline accuracy: **96.61 %** (with 0 % recall) — why accuracy alone is misleading
- Failure rate by Type: {'H': {'failures': 21, 'n': 1003, 'rate_pct': 2.094}, 'L': {'failures': 235, 'n': 6000, 'rate_pct': 3.917}, 'M': {'failures': 83, 'n': 2997, 'rate_pct': 2.769}}
- Chi-square Type vs failure: chi2=13.752, dof=2, p=0.001032
- Expected positives per split at {'train': 0.7, 'validation': 0.15, 'test': 0.15}: {'train': 237.3, 'validation': 50.9, 'test': 50.9}

## 4. Failure-mode flags vs documentation
- Counts: {'TWF': 46, 'HDF': 115, 'PWF': 95, 'OSF': 98, 'RNF': 19}
  - HDF: {'observed': 115, 'documented': 115}
  - PWF: {'observed': 95, 'documented': 95}
  - OSF: {'observed': 98, 'documented': 98}
  - RNF_rate_pct: {'observed': 0.19, 'documented': 0.1}
  - TWF: {'observed': 46, 'documented_note': 'tool replaced 69 times and fails 51 times between 200-240 min of tool wear'}
- Rows with more than one mode flag: 24
- Label consistency: {'failure_1_but_no_mode_flag': 9, 'failure_0_but_some_mode_flag': 18, 'failure_0_with_RNF_flag': 18, 'failure_1_with_RNF_flag': 1, 'rows_where_target_equals_any_mode': 9973}

## 5. Documented generating rules vs flags (rule concordance)
- **HDF** (air-process temperature difference < 8.6 K AND rotational speed < 1380 rpm): rule_true=115, flag_true=115, both=115, rule_only=0, flag_only=0
- **PWF** (power = torque * rad/s outside [3500, 9000] W): rule_true=95, flag_true=95, both=95, rule_only=0, flag_only=0
- **OSF** (tool wear * torque > 11000 (L) / 12000 (M) / 13000 (H) minNm): rule_true=98, flag_true=98, both=98, rule_only=0, flag_only=0
- TWF tool-wear range: {'min': 198, 'max': 253, 'n': 46}; rows with tool wear >= 200: 801 (failure rate 15.36 %)
- HDF/PWF/OSF rules alone vs target: {'target_pos': 339, 'rule_pos': 287, 'target_pos_covered_by_rules': 287, 'target_pos_not_covered': 52, 'rule_pos_but_target_neg': 0}

## 6. Outliers (IQR rule; investigated, NOT removed)
| feature | IQR fence low | IQR fence high | n | % | failure rate in outliers % | skew |
|---|---|---|---|---|---|---|
| Air temperature [K] | 293.5 | 306.3 | 0 | 0.0 | None | 0.114 |
| Process temperature [K] | 305.35 | 314.55 | 0 | 0.0 | None | 0.015 |
| Rotational speed [rpm] | 1139.5 | 1895.5 | 418 | 4.18 | 8.37 | 1.993 |
| Torque [Nm] | 12.8 | 67.2 | 69 | 0.69 | 89.86 | -0.01 |
| Tool wear [min] | -110.5 | 325.5 | 0 | 0.0 | None | 0.027 |

## 7. Univariate association with failure
| feature | median (failure) | median (no failure) | Mann-Whitney p |
|---|---|---|---|
| Air temperature [K] | 301.6 | 300.0 | 8.66e-17 |
| Process temperature [K] | 310.4 | 310.0 | 6.49e-05 |
| Rotational speed [rpm] | 1365.0 | 1507.0 | 9.71e-63 |
| Torque [Nm] | 53.7 | 39.9 | 2.26e-64 |
| Tool wear [min] | 165.0 | 107.0 | 2.92e-24 |

- Strongest feature-feature |corr|: {'pair': ['Air temperature [K]', 'Process temperature [K]'], 'abs_corr': 0.8761, 'corr': 0.8761}

## 8. Independence / split suitability
- Lag-1 autocorrelation of each feature in UDI order: {'Air temperature [K]': 0.9994, 'Process temperature [K]': 0.9985, 'Rotational speed [rpm]': 0.0077, 'Torque [Nm]': 0.0054, 'Tool wear [min]': 0.9306}
- Lag-1 autocorrelation of target: 0.0535

## 9. Leakage register
- excluded_identifiers: ['UDI', 'Product ID']
- excluded_post_outcome: ['Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
- approved_features: ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
- failure_modes_perfectly_determine_target_in_pct: 99.73
