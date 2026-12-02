# MaintAI Development Checklist (all 6 phases)
_Every item below was executed and observed in a clean end-to-end run (`python scripts/run_all.py`, 338 s)._

| Phase | Status | Evidence |
|---|---|---|
| 1 Data acquisition, validation, EDA | DONE | `reports/data_audit.md`, 7 figures, notebook 01 |
| 2 Preprocessing & feature engineering | DONE | `features.py`, `split.py`, unit-tested leakage/fit-scope checks |
| 3 Benchmarking & tuning | DONE | `reports/model_comparison.md`, `reports/results/*.csv` |
| 4 Evaluation, threshold, explainability | DONE | `reports/evaluation_report.md`, figures 08-22 |
| 5 Prediction, FastAPI, Streamlit | DONE | `predict.py`, `api.py`, `app/streamlit_app.py`, live smoke test |
| 6 Tests, docs, QA | DONE | README, reports, tests |

## Verified execution results
- Unit + API tests: 40 passed (pytest, 0 failures)
- Live services: 13/13 passed (real uvicorn + Streamlit servers)
- Notebooks: 01 -> executed, 14 code cells, 0 error outputs; 02 -> executed, 13 code cells, 0 error outputs
- Reproducibility: two independent full runs gave identical test metrics and identical model SHA-256.

## Outstanding issues (honest)
1. **Dataset provenance:** sandbox could not reach UCI; data came from a GitHub mirror (`is_official_source: false`). Content matched documented counts and rules exactly, but re-run `python scripts/download_data.py --force` on your machine (tries UCI first) and compare the SHA-256 in `data/raw/PROVENANCE.json`.
2. Built on Python 3.12 / Linux, not your Windows + 3.11 target: run `python scripts/run_all.py` once locally.
3. Optimistic-split risk (autocorrelated rows) quantified in sensitivity analysis but not eliminated.
4. Synthetic data; thresholds and risk bands are project-defined; ~51 positives -> wide CIs.
5. Small tuning budget (15 draws/model) because of a 1-CPU sandbox.
