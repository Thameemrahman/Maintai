# MaintAI workflow

```mermaid
flowchart TD
    A[UCI AI4I 2020 dataset<br/>download_data.py + SHA-256 provenance] --> B[Schema validation<br/>data.py]
    B --> C[Data audit + EDA<br/>audit.py, eda.py, notebook 01]
    C --> D{Leakage register<br/>drop IDs, target, TWF/HDF/PWF/OSF/RNF}
    D --> E[Stratified split 70/15/15, seed 42<br/>split.py]
    E --> TR[(Train)]
    E --> VA[(Validation)]
    E --> TE[(Test: sealed)]
    TR --> F[Pipeline: PhysicsFeatures -> OneHot/Scale -> model<br/>features.py]
    F --> G[Repeated CV ablation: raw vs engineered<br/>benchmark.py]
    G --> H[RandomizedSearchCV, scorer = Average Precision<br/>LogReg, RandomForest, HistGB, SVM + Dummy]
    H --> I[Select model on VALIDATION AP<br/>pre-declared rule]
    VA --> I
    I --> J[Threshold = max F2 on VALIDATION<br/>freeze model + threshold]
    J --> K[(models/maintai_model.joblib + metadata.json)]
    K --> L[Evaluate TEST once<br/>metrics, bootstrap CI, confusion matrix]
    TE --> L
    L --> M[Error analysis FP/FN + explainability<br/>permutation, SHAP]
    L --> N[Sensitivity: 10 seeds, chronological split]
    K --> P[Predictor: validation + single/batch<br/>predict.py]
    P --> Q[FastAPI service<br/>api.py]
    P --> S[Streamlit UI<br/>app/streamlit_app.py]
    P --> T[CLI predict.py]
    M --> R[Reports + README<br/>make_reports.py]
    N --> R
    Q --> U[Tests: pytest + live smoke]
    S --> U
```
