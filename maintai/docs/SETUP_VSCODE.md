# Setting up MaintAI in VS Code (Windows)

## 0. What you need installed
| Tool | Get it | Check in PowerShell |
|---|---|---|
| Python 3.11 (3.12 also worked in my tests) | python.org -> tick **"Add python.exe to PATH"** | `python --version` |
| VS Code | code.visualstudio.com | - |
| Git (optional) | git-scm.com | `git --version` |

## 1. Open the project
1. Unzip `maintai_complete.zip` to a **short path without spaces**, e.g. `C:\work\maintai`.
2. VS Code -> **File -> Open Folder** -> select the `maintai` folder -> "Yes, I trust the authors".
3. Accept the popup "Install recommended extensions" (Python, Pylance, Jupyter, Markdown Mermaid, Debugpy). Or press `Ctrl+Shift+X` and install them manually.

## 2. Create the virtual environment
Open the terminal: **Terminal -> New Terminal** (PowerShell). Then:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
* If activation says *"running scripts is disabled"*: run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.
* Tell VS Code which Python to use: `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `.venv`. The prompt should show `(.venv)`.

## 3. Run everything with one command
```powershell
python scripts/run_all.py
```
It downloads the data (official UCI first), audits, trains, evaluates, runs the tests, starts and checks the real API and UI, executes the notebooks and writes the reports. Takes about 6 minutes. Success looks like `ALL STEPS PASSED`.

Check the data is the official file (important for the assessment):
```powershell
Get-FileHash data\raw\ai4i2020.csv -Algorithm SHA256
type data\raw\PROVENANCE.json        # look for "is_official_source": true
```
If it says `false`, UCI was unreachable; try again later or download the CSV from the UCI page and run `python scripts/download_data.py --force --from-file C:\path\ai4i2020.csv`.

## 4. Run each piece (or press F5 and pick from the dropdown)
`.vscode/launch.json` provides ready-made configurations: **full pipeline, FastAPI, Streamlit, CLI prediction, tests**.

| What | Command | Open |
|---|---|---|
| Web UI | `streamlit run app/streamlit_app.py` | http://localhost:8501 (press Enter if it asks for an email) |
| API | `uvicorn maintai.api:app --app-dir src --port 8000` | http://127.0.0.1:8000/docs (try `/predict`) |
| One prediction | `python scripts/predict.py --type L --air 301 --process 309.5 --rpm 1300 --torque 65 --wear 180` | terminal |
| Tests | `python -m pytest -q tests` (or the VS Code beaker icon) | terminal |

Run API and UI in two separate terminals.

## 5. Notebooks
Open `notebooks/01_data_validation_eda.ipynb` or `02_modeling_experiments.ipynb` -> top right **Select Kernel -> Python Environments -> .venv** -> **Run All**. Notebook 02 reads results saved by `run_all.py`, so run that first.

## 6. Reports to read
`reports/MaintAI_Report.html` (open in a browser; **Print -> Save as PDF** if you want a PDF, a PDF is also generated), then `reports/evaluation_report.md` (in VS Code: `Ctrl+Shift+V` for preview), `reports/model_comparison.md`, `README.md`.

## 7. Troubleshooting
| Problem | Fix |
|---|---|
| `pip install` fails on `shap` | Upgrade pip; make sure Python is 3.11/3.12 (64-bit). SHAP is optional - the pipeline skips it if missing. |
| `ModuleNotFoundError: maintai` | Run commands from the project root; for uvicorn keep `--app-dir src`. |
| Port 8000/8501 in use | Add `--port 8001` (uvicorn) or `--server.port 8502` (streamlit). |
| Slow training | Normal on 1-2 CPUs (~4 min). Use `python scripts/run_all.py --skip-train` to reuse the saved model. |
| Windows long-path errors | Move the folder closer to `C:\`. |
| Results differ slightly | Different library versions can change numbers a little; the code is seeded (seed 42). |
