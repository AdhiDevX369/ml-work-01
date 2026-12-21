# HR Attrition: Attrition desk

A small app that estimates how likely an employee is to leave. You set an employee's details (age, income, overtime, burnout, role and so on), and the app returns a probability of attrition and whether it is above the model's decision threshold.

You can open the app in two ways. Both use the same trained model in `models/`:

| Option | What it is | URL |
|---|---|---|
| **A. Streamlit app** | Interactive web app (`app.py`) | http://localhost:8501 |
| **B. Web desk + API** | FastAPI server that serves `web/index.html` and a JSON API | http://127.0.0.1:8765 |

---

## 1. Setup (one time)

You need Python 3.10 or newer.

```bash
cd hr-attrition

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The trained model is already in `models/`: `current.json` points to the published run in `models/runs/`. You don't need to retrain to open the app.

---

## 2. Open the app live

### Option A: Streamlit app (recommended)

```bash
source .venv/bin/activate
streamlit run app.py
```

Streamlit opens your browser at **http://localhost:8501**. If it doesn't, open that URL yourself.

- Click **Typical stayer** or **Typical leaver** to fill in an example, then change any field.
- Fields are grouped into three tabs: **Job & pay**, **Wellbeing** and **Person**.
- The result card on the right updates as you type. It shows the chance of leaving, a risk level (low, medium or high), and **what drives this result**: the fields that add or remove the most risk compared with a typical employee who stays.
- **Save this check** records the result in `models/traces/predict.jsonl`.
- The page theme comes from `.streamlit/config.toml`.

To use a different port, run `streamlit run app.py --server.port 8600`.

### Option B: Web desk + scoring API

```bash
source .venv/bin/activate
PYTHONPATH=src python -m hr_attrition.api
```

Then open **http://127.0.0.1:8765** in your browser.

The server listens only on `127.0.0.1` (loopback), so only your own machine can reach it. You set the host and port in `src/hr_attrition/config.py` (`HOST`, `PORT`).

**Endpoints**

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | The web desk page |
| GET | `/health` | Model status: run id, threshold, test F1 and accuracy |
| GET | `/desk` | Field ranges, choices and example profiles for the UI |
| POST | `/preview` | Score one employee without logging it |
| POST | `/predict` | Score one employee and log a trace to `models/traces/predict.jsonl` |

Quick check:

```bash
curl http://127.0.0.1:8765/health
```

To stop either app, press `Ctrl+C` in its terminal.

---

## 3. Retrain the model (optional)

Training reads the Kaggle dataset from `../kaggle/data/train.csv`, a folder next to this project (see `DATA_PATH` in `src/hr_attrition/config.py`).

```bash
PYTHONPATH=src python -m hr_attrition.train
```

Each run writes a new model to `models/runs/<run_id>/`, updates `models/current.json` and `models/metrics.json`, and keeps the 3 most recent runs. Restart the app to load the new model.

Current published model (from `models/metrics.json`): test accuracy ≈ 0.83, ROC AUC ≈ 0.83, F1 ≈ 0.51, threshold 0.71.

---

## 4. Run the tests

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

---

## Project layout

```
app.py                  Streamlit app (Option A)
web/index.html          Web desk page served by the API (Option B)
src/hr_attrition/
  api.py                FastAPI server
  service.py            Loads the published model and scores employees
  train.py              Retrains and publishes a model
  pipeline.py, data.py  Features, splits, model fitting
  config.py             Paths, host/port, feature lists
models/                 Published model, metrics, run history, traces
notebooks/              Exploratory analysis (attrition_az.ipynb) and charts
tests/                  Unit tests
```

## Troubleshooting

- **"The model is not published"** or HTTP 503: `models/current.json` or the model file it points to is missing. Run the retrain step.
- **`ModuleNotFoundError: hr_attrition`**: for Option B, training and tests, run the command from the project root with `PYTHONPATH=src`.
- **Port already in use**: stop the other process, or choose another port (see above).
