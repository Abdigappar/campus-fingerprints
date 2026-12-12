# Campus Fingerprints — ML II Final Project (RK2), Variant 8

**Student:** Беркінбай Әбдіғаппар Нұрланұлы · **Course:** Machine Learning II (SFT6540) · **Instructor:** Kaussylkhanova A.T.

> **Thesis:** *Labelling a student as at-risk can create the risk it predicts.*

**Live dashboard:** https://campus-fingerprints-zu6ljdgspgmws3gdjxmnmu.streamlit.app (group-level only, see *Public dashboard* below)

A university wants to understand how students use online learning services **without surveilling
individuals**. Using the public, anonymised OULAD dataset we

1. find **5 behaviour profiles** of students from their first 60 days of clicks (Stage 1),
2. generate **synthetic students** with a VAE and a WGAN-GP and check that no real student can be recovered (Stage 2),
3. audit an **early-warning ("at-risk") model** for bias by disability, deprivation, age, gender and region (Stage 3),
4. serve **group-level only** results from a FastAPI service with tests, Docker, CI, MLflow and drift monitoring (Stage 4),
5. connect it to the **2020 UK A-level algorithm** case and look ahead to 2030 (Stage 5, in the report).

The report is in `report/report.pdf`, the Model Card in `MODEL_CARD.md`.

---

## Repository layout

```
src/
  config.py               paths, seeds, feature lists
  data.py                 Step 0: load OULAD, build one row per student-course (first 60 days)
  stage1_clustering.py    K-Means + Ward, PCA + t-SNE, 3 criteria for k, bootstrap ARI, null model
  train.py                early-warning model (logistic regression) + MLflow tracking
  stage2_generative.py    VAE + WGAN-GP, beta sweep, mode-collapse test, C2ST, TSTR, privacy
  stage3_fairness.py      fairness metrics with bootstrap CI, proxy check, mitigation curve, feedback simulation
  drift.py                PSI + KS test, four drift scenarios
  features.py             raw API input -> model features
  api/main.py             FastAPI: /predict (group-level) and /health
notebooks/campus_fingerprints.ipynb   runs everything in order and shows all results
tests/                    11 pytest tests (API, validation, privacy rules, drift, features)
models/                   trained models used by the API (small .joblib files)
reports/figures, reports/results      every figure and every number of the report (JSON)
docs/example_request.json             a real 30-student group to try the API
app/streamlit_app.py                  public group-level dashboard (Streamlit), same privacy rules as the API
Dockerfile, .github/workflows/ci.yml, requirements*.txt, run_all.sh
```

## How to run

Requires **Python 3.11+** (tested on 3.13).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh            # or open notebooks/campus_fingerprints.ipynb and "Run all"
```

`python -m src.data` uses the official CSVs if you put them in `data/raw/`
(download from https://analyse.kmi.open.ac.uk/open-dataset); otherwise it downloads the same tables
from a pinned GitHub mirror (`ehoward1/oulad_data`, commit `d451a05`). Raw data is not committed.

All random parts use fixed seeds (`SEED = 42`, `SEEDS = [0..4]`). Results that depend on randomness
are reported as mean ± std over 5 runs. A full run takes about 15 minutes on a laptop CPU (no GPU needed).

Reproducibility check: a clean run in a `python:3.13-slim` container (Linux, arm64) reproduced Stages 1
and 3, the at-risk model and the drift results exactly. Stage 2 (VAE / WGAN-GP) numbers moved only in the
third decimal (e.g. WGAN-GP C2ST AUC 0.602 ± 0.030 vs 0.608 ± 0.025), always inside the reported std:
PyTorch training is not bit-identical across CPU types even with fixed seeds.

### API

```bash
uvicorn src.api.main:app --reload                       # http://127.0.0.1:8000/docs
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @docs/example_request.json
```

Privacy rules built into the API:
* a request must contain **at least 10 students** (otherwise HTTP 422);
* the response has **no per-student output** — only counts and shares per profile;
* any profile with **fewer than 5 students is suppressed** (`"<5"`);
* no names or IDs are accepted; every field is range-checked by Pydantic.

### Docker

```bash
docker build -t campus-fingerprints .
docker run -p 8000:8000 campus-fingerprints
```

### Public dashboard (Streamlit Community Cloud)

`app/streamlit_app.py` is a group-level dashboard. Its group report calls the same `predict` function
as the API, so the privacy rules are identical; a second tab shows the main figures of Stages 1-4.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py                      # http://localhost:8501
```

Deployed on Streamlit Community Cloud at
https://campus-fingerprints-zu6ljdgspgmws3gdjxmnmu.streamlit.app from this repository (entrypoint `app/streamlit_app.py`,
Python 3.13, dependencies from `app/requirements.txt`). Every push to `main` redeploys it; rollback =
`git revert` the bad commit. (A Hugging Face Docker Space was tried first, but on the free tier
Docker Spaces now require a PRO subscription.)

### Tests, lint, MLflow

```bash
pytest -v
ruff check src tests app
mlflow ui --backend-store-uri sqlite:///mlflow.db       # after `python -m src.train`
```

CI (`.github/workflows/ci.yml`) runs on every push: **lint** (ruff) → **test** (pytest) →
**build** (docker build + start the container + call `/health`).

---

## Monitoring and drift

`python -m src.drift` compares new data with the training reference using **PSI** (10 quantile bins;
> 0.25 = major) and the **KS test** (p < 0.05 and statistic > 0.1). Four scenarios:

| Scenario | What happens | PSI alarm? |
|---|---|---|
| no change | new students, same population | no |
| mobile app | app clicks are not logged → recorded clicks halve | **yes** (data drift) |
| new course mix | mostly low-click courses enrol | **yes** (population drift) |
| tutoring programme | 25% of at-risk students are rescued | **no** — concept drift is invisible to PSI |

So PSI is only half of monitoring: we also compare the flag rate with real outcomes at the end of every
course presentation (labels arrive ~9 months later).

## Rollback plan

Every model is a versioned file (`models/at_risk_model.joblib`, field `version`) and an MLflow run;
every deployed image is tagged with the git commit SHA.

1. **When to roll back** — any of: `/health` fails after a deploy; CI smoke test fails; PSI > 0.25 on
   a key feature *and* the group flag rate moves by more than 10 percentage points; the false-alarm gap
   between disabled and non-disabled students exceeds 0.10 on the latest labelled cohort; or a complaint
   shows the output was used about an individual student.
2. **How** — redeploy the previous image tag (`docker run campus-fingerprints:<previous-sha>`), or
   `git revert <commit>` and let CI rebuild. To restore an older model only, download its artifact from
   MLflow (`mlflow artifacts download -r <run_id>`) into `models/` and redeploy.
3. **Safe fallback** — if no previous version is trusted, switch `/predict` off and return only the
   behaviour-profile counts (no at-risk shares). Support staff go back to the manual process.
4. **After** — write a short incident note (what fired, which version, what changed), add a test that
   reproduces the problem, retrain on fresh data, re-run the Stage 3 fairness audit before redeploying.

---

## Use of AI tools

An AI assistant (Claude, Anthropic) was used to help draft code structure, the report text, the
Streamlit dashboard and this
README. All code was run and checked by the author, every number comes from the scripts in this
repository, and the author can explain and reproduce every part.

## Data licence and citation

Kuzilek J., Hlosta M., Zdrahal Z. (2017). *Open University Learning Analytics dataset.* Scientific Data 4, 170171.
https://doi.org/10.1038/sdata.2017.171 — licence CC-BY 4.0.
