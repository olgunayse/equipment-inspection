# Predictive Equipment Failure Detection

**CMPA 4304 · Project 02 (final) · Ayse Olgundeney**

A web app that takes six machine readings and estimates whether they look like conditions linked to equipment failure. It shows the estimate, explains which readings moved it, and lets you compare two sets of readings side by side.

- **Live demo (no install):** https://olgunayse.github.io/equipment-inspection/
- **Source code:** https://github.com/olgunayse/equipment-inspection

> **Simulated data.** The model is trained on the UCI AI4I 2020 Predictive Maintenance Dataset, which is synthetic. Every result is an estimate for learning and testing. It is not a real inspection or a maintenance decision.

---

## What it does

The app has three pages, linked from the top of every page:

| Page | File | What's on it |
|---|---|---|
| **Check** | `index.html` | Presets, the six readings, and the score |
| **Why** | `why.html` | What moved the estimate, the one-reading chart, and the power dial |
| **About** | `about.html` | How to use it, the model, its limits, and links |

The readings travel between pages in the link, so **Why** explains the readings you entered on **Check**.

1. **Enter readings.** Load a preset (**Baseline**, **Low torque**, **High torque**) or type or drag the six readings: air temperature, process temperature, rotational speed, torque, tool wear, and product type (L, M, H).
2. **Get an estimate.** The dark card shows the model's estimated chance of failure. Readings at or above **38%** are **flagged for inspection**. The 38% threshold was chosen from training data only (see [The model](#the-model)).
3. **See why** (Why tab). *What moved the estimate* shows how much the estimate changes when each reading alone is set back to the Baseline preset. *Change one reading* plots the estimate across one reading's full range, with the flag line marked.
4. **Compare.** *Side-by-side* compares the current readings with the last preset you loaded, or with readings you pinned using **Pin these readings**.
5. **Bad input is rejected.** A value outside the training data's range, or an empty value, turns the field orange and shows the allowed range. The model then gives **no estimate** until the value is fixed.

The power dial is a separate physics calculation (speed × torque). It is **not** the model.

| Reading | Accepted range |
|---|---|
| Air temperature | 295–305 K |
| Process temperature | 305–315 K |
| Rotational speed | 1,100–2,900 rpm |
| Torque | 3–77 N·m |
| Tool wear | 0–260 min |
| Product type | L, M or H |

---

## Three ways to run it

### A. Live demo (recommended for grading)

Open **https://olgunayse.github.io/equipment-inspection/**. It needs no account, sign-in, or install. The model runs in the browser, and the card label says **In-browser model**.

### B. Offline from a download (no Python)

1. On the GitHub repo page, click **Code → Download ZIP**, then unzip it. Or clone it:
   ```bash
   git clone https://github.com/olgunayse/equipment-inspection.git
   ```
2. Double-click **`index.html`**. It opens in Chrome, Edge, Firefox, or Safari and works without internet. Without internet, the page uses system fonts.

### C. With the FastAPI backend (Python 3.10+)

From the project folder:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m uvicorn api.main:app --port 8000
```

Open **http://127.0.0.1:8000**. The card label changes to **FastAPI · /api/predict**, and scores come from the Python API. Press `Ctrl+C` to stop the server.

Example API call (in a second terminal, while the server runs):

```bash
curl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d "{\"air\":298.9,\"proc\":309.1,\"speed\":1817,\"torque\":12.8,\"wear\":21,\"type\":\"M\"}"
```

The response (shortened) has `"failure_probability": 0.72175…` (shown on the page as 72.2%), `"flagged": true`, and `"threshold": 0.38`. It also has an `"explanation"` list, starting with `{"reading": "torque", "baseline_value": 40.0, "change": 0.7218}`. Out-of-range or missing values return HTTP **422** with an `errors` list, for example `"torque: must be between 3 and 77"`.

---

## Quick example: what to try (about 2 minutes)

1. Open the demo. It starts on **Low torque**: **72.2%, flagged**. *What moved the estimate* puts **torque** at the top (+72.2 pts). At 12.8 N·m the machine delivers only 2,436 W. In the dataset's rules, that is a power failure.
2. Click **High torque**: **34.1%, not flagged**. The **Side-by-side** panel shows Low torque 72.2% next to it. Open the **Why** tab and, in *Change one reading*, pick **Rotational speed**. The estimate jumps above the flag line once speed passes about 1,400 rpm. At 65 N·m, that is where power goes over 9,000 W.
3. Type these readings: air **302.0**, process **310.5**, speed **1400**, torque **60.0**, wear **220**, type **L**. The estimate is **87.9%, flagged**. Click **Pin these readings**, then change tool wear to **100**. The estimate drops to **22.5%**, and the side-by-side panel says it "fell 65.5 points and is no longer flagged."
4. Type a torque of **120**. The field turns orange with "Must be 3–77 N·m", and there is no estimate.

---

## The model

- **Data:** UCI AI4I 2020 Predictive Maintenance Dataset (`data/ai4i2020.csv`). It has 10,000 synthetic rows, and 339 are failures (3.39%).
- **Inputs:** the six readings, plus three values the app calculates from them: **power** (speed × torque × 2π/60), **temperature difference** (process − air), and **tool wear × torque**. Users still type only the six readings.
- **Never inputs:** the record IDs (`UDI`, `Product ID`) and the failure subtype flags (`TWF HDF PWF OSF RNF`). The subtype flags are used only afterwards, to report which kinds of failure are caught.
- **Split:** stratified 80/20 split with `random_state=42`. Training has 8,000 rows (271 failures). Test has 2,000 rows (68 failures).
- **How choices were made:** 5-fold cross-validation on the **training split only**. For each candidate, the flag threshold with the highest **F2** was picked. F2 weights recall twice as much as precision, because missing a failure matters most. The candidate with the highest F2 was selected. The test split was scored once, after the model and threshold were fixed.

| Candidate (training CV) | Threshold | Precision | Recall | F2 |
|---|---|---|---|---|
| Random forest, Project 01 inputs | 0.37 | 0.566 | 0.790 | 0.732 |
| Logistic regression + calculated values | 0.80 | 0.335 | 0.620 | 0.530 |
| **Random forest + calculated values (selected)** | **0.38** | **0.842** | **0.845** | **0.844** |

**Held-out test set (68 failures, 2,000 rows):**

| | Failures caught | False alarms | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Project 01: random forest @ 0.50 | 47 of 68 | 27 | 0.635 | 0.691 | 0.662 |
| **Project 02: random forest + calculated values @ 0.38** | **58 of 68** | **14** | **0.806** | **0.853** | **0.829** |

By failure type (test set, Project 02 model): heat dissipation **29/29**, power **13/13**, overstrain **16/16**, tool wear **2/10**, no subtype **0/2**. Tool-wear failures are the main gap. In the training split, all 36 tool-wear failures occur between 203 and 253 minutes of wear, but 427 rows in that same range did not fail. The six readings can't separate them.

All numbers are in `training/metrics.json`. Project 01's numbers are kept in `training/metrics_project01.json`.

To retrain, which rewrites `model/` and `training/metrics.json`:

```bash
python -m pip install -r requirements-dev.txt
python training/train.py
```

---

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q              # 10 API/model tests (no browser needed)
python tests/subtype_check.py          # catches by failure type on the test split
python -m playwright install chromium  # once
python tests/run_browser_check.py      # full browser run: offline, FastAPI, GitHub-Pages-style, phone width
```

Results from the last run are in [`tests/RESULTS.md`](tests/RESULTS.md), with screenshots in `tests/screenshots/`.

---

## What changed since Project 01

| Project 01 | Project 02 |
|---|---|
| Random forest on the six readings, flag at 50% | Adds power, temperature difference, and wear × torque. Threshold of 38% tuned on training CV. Test: 58 of 68 caught (was 47), 14 false alarms (was 27) |
| One long page with a lot of text | Three pages: `index.html` (Check), `why.html`, `about.html`; long explanations moved to About |
| Score only | **What moved the estimate** and **Change one reading** chart |
| Compare by remembering the last score | **Side-by-side** with the last preset or pinned readings |
| Simulated-data notice only at the top of the page | Note **beside the score**, where it's read (peer review) |
| Score card could scroll out of view | Score card stays in view on wide screens, and a score bar stays on phones (peer review) |
| Threshold "50%" hard-coded in the page | Read from `model/model.json`, so the page, API, and tests always agree |
| `pytest tests` crashed without a browser installed | pytest runs API/model tests only. The browser check is a separate script and also tests GitHub Pages and phone width |
| Not on GitHub | Hosted on GitHub Pages. The checkpoint mockups are kept at [`/checkpoint/`](https://olgunayse.github.io/equipment-inspection/checkpoint/) |

The Project 01 version is tagged **`project-01`** in this repo (`git checkout project-01`).

---

## Folder map

```
index.html  styles.css  app.js     the app: Check page, styles, script
why.html  about.html               Why and About pages (generated from index.html)
tools/make_pages.py                regenerates why.html and about.html after editing index.html
model/model.js, model/model.json   exported random forest (same 100 trees)
api/main.py, api/predictor.py      FastAPI app + pure-Python scorer
training/train.py                  model comparison, threshold tuning, export
training/metrics.json              Project 02 numbers (metrics_project01.json = Project 01)
data/ai4i2020.csv                  dataset (CC BY 4.0, S. Matzka)
tests/                             pytest tests, browser check, results, screenshots
checkpoint/index.html              Exercise 02 design mockups (A/B/C)
```

## Limits

- The data is simulated, and the dataset's failure rules are simple. The calculated values match those rules closely, which is a big part of why recall improved. Real machines would not be this tidy, so these numbers would not carry over to real equipment.
- Tool-wear failures are mostly missed (2 of 10 on test).
- *What moved the estimate* is a one-at-a-time what-if against the Baseline preset. It is not a full attribution method, and readings can interact.

Dataset credit: Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C (CC BY 4.0).
