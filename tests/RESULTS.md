# Test results · Project 02 · 10 Dec 2026

These were run on the files in this repo. The raw browser output is in `browser_results.json`, and the screenshots are in `screenshots/`.

## 1. API and model tests: `python -m pytest tests -q`

**10 passed.** The tests cover:

- health
- the Low torque preset
- the threshold coming from the model file and matching `training/metrics.json`
- the explanation list, including that the Baseline compared with itself gives 0 change
- a manual entry
- the lowest and highest allowed values being accepted
- invalid input: torque 120, type "X", a missing air temperature, and tool wear −1 all return 422
- the API scorer matching scikit-learn on all 2,000 test rows
- all three pages and the assets being served, including `/checkpoint/`
- `why.html` and `about.html` matching `index.html` (generated, not hand-edited)

The scorer matched scikit-learn with a largest difference of 5 × 10⁻⁷ and 0 flag changes at the 38% threshold.

(Project 01 bug fixed: `pytest tests` used to collect the browser script and crash when Playwright's browser wasn't installed.)

## 2. Failure types caught: `python tests/subtype_check.py`

Held-out test split (2,000 rows, 68 failures), flag threshold 0.38:

| Failure type | Project 01 (@ 0.50) | Project 02 (@ 0.38) |
|---|---|---|
| Heat dissipation (HDF) | 23 of 29 | **29 of 29** |
| Power (PWF) | 10 of 13 | **13 of 13** |
| Overstrain (OSF) | 15 of 16 | **16 of 16** |
| Tool wear (TWF) | 1 of 10 | 2 of 10 |
| No subtype flag | 0 of 2 | 0 of 2 |
| **All failures** | **47 of 68, 27 false alarms** | **58 of 68, 14 false alarms** |

The subtype flags are used only for this check. They are never model inputs. A failure can have more than one subtype, so the rows don't add up to 68.

## 3. Browser check: `python tests/run_browser_check.py`

I ran the same steps three ways: **offline** (`index.html` opened from disk), **FastAPI** (`uvicorn api.main:app`), and **Pages-style**, which is a static server under `/equipment-inspection/`, the way GitHub Pages serves it. All three gave the same results:

| Step | Model card | What moved it most | Side-by-side |
|---|---|---|---|
| Preset: Low torque (298.9 K, 309.1 K, 1,817 rpm, 12.8 N·m, 21 min, M) | **72.2%, flagged** | Torque +72.2 pts | — |
| Preset: Baseline (298.1 K, 308.6 K, 1,538 rpm, 40.0 N·m, 0 min, M) | 0.0%, not flagged | (all same as baseline) | — |
| Preset: High torque (298.4 K, 308.3 K, 1,320 rpm, 65.0 N·m, 108 min, L) | **34.1%, not flagged** | Rotational speed −52.1 pts | — |
| Manual: 302.0 K, 310.5 K, 1,400 rpm, 60.0 N·m, 220 min, L | 87.9%, flagged | Tool wear +72.6 pts | High torque 34.1% → 87.9%, "rose 53.8 points and is now flagged" |
| Pin, then tool wear 100 | 22.5%, not flagged | Rotational speed −22.1 pts | Pinned 87.9% → 22.5%, "fell 65.5 points and is no longer flagged" |
| Torque 120 | No estimate, "Must be 3–77 N·m" | "No explanation until every reading is inside its allowed range." | "Fix the readings to compare." |
| Air temperature empty (torque back to 60) | No estimate, "Enter a number" | same message | same |
| Recovered (air 302.0) | 87.9%, flagged | Tool wear +72.6 pts | — |
| Range edges (295 K, 315 K, 2,900 rpm, 3 N·m, 260 min) | 77.3%, flagged (accepted, not rejected) | Torque +46.6 pts | — |

Other results:

- The **Check / Why / About** links open `index.html`, `why.html` and `about.html` in all three modes. After a manual entry, `why.html` showed the same 87.9% and "1,400 rpm · 60.0 N·m · 220 min wear", and going back to Check kept those readings. `about.html` shows the model figures (85% of failures caught, 81% of flags real).
- The card label said **In-browser model** offline and Pages-style, and **FastAPI · /api/predict** when served by FastAPI.
- Running in the browser, the scorer matched scikit-learn on all 2,000 test rows (largest difference 5 × 10⁻⁷, 0 flag changes) in all three modes.
- There were no JavaScript errors and no failed requests in any mode. The Pages-style run allows its one expected `api/health` 404, since there is no API there. On `*.github.io` the page skips that probe.
- The checkpoint mockups open at `/checkpoint/` (title "No name yet · Motor health check").
- **Phone width (390 px):** there is no sideways scrolling, and the score bar stays at the bottom of the screen.

## Compared with Project 01

The Low torque and High torque presets changed in opposite directions:

- **Low torque:** 31.9% (not flagged) → **72.2% (flagged)**. Project 01's results noted that 2,436 W counts as a power failure under the dataset's own rules (below 3,500 W), yet the old model missed it.
- **High torque:** 58.7% (flagged) → **34.1% (not flagged)**. Under the dataset's rules it is not a failure condition. Power is 8,985 W, just under the 9,000 W limit. Wear × torque is 7,020, under the 11,000 limit for type L. The temperature difference is 9.9 K, above the 8.6 K limit. *Change one reading* shows the estimate crossing the flag line once speed passes about 1,400 rpm, where power goes over 9,000 W.

## Not tested here

- **Real users.** The 2–3 person usability test planned in Assignment 2 has not been run by me. Its results would come from the author.
- **Browsers other than Chromium.** Firefox and Safari were not run here.
