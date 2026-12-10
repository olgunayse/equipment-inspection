"""Project 02 training: compare models, tune the flag threshold, export the forest.

Inputs: the six readings (air temperature, process temperature, rotational
speed, torque, tool wear, product type one-hot) plus, for the "engineered"
candidates, three values calculated from them:
    power  = speed x torque x 2*pi / 60   (W)
    tdiff  = process temperature - air temperature   (K)
    strain = tool wear x torque   (min*N*m)
The user still types only the six readings; the page and the API calculate
the other three the same way.

Never inputs: UDI and Product ID (record IDs) and the failure subtype flags
TWF, HDF, PWF, OSF, RNF (they are part of the label). The subtype flags are
used only afterwards, to report which kinds of failure the model catches.

Every choice (model and threshold) is made from 5-fold cross-validation on
the 8,000-row training split. The 2,000-row test split is scored once, at
the end, with the choices already fixed.

Run from the project folder:  python training/train.py
Writes model/model.json, model/model.js, training/metrics.json and
tests/sklearn_reference.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, fbeta_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
BASE = ["air", "proc", "speed", "torque", "wear", "type_L", "type_M", "type_H"]
ENGINEERED = ["power", "tdiff", "strain"]
SUBTYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
RANGES = {"air": [295, 305], "proc": [305, 315], "speed": [1100, 2900], "torque": [3, 77], "wear": [0, 260]}
BETA = 2              # F2: recall counts twice as much as precision (my proposal said recall matters most)
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def load():
    d = pd.read_csv(ROOT / "data" / "ai4i2020.csv", encoding="utf-8-sig")
    X = pd.DataFrame({
        "air": d["Air temperature [K]"],
        "proc": d["Process temperature [K]"],
        "speed": d["Rotational speed [rpm]"].astype(float),
        "torque": d["Torque [Nm]"],
        "wear": d["Tool wear [min]"].astype(float),
    })
    for t in "LMH":
        X["type_" + t] = (d["Type"] == t).astype(float)
    # Same arithmetic, in the same order, as app.js and api/predictor.py.
    X["power"] = X["speed"] * X["torque"] * 2 * np.pi / 60
    X["tdiff"] = X["proc"] - X["air"]
    X["strain"] = X["wear"] * X["torque"]
    y = d["Machine failure"].astype(int)
    return d, X, y


def scores(y_true, flags):
    p, r, f, _ = precision_recall_fscore_support(y_true, flags, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, flags).ravel()
    return {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4),
            "f2": round(float(fbeta_score(y_true, flags, beta=BETA, zero_division=0)), 4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "flags": int(tp + fp)}


def subtype_catch(d_rows, flags):
    out = {}
    fails = d_rows["Machine failure"].values == 1
    for m in SUBTYPES:
        s = fails & (d_rows[m].values == 1)
        out[m] = {"caught": int((flags & s).sum()), "of": int(s.sum())}
    s = fails & (d_rows[SUBTYPES].sum(axis=1).values == 0)
    out["no_subtype"] = {"caught": int((flags & s).sum()), "of": int(s.sum())}
    return out


def forest():
    return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=3,
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


CANDIDATES = {
    # name: (estimator factory, feature list)
    "rf_project01_features": (forest, BASE),          # the Project 01 model
    "logreg_engineered": (logreg, BASE + ENGINEERED),
    "rf_engineered": (forest, BASE + ENGINEERED),
}


def export_forest(rf):
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        val = t.value[:, 0, :]
        prob = val[:, 1] / val.sum(axis=1)
        trees.append({"f": t.feature.tolist(), "t": [float(x) for x in t.threshold],
                      "l": t.children_left.tolist(), "r": t.children_right.tolist(),
                      "p": [round(float(x), 6) for x in prob]})
    return trees


def main():
    d, X, y = load()
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    ytr, yte = y.values[tr], y.values[te]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    out = {"dataset": {"rows": int(len(d)), "failures": int(y.sum()), "failure_rate": round(float(y.mean()), 4)},
           "split": {"test_size": 0.2, "stratified": True, "random_state": SEED,
                     "train_rows": int(len(tr)), "train_failures": int(ytr.sum()),
                     "test_rows": int(len(te)), "test_failures": int(yte.sum())},
           "inputs_typed": ["air", "proc", "speed", "torque", "wear", "type"],
           "engineered": {"power": "speed * torque * 2*pi / 60 (W)", "tdiff": "proc - air (K)",
                          "strain": "wear * torque (min*N*m)"},
           "excluded": ["UDI", "Product ID"] + SUBTYPES,
           "selection_rule": ("Out-of-fold probabilities from 5-fold stratified CV on the training split. "
                              "For each candidate, the threshold with the highest F2 (0.05-0.95, step 0.01) is found; "
                              "the candidate with the highest out-of-fold F2 at its own threshold is selected. "
                              "The test split is scored once, after both choices are fixed."),
           "candidates": {}}

    oof_by = {}
    for name, (make, feats) in CANDIDATES.items():
        oof = cross_val_predict(make(), X.iloc[tr][feats], ytr, cv=cv, method="predict_proba")[:, 1]
        oof_by[name] = oof
        f2 = [fbeta_score(ytr, oof >= t, beta=BETA, zero_division=0) for t in GRID]
        best_t = float(GRID[int(np.argmax(f2))])
        out["candidates"][name] = {
            "features": feats,
            "cv_average_precision": round(float(average_precision_score(ytr, oof)), 4),
            "cv_at_0.50": scores(ytr, oof >= 0.5),
            "tuned_threshold": best_t,
            "cv_at_tuned": scores(ytr, oof >= best_t),
            "cv_curve": [{"t": float(t), **{k: v for k, v in scores(ytr, oof >= t).items() if k in ("precision", "recall", "f2", "flags")}}
                         for t in GRID[::5]],
        }

    chosen = max(out["candidates"], key=lambda k: out["candidates"][k]["cv_at_tuned"]["f2"])
    out["selected"] = chosen
    assert chosen.startswith("rf_"), "export below assumes a forest wins"
    threshold = out["candidates"][chosen]["tuned_threshold"]
    out["threshold"] = threshold

    # One final fit per candidate on the full training split; test is scored once.
    fitted = {}
    for name, (make, feats) in CANDIDATES.items():
        m = make().fit(X.iloc[tr][feats], ytr)
        fitted[name] = m
        p = m.predict_proba(X.iloc[te][feats])[:, 1]
        t_own = out["candidates"][name]["tuned_threshold"]
        out["candidates"][name]["test_at_0.50"] = scores(yte, p >= 0.5)
        out["candidates"][name]["test_at_tuned"] = scores(yte, p >= t_own)
        out["candidates"][name]["test_subtypes_at_0.50"] = subtype_catch(d.iloc[te], p >= 0.5)
        out["candidates"][name]["test_subtypes_at_tuned"] = subtype_catch(d.iloc[te], p >= t_own)

    rf = fitted[chosen]
    feats = CANDIDATES[chosen][1]
    imp = sorted(zip(feats, rf.feature_importances_), key=lambda x: -x[1])
    out["candidates"][chosen]["feature_importance"] = {k: round(float(v), 4) for k, v in imp}

    # Tool-wear failures: what the training data says about them.
    dtr = d.iloc[tr]
    twf = dtr[dtr["TWF"] == 1]["Tool wear [min]"]
    lo, hi = int(twf.min()), int(twf.max())
    out["tool_wear_failures_train"] = {
        "count": int(len(twf)), "wear_min": lo, "wear_max": hi,
        "non_failures_in_same_wear_range": int(((dtr["Machine failure"] == 0) & dtr["Tool wear [min]"].between(lo, hi)).sum()),
    }
    print(json.dumps({k: v for k, v in out.items() if k != "candidates"}, indent=2))
    for name, c in out["candidates"].items():
        print(name, "CV F2 tuned", c["cv_at_tuned"]["f2"], "thr", c["tuned_threshold"], "| test tuned", c["test_at_tuned"])

    model = {
        "name": "AI4I 2020 random forest (Project 02)",
        "trained_on": "UCI AI4I 2020 Predictive Maintenance Dataset (synthetic)",
        "features": feats, "threshold": threshold, "ranges": RANGES,
        "test_metrics": out["candidates"][chosen]["test_at_tuned"],
        "trees": export_forest(rf),
    }
    (ROOT / "model").mkdir(exist_ok=True)
    js = json.dumps(model, separators=(",", ":"))
    (ROOT / "model" / "model.json").write_text(js)
    (ROOT / "model" / "model.js").write_text("window.PFD_MODEL = " + js + ";\n")

    Xte = X.iloc[te]
    ref = {"X": Xte[BASE].values.tolist(), "p": [round(float(v), 6) for v in rf.predict_proba(Xte[feats])[:, 1]]}
    (ROOT / "tests" / "sklearn_reference.json").write_text(json.dumps(ref))
    (ROOT / "training" / "metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
