"""Pure-Python scorer for the exported random forest (model/model.json).

The browser demo (app.js) runs the same file with the same logic, so the API
and the offline page give the same estimate for the same readings.
"""
import json
import math
import struct
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.json"
MODEL = json.loads(MODEL_PATH.read_text())
FIELDS = ["air", "proc", "speed", "torque", "wear"]
# The "Baseline" preset on the page; explain() compares against it.
BASELINE = {"air": 298.1, "proc": 308.6, "speed": 1538, "torque": 40.0, "wear": 0, "type": "M"}


def _f32(x: float) -> float:
    # scikit-learn compares inputs as 32-bit floats; match it exactly.
    return struct.unpack("f", struct.pack("f", x))[0]


def features(r: dict) -> dict:
    """The six typed readings plus the three values the model calculates from them.
    Same arithmetic, in the same order, as training/train.py and app.js."""
    f = {k: float(r[k]) for k in FIELDS}
    t = r["type"]
    f.update(type_L=float(t == "L"), type_M=float(t == "M"), type_H=float(t == "H"))
    f["power"] = f["speed"] * f["torque"] * 2 * math.pi / 60
    f["tdiff"] = f["proc"] - f["air"]
    f["strain"] = f["wear"] * f["torque"]
    return f


def vector(r: dict) -> list:
    f = features(r)
    return [f[k] for k in MODEL["features"]]


def score_vector(x: list) -> float:
    x = [_f32(v) for v in x]
    total = 0.0
    for tree in MODEL["trees"]:
        n = 0
        while tree["l"][n] != -1:
            n = tree["l"][n] if x[tree["f"][n]] <= tree["t"][n] else tree["r"][n]
        total += tree["p"][n]
    return total / len(MODEL["trees"])


def validate(r: dict) -> list:
    """Return a list of error messages; empty means the readings are usable."""
    errors = []
    for k in FIELDS:
        lo, hi = MODEL["ranges"][k]
        v = r.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v != v:
            errors.append(f"{k}: enter a number")
        elif not lo <= v <= hi:
            errors.append(f"{k}: must be between {lo} and {hi}")
    if r.get("type") not in ("L", "M", "H"):
        errors.append("type: must be L, M or H")
    return errors


def explain(r: dict) -> list:
    """How much each typed reading moved the estimate: the score with this
    reading, minus the score with only that reading set back to the Baseline
    preset. A simple what-if, not a full attribution method."""
    p = score_vector(vector(r))
    out = []
    for k in FIELDS + ["type"]:
        alt = dict(r, **{k: BASELINE[k]})
        out.append({"reading": k, "baseline_value": BASELINE[k], "change": round(p - score_vector(vector(alt)), 4)})
    return sorted(out, key=lambda e: -abs(e["change"]))


def predict(r: dict) -> dict:
    p = score_vector(vector(r))
    return {"failure_probability": p,   # unrounded, so the page shows the same 0.1% digit as the offline scorer
            "flagged": p >= MODEL["threshold"],
            "threshold": MODEL["threshold"],
            "model": MODEL["name"],
            "explanation": explain(r),
            "note": "Estimate based on simulated data (UCI AI4I 2020). Not a real inspection result."}
