"""Which failure types does the model catch on the held-out test split?
Subtype flags are used here only for evaluation, never as model inputs.
Run from the project folder: python tests/subtype_check.py"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from api import predictor as P

d = pd.read_csv(ROOT / "data" / "ai4i2020.csv", encoding="utf-8-sig")
_, te = train_test_split(d, test_size=0.2, stratify=d["Machine failure"], random_state=42)
te = te.assign(p=[P.score_vector(P.vector(dict(
    air=r["Air temperature [K]"], proc=r["Process temperature [K]"], speed=r["Rotational speed [rpm]"],
    torque=r["Torque [Nm]"], wear=r["Tool wear [min]"], type=r["Type"]))) for _, r in te.iterrows()])
fails = te[te["Machine failure"] == 1]
t = P.MODEL["threshold"]
print(f"Flag threshold {t:.2f} (from model/model.json)")
for m in ["TWF", "HDF", "PWF", "OSF", "RNF"]:
    s = fails[fails[m] == 1]
    print(f"{m}: {int((s.p >= t).sum())} of {len(s)} caught")
s = fails[fails[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum(axis=1) == 0]
print(f"No subtype flag: {int((s.p >= t).sum())} of {len(s)} caught")
print(f"All failures: {int((fails.p >= t).sum())} of {len(fails)} caught; false alarms: {int(((te.p >= t) & (te['Machine failure'] == 0)).sum())}")
