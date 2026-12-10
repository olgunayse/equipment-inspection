"""API and model checks. Run from the project folder:  python -m pytest tests -q
(needs requirements-dev.txt: fastapi, httpx, pytest)"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from api import predictor

client = TestClient(app)
LOW = dict(air=298.9, proc=309.1, speed=1817, torque=12.8, wear=21, type="M")
REF = json.loads((Path(__file__).parent / "sklearn_reference.json").read_text())


def readings(x):
    return dict(air=x[0], proc=x[1], speed=x[2], torque=x[3], wear=x[4],
                type="L" if x[5] else "M" if x[6] else "H")


def test_health():
    j = client.get("/api/health").json()
    assert j["status"] == "ok" and j["trees"] == 100


def test_preset_low_torque():
    j = client.post("/api/predict", json=LOW).json()
    assert 0 <= j["failure_probability"] <= 1 and "simulated" in j["note"]
    assert j["flagged"] == (j["failure_probability"] >= j["threshold"])


def test_threshold_comes_from_model_file():
    j = client.post("/api/predict", json=LOW).json()
    assert j["threshold"] == predictor.MODEL["threshold"]
    metrics = json.loads((Path(__file__).parent.parent / "training" / "metrics.json").read_text())
    assert j["threshold"] == metrics["threshold"]


def test_explanation():
    j = client.post("/api/predict", json=LOW).json()
    e = j["explanation"]
    assert {r["reading"] for r in e} == {"air", "proc", "speed", "torque", "wear", "type"}
    assert abs(e[0]["change"]) >= abs(e[-1]["change"])          # sorted, biggest first
    base = client.post("/api/predict", json=predictor.BASELINE).json()
    assert all(r["change"] == 0 for r in base["explanation"])    # baseline vs itself


def test_manual_entry():
    r = client.post("/api/predict", json=dict(air=302.0, proc=310.5, speed=1400, torque=60.0, wear=220, type="L"))
    assert r.status_code == 200


def test_range_edges_accepted():
    lo = {k: v[0] for k, v in predictor.MODEL["ranges"].items()}
    hi = {k: v[1] for k, v in predictor.MODEL["ranges"].items()}
    for r in (lo, hi):
        assert client.post("/api/predict", json=dict(r, type="H")).status_code == 200


def test_invalid_input():
    r = client.post("/api/predict", json=dict(LOW, torque=120))
    assert r.status_code == 422 and any("torque" in e for e in r.json()["errors"])
    assert client.post("/api/predict", json=dict(LOW, type="X")).status_code == 422
    missing = dict(LOW); del missing["air"]
    r = client.post("/api/predict", json=missing)
    assert r.status_code == 422 and any("air" in e for e in r.json()["errors"])
    assert client.post("/api/predict", json=dict(LOW, wear=-1)).status_code == 422


def test_matches_sklearn():
    t = predictor.MODEL["threshold"]
    worst, flips = 0.0, 0
    for x, p in zip(REF["X"], REF["p"]):
        q = predictor.score_vector(predictor.vector(readings(x)))
        worst = max(worst, abs(q - p))
        flips += (q >= t) != (p >= t)
    assert worst < 1e-5 and flips == 0


def test_serves_page_and_assets():
    assert "Predictive Equipment Failure Detection" in client.get("/").text
    for path in ("/index.html", "/why.html", "/about.html", "/app.js", "/styles.css", "/model/model.js", "/checkpoint/"):
        assert client.get(path).status_code == 200, path


def test_pages_are_generated_from_index():
    root = Path(__file__).parent.parent
    src = (root / "index.html").read_text(encoding="utf-8")
    for name, page in (("why.html", "why"), ("about.html", "about")):
        html = (root / name).read_text(encoding="utf-8")
        assert f'<body data-page="{page}">' in html
        # Same markup apart from the body tag, title and the generated-file comment.
        strip = lambda h: [l for l in h.splitlines() if not l.startswith(("<body", "<title", "<!-- Generated"))]
        assert strip(html) == strip(src), f"{name} is out of date: run python tools/make_pages.py"
