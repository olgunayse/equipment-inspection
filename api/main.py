"""FastAPI option for Predictive Equipment Failure Detection.

Run from the project folder:
    python -m pip install -r requirements.txt
    python -m uvicorn api.main:app --port 8000
Then open http://127.0.0.1:8000 . The page notices the API and sends readings
to /api/predict instead of scoring them in the browser.
"""
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import predictor

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Predictive Equipment Failure Detection API", version="2.0")


class Readings(BaseModel):
    # Types are loose on purpose so out-of-range values reach validate() and
    # get the same messages the page shows.
    air: Optional[float] = None
    proc: Optional[float] = None
    speed: Optional[float] = None
    torque: Optional[float] = None
    wear: Optional[float] = None
    type: Optional[Literal["L", "M", "H"]] = None


@app.get("/api/health")
def health():
    return {"status": "ok", "model": predictor.MODEL["name"], "trees": len(predictor.MODEL["trees"])}


@app.post("/api/predict")
def predict(r: Readings):
    data = r.model_dump()
    errors = predictor.validate(data)
    if errors:
        return JSONResponse(status_code=422, content={"errors": errors})
    return predictor.predict(data)


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/index.html")
def index_file():
    return FileResponse(ROOT / "index.html")


@app.get("/why.html")
def why_page():
    return FileResponse(ROOT / "why.html")


@app.get("/about.html")
def about_page():
    return FileResponse(ROOT / "about.html")


@app.get("/styles.css")
def css():
    return FileResponse(ROOT / "styles.css")


@app.get("/app.js")
def js():
    return FileResponse(ROOT / "app.js")


app.mount("/model", StaticFiles(directory=ROOT / "model"), name="model")
app.mount("/checkpoint", StaticFiles(directory=ROOT / "checkpoint", html=True), name="checkpoint")
