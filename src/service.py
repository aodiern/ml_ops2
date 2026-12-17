# -*- coding: utf-8 -*-
"""HTTP-сервис модели sleep_debt_category."""

import os
import time
import uuid

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.monitor import ServiceMonitor
from src.preprocess import DRIFT_FEATURES, RAW_FEATURES, align_columns, apply_winsor, encode_frame

BUNDLE_PATH = os.environ.get("MODEL_PATH", "models/service_bundle.joblib")
bundle = joblib.load(BUNDLE_PATH)
pipeline = bundle["pipeline"]
columns = bundle["columns"]
bounds = bundle["winsor_bounds"]
reference = bundle["reference"]
monitor = ServiceMonitor()

app = FastAPI(title="Sleep debt model", version="1.0")


class PredictRequest(BaseModel):
    age: float
    gender: str
    chronotype: str
    occupation: str
    bedtime_hour: float
    screen_time_before_bed_min: float
    primary_app_category: str
    screen_brightness_pct: float
    blue_light_filter_on: bool
    caffeine_intake_mg: float
    caffeine_last_hour: float
    physical_activity_min: float
    room_temperature_f: float
    ambient_noise_db: float
    sleep_onset_latency_min: float
    total_sleep_hours: float
    rem_sleep_pct: float
    deep_sleep_pct: float
    awakenings_count: float
    sleep_efficiency_pct: float
    next_day_fatigue_score: float


class FeedbackRequest(BaseModel):
    request_id: str
    true_label: str = Field(description="No Debt, Mild, Moderate или Severe")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": bundle.get("model_name", "Voting(RF+HistGB)"),
        "metrics": bundle["metrics"],
    }


@app.post("/predict")
def predict(body: PredictRequest):
    request_id = str(uuid.uuid4())
    started = time.perf_counter()
    raw = body.model_dump()
    try:
        frame = encode_frame(pd.DataFrame([raw]))
        frame = align_columns(frame, columns)
        frame = apply_winsor(frame, bounds)
        features = frame.to_numpy()
        label = str(pipeline.predict(features)[0])
        proba = None
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(features)[0]
            proba = {str(cls): round(float(p), 4) for cls, p in zip(pipeline.classes_, probs)}
        latency = (time.perf_counter() - started) * 1000
        monitor.record({
            "request_id": request_id,
            "error": False,
            "latency_ms": round(latency, 2),
            "prediction": label,
            "features": {name: raw.get(name) for name in DRIFT_FEATURES},
        })
        return {"request_id": request_id, "sleep_debt_category": label, "proba": proba, "latency_ms": round(latency, 2)}
    except Exception as exc:
        latency = (time.perf_counter() - started) * 1000
        monitor.record({"request_id": request_id, "error": True, "latency_ms": round(latency, 2), "message": str(exc)})
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/feedback")
def feedback(body: FeedbackRequest):
    monitor.add_feedback(body.request_id, body.true_label)
    return {"saved": True, "labels": len(monitor.feedback)}


@app.get("/metrics")
def metrics():
    return monitor.summary(reference)


@app.get("/dashboard")
def dashboard():
    snap = monitor.summary(reference)
    rows = "".join(
        f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in snap["psi"].items()
    ) or "<tr><td colspan='2'>пока мало запросов</td></tr>"
    reasons = "".join(f"<li>{item}</li>" for item in snap["retrain_reasons"]) or "<li>нет</li>"
    html = f"""
    <html><head><meta charset="utf-8"><title>Мониторинг модели</title>
    <style>body{{font-family:sans-serif;margin:2rem}} table{{border-collapse:collapse}}
    td,th{{border:1px solid #ccc;padding:.4rem .8rem}}</style></head>
    <body>
    <h1>Сервис sleep_debt</h1>
    <p>Запросов в окне: {snap['requests_in_window']}. Доля ошибок: {snap['error_rate']}.
    p50: {snap['latency_ms_p50']} мс, p95: {snap['latency_ms_p95']} мс.</p>
    <p>Переобучение: <b>{"да" if snap["retrain"] else "нет"}</b></p>
    <ul>{reasons}</ul>
    <h2>Дрейф, PSI</h2>
    <table><tr><th>Признак</th><th>PSI</th></tr>{rows}</table>
    <p>Порог PSI 0.25. Меток обратной связи: {snap['feedback_labels']}.
    F1-macro по ним: {snap['feedback_f1_macro'] if snap['feedback_f1_macro'] is not None else "ещё меньше 50 меток"}.</p>
    </body></html>
    """
    from fastapi.responses import HTMLResponse
    return HTMLResponse(html)


@app.get("/schema")
def schema():
    return {"features": RAW_FEATURES, "classes": bundle["target_classes"]}
