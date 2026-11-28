"""API opcional para integrar Blueberry Vision con otras plataformas.

Ejecute localmente: uvicorn api:app --host 127.0.0.1 --port 8000
No se incluye autenticación ni limitador de tasa; NO publicarla en Internet sin protección.
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from nucleo.analysis_service import MAX_BYTES, InvalidPhoto, analyze_image, open_photo, public_analysis
from nucleo.blueberry_core import load_cvae
from generativo.generative_extensions import load_normalizing_flow, load_temporal_cvae, forecast_temporal_cvae

ROOT = Path(__file__).resolve().parent
YOLO_PATH = Path(os.environ.get("BLUEBERRY_YOLO_WEIGHTS", ROOT / "models/yolo_madurez.pt"))
CVAE_PATH = Path(os.environ.get("BLUEBERRY_CVAE_WEIGHTS", ROOT / "models/cvae_madurez.pt"))
TIME_PATH = Path(os.environ.get("BLUEBERRY_TEMPORAL_MODEL", ROOT / "models/temporal_regressor.joblib"))
FLOW_PATH = Path(os.environ.get('BLUEBERRY_FLOW_WEIGHTS', ROOT / 'models/normalizing_flow.pt'))
TCVAE_PATH = Path(os.environ.get('BLUEBERRY_TCVAE_WEIGHTS', ROOT / 'models/temporal_cvae.pt'))
FM_PATH = Path(os.environ.get('BLUEBERRY_FM_WEIGHTS', ROOT / 'models/flow_matching.pt'))
app = FastAPI(title="Blueberry Vision API", version="3.0.0",
              description="Clasificación de madurez y cribado de anomalías; no es diagnóstico fitopatológico.")


@lru_cache(maxsize=3)
def _yolo_loader(path: str, mtime: int):
    from ultralytics import YOLO
    return YOLO(path)


@lru_cache(maxsize=3)
def _cvae_loader(path: str, mtime: int):
    return load_cvae(Path(path))


@lru_cache(maxsize=3)
def _temporal_loader(path: str, mtime: int):
    import joblib
    return joblib.load(path)


@lru_cache(maxsize=3)
def _flow_loader(path: str, mtime: int, cvae_path: str, cvae_mtime: int):
    return load_normalizing_flow(Path(path), Path(cvae_path))


@lru_cache(maxsize=3)
def _tcvae_loader(path: str, mtime: int, cvae_path: str, cvae_mtime: int):
    return load_temporal_cvae(Path(path), Path(cvae_path))


def _optional(path, loader):
    if not path.is_file():
        return None, f"{path.name}: pesos no disponibles"
    try:
        return loader(str(path), path.stat().st_mtime_ns), None
    except Exception as exc:
        return None, f"{path.name}: error al cargar ({type(exc).__name__})"


@app.get("/health")
def health():
    return {"estado": "disponible", "modelos_en_disco": {
        "yolo": YOLO_PATH.is_file(), "cvae": CVAE_PATH.is_file(), "regresion_temporal": TIME_PATH.is_file(),
        "normalizing_flows": FLOW_PATH.is_file(), "flow_matching": FM_PATH.is_file(),
        "temporal_cvae": TCVAE_PATH.is_file()},
        "nota": "Presencia de pesos no equivale a desempeño validado."}


@app.post("/predict")
async def predict(file: UploadFile = File(...), confidence: float = Query(0.30, ge=0.10, le=0.90)):
    """Una fotografía por solicitud, resultados JSON por fruto; sin almacenar el archivo."""
    if not YOLO_PATH.is_file():
        raise HTTPException(status_code=503, detail="No se han configurado pesos YOLO reales.")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Formato no aceptado. Use imagen JPEG, PNG o WEBP.")
    try:
        raw = await file.read(MAX_BYTES + 1)
        photo = open_photo(raw)
    except InvalidPhoto as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await file.close()
    yolo, error = _optional(YOLO_PATH, _yolo_loader)
    if error:
        raise HTTPException(status_code=503, detail=error)
    cvae, cvae_error = _optional(CVAE_PATH, _cvae_loader)
    temporal, temporal_error = _optional(TIME_PATH, _temporal_loader)
    flow, flow_error = (None, None)
    if FLOW_PATH.is_file() and CVAE_PATH.is_file():
        flow, flow_error = _optional(FLOW_PATH, lambda p, m: _flow_loader(p,m,str(CVAE_PATH),CVAE_PATH.stat().st_mtime_ns))
    try:
        result = analyze_image(photo, file.filename or "foto.jpg", yolo, cvae, temporal, confidence, flow)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inferencia no completada: {type(exc).__name__}") from exc
    warnings = [message for message in (cvae_error, temporal_error, flow_error) if message]
    return {"resultado": public_analysis(result), "avisos": warnings,
            "advertencia": "Inspección visual auxiliar, no diagnóstico agronómico."}


@app.post('/forecast-temporal')
async def forecast_temporal(files: list[UploadFile] = File(...),
                            dates: str = Form(...), stages: str = Form(...),
                            horizon_days: int = Query(1, ge=1, le=7)):
    """Pronóstico experimental para fotos fechadas del mismo fruto; SIN guardar datos."""
    if not CVAE_PATH.is_file() or not TCVAE_PATH.is_file():
        raise HTTPException(503, 'Temporal CVAE y CVAE requieren checkpoints reales.')
    ds = [s.strip() for s in dates.split(',')]
    ss = [s.strip() for s in stages.split(',')]
    if not (2 <= len(files) <= 4 and len(ds) == len(files) == len(ss)):
        raise HTTPException(422, 'Envíe de 2 a 4 imágenes, fechas ISO y etapas en igual orden.')
    observations=[]
    for file, dt, st in zip(files, ds, ss):
        try:
            observations.append({'image':open_photo(await file.read(MAX_BYTES+1)),
                                 'capture_date':dt,'stage':st})
        except InvalidPhoto as exc:
            raise HTTPException(422,str(exc)) from exc
        finally:
            await file.close()
    cv, e1=_optional(CVAE_PATH,_cvae_loader)
    tc, e2=_optional(TCVAE_PATH, lambda p,m:_tcvae_loader(p,m,str(CVAE_PATH),CVAE_PATH.stat().st_mtime_ns))
    if e1 or e2:
        raise HTTPException(503, e1 or e2)
    try:
        result=forecast_temporal_cvae(observations,horizon_days,tc,cv)
    except (ValueError,FileNotFoundError) as exc:
        raise HTTPException(422,str(exc)) from exc
    return {'estado_futuro_simulado':result['future_stage'],
            'probabilidades':result['stage_probabilities'], 'horizonte_dias':horizon_days,
            'nota':result['note'],
            'aviso':'Imagen sintética no incluida en JSON. Consulte la pestaña temporal de Streamlit.'}
