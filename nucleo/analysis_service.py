"""Servicios de inferencia y exportación; compartidos por Streamlit y la API.

Los resultados no equivalen a un diagnóstico agronómico. El CVAE señala desviación
visual respecto de frutos normales verificados; no identifica la patología.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
import csv
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from nucleo.blueberry_core import STAGES, detect_fruits, inspect_crop, predict_temporal
from generativo.generative_extensions import inspect_flow_crop

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_FILES = 15
MAX_FRUITS_PER_IMAGE = 250
COLORS = {"inmaduro": "#77b255", "semimaduro": "#e9aa42", "maduro": "#5685e9", "sobremaduro": "#d16f9a"}


class InvalidPhoto(ValueError):
    """Archivo de imagen inválido o demasiado grande para el prototipo."""


def safe_name(value: str, max_length: int = 70) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(str(value)).name)
    name = name.lstrip("._")[:max_length]
    return name or "imagen"


def strip_metadata(image: Image.Image) -> Image.Image:
    """Devuelve solo los píxeles: descarta EXIF (GPS, fecha, dispositivo), XMP, ICC y comentarios.

    Privacidad (Ley N.° 29733): la ubicación del predio y el equipo del fotógrafo no son
    necesarios para estimar la madurez, así que no se conservan ni se exportan.
    """
    clean = Image.new("RGB", image.size)
    clean.paste(image.convert("RGB"))
    return clean


def open_photo(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise InvalidPhoto(f"La fotografía debe pesar entre 1 byte y {MAX_BYTES // 1048576} MB.")
    try:
        with Image.open(BytesIO(data)) as raw:
            if raw.format not in {"PNG", "JPEG", "WEBP"}:
                raise InvalidPhoto("Formato no permitido. Use JPG, PNG o WEBP.")
            if raw.width * raw.height > MAX_PIXELS:
                raise InvalidPhoto("La fotografía supera el límite de 24 megapíxeles.")
            return strip_metadata(ImageOps.exif_transpose(raw).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidPhoto(f"No se pudo abrir la imagen: {exc}") from exc


def _overlay(image: Image.Image, detected: list[dict]) -> Image.Image:
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width = max(2, min(image.width, image.height) // 220)
    for i, det in enumerate(detected, 1):
        bbox = det["bbox"]
        stage = det["stage"]
        color = COLORS[stage]
        draw.rectangle(bbox, outline=color, width=width)
        label = f"#{i} {stage} {det['confidence']:.0%}"
        x1, y1, _, _ = bbox
        box = draw.textbbox((x1, y1), label)
        h_label = max(17, box[3] - box[1] + 8)
        top = max(0, y1 - h_label)
        draw.rectangle((x1, top, x1 + max(12, box[2] - box[0] + 10), top + h_label), fill=color)
        draw.text((x1 + 4, top + 3), label, fill="white", stroke_width=0)
    return annotated


def analyze_image(image: Image.Image, filename: str, yolo, cvae_bundle=None,
                  temporal_bundle=None, confidence: float = 0.30, flow_bundle=None,
                  image_size: int = 640) -> dict:
    """Procesa 1 imagen; `items` contiene resultados serializables y `visuals` PIL.

    Un fallo de un modelo auxiliar solo invalida ese módulo de ese fruto.
    """
    if not (0.05 <= confidence <= 0.95):
        raise ValueError("confidence debe estar entre 0.05 y 0.95")
    if image_size not in (320, 640, 960, 1280):
        raise ValueError("Resolución YOLO no válida. Use 320, 640, 960 o 1280.")
    detections = detect_fruits(image, yolo, conf=confidence, imgsz=image_size)
    if len(detections) > MAX_FRUITS_PER_IMAGE:
        raise ValueError(f"Se detectaron más de {MAX_FRUITS_PER_IMAGE} frutos. Divida la imagen.")
    rows, visuals = [], []
    for idx, det in enumerate(detections, 1):
        stage = det["stage"]
        row = {
            "archivo": safe_name(filename), "fruto": idx, "madurez": stage,
            "confianza_yolo": round(float(det["confidence"]), 5),
            "bbox_xyxy": list(map(int, det["bbox"])),
            "estado_anomalia": "no_evaluado", "error_cvae": None,
            "umbral_cvae": None, "requiere_revision": None,
            "dias_hasta_cosecha": None, "observaciones": [],
            "estado_flow": "no_evaluado", "nll_flow": None, "umbral_flow": None,
            "revisar_flow": None,
        }
        visual = {"crop": det["crop"], "reconstruction": None, "heatmap": None}
        if cvae_bundle is not None:
            try:
                model, checkpoint, device = cvae_bundle
                r = inspect_crop(det["crop"], stage, model, checkpoint, device)
                row.update({
                    "estado_anomalia": "revisar" if r["review"] else "sin_alerta",
                    "error_cvae": round(float(r["score"]), 8),
                    "umbral_cvae": round(float(r["threshold"]), 8),
                    "requiere_revision": bool(r["review"]),
                })
                visual["reconstruction"], visual["heatmap"] = r["reconstruction"], r["heatmap"]
            except Exception as exc:
                row["estado_anomalia"] = "error"
                row["observaciones"].append(f"Error CVAE: {type(exc).__name__}")
        if flow_bundle is not None:
            if cvae_bundle is None:
                row["observaciones"].append("Normalizing Flow requiere CVAE.")
            else:
                try:
                    result_flow = inspect_flow_crop(det["crop"], stage, flow_bundle, cvae_bundle)
                    row.update({"estado_flow": "revisar" if result_flow["review"] else "sin_alerta",
                                "nll_flow": round(float(result_flow["score"]), 6),
                                "umbral_flow": round(float(result_flow["threshold"]), 6),
                                "revisar_flow": bool(result_flow["review"])})
                except Exception as exc:
                    row["estado_flow"] = "error"
                    row["observaciones"].append(f"Error Flow: {type(exc).__name__}")
        if temporal_bundle is not None:
            try:
                row["dias_hasta_cosecha"] = round(float(predict_temporal(det["crop"], stage, temporal_bundle)), 2)
            except Exception as exc:
                row["observaciones"].append(f"Regresión no disponible: {type(exc).__name__}")
        rows.append(row)
        visuals.append(visual)
    return {"filename": safe_name(filename), "items": rows,
            "annotated": _overlay(image, detections), "visuals": visuals,
            "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
            "detection_settings": {"confidence": confidence, "image_size": image_size}}


def summarize(analyses: list[dict]) -> dict:
    rows = [row for analysis in analyses for row in analysis["items"]]
    stages = Counter(r["madurez"] for r in rows)
    return {"imagenes": len(analyses), "frutos": len(rows),
            "distribucion": {stage: stages.get(stage, 0) for stage in STAGES},
            "alertas": sum(r["requiere_revision"] is True for r in rows),
            "evaluados_cvae": sum(r["requiere_revision"] is not None for r in rows),
            "estimaciones_temporales": sum(r["dias_hasta_cosecha"] is not None for r in rows),
            "alertas_flow": sum(r.get("revisar_flow") is True for r in rows),
            "evaluados_flow": sum(r.get("revisar_flow") is not None for r in rows)}


def public_analysis(analysis: dict) -> dict:
    """Separa información JSON de objetos PIL internos para API y auditoría."""
    return {"archivo": analysis["filename"], "fecha_analisis_utc": analysis["analyzed_at_utc"],
            "cantidad_frutos": len(analysis["items"]), "frutos": analysis["items"]}


def to_csv_bytes(analyses: list[dict]) -> bytes:
    fields = ["archivo", "fruto", "madurez", "confianza_yolo", "bbox_xyxy",
              "estado_anomalia", "error_cvae", "umbral_cvae", "requiere_revision",
              "dias_hasta_cosecha", "observaciones", "estado_flow", "nll_flow",
              "umbral_flow", "revisar_flow"]
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for item in analyses:
        for row in item["items"]:
            entry = dict(row)
            entry["bbox_xyxy"] = json.dumps(row["bbox_xyxy"])
            entry["observaciones"] = "; ".join(row["observaciones"])
            writer.writerow(entry)
    return stream.getvalue().encode("utf-8-sig")


def to_json_bytes(analyses: list[dict]) -> bytes:
    payload = {"advertencia": "Evaluación visual automatizada; no es diagnóstico agronómico.",
               "resumen": summarize(analyses), "resultados": [public_analysis(a) for a in analyses]}
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def _image_bytes(img: Image.Image) -> bytes:
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def build_report_zip(analyses: list[dict]) -> bytes:
    """ZIP autocontenido: CSV, JSON, anotaciones y reconstrucciones disponibles."""
    buffer = BytesIO()
    with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        archive.writestr("resultados.csv", to_csv_bytes(analyses))
        archive.writestr("resultados.json", to_json_bytes(analyses))
        for index, item in enumerate(analyses, 1):
            stem = f"{index:02d}_{safe_name(Path(item['filename']).stem, 38)}"
            archive.writestr(f"imagenes/{stem}_anotada.png", _image_bytes(item["annotated"]))
            for idx, visual in enumerate(item["visuals"], 1):
                folder = f"frutos/{stem}/fruto_{idx:03d}"
                for key, suffix in (("crop", "original"), ("reconstruction", "reconstruccion"),
                                    ("heatmap", "mapa_diferencias")):
                    if visual[key] is not None:
                        archive.writestr(f"{folder}_{suffix}.png", _image_bytes(visual[key]))
        archive.writestr("LEEME.txt", "Los mapas de diferencia muestran error de reconstrucción visual, no un diagnóstico fitopatológico. Las estimaciones temporales solo proceden de modelos entrenados con fechas reales.\n")
    return buffer.getvalue()


def generate_conditioned_samples(cvae_bundle, seed: int = 42, samples_per_stage: int = 3) -> dict[str, list[Image.Image]]:
    """Muestras de la distribución latente condicionadas por madurez.

    Son imágenes sintetizadas para estudiar el modelo, NO pronósticos biológicos.
    Para la ablación sin condición se rechaza presentar diferencias por etapa.
    """
    import torch
    from nucleo.blueberry_core import STAGES
    model, checkpoint, device = cvae_bundle
    if checkpoint.get("model_type") == "unconditional_baseline":
        raise ValueError("Se requieren pesos del CVAE condicional, no de la ablación incondicional.")
    if not (1 <= samples_per_stage <= 8):
        raise ValueError("samples_per_stage debe estar entre 1 y 8")
    random_generator = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn(samples_per_stage, model.latent_dim, generator=random_generator).to(device)
    gallery = {}
    model.eval()
    with torch.no_grad():
        for stage_idx, stage in enumerate(STAGES):
            labels = torch.full((samples_per_stage,), stage_idx, device=device, dtype=torch.long)
            outputs = model.decode(z, labels).permute(0, 2, 3, 1).cpu().numpy()
            gallery[stage] = [Image.fromarray(np.uint8(np.clip(frame * 255, 0, 255))) for frame in outputs]
    return gallery
