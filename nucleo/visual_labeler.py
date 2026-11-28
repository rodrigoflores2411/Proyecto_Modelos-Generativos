"""Revisión humana de recortes en manifest.csv, sin inferir etiquetas.

El plan de muestreo es exploratorio y estratificado por split/etapa.
Los cambios se escriben de manera atómica sobre la versión más reciente del CSV.
"""
from __future__ import annotations

import csv
import io
import json
import os
import random
import shutil
import tempfile
from datetime import datetime
from html import escape
from pathlib import Path

from PIL import Image, ImageOps

SPLITS = ("train", "val", "test")
STAGES = ("inmaduro", "semimaduro", "maduro", "sobremaduro")
DEFAULT_QUOTAS = {"train": 40, "val": 20, "test": 20}  # por etapa
KEY_FIELDS = ("split", "image_path")


def read_table(manifest: Path):
    manifest = Path(manifest)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    missing = {"image_path", "split", "stage", "normal"} - set(fields)
    if missing:
        raise ValueError(f"Faltan columnas en el manifiesto: {sorted(missing)}")
    for row in rows:
        if (row.get("normal") or "").strip() not in ("", "0", "1"):
            raise ValueError(f"Etiqueta de normalidad no válida: {row.get('normal')!r}")
    return fields, rows


def row_key(row):
    return (str(row["split"]).strip(), str(row["image_path"]).strip())


def sample_plan(rows, quotas=None, seed=42):
    """Selecciona hasta N por clase y partición; intenta diversificar imágenes de origen."""
    quotas = dict(DEFAULT_QUOTAS if quotas is None else quotas)
    if any(v < 0 for v in quotas.values()):
        raise ValueError("Las cuotas no pueden ser negativas")
    rng = random.Random(seed)
    chosen = []
    seen_keys = set()
    for split in SPLITS:
        for stage in STAGES:
            candidates = [r for r in rows if r.get("split") == split and r.get("stage") == stage]
            rng.shuffle(candidates)
            # Evitar duplicar el mismo recorte aunque existieran filas repetidas.
            unique = []
            for r in candidates:
                key = row_key(r)
                if key not in seen_keys:
                    unique.append(r)
            diverse, repeated, seen_sources = [], [], set()
            for r in unique:
                source = r.get("source_image", "") or r.get("image_path", "")
                if source not in seen_sources:
                    diverse.append(r)
                    seen_sources.add(source)
                else:
                    repeated.append(r)
            for row in (diverse + repeated)[:quotas.get(split, 0)]:
                key = row_key(row)
                if key not in seen_keys:
                    chosen.append({"split": key[0], "image_path": key[1], "stage": stage})
                    seen_keys.add(key)
    return chosen


def load_or_create_plan(manifest, quotas=None, seed=42, plan_path=None):
    manifest = Path(manifest)
    plan_path = Path(plan_path) if plan_path is not None else manifest.parent / "plan_revision_visual.json"
    _, rows = read_table(manifest)
    if plan_path.exists():
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
        plan = payload["items"]
    else:
        plan = sample_plan(rows, quotas, seed)
        payload = {"version": 1, "seed": seed, "quotas_por_etapa": quotas or DEFAULT_QUOTAS,
                   "items": plan}
        plan_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    current = {row_key(r) for r in rows}
    missing = [p for p in plan if row_key(p) not in current]
    if missing:
        raise ValueError(f"El plan tiene {len(missing)} recortes que ya no están en manifest.csv. "
                         "¿Se regeneró el manifiesto? Revise los archivos antes de continuar.")
    return plan, plan_path


def safe_image_path(manifest: Path, relative: str):
    root = Path(manifest).parent.resolve()
    if not relative:
        raise ValueError("Ruta de recorte vacía")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("La ruta del recorte apunta fuera de data/crops")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def save_label(manifest: Path, key: tuple[str, str], label: str, *, expected: str | None = None):
    """Guarda solo una etiqueta; no sobrescribe otras ediciones recientes.

    expected, si se suministra, implementa control de conflicto optimista.
    """
    if label not in ("", "0", "1"):
        raise ValueError("normal debe ser '', '0' o '1'")
    manifest = Path(manifest)
    fields, rows = read_table(manifest)
    matches = [i for i, row in enumerate(rows) if row_key(row) == key]
    if len(matches) != 1:
        raise ValueError(f"Se esperó una fila única para {key}; encontradas: {len(matches)}")
    idx = matches[0]
    old = (rows[idx].get("normal") or "").strip()
    if expected is not None and old != expected:
        raise RuntimeError("El registro cambió en el CSV desde que se mostró. Recargue la revisión.")
    if old == label:
        return False
    backup = manifest.with_name("manifest_antes_etiquetado.csv")
    if not backup.exists():
        shutil.copy2(manifest, backup)
    rows[idx]["normal"] = label
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", suffix=".csv",
                                         prefix=".manifest_tmp_", dir=manifest.parent,
                                         delete=False) as temp:
            temp_name = temp.name
            writer = csv.DictWriter(temp, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, manifest)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)
    return True


def counts_by_split_stage(rows):
    out = {}
    for split in SPLITS:
        for stage in STAGES:
            subset = [r for r in rows if r.get("split") == split and r.get("stage") == stage]
            out[(split, stage)] = {label: sum((r.get("normal") or "").strip() == label for r in subset)
                                   for label in ("0", "1", "")}
    return out


def _image_bytes(path, *, max_size=(380, 310)):
    with Image.open(path) as original:
        im = ImageOps.exif_transpose(original).convert("RGB")
        im.thumbnail(max_size)
        bio = io.BytesIO()
        im.save(bio, format="PNG")
        return bio.getvalue()


def launch_visual_labeler(manifest, *, quotas=None, seed=42):
    """Muestra interfaz ipywidgets en Jupyter. Cada clic escribe en manifest.csv."""
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError as exc:
        raise RuntimeError("Instala ipywidgets en este kernel: %pip install ipywidgets") from exc

    manifest = Path(manifest).resolve()
    _, initial_rows = read_table(manifest)
    if not initial_rows:
        raise ValueError("Manifest sin filas")
    plan, plan_path = load_or_create_plan(manifest, quotas, seed)
    current = {row_key(r): r for r in initial_rows}
    selected_split = widgets.Dropdown(options=[("Todas", "all"), ("Train", "train"),
                                               ("Val", "val"), ("Test", "test")], value="train", description="Partición:")
    selected_stage = widgets.Dropdown(options=[("Todas", "all")] + [(s, s) for s in STAGES],
                                      value="all", description="Madurez:")
    only_pending = widgets.Checkbox(value=True, description="Solo pendientes")
    show_source = widgets.Checkbox(value=False, description="Ver foto original")
    progress = widgets.HTML()
    details = widgets.HTML()
    crop_image = widgets.Image(format="png", width=280, height=280)
    source_image = widgets.Image(format="png", width=350, height=280)
    source_image.layout.display = "none"
    normal_btn = widgets.Button(description="Normal (1)", button_style="success", icon="check")
    anomaly_btn = widgets.Button(description="Anómalo (0)", button_style="warning", icon="exclamation-triangle")
    skip_btn = widgets.Button(description="Omitir", icon="forward")
    prev_btn = widgets.Button(description="Anterior", icon="arrow-left")
    next_btn = widgets.Button(description="Siguiente", icon="arrow-right")
    refresh_btn = widgets.Button(description="Recargar CSV", icon="refresh")
    feedback = widgets.HTML(value="")
    selected_index = [0]
    last_key = [None]
    last_label = [None]
    current_list = [[]]

    def filtered_items():
        result = []
        for entry in plan:
            key = row_key(entry)
            row = current.get(key)
            if row is None:
                continue
            if selected_split.value != "all" and row["split"] != selected_split.value:
                continue
            if selected_stage.value != "all" and row["stage"] != selected_stage.value:
                continue
            if only_pending.value and (row.get("normal") or "").strip() != "":
                continue
            result.append(key)
        return result

    def render(*args):
        visible = filtered_items()
        current_list[0] = visible
        total_plan = len(plan)
        done_plan = sum((current.get(row_key(p), {}).get("normal") or "").strip() in ("0", "1") for p in plan)
        normal_count = sum((r.get("normal") or "").strip() == "1" for r in current.values())
        anomaly_count = sum((r.get("normal") or "").strip() == "0" for r in current.values())
        progress.value = (f"<b>Muestra:</b> {done_plan}/{total_plan} revisados | "
                          f"<b>Manifest completo:</b> {normal_count} normales, {anomaly_count} anómalos. "
                          f"<small>Plan: {escape(str(plan_path.name))}</small>")
        if not visible:
            selected_index[0] = 0
            last_key[0] = None
            last_label[0] = None
            details.value = "<b>Sin registros con estos filtros.</b> Desactiva «Solo pendientes» para ver los revisados."
            crop_image.value = b""
            source_image.value = b""
            return
        selected_index[0] %= len(visible)
        key = visible[selected_index[0]]
        row = current[key]
        label = (row.get("normal") or "").strip()
        last_key[0], last_label[0] = key, label
        details.value = (f"<b>{selected_index[0]+1}/{len(visible)}</b> — "
                         f"<b>{escape(row['split'])}</b> / {escape(row['stage'])} | "
                         f"Etiqueta: <b>{escape(label) if label else 'sin revisar'}</b>"
                         f"<br><small>{escape(row['image_path'])}</small>")
        try:
            crop_image.value = _image_bytes(safe_image_path(manifest, row["image_path"]))
        except Exception as exc:
            crop_image.value = b""
            feedback.value = f"<span style='color:#b91c1c'>Error al abrir imagen: {escape(str(exc))}</span>"
        source_image.layout.display = "" if show_source.value else "none"
        if show_source.value:
            try:
                src = Path(row.get("source_image") or "")
                source_image.value = _image_bytes(src) if src.is_file() else b""
            except Exception:
                source_image.value = b""
        else:
            source_image.value = b""

    def move(delta):
        if current_list[0]:
            selected_index[0] = (selected_index[0] + delta) % len(current_list[0])
        feedback.value = ""
        render()

    def set_label(value):
        key, expected = last_key[0], last_label[0]
        if key is None:
            return
        try:
            save_label(manifest, key, value, expected=expected)
            current[key]["normal"] = value
            feedback.value = f"<span style='color:#16803c'>Guardado: {escape(key[1])} → normal={value}</span>"
            # Si "solo pendientes" está activo, la fila desaparece automáticamente.
            if only_pending.value:
                selected_index[0] = min(selected_index[0], max(len(filtered_items())-1, 0))
            else:
                selected_index[0] = min(selected_index[0] + 1, max(len(current_list[0])-1, 0))
            render()
        except Exception as exc:
            feedback.value = f"<span style='color:#b91c1c'>No se guardó: {escape(str(exc))}</span>"

    def reload_file(*args):
        try:
            _, rows = read_table(manifest)
            current.clear()
            current.update({row_key(r): r for r in rows})
            feedback.value = "CSV recargado desde disco."
            render()
        except Exception as exc:
            feedback.value = f"Error al recargar: {escape(str(exc))}"

    def filter_changed(change):
        if change.get("name") == "value":
            selected_index[0] = 0
            feedback.value = ""
            render()

    for w in (selected_split, selected_stage, only_pending, show_source):
        w.observe(filter_changed, names="value")
    normal_btn.on_click(lambda b: set_label("1"))
    anomaly_btn.on_click(lambda b: set_label("0"))
    skip_btn.on_click(lambda b: move(1))
    prev_btn.on_click(lambda b: move(-1))
    next_btn.on_click(lambda b: move(1))
    refresh_btn.on_click(reload_file)
    render()
    display(widgets.VBox([
        widgets.HTML("<h3>Revisión visual de arándanos</h3>"
                     "<small>No asignes diagnósticos; marca solo apariencia visual normal/anómala. "
                     "Las etiquetas se guardan tras cada clic, sin requerir ejecutar otra celda.</small>"),
        widgets.HBox([selected_split, selected_stage]),
        widgets.HBox([only_pending, show_source]),
        progress, details,
        widgets.HBox([crop_image, source_image]),
        widgets.HBox([normal_btn, anomaly_btn, skip_btn]),
        widgets.HBox([prev_btn, next_btn, refresh_btn]),
        feedback,
    ]))
    return {"manifest": manifest, "plan": plan_path, "num_muestra": len(plan)}
