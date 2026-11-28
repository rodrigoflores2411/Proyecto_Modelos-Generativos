"""Auditoría determinista de calidad y particiones del manifiesto YOLO/CVAE.

No infiere anomalías ni inventa normalidad. Las etiquetas en blanco quedan sin revisar.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
import csv

from nucleo.blueberry_core import STAGES, normalize_stage, read_manifest

REQUIRED = {"image_path", "split", "stage", "normal"}
SPLITS = {"train", "val", "test"}


def audit_manifest_rows(rows: list[dict], columns: set[str] | None = None,
                        root: Path | None = None, check_files: bool = False) -> dict:
    columns = columns if columns is not None else set().union(*(r.keys() for r in rows)) if rows else set()
    missing = REQUIRED - columns
    issues = []
    if missing:
        issues.append({"nivel": "error", "tipo": "columnas", "detalle": f"Columnas obligatorias ausentes: {', '.join(sorted(missing))}"})
    distribution = Counter()
    normality = Counter()
    ids = defaultdict(set)
    source_splits = defaultdict(set)
    image_splits = defaultdict(set)
    image_counts = Counter()
    valid_history_fruits = set()
    test_labels = Counter()
    for idx, row in enumerate(rows, 2):
        split = str(row.get("split", "")).strip()
        if split not in SPLITS:
            issues.append({"nivel": "error", "tipo": "particion", "detalle": f"Fila {idx}: split inválido {split!r}"})
        stage = str(row.get("stage", "")).strip()
        try:
            normalized = normalize_stage(stage)
        except ValueError:
            issues.append({"nivel": "error", "tipo": "madurez", "detalle": f"Fila {idx}: etapa desconocida {stage!r}"})
            normalized = "no_valida"
        distribution[(split, normalized)] += 1
        normal = str(row.get("normal", "")).strip()
        normality[normal if normal in ("0", "1", "") else "invalido"] += 1
        if split == "test":
            test_labels[normal] += 1
        if normal not in ("0", "1", ""):
            issues.append({"nivel": "error", "tipo": "normalidad", "detalle": f"Fila {idx}: normal debe ser 0, 1 o vacío"})
        image_path = str(row.get("image_path", "")).strip()
        if not image_path:
            issues.append({"nivel": "error", "tipo": "ruta", "detalle": f"Fila {idx}: image_path vacío"})
        else:
            image_splits[image_path].add(split)
            image_counts[(split, image_path)] += 1
            if check_files and root is not None:
                resolved_root = Path(root).resolve()
                resolved_path = (resolved_root / image_path).resolve()
                if not resolved_path.is_relative_to(resolved_root):
                    issues.append({"nivel": "error", "tipo": "ruta", "detalle": f"Fila {idx}: ruta fuera del dataset: {image_path}"})
                elif not resolved_path.is_file():
                    issues.append({"nivel": "error", "tipo": "archivo", "detalle": f"Fila {idx}: archivo ausente: {image_path}"})
        fruit_id = str(row.get("fruit_id", "")).strip()
        if fruit_id:
            ids[fruit_id].add(split)
        source = str(row.get("source_image", "")).strip()
        if source:
            source_splits[source].add(split)
        cap, harvest = str(row.get("capture_date", "")).strip(), str(row.get("harvest_date", "")).strip()
        if cap or harvest:
            try:
                capture_date = date.fromisoformat(cap) if cap else None
                harvest_date = date.fromisoformat(harvest) if harvest else None
                if capture_date and harvest_date and harvest_date < capture_date:
                    issues.append({"nivel": "error", "tipo": "fechas", "detalle": f"Fila {idx}: cosecha anterior a captura"})
                elif fruit_id and capture_date and harvest_date:
                    valid_history_fruits.add(fruit_id)
            except ValueError:
                issues.append({"nivel": "error", "tipo": "fechas", "detalle": f"Fila {idx}: fecha no ISO YYYY-MM-DD"})
    duplicate_count = sum(n > 1 for n in image_counts.values())
    if duplicate_count:
        issues.append({"nivel": "advertencia", "tipo": "duplicados", "detalle": f"{duplicate_count} rutas repetidas dentro de su partición"})
    for name, groups in (("fruit_id", ids), ("source_image", source_splits), ("image_path", image_splits)):
        leaks = [(k, v) for k, v in groups.items() if len(v) > 1]
        for key, splits in leaks[:100]:
            issues.append({"nivel": "error", "tipo": "fuga_datos", "detalle": f"{name} {key!r} aparece en {', '.join(sorted(splits))}"})
        if len(leaks) > 100:
            issues.append({"nivel": "advertencia", "tipo": "fuga_datos", "detalle": f"{len(leaks)-100} fugas adicionales de {name} sin detallar"})
    count_by_split = Counter(str(r.get("split", "")).strip() for r in rows)
    normal_train = set()
    for row in rows:
        if str(row.get('split', '')).strip() == 'train' and str(row.get('normal', '')).strip() == '1':
            try:
                normal_train.add(normalize_stage(row.get('stage', '')))
            except ValueError:
                pass
    if count_by_split['test'] == 0:
        issues.append({"nivel": "advertencia", "tipo": "test", "detalle": "Sin conjunto test: no puede reportarse generalización independiente"})
    if len(normal_train) < 4:
        issues.append({"nivel": "advertencia", "tipo": "cvae", "detalle": "No hay frutos normales revisados de todas las etapas en train"})
    return {
        "filas": len(rows), "splits": {s: count_by_split[s] for s in ('train', 'val', 'test')},
        "normalidad": {"sin_revisar": normality[''], "normal": normality['1'],
                       "sospechoso": normality['0'], "invalido": normality['invalido']},
        "historial_fechado_frutos": len(valid_history_fruits),
        "distribucion": [{"split": split, "madurez": stage, "cantidad": distribution[(split,stage)]}
                         for split in ("train", "val", "test") for stage in STAGES],
        "incidencias": issues, "errores": sum(x['nivel'] == 'error' for x in issues),
        "advertencias": sum(x['nivel'] == 'advertencia' for x in issues),
        "evaluacion_cvae_apta": all(test_labels[v] > 0 for v in ('0', '1')),
    }


def audit_manifest(path: Path, check_files: bool = True) -> dict:
    path = Path(path)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = set(reader.fieldnames or [])
    return audit_manifest_rows(rows, columns=columns, root=path.parent, check_files=check_files)
