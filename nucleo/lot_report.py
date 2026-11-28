"""Reporte agronómico por lote a partir de las fotografías analizadas.

Para cada fotografía y para el lote completo informa: cuántos arándanos se
detectaron, cuántos hay en cada etapa, cuál es la etapa MÁS AVANZADA presente y
una recomendación orientativa de cosecha (general, selectiva o esperar).

La recomendación es un conjunto de REGLAS transparentes sobre los conteos de
YOLO; no es un modelo aprendido ni sustituye al agrónomo. Los umbrales por
defecto son parámetros operativos de ejemplo que la empresa debe ajustar: el
arándano madura de forma escalonada y normalmente se cosecha en varias pasadas.
El color no acredita por sí solo dulzor (°Brix), firmeza ni aptitud comercial.
"""
from __future__ import annotations

import base64
import csv
import html
from dataclasses import dataclass, asdict
from datetime import datetime
from io import BytesIO, StringIO

from nucleo.blueberry_core import STAGES

STAGE_TITLES = {"inmaduro": "Inmaduro", "semimaduro": "Semimaduro", "maduro": "Maduro", "sobremaduro": "Sobremaduro"}
DECISIONS = {
    "cosecha_general": ("Sí", "Cosecha general recomendable"),
    "cosecha_prioritaria": ("Sí, con prioridad", "Cosecha prioritaria con selección de sobremaduros"),
    "cosecha_selectiva": ("Parcial", "Cosecha selectiva: solo los frutos maduros"),
    "esperar": ("No", "Aún no cosechar"),
    "sin_datos": ("Sin datos suficientes", "Muestra insuficiente para recomendar"),
}


@dataclass(frozen=True)
class HarvestRules:
    """Umbrales configurables (porcentaje de frutos detectados)."""
    general_pct: float = 80.0      # maduros + sobremaduros >= este % -> cosecha general
    selectiva_pct: float = 30.0    # maduros + sobremaduros >= este % -> cosecha selectiva
    sobremaduro_pct: float = 10.0  # sobremaduros >= este % -> prioridad (la fruta se está pasando)
    min_frutos: int = 20           # mínimo de frutos detectados para emitir recomendación de lote
    min_frutos_foto: int = 5       # mínimo por fotografía
    confianza_baja: float = 0.50   # detecciones por debajo se cuentan como de baja confianza

    def validate(self):
        if not (0 < self.selectiva_pct < self.general_pct <= 100):
            raise ValueError("Se requiere 0 < selectiva_pct < general_pct <= 100")
        if not (0 < self.sobremaduro_pct <= 100) or self.min_frutos < 1 or self.min_frutos_foto < 1:
            raise ValueError("Umbrales de sobremaduro o mínimos de frutos inválidos")
        return self


def _summarize_items(items: list[dict], rules: HarvestRules, minimum: int) -> dict:
    total = len(items)
    counts = {stage: sum(1 for r in items if r["madurez"] == stage) for stage in STAGES}
    pct = {stage: (100.0 * counts[stage] / total if total else 0.0) for stage in STAGES}
    present = [stage for stage in STAGES if counts[stage]]
    most_advanced = present[-1] if present else None       # STAGES está ordenado de menor a mayor madurez
    dominant = max(present, key=lambda s: counts[s]) if present else None
    ready = pct["maduro"] + pct["sobremaduro"]
    low_conf = sum(1 for r in items if float(r.get("confianza_yolo", 1.0)) < rules.confianza_baja)
    alerts = sum(1 for r in items if r.get("requiere_revision") is True or r.get("revisar_flow") is True)

    if total < minimum:
        key = "sin_datos"
        reason = (f"Se detectaron {total} frutos y la regla exige al menos {minimum}. "
                  "Tome más fotografías o acérquese a los racimos.")
        action = "Repetir la toma con más fotografías representativas del lote."
    elif pct["sobremaduro"] >= rules.sobremaduro_pct:
        key = "cosecha_prioritaria"
        reason = (f"El {pct['sobremaduro']:.0f}% de los frutos detectados se ve sobremaduro "
                  f"(umbral {rules.sobremaduro_pct:.0f}%): la fruta se está pasando.")
        action = ("Cosechar cuanto antes los frutos maduros y separar los sobremaduros para evaluación de calidad; "
                  "no descartarlos automáticamente.")
    elif ready >= rules.general_pct:
        key = "cosecha_general"
        reason = (f"El {ready:.0f}% de los frutos detectados está en madurez de color "
                  f"(umbral {rules.general_pct:.0f}%).")
        action = "Programar una pasada general, confirmando antes firmeza y °Brix en una muestra física."
    elif ready >= rules.selectiva_pct:
        key = "cosecha_selectiva"
        reason = (f"El {ready:.0f}% de los frutos detectados está maduro y el {100 - ready:.0f}% todavía no "
                  f"(umbrales {rules.selectiva_pct:.0f}–{rules.general_pct:.0f}%).")
        action = ("Cosechar solo los frutos azules completos y dejar el resto en planta; "
                  "reinspeccionar en 3–6 días (referencia bibliográfica para frutos azul-rosados).")
    else:
        key = "esperar"
        reason = (f"Solo el {ready:.0f}% de los frutos detectados está maduro "
                  f"(umbral mínimo {rules.selectiva_pct:.0f}%).")
        wait = ("10–26 días (referencia bibliográfica para frutos verdes)" if dominant == "inmaduro"
                else "3–6 días (referencia bibliográfica para frutos azul-rosados)")
        action = f"Mantener la fruta en planta y reinspeccionar en {wait}; el plazo real depende de variedad y clima."
    answer, title = DECISIONS[key]
    return {"frutos": total, "conteo": counts, "porcentaje": {k: round(v, 1) for k, v in pct.items()},
            "etapa_mas_avanzada": most_advanced, "etapa_dominante": dominant,
            "porcentaje_listo": round(ready, 1), "baja_confianza": low_conf, "alertas_visuales": alerts,
            "decision": key, "cosechar_todo": answer, "recomendacion": title, "motivo": reason, "accion": action}


def build_lot_report(analyses: list[dict], rules: HarvestRules | None = None, lote: str = "",
                     contexto: str = "en_planta") -> dict:
    """analyses: salida de analysis_service.analyze_image para cada fotografía."""
    rules = (rules or HarvestRules()).validate()
    photos = []
    for analysis in analyses:
        entry = _summarize_items(analysis["items"], rules, rules.min_frutos_foto)
        entry["archivo"] = analysis["filename"]
        photos.append(entry)
    all_items = [row for analysis in analyses for row in analysis["items"]]
    lot = _summarize_items(all_items, rules, rules.min_frutos)
    lot["fotografias"] = len(analyses)
    lot["fotografias_sin_frutos"] = sum(1 for p in photos if p["frutos"] == 0)
    decisions = {p["decision"] for p in photos if p["decision"] != "sin_datos"}
    lot["lote_heterogeneo"] = len(decisions) > 1
    if contexto == "cosechado":
        lot.update({"decision": "sin_datos", "cosechar_todo": "No aplica", "recomendacion": "Fruta ya cosechada",
                    "motivo": "Las reglas de cosecha describen fruta en planta.",
                    "accion": "Usar los conteos por etapa para clasificación poscosecha según el protocolo de calidad."})
    notes = [
        "Los conteos son frutos DETECTADOS por YOLO: frutos ocultos por hojas u otros frutos no se cuentan, "
        "y un mismo fruto puede aparecer en dos fotografías.",
        "La etapa es una clasificación visual de color; no mide °Brix, firmeza ni calibre.",
        "La recomendación aplica reglas con umbrales configurables; debe confirmarla un responsable agronómico "
        "con una muestra física antes de decidir la cosecha.",
    ]
    if lot["lote_heterogeneo"]:
        notes.append("Las fotografías dan recomendaciones distintas: el lote es heterogéneo y conviene decidir por sector.")
    if lot["frutos"] and lot["baja_confianza"] / lot["frutos"] > 0.3:
        notes.append("Más del 30% de las detecciones tiene baja confianza: repita las fotografías con mejor luz y enfoque.")
    return {"lote": lote.strip() or "Sin nombre", "generado": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "contexto": contexto, "reglas": asdict(rules), "resumen": lot, "fotografias": photos, "advertencias": notes}


def lot_report_csv(report: dict) -> bytes:
    stream = StringIO()
    fields = ["archivo", "frutos"] + list(STAGES) + ["etapa_mas_avanzada", "etapa_dominante", "porcentaje_listo",
                                                      "baja_confianza", "alertas_visuales", "cosechar_todo",
                                                      "recomendacion", "motivo"]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in report["fotografias"] + [dict(report["resumen"], archivo="TOTAL DEL LOTE")]:
        writer.writerow({"archivo": row["archivo"], "frutos": row["frutos"], **row["conteo"],
                         "etapa_mas_avanzada": row["etapa_mas_avanzada"] or "", "etapa_dominante": row["etapa_dominante"] or "",
                         "porcentaje_listo": row["porcentaje_listo"], "baja_confianza": row["baja_confianza"],
                         "alertas_visuales": row["alertas_visuales"], "cosechar_todo": row["cosechar_todo"],
                         "recomendacion": row["recomendacion"], "motivo": row["motivo"]})
    return stream.getvalue().encode("utf-8-sig")


def _jpeg_data_uri(image, max_width: int = 820) -> str:
    img = image.convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, round(img.height * max_width / img.width)))
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def lot_report_html(report: dict, analyses: list[dict] | None = None) -> bytes:
    """Informe autocontenido (imprimible a PDF desde el navegador)."""
    e = html.escape
    lot = report["resumen"]
    colors = {"cosecha_general": "#2e7d32", "cosecha_prioritaria": "#c62828", "cosecha_selectiva": "#ef6c00",
              "esperar": "#1565c0", "sin_datos": "#616161"}

    def stage_cells(row):
        return "".join(f"<td>{row['conteo'][s]} <small>({row['porcentaje'][s]:.0f}%)</small></td>" for s in STAGES)

    def title(stage):
        return STAGE_TITLES.get(stage, "—")

    rows = "".join(
        f"<tr><td>{e(p['archivo'])}</td><td>{p['frutos']}</td>{stage_cells(p)}<td>{title(p['etapa_mas_avanzada'])}</td>"
        f"<td style='color:{colors[p['decision']]};font-weight:600'>{e(p['recomendacion'])}</td></tr>"
        for p in report["fotografias"])
    photos = ""
    if analyses:
        for p, a in zip(report["fotografias"], analyses):
            photos += (f"<section class='foto'><h3>{e(p['archivo'])}</h3>"
                       f"<p><b>{p['frutos']}</b> frutos detectados · etapa más avanzada: <b>{title(p['etapa_mas_avanzada'])}</b> · "
                       f"etapa dominante: <b>{title(p['etapa_dominante'])}</b><br>"
                       f"<span style='color:{colors[p['decision']]}'><b>{e(p['recomendacion'])}.</b></span> {e(p['motivo'])}</p>"
                       f"<img src='{_jpeg_data_uri(a['annotated'])}' alt='Detecciones'></section>")
    rules = report["reglas"]
    doc = f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<title>Reporte agronómico — {e(report['lote'])}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;color:#1c2733;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.45}}
h1{{font-size:1.5rem;margin-bottom:0}} h2{{font-size:1.15rem;margin-top:1.6rem;border-bottom:1px solid #d5dbe3;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}} th,td{{border:1px solid #d5dbe3;padding:6px 8px;text-align:left}}
th{{background:#1d3557;color:#fff}} small{{color:#5f6b7a}}
.decision{{border-left:8px solid {colors[lot['decision']]};background:#f4f6f9;padding:12px 16px;margin:14px 0}}
.decision b.big{{font-size:1.25rem;color:{colors[lot['decision']]}}}
.kpi{{display:flex;gap:12px;flex-wrap:wrap}} .kpi div{{flex:1;min-width:130px;background:#f4f6f9;border-radius:8px;padding:10px 12px}}
.kpi b{{display:block;font-size:1.3rem}} img{{max-width:100%;border:1px solid #d5dbe3;border-radius:6px}}
.foto{{page-break-inside:avoid;margin-top:18px}} .nota{{font-size:.85rem;color:#5f6b7a}}
</style></head><body>
<h1>Reporte agronómico de lote — Blueberry Vision</h1>
<p class="nota">Lote: <b>{e(report['lote'])}</b> · Generado: {e(report['generado'])} · Contexto: {e(report['contexto'].replace('_', ' '))}</p>
<div class="decision"><span class="nota">¿Es recomendable cosechar todo el lote?</span><br>
<b class="big">{e(lot['cosechar_todo'])} — {e(lot['recomendacion'])}</b><br>{e(lot['motivo'])}<br><b>Acción sugerida:</b> {e(lot['accion'])}</div>
<div class="kpi"><div>Fotografías<b>{lot['fotografias']}</b></div><div>Arándanos detectados<b>{lot['frutos']}</b></div>
<div>Etapa más avanzada<b>{title(lot['etapa_mas_avanzada'])}</b></div><div>Etapa dominante<b>{title(lot['etapa_dominante'])}</b></div>
<div>Maduros + sobremaduros<b>{lot['porcentaje_listo']:.0f}%</b></div></div>
<h2>Conteo por fotografía</h2>
<table><tr><th>Fotografía</th><th>Arándanos</th>{''.join(f'<th>{STAGE_TITLES[s]}</th>' for s in STAGES)}<th>Etapa más avanzada</th><th>Recomendación</th></tr>
{rows}
<tr style="font-weight:700;background:#eef1f5"><td>Total del lote</td><td>{lot['frutos']}</td>{stage_cells(lot)}<td>{title(lot['etapa_mas_avanzada'])}</td><td>{e(lot['recomendacion'])}</td></tr></table>
<h2>Reglas aplicadas</h2>
<p class="nota">Cosecha general si maduros + sobremaduros ≥ {rules['general_pct']:.0f}%; cosecha selectiva si ≥ {rules['selectiva_pct']:.0f}%;
prioridad si sobremaduros ≥ {rules['sobremaduro_pct']:.0f}%; se exige un mínimo de {rules['min_frutos']} frutos detectados en el lote.
Detecciones de baja confianza: {lot['baja_confianza']} · Alertas visuales de los modelos generativos: {lot['alertas_visuales']}.</p>
<h2>Advertencias</h2><ul>{''.join(f'<li>{e(n)}</li>' for n in report['advertencias'])}</ul>
{'<h2>Detalle por fotografía</h2>' + photos if photos else ''}
</body></html>"""
    return doc.encode("utf-8")
