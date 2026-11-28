"""Panel de arándanos: inspección por lotes, auditoría, validación y reportes.

Iniciar: streamlit run app.py
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from io import StringIO
from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st
import torch

from nucleo.analysis_service import (MAX_BYTES, MAX_FILES, InvalidPhoto, analyze_image,
                              build_report_zip, generate_conditioned_samples,
                              open_photo, summarize, to_csv_bytes, to_json_bytes)
from nucleo.blueberry_core import (STAGES, evaluate_cvae_test, image_folder, load_cvae,
                             make_yolo_yaml, read_manifest)
from nucleo.dataset_audit import audit_manifest, audit_manifest_rows
from generativo.generative_extensions import (load_normalizing_flow, load_flow_matching,
    load_temporal_cvae, generate_flow_matching_samples, forecast_temporal_cvae,
    evaluate_flow_test, evaluate_temporal_cvae_test)
from nucleo.lot_report import HarvestRules, STAGE_TITLES, build_lot_report, lot_report_csv, lot_report_html

ROOT = Path(__file__).resolve().parent
YOLO_WEIGHTS = Path(os.environ.get("BLUEBERRY_YOLO_WEIGHTS", ROOT / "models/yolo_madurez.pt"))
CVAE_WEIGHTS = Path(os.environ.get("BLUEBERRY_CVAE_WEIGHTS", ROOT / "models/cvae_madurez.pt"))
TEMPORAL_MODEL = Path(os.environ.get("BLUEBERRY_TEMPORAL_MODEL", ROOT / "models/temporal_regressor.joblib"))
FLOW_WEIGHTS = Path(os.environ.get("BLUEBERRY_FLOW_WEIGHTS", ROOT / "models/normalizing_flow.pt"))
FM_WEIGHTS = Path(os.environ.get("BLUEBERRY_FM_WEIGHTS", ROOT / "models/flow_matching.pt"))
TCVAE_WEIGHTS = Path(os.environ.get("BLUEBERRY_TCVAE_WEIGHTS", ROOT / "models/temporal_cvae.pt"))
DEFAULT_MANIFEST = ROOT / "data/crops/manifest.csv"
# Modelos del estudio generativo (entrenados con todos los recortes). Si faltan, se usan los pilotos.
GEN_CVAE = ROOT / "models/cvae_generativo.pt"
GEN_FM = ROOT / "models/flow_matching_generativo.pt"
GEN_NVP = ROOT / "models/realnvp_generativo.pt"
GEN_RESULTS = ROOT / "resultados_generativos"
SHARP_AE = ROOT / "models/nitido_autoencoder.pt"
SHARP_FM = ROOT / "models/nitido_flow_matching.pt"

st.set_page_config(page_title="Blueberry Vision | Inspección", page_icon="🫐", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.7rem;max-width:1350px}
[data-testid='stMetric']{background:rgba(105,105,145,.08);border:1px solid rgba(105,105,145,.16);border-radius:12px;padding:14px}
h1,h2,h3{letter-spacing:-.02em}
</style>""", unsafe_allow_html=True)
st.title("🫐 Blueberry Vision")
st.caption("Modelos generativos condicionados por madurez (CVAE, Normalizing Flows, Flow Matching) y reporte agronómico de lotes de arándano")
st.info("**Alcance:** prototipo de apoyo. Las imágenes generadas son sintéticas, las alertas no identifican enfermedades y la recomendación de cosecha aplica reglas orientativas que debe confirmar un responsable agronómico.", icon="ℹ️")


@st.cache_resource(show_spinner=False)
def get_yolo(path: str, mtime: int):
    from ultralytics import YOLO
    return YOLO(path)


@st.cache_resource(show_spinner=False)
def get_cvae(path: str, mtime: int):
    return load_cvae(Path(path))


@st.cache_resource(show_spinner=False)
def get_temporal(path: str, mtime: int):
    import joblib
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def get_normalizing_flow(path: str, mtime: int, parent: str, parent_mtime: int):
    return load_normalizing_flow(Path(path), Path(parent))


@st.cache_resource(show_spinner=False)
def get_flow_matching(path: str, mtime: int, parent: str, parent_mtime: int):
    return load_flow_matching(Path(path), Path(parent))


@st.cache_resource(show_spinner=False)
def get_temporal_cvae(path: str, mtime: int, parent: str, parent_mtime: int):
    return load_temporal_cvae(Path(path), Path(parent))


@st.cache_resource(show_spinner="Cargando el generador nítido...")
def get_sharp(ae_path: str, fm_path: str, mtime: int):
    from generativo import generative_nitidez as gn
    return gn.load_ae(Path(ae_path))[0], gn.load_fm(Path(fm_path))


@st.cache_resource(show_spinner="Cargando los recortes reales para la explicación...")
def get_real_crops():
    from generativo import generative_nitidez as gn
    data = gn.load_data()
    gn.cached_features(data)
    return data


@st.cache_data(show_spinner="Auditando el manifiesto y la existencia de los recortes (solo la primera vez)...")
def cached_audit(path: str, mtime: int):
    # Verificar miles de archivos en cada recarga hacía que toda la aplicación tardara más de un minuto.
    return audit_manifest(Path(path), check_files=True)


def extension_loader(path: Path, method):
    if not CVAE_WEIGHTS.is_file():
        return None, "La extensión requiere pesos CVAE previos."
    return load_optional(path, lambda p, m: method(p, m, str(CVAE_WEIGHTS),
                          CVAE_WEIGHTS.stat().st_mtime_ns))


def load_optional(path: Path, loader):
    if not path.is_file():
        return None, None
    try:
        return loader(str(path), path.stat().st_mtime_ns), None
    except Exception as exc:
        return None, f"{path.name}: {type(exc).__name__}: {exc}"


with st.sidebar:
    st.header("Configuración")
    yolo_ready, cvae_ready, time_ready = (p.is_file() for p in (YOLO_WEIGHTS, CVAE_WEIGHTS, TEMPORAL_MODEL))
    st.write(f"{'✅' if yolo_ready else '❌'} YOLO de madurez")
    st.write(f"{'✅' if cvae_ready else '⚪'} CVAE de anomalías")
    st.write(f"{'✅' if time_ready else '⚪'} Regresión de días")
    st.write(f"{'✅' if FLOW_WEIGHTS.is_file() else '⚪'} Normalizing Flows (RealNVP)")
    st.write(f"{'✅' if FM_WEIGHTS.is_file() else '⚪'} Flow Matching")
    st.write(f"{'✅' if TCVAE_WEIGHTS.is_file() else '⚪'} Temporal CVAE")
    conf = st.slider("Confianza YOLO", min_value=0.1, max_value=0.9, value=0.30, step=0.05)
    detection_size = st.selectbox("Resolución de detección", [640, 960, 1280, 320],
                                format_func=lambda n: f"{n} píxeles")
    st.caption("Si faltan frutos pequeños, pruebe 960 píxeles y confianza 0.15–0.20. "
               "Una confianza menor admite más falsos positivos; más resolución consume más memoria y tiempo. "
               "Después de cambiar estos valores, pulse Analizar lote de nuevo.")
    st.caption("Ruta de pesos y modelos configurable mediante variables de entorno. La ausencia de un modelo se informa explícitamente.")
    st.divider()
    st.subheader("Reglas del reporte de lote")
    lot_name = st.text_input("Nombre del lote o sector", value="", placeholder="Ej.: Lote 7 - Sector B")
    lot_context = st.selectbox("Estado de la fruta", ["en_planta", "cosechado"],
                               format_func=lambda v: {"en_planta": "En planta", "cosechado": "Ya cosechada"}[v])
    rule_general = st.slider("Cosecha general si maduros ≥ (%)", 50, 100, 80, 5)
    rule_selective = st.slider("Cosecha selectiva si maduros ≥ (%)", 5, 45, 30, 5)
    rule_over = st.slider("Prioridad si sobremaduros ≥ (%)", 5, 50, 10, 5)
    rule_min = st.number_input("Mínimo de frutos detectados en el lote", min_value=1, max_value=500, value=20)
    st.caption("Umbrales operativos de ejemplo: ajústelos al criterio de su empresa. No provienen de un modelo entrenado.")
    st.divider()
    st.caption("Versión ampliada · análisis local: las fotos no se envían a servicios externos, no se guardan en disco y se les eliminan los metadatos (EXIF/GPS) al cargarlas")


tab_analyze, tab_gen, tab_data, tab_eval, tab_lab, tab_flow, tab_tcv, tab_help = st.tabs([
    "🔬 Inspección y reporte de lote", "🧬 Estudio generativo", "🗃️ Auditoría de datos", "📊 Evaluación",
    "🧪 Laboratorio CVAE (piloto)", "🌊 Flow Matching (piloto)", "⏳ Temporal CVAE", "📖 Uso y metodología"])

with tab_analyze:
    st.subheader("Analizar fotografías")
    files = st.file_uploader("Cargue una o varias fotografías (JPG, PNG o WEBP)",
                             type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                             key="batch_files", help=f"Hasta {MAX_FILES} archivos, {MAX_BYTES//1048576} MB cada uno")
    run = st.button("Analizar lote", type="primary", disabled=not bool(files))
    if run:
        if not yolo_ready:
            st.error("Faltan los pesos de YOLO. Coloque models/yolo_madurez.pt antes de ejecutar inferencia real.")
        elif len(files) > MAX_FILES:
            st.error(f"Seleccione como máximo {MAX_FILES} fotografías por lote.")
        elif sum(f.size for f in files) > 60 * 1048576:
            st.error("El tamaño combinado del lote supera 60 MB.")
        else:
            model, error = load_optional(YOLO_WEIGHTS, get_yolo)
            if error:
                st.error(error)
            else:
                cvae, error_cvae = load_optional(CVAE_WEIGHTS, get_cvae)
                temporal, error_time = load_optional(TEMPORAL_MODEL, get_temporal)
                nf, error_flow = extension_loader(FLOW_WEIGHTS, get_normalizing_flow) if FLOW_WEIGHTS.is_file() else (None, None)
                for warning in (error_cvae, error_time, error_flow):
                    if warning:
                        st.warning(warning)
                analyses, errors = [], []
                progress = st.progress(0, text="Analizando imágenes")
                for index, file in enumerate(files, 1):
                    try:
                        image = open_photo(file.getvalue())
                        analyses.append(analyze_image(image, file.name, model, cvae, temporal, conf, nf,
                                                      image_size=detection_size))
                    except (InvalidPhoto, ValueError, RuntimeError, OSError) as exc:
                        errors.append(f"{file.name}: {exc}")
                    progress.progress(index / len(files), text=f"Procesadas: {index}/{len(files)}")
                progress.empty()
                st.session_state["batch_results"] = analyses
                st.session_state["batch_errors"] = errors

    analyses = st.session_state.get("batch_results", [])
    if st.session_state.get("batch_errors"):
        with st.expander(f"Incidencias en {len(st.session_state['batch_errors'])} fotografía(s)", expanded=True):
            for warning in st.session_state["batch_errors"]:
                st.warning(warning)
    if analyses:
        summary = summarize(analyses)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fotografías", summary["imagenes"])
        c2.metric("Frutos detectados", summary["frutos"])
        c3.metric("Alertas visuales", summary["alertas"] if summary["evaluados_cvae"] else "No disponible")
        c4.metric("Estimaciones de días", summary["estimaciones_temporales"])
        st.caption(f"CVAE evaluó {summary['evaluados_cvae']} y Normalizing Flow {summary['evaluados_flow']} de {summary['frutos']} frutos. "
                   "Sus alertas se muestran por separado: ninguna diagnostica enfermedades.")
        # ---------------- Reporte agronómico del lote ----------------
        st.subheader("Reporte agronómico del lote")
        try:
            rules = HarvestRules(general_pct=float(rule_general), selectiva_pct=float(rule_selective),
                                 sobremaduro_pct=float(rule_over), min_frutos=int(rule_min))
            lot = build_lot_report(analyses, rules, lote=lot_name, contexto=lot_context)
        except ValueError as exc:
            lot = None
            st.error(f"Reglas inválidas: {exc}")
        if lot:
            res = lot["resumen"]
            banner = {"cosecha_general": st.success, "cosecha_prioritaria": st.error,
                      "cosecha_selectiva": st.warning, "esperar": st.info, "sin_datos": st.info}[res["decision"]]
            banner(f"**¿Cosechar todo el lote? {res['cosechar_todo']} — {res['recomendacion']}.**  \n"
                   f"{res['motivo']}  \n**Acción sugerida:** {res['accion']}")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Arándanos detectados", res["frutos"])
            r2.metric("Etapa más avanzada", STAGE_TITLES.get(res["etapa_mas_avanzada"], "—"))
            r3.metric("Etapa dominante", STAGE_TITLES.get(res["etapa_dominante"], "—"))
            r4.metric("Maduros + sobremaduros", f"{res['porcentaje_listo']:.0f}%")
            per_photo = pd.DataFrame([{
                "Fotografía": p["archivo"], "Arándanos": p["frutos"],
                **{STAGE_TITLES[s]: p["conteo"][s] for s in STAGES},
                "Etapa más avanzada": STAGE_TITLES.get(p["etapa_mas_avanzada"], "—"),
                "¿Cosechar todo?": p["cosechar_todo"], "Recomendación": p["recomendacion"]}
                for p in lot["fotografias"]])
            st.dataframe(per_photo, hide_index=True, use_container_width=True)
            with st.expander("Advertencias y límites del reporte", expanded=False):
                for note in lot["advertencias"]:
                    st.write("• " + note)
            d1, d2 = st.columns(2)
            d1.download_button("Descargar reporte agronómico (HTML, imprimible a PDF)",
                               data=lot_report_html(lot, analyses), file_name="reporte_agronomico_lote.html",
                               mime="text/html", use_container_width=True, type="primary")
            d2.download_button("Descargar resumen por fotografía (CSV)", data=lot_report_csv(lot),
                               file_name="reporte_agronomico_lote.csv", mime="text/csv", use_container_width=True)
        st.subheader("Distribución de madurez")
        distribution = pd.DataFrame({"Estado": [x.title() for x in STAGES],
                                     "Frutos": [summary["distribucion"][s] for s in STAGES]})
        st.bar_chart(distribution.set_index("Estado"))

        rows = [r for a in analyses for r in a["items"]]
        if rows:
            stage_filter = st.multiselect("Filtrar por madurez", STAGES, default=list(STAGES))
            only_alerts = st.checkbox("Mostrar únicamente alertas CVAE")
            filtered = [r for r in rows if r["madurez"] in stage_filter and
                        (not only_alerts or r["requiere_revision"] is True)]
            df = pd.DataFrame(filtered)
            keep = ["archivo", "fruto", "madurez", "confianza_yolo", "estado_anomalia",
                    "error_cvae", "umbral_cvae", "estado_flow", "nll_flow", "umbral_flow", "dias_hasta_cosecha"]
            st.dataframe(df[keep] if not df.empty else pd.DataFrame(columns=keep),
                         hide_index=True, use_container_width=True)
            st.caption("El umbral CVAE se calibra con recortes normales de validación, no con los casos analizados.")
        else:
            st.warning("Ninguna fotografía presentó detecciones que superaran la confianza configurada.")
        st.subheader("Detalle visual por fotografía y fruto")
        img_idx = st.selectbox("Fotografía", range(len(analyses)),
                               format_func=lambda n: f"{n+1}. {analyses[n]['filename']} ({len(analyses[n]['items'])} frutos)")
        current = analyses[img_idx]
        settings = current.get("detection_settings")
        if settings:
            st.caption(f"Este análisis usó confianza {settings['confidence']:.0%} y "
                       f"resolución {settings['image_size']} píxeles.")
        if not current["items"]:
            st.warning("No se detectaron frutos en esta fotografía. Pruebe más resolución o menor confianza "
                       "y vuelva a analizar. Si persiste, la imagen puede diferir de los datos del detector.")
        left, right = st.columns([1.15, 1])
        with left:
            st.image(current["annotated"], caption="Detecciones YOLO y clasificación de madurez", use_container_width=True)
        with right:
            if current["items"]:
                fruit_idx = st.selectbox("Fruto detectado", range(len(current["items"])),
                                         format_func=lambda n: f"#{n+1} — {current['items'][n]['madurez'].title()}")
                record = current["items"][fruit_idx]
                visual = current["visuals"][fruit_idx]
                st.write(f"**Madurez:** {record['madurez'].title()} · confianza YOLO: {record['confianza_yolo']:.1%}")
                st.write(f"**Inspección de anomalías:** {record['estado_anomalia'].replace('_',' ')}")
                if record.get("revisar_flow") is not None:
                    st.write(f"**Normalizing Flow:** {record['estado_flow']} · NLL {record['nll_flow']:.3f} · umbral {record['umbral_flow']:.3f}")
                if record["dias_hasta_cosecha"] is not None:
                    st.write(f"**Estimación aproximada:** {record['dias_hasta_cosecha']} días hasta cosecha")
                if visual["heatmap"] is not None:
                    st.write(f"**Error de reconstrucción:** {record['error_cvae']:.6f} · **umbral:** {record['umbral_cvae']:.6f}")
                    alpha = st.slider("Opacidad del mapa de diferencias", 0.0, 1.0, 0.48, 0.05)
                    overlay = Image.blend(visual["crop"].convert("RGB"), visual["heatmap"].convert("RGB"), alpha)
                    mini1, mini2 = st.columns(2)
                    mini1.image(visual["crop"], caption="Recorte original", use_container_width=True)
                    mini2.image(overlay, caption="Superposición del error", use_container_width=True)
                    mini3, mini4 = st.columns(2)
                    mini3.image(visual["reconstruction"], caption="Reconstrucción CVAE", use_container_width=True)
                    mini4.image(visual["heatmap"], caption="Mapa de diferencias", use_container_width=True)
                else:
                    st.image(visual["crop"], caption="Recorte original", width=180)
                    st.caption("Mapa CVAE no disponible: instale y calibre los pesos del modelo generativo.")
                if record["observaciones"]:
                    st.warning("; ".join(record["observaciones"]))
            else:
                st.info("Sin frutos detectados. Ajuste la iluminación o el umbral y vuelva a analizar.")

        st.subheader("Exportar resultados del lote")
        b1, b2, b3 = st.columns(3)
        b1.download_button("Descargar CSV", data=to_csv_bytes(analyses), file_name="arandanos_resultados.csv", mime="text/csv", use_container_width=True)
        b2.download_button("Descargar JSON", data=to_json_bytes(analyses), file_name="arandanos_resultados.json", mime="application/json", use_container_width=True)
        b3.download_button("Informe completo (ZIP)", data=build_report_zip(analyses), file_name="arandanos_informe_visual.zip", mime="application/zip", use_container_width=True)

with tab_gen:
    st.subheader("Generación de arándanos sintéticos condicionada por madurez")
    st.write("El CVAE aprende la apariencia de cada etapa con **todos** los recortes de entrenamiento. "
             "Para generar una imagen nueva se muestrea un código latente —desde el prior N(0,I), desde un "
             "**RealNVP** invertido o integrando un **Flow Matching**— y el decodificador lo convierte en imagen.")
    gen_cvae = GEN_CVAE if GEN_CVAE.is_file() else CVAE_WEIGHTS
    gen_fm = GEN_FM if GEN_CVAE.is_file() and GEN_FM.is_file() else FM_WEIGHTS
    gen_nvp = GEN_NVP if GEN_CVAE.is_file() and GEN_NVP.is_file() else FLOW_WEIGHTS
    if not GEN_CVAE.is_file():
        st.warning("No se encontró models/cvae_generativo.pt: se usan los pesos piloto. Ejecute `python -m generativo.generative_lab`.")
    g1, g2, g3, g4 = st.columns(4)
    gen_stage = g1.selectbox("Etapa de madurez", STAGES, index=3, format_func=lambda s: STAGE_TITLES[s], key="gen_stage")
    sharp_ready = SHARP_AE.is_file() and SHARP_FM.is_file()
    gen_kinds = (["nitido"] if sharp_ready else []) + ["fm", "realnvp", "prior"]
    gen_kind = g2.selectbox("Generador", gen_kinds, key="gen_kind",
                            format_func=lambda k: {"nitido": "Nítido: CVAE espacial + Flow Matching",
                                                   "fm": "Anterior: CVAE + Flow Matching", "realnvp": "Anterior: CVAE + RealNVP",
                                                   "prior": "Anterior: CVAE + prior N(0,I)"}[k])
    gen_count = g3.slider("Cantidad", 4, 24, 12, 4, key="gen_count")
    gen_seed = g4.number_input("Semilla", min_value=0, max_value=999999, value=7, key="gen_seed")
    gen_guidance = 1.0
    if gen_kind == "nitido":
        default_w = 1.5
        sharp_metrics = GEN_RESULTS / "metricas_nitidez.json"
        if sharp_metrics.is_file():
            default_w = float(json.loads(sharp_metrics.read_text(encoding="utf-8")).get("guia_seleccionada", 1.5))
        gen_guidance = st.slider("Guía hacia la etapa pedida (1 = sin guía; valores altos refuerzan los rasgos de la etapa)",
                                 1.0, 4.0, default_w, 0.25, key="gen_guidance")
    gen_explain = gen_kind == "nitido" and st.checkbox(
        "Explicar cada imagen: mostrar el recorte real de entrenamiento más parecido (añade unos segundos)",
        value=True, key="gen_explain")
    if gen_kind == "nitido" and st.button("Generar arándanos sintéticos", type="primary", key="gen_sharp_btn"):
        try:
            from generativo import generative_nitidez as gn
            sharp_ae, (sharp_net, sharp_ck) = get_sharp(str(SHARP_AE), str(SHARP_FM), int(SHARP_FM.stat().st_mtime))
            y = torch.full((gen_count,), STAGES.index(gen_stage), dtype=torch.long)
            imgs = gn.generate(sharp_ae, sharp_net, sharp_ck, y, int(gen_seed), float(gen_guidance))
            st.session_state["gen_gallery"] = [Image.fromarray(im.permute(1, 2, 0).numpy()) for im in imgs]
            st.session_state["gen_gallery_key"] = (gen_stage, gen_kind)
            st.session_state.pop("gen_neighbors", None)
            if gen_explain:
                try:
                    near, dist = gn.nearest_train(imgs, STAGES.index(gen_stage), get_real_crops())
                    st.session_state["gen_neighbors"] = ([Image.fromarray(im.permute(1, 2, 0).numpy()) for im in near],
                                                         [float(d) for d in dist])
                except Exception:
                    # Los recortes reales no se distribuyen con el repositorio: la generación sigue funcionando sin ellos.
                    st.info("Las imágenes se generaron, pero la explicación necesita los recortes reales de entrenamiento "
                            "(carpeta data/, que no se incluye en el repositorio). Ejecute `recuperar_dataset_yolo.ipynb` "
                            "y la extracción de recortes del notebook principal para activarla.")
        except Exception as exc:
            st.error(f"No se pudo generar: {type(exc).__name__}: {exc}")
    if gen_kind != "nitido" and st.button("Generar arándanos sintéticos", type="primary", key="gen_old_btn"):
        try:
            from generativo.generative_lab import sample_latents
            bundle_cvae, err = load_optional(gen_cvae, get_cvae)
            if err or bundle_cvae is None:
                raise RuntimeError(err or "Falta el checkpoint del CVAE.")
            latent_bundle = None
            if gen_kind == "fm":
                latent_bundle = load_flow_matching(gen_fm, gen_cvae, device=torch.device("cpu"))[:2]
            elif gen_kind == "realnvp":
                latent_bundle = load_normalizing_flow(gen_nvp, gen_cvae, device=torch.device("cpu"))[:2]
            y = torch.full((gen_count,), STAGES.index(gen_stage), dtype=torch.long)
            z = sample_latents(gen_kind, y, bundle_cvae[0].latent_dim, int(gen_seed), latent_bundle)
            device = bundle_cvae[2]
            with torch.no_grad():
                imgs = (bundle_cvae[0].decode(z.to(device), y.to(device)).clamp(0, 1) * 255).round().to(torch.uint8).cpu()
            st.session_state["gen_gallery"] = [Image.fromarray(im.permute(1, 2, 0).numpy()) for im in imgs]
            st.session_state["gen_gallery_key"] = (gen_stage, gen_kind)
        except Exception as exc:
            st.error(f"No se pudo generar: {type(exc).__name__}: {exc}")
    if st.session_state.get("gen_gallery") and st.session_state.get("gen_gallery_key") == (gen_stage, gen_kind):
        cols = st.columns(6)
        for k, img in enumerate(st.session_state["gen_gallery"]):
            cols[k % 6].image(img, use_container_width=True)
        st.warning("Contenido generado por IA: imágenes sintéticas de 128×128 px. No son fotografías reales, "
                   "no predicen la evolución de un fruto y no deben usarse como evidencia del estado de un lote.")
        if gen_kind == "nitido" and st.session_state.get("gen_neighbors"):
            near, dist = st.session_state["gen_neighbors"]
            st.write("**Explicabilidad: recorte real de entrenamiento más parecido a cada imagen generada**")
            cols = st.columns(6)
            for k, (img, d) in enumerate(zip(near, dist)):
                cols[k % 6].image(img, caption=f"distancia {d:.1f}", use_container_width=True)
            ref = None
            if sharp_metrics.is_file():
                ref = json.loads(sharp_metrics.read_text(encoding="utf-8")).get("memorizacion", {}).get("por_etapa", {}).get(gen_stage, {}).get("dist_mediana_real_val_a_train")
            st.caption("Distancia en el espacio de activaciones Inception-v3 (misma posición que la imagen de arriba). "
                       + (f"Referencia: un recorte real nuevo de esta etapa queda a una distancia mediana de {ref:.1f} de su vecino de entrenamiento; "
                          "una distancia mucho menor indicaría que el generador copia." if ref else ""))
    st.divider()
    sharp_file = GEN_RESULTS / "metricas_nitidez.json"
    if sharp_file.is_file():
        sm = json.loads(sharp_file.read_text(encoding="utf-8"))
        st.subheader("Resultados del generador nítido")
        if sm.get("calidad_generativa"):
            st.dataframe(pd.DataFrame([{"Modelo": k, "FID": round(v["fid"], 1), "KID ×1000": round(v["kid_x1000"], 1),
                                        "± KID": round(v["kid_desv"], 1)} for k, v in sm["calidad_generativa"].items()]),
                         hide_index=True, use_container_width=True)
            st.caption(f"{sm.get('referencia', '')}. Guía seleccionada: {sm.get('guia_seleccionada')} ({sm.get('criterio_seleccion', '')}).")
        if sm.get("consistencia_condicion"):
            st.write("**Consistencia de la condición de madurez**")
            st.dataframe(pd.DataFrame(sm["consistencia_condicion"]["por_muestreador"]).T.round(3), use_container_width=True)
        if sm.get("memorizacion"):
            st.write("**Prueba de memorización** (distancia al recorte de entrenamiento más parecido; si los generados quedan mucho más cerca que los reales de validación, el modelo copia)")
            st.dataframe(pd.DataFrame(sm["memorizacion"]["por_etapa"]).T.round(2), use_container_width=True)
        for name, caption in (("fig_nitidez_muestras.png", "Reales, generador anterior y generador nítido"),
                              ("fig_nitidez_galeria.png", "Galería del generador nítido"),
                              ("fig_nitidez_reconstrucciones.png", "Reconstrucciones en test"),
                              ("fig_nitidez_vecinos.png", "Generados de sobremaduro y su vecino real más cercano"),
                              ("fig_nitidez_curvas.png", "Curvas de entrenamiento del generador nítido")):
            if (GEN_RESULTS / name).is_file():
                st.image(str(GEN_RESULTS / name), caption=caption, use_container_width=True)
        st.divider()
    st.subheader("Resultados del estudio generativo (primer modelo)")
    metrics_file = GEN_RESULTS / "metricas_generativas.json"
    if not metrics_file.is_file():
        st.info("Aún no hay resultados. Ejecute `python -m generativo.generative_lab` para entrenar y evaluar los modelos.")
    else:
        gm = json.loads(metrics_file.read_text(encoding="utf-8"))
        if gm.get("calidad_generativa"):
            st.write("**Calidad de las imágenes (FID y KID frente a recortes reales de validación y prueba; menor es mejor)**")
            st.dataframe(pd.DataFrame([{"Modelo y muestreador": k, "FID": round(v["fid"], 1),
                                        "KID ×1000": round(v["kid_x1000"], 1), "± KID": round(v["kid_desv"], 1)}
                                       for k, v in gm["calidad_generativa"].items()]),
                         hide_index=True, use_container_width=True)
            st.caption(f"{gm.get('referencia', '')}. β seleccionado: {gm.get('beta_seleccionado')}.")
        if gm.get("consistencia_condicion"):
            st.write("**Consistencia de la condición de madurez** (fracción de imágenes generadas que un clasificador entrenado con reales asigna a la etapa pedida)")
            st.dataframe(pd.DataFrame(gm["consistencia_condicion"]["por_muestreador"]).T.round(3), use_container_width=True)
        util = gm.get("utilidad_sinteticos", {}).get("regimenes")
        if util:
            st.write("**Utilidad de los sintéticos para la clase escasa (sobremaduro)** — clasificador evaluado en recortes reales de validación + prueba")
            st.dataframe(pd.DataFrame([{"Datos de entrenamiento": k,
                                        "Exactitud": round(v["val_test"]["accuracy"]["media"], 3),
                                        "F1 macro": round(v["val_test"]["f1_macro"]["media"], 3),
                                        "Recall sobremaduro": round(v["val_test"]["recall_sobremaduro"]["media"], 3),
                                        "± recall": round(v["val_test"]["recall_sobremaduro"]["desv"], 3)}
                                       for k, v in util.items()]), hide_index=True, use_container_width=True)
            st.caption(gm["utilidad_sinteticos"].get("nota", ""))
        for name, caption in (("fig_muestras_por_etapa.png", "Reales frente a los tres muestreadores"),
                              ("fig_reconstrucciones.png", "Reconstrucciones en test"),
                              ("fig_condicion_madurez.png", "Mismo latente, cuatro condiciones de madurez"),
                              ("fig_interpolacion.png", "Interpolación en el espacio latente"),
                              ("fig_curvas.png", "Curvas de entrenamiento")):
            if (GEN_RESULTS / name).is_file():
                st.image(str(GEN_RESULTS / name), caption=caption, use_container_width=True)

with tab_data:
    st.subheader("Auditoría de dataset longitudinal y anotaciones")
    uploaded_manifest = st.file_uploader("Subir CSV del manifiesto (opcional)", type="csv", key="audit_csv")
    local_manifest = DEFAULT_MANIFEST if DEFAULT_MANIFEST.is_file() else None
    rows, fields, manifest_root = [], [], None
    try:
        if uploaded_manifest is not None:
            raw = uploaded_manifest.getvalue().decode("utf-8-sig")
            reader = csv.DictReader(StringIO(raw))
            rows, fields = list(reader), list(reader.fieldnames or [])
            audit = audit_manifest_rows(rows, columns=set(fields), check_files=False)
            st.caption("Manifiesto cargado: se auditan etiquetas, fechas y particiones; no se verifica la existencia física de las imágenes.")
        elif local_manifest:
            with local_manifest.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                rows, fields = list(reader), list(reader.fieldnames or [])
            audit = cached_audit(str(local_manifest), int(local_manifest.stat().st_mtime))
            manifest_root = local_manifest.parent
            st.caption(f"Manifiesto local: {local_manifest}")
        else:
            audit = None
            st.info("Extraiga los recortes desde el notebook para crear data/crops/manifest.csv, o suba un manifiesto para auditar su contenido.")
    except Exception as exc:
        audit = None
        st.error(f"No se pudo leer el manifiesto: {exc}")
    if audit is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Registros", audit["filas"])
        c2.metric("Normales revisados", audit["normalidad"]["normal"])
        c3.metric("Sin revisar", audit["normalidad"]["sin_revisar"])
        c4.metric("Errores de integridad", audit["errores"])
        st.write("**Distribución por conjunto y madurez**")
        pivot = pd.DataFrame(audit["distribucion"]).pivot(index="madurez", columns="split", values="cantidad").fillna(0)
        st.bar_chart(pivot)
        st.write(f"**Frutos con fechas válidas:** {audit['historial_fechado_frutos']} · **Anómalos revisados:** {audit['normalidad']['sospechoso']}")
        if audit["incidencias"]:
            with st.expander(f"Incidencias detectadas ({len(audit['incidencias'])})", expanded=audit["errores"] > 0):
                st.dataframe(pd.DataFrame(audit["incidencias"]), hide_index=True, use_container_width=True)
        else:
            st.success("No se detectaron inconsistencias en las reglas de auditoría implementadas.")
        st.download_button("Descargar diagnóstico JSON", data=json.dumps(audit, indent=2, ensure_ascii=False).encode("utf-8"),
                           file_name="diagnostico_dataset.json", mime="application/json")
        st.divider()
        st.subheader("Revisión manual del estado visual")
        st.caption("Normal = 1; aspecto sospechoso = 0; vacío = sin revisar. Estas etiquetas solo pueden asignarse mediante revisión humana.")
        if not rows or "normal" not in fields or "image_path" not in fields:
            st.warning("El CSV necesita las columnas 'image_path' y 'normal' para editar sus etiquetas.")
        else:
            manifest_id = (uploaded_manifest.name, len(rows)) if uploaded_manifest else (str(local_manifest), len(rows))
            if st.session_state.get("manifest_id") != manifest_id:
                st.session_state["manifest_id"] = manifest_id
                st.session_state["label_changes"] = {}
            options = list(range(len(rows)))
            chosen = st.selectbox("Registro que desea revisar", options,
                                  format_func=lambda n: f"Fila {n+2}: {rows[n].get('image_path','')} — {rows[n].get('stage','')}")
            can_review = False
            if manifest_root is not None:
                img_path = (manifest_root / str(rows[chosen].get("image_path", ""))).resolve()
                if img_path.is_file() and img_path.is_relative_to(manifest_root.resolve()):
                    st.image(str(img_path), width=220, caption="Recorte para revisión manual")
                    can_review = True
            if not can_review:
                st.warning("El recorte no está disponible visualmente. Para asignar normalidad, abra el manifiesto local junto a sus imágenes; no se puede etiquetar una fotografía sin inspeccionarla.")
            current_label = st.session_state["label_changes"].get(chosen, rows[chosen].get("normal", "").strip())
            label = st.radio("Clasificación humana", options=["", "1", "0"], index=["", "1", "0"].index(current_label) if current_label in ["", "1", "0"] else 0,
                             format_func=lambda v: {"": "Sin revisar", "1": "Normal", "0": "Sospechoso/anómalo"}[v], horizontal=True,
                             key=f"label_review_{manifest_id}_{chosen}", disabled=not can_review)
            if st.button("Guardar clasificación en esta sesión", disabled=not can_review):
                st.session_state["label_changes"][chosen] = label
                st.success("Etiqueta registrada en esta sesión. Descargue el CSV revisado para conservarla.")
            reviewed = [dict(r) for r in rows]
            for index, value in st.session_state["label_changes"].items():
                reviewed[index]["normal"] = value
            csv_output = StringIO()
            writer = csv.DictWriter(csv_output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(reviewed)
            st.download_button(f"Descargar manifiesto revisado ({len(st.session_state['label_changes'])} cambios)",
                               data=csv_output.getvalue().encode("utf-8-sig"), file_name="manifest_revisado.csv", mime="text/csv")
            st.caption("La descarga no modifica automáticamente el archivo utilizado para entrenar. Revise y reemplace el CSV de trabajo antes de reentrenar.")

with tab_eval:
    st.subheader("Evidencia de evaluación de los modelos")
    st.caption("Las pruebas sintéticas del repositorio verifican código, no precisión sobre arándanos reales.")
    if CVAE_WEIGHTS.is_file():
        try:
            checkpoint = torch.load(CVAE_WEIGHTS, map_location="cpu", weights_only=True)
            st.write("**CVAE: entrenamiento y calibración**")
            st.metric("Frutos normales de calibración", checkpoint.get("calibration_n", "Sin datos"))
            st.write(f"Método de calibración: `{checkpoint.get('calibration_method','no especificado')}`")
            history = checkpoint.get("history", [])
            if history:
                st.line_chart(pd.DataFrame(history).set_index("epoch")[["train_loss", "val_mse"]])
            if DEFAULT_MANIFEST.is_file() and st.button("Evaluar CVAE en test etiquetado"):
                with st.spinner("Procesando test independiente"):
                    try:
                        st.session_state["cvae_test_metrics"] = evaluate_cvae_test(DEFAULT_MANIFEST, CVAE_WEIGHTS)
                    except Exception as exc:
                        st.error(f"Evaluación CVAE no disponible: {exc}")
            metrics = st.session_state.get("cvae_test_metrics")
            if metrics:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Precisión anomalías", f"{metrics['precision_anomaly']:.2%}")
                k2.metric("Sensibilidad", f"{metrics['recall_anomaly']:.2%}")
                k3.metric("F1", f"{metrics['f1_anomaly']:.2%}")
                k4.metric("ROC-AUC", f"{metrics['roc_auc_score_raw_mse']:.3f}")
                st.dataframe(pd.DataFrame({"Predicho normal": [metrics["tn"], metrics["fn"]],
                                           "Predicho anómalo": [metrics["fp"], metrics["tp"]]},
                                          index=["Real normal", "Real anómalo"]))
                st.download_button("Descargar métricas CVAE", data=json.dumps(metrics, indent=2, ensure_ascii=False),
                                   file_name="evaluacion_cvae_test.json", mime="application/json")
            elif DEFAULT_MANIFEST.is_file():
                st.info("Presione 'Evaluar CVAE' si tiene ejemplos de test con normal=0 y normal=1 revisados.")
        except Exception as exc:
            st.error(f"No se pudo consultar el checkpoint CVAE: {exc}")
    else:
        st.warning("CVAE no entrenado o no colocado en models/cvae_madurez.pt.")
    st.divider()
    st.write("**Normalizing Flow: distribución de normales en latentes CVAE**")
    if FLOW_WEIGHTS.is_file():
        try:
            flow_ckpt = torch.load(FLOW_WEIGHTS, map_location='cpu', weights_only=True)
            if flow_ckpt.get('history'):
                st.line_chart(pd.DataFrame(flow_ckpt['history']).set_index('epoch')[['train_nll','val_nll']])
            if DEFAULT_MANIFEST.is_file() and CVAE_WEIGHTS.is_file() and st.button('Evaluar Flow en test real'):
                with st.spinner('Evaluando Normalizing Flow con test etiquetado...'):
                    st.session_state['flow_test_metrics'] = evaluate_flow_test(DEFAULT_MANIFEST, CVAE_WEIGHTS, FLOW_WEIGHTS)
            if st.session_state.get('flow_test_metrics'):
                st.json(st.session_state['flow_test_metrics'])
        except Exception as exc:
            st.warning(f"Normalizing Flow no disponible: {exc}")
    else:
        st.info('Sin pesos models/normalizing_flow.pt. Entrénelos primero sobre latentes CVAE.')
    if FM_WEIGHTS.is_file():
        try:
            fm_hist = torch.load(FM_WEIGHTS, map_location='cpu', weights_only=True).get('history', [])
            if fm_hist:
                st.write('**Flow Matching: entrenamiento y validación de velocidad**')
                st.line_chart(pd.DataFrame(fm_hist).set_index('epoch'))
        except Exception as exc:
            st.warning(f'No se pudo leer Flow Matching: {exc}')
    if TCVAE_WEIGHTS.is_file():
        try:
            tc_hist = torch.load(TCVAE_WEIGHTS, map_location='cpu', weights_only=True).get('history', [])
            if tc_hist:
                st.write('**Temporal CVAE: pérdidas y exactitud de estado futuro**')
                st.line_chart(pd.DataFrame(tc_hist).set_index('epoch'))
            if CVAE_WEIGHTS.is_file() and DEFAULT_MANIFEST.is_file() and st.button('Evaluar Temporal CVAE en test longitudinal'):
                with st.spinner('Evaluando individuos test independientes...'):
                    st.session_state['tc_test_metrics'] = evaluate_temporal_cvae_test(
                        DEFAULT_MANIFEST, CVAE_WEIGHTS, TCVAE_WEIGHTS)
            if st.session_state.get('tc_test_metrics'):
                st.json(st.session_state['tc_test_metrics'])
        except Exception as exc:
            st.warning(f'No se pudo leer Temporal CVAE: {exc}')
    st.divider()
    st.write("**YOLO: evaluación real de madurez**")
    if YOLO_WEIGHTS.is_file():
        dataset_dir = st.text_input("Directorio del dataset YOLO (contiene data.yaml)", value=str(ROOT / "data/raw/blueberry"))
        if st.button("Evaluar YOLO con imágenes etiquetadas"):
            try:
                root = Path(dataset_dir).expanduser().resolve()
                yaml_path = make_yolo_yaml(root, ROOT / "data/dataset_eval.yaml")
                split = "test" if image_folder(root, "test") else "val"
                yolo, error = load_optional(YOLO_WEIGHTS, get_yolo)
                if error:
                    raise RuntimeError(error)
                with st.spinner(f"Evaluando YOLO en {split}..."):
                    m = yolo.val(data=str(yaml_path), split=split, verbose=False)
                box = getattr(m, "box", None)
                seg = getattr(m, "seg", None)
                result = {"split": split, "bbox_map50": getattr(box, "map50", None),
                          "bbox_map50_95": getattr(box, "map", None),
                          "mask_map50": getattr(seg, "map50", None),
                          "mask_map50_95": getattr(seg, "map", None)}
                st.session_state["yolo_metrics"] = result
            except Exception as exc:
                st.error(f"No se pudo evaluar YOLO: {exc}")
        if st.session_state.get("yolo_metrics"):
            st.json(st.session_state["yolo_metrics"])
            st.caption("No confunda validación con test; la partición evaluada aparece en el resultado.")
    else:
        st.info("Se requieren los pesos YOLO para ejecutar evaluación de detección y/o segmentación.")
    st.divider()
    st.write("**Regresión temporal opcional**")
    if TEMPORAL_MODEL.is_file():
        temporal, error = load_optional(TEMPORAL_MODEL, get_temporal)
        if error:
            st.warning(error)
        else:
            st.metric("MAE de validación guardada (días)", f"{temporal.get('mae_days', float('nan')):.2f}")
            st.caption(f"Identidades: train {temporal.get('train_fruits','?')}; validación {temporal.get('val_fruits','?')}. Un MAE de validación no sustituye test externo.")
    else:
        st.info("Sin datos históricos reales no se puede calcular ni mostrar una predicción de días.")

with tab_lab:
    st.subheader("Generación condicional por etapa de madurez")
    st.write("El CVAE puede sintetizar muestras en cada etapa a partir del **mismo vector latente**, para observar cómo influye la condición de madurez.")
    st.warning("Las imágenes generadas no son observaciones reales ni describen una trayectoria temporal hacia la cosecha. Son visualizaciones exploratorias.")
    seed = st.number_input("Semilla de generación", min_value=0, max_value=999999, value=42)
    n_samples = st.slider("Ejemplos por etapa", 1, 6, 3)
    if st.button("Generar muestras condicionales"):
        if not CVAE_WEIGHTS.is_file():
            st.error("Primero entrene el CVAE y guarde su checkpoint en models/cvae_madurez.pt.")
        else:
            loaded, error = load_optional(CVAE_WEIGHTS, get_cvae)
            if error:
                st.error(error)
            else:
                try:
                    st.session_state["generated_gallery"] = generate_conditioned_samples(
                        loaded, seed=int(seed), samples_per_stage=n_samples)
                except Exception as exc:
                    st.error(f"Generación no disponible: {exc}")
    gallery = st.session_state.get("generated_gallery")
    if gallery:
        for stage, images in gallery.items():
            st.write(f"**{stage.title()}**")
            columns = st.columns(len(images))
            for column, img in zip(columns, images):
                column.image(img, caption="Muestra sintética", use_container_width=True)

with tab_flow:
    st.subheader('Flow Matching condicional en el espacio latente del CVAE')
    st.caption('Genera nuevos recortes de apariencia normal condicionados por madurez. No genera lesiones ni predice el crecimiento real.')
    fm_stage = st.selectbox('Etapa que se desea sintetizar', STAGES, index=2, key='fm_stage')
    fm_count = st.slider('Cantidad de imágenes', 1, 8, 4, key='fm_count')
    fm_steps = st.slider('Pasos de integración de Euler', 10, 100, 40, step=10)
    if st.button('Generar imágenes con Flow Matching'):
        if not CVAE_WEIGHTS.is_file() or not FM_WEIGHTS.is_file():
            st.error('Faltan checkpoints CVAE y/o Flow Matching; no se generan imágenes de relleno.')
        else:
            fm, error_fm = extension_loader(FM_WEIGHTS, get_flow_matching)
            cvae, error_cvae = load_optional(CVAE_WEIGHTS, get_cvae)
            if error_fm or error_cvae:
                st.error(str(error_fm or error_cvae))
            else:
                try:
                    st.session_state['fm_gallery'] = generate_flow_matching_samples(
                        fm, cvae, fm_stage, count=fm_count, steps=fm_steps)
                    st.session_state['fm_gallery_stage'] = fm_stage
                except Exception as exc:
                    st.error(f'No se pudo generar: {exc}')
    if st.session_state.get('fm_gallery') and st.session_state.get('fm_gallery_stage') == fm_stage:
        cols = st.columns(len(st.session_state['fm_gallery']))
        for col, img in zip(cols, st.session_state['fm_gallery']):
            col.image(img, caption='Muestra sintética (no real)', use_container_width=True)

with tab_tcv:
    st.subheader('Temporal CVAE: futuro simulado a partir de observaciones longitudinales')
    st.warning('Se requieren >=2 fotos fechadas del MISMO fruto. La imagen futura es sintética; la probabilidad de madurez no constituye una fecha fiable de cosecha.')
    if not DEFAULT_MANIFEST.is_file():
        st.info('Falta data/crops/manifest.csv con fruit_id, capture_date y fotografías normales revisadas.')
    else:
        try:
            temporal_rows = [r for r in read_manifest(DEFAULT_MANIFEST) if r.get('fruit_id','').strip() and
                             r.get('capture_date','').strip() and r.get('normal','').strip() == '1' and
                             (DEFAULT_MANIFEST.parent/r.get('image_path','')).is_file()]
            by_fruit = {}
            for r in temporal_rows:
                by_fruit.setdefault((r['split'], r['fruit_id']), []).append(r)
            choices = [key for key,rs in by_fruit.items() if len(rs)>=2]
            if not choices:
                st.info('No hay frutos con dos o más imágenes fechadas. Primero recolecte el dataset longitudinal.')
            else:
                key=st.selectbox('Fruto con historial', choices, format_func=lambda x: f'{x[1]} (partición {x[0]})')
                history_rows=sorted(by_fruit[key],key=lambda r:r['capture_date'])
                history_rows=history_rows[-4:]
                st.dataframe(pd.DataFrame([{k:r.get(k,'') for k in ('fruit_id','capture_date','stage','image_path')} for r in history_rows]),hide_index=True)
                try:
                    horizon_ckpt = torch.load(TCVAE_WEIGHTS, map_location='cpu', weights_only=True) if TCVAE_WEIGHTS.is_file() else {}
                    min_h = int(horizon_ckpt.get('min_trained_horizon_days', 1))
                    max_h = int(horizon_ckpt.get('max_trained_horizon_days', 7))
                except Exception:
                    min_h, max_h = 1, 7
                if min_h == max_h:
                    future_h = min_h
                    st.caption(f'Horizonte disponible según entrenamiento: {future_h} día(s).')
                else:
                    future_h=st.slider('Días después de la última captura',min_h,max_h,min_h)
                if st.button('Simular siguiente estado con Temporal CVAE'):
                    if not CVAE_WEIGHTS.is_file() or not TCVAE_WEIGHTS.is_file():
                        st.error('Faltan pesos entrenados CVAE y/o Temporal CVAE.')
                    else:
                        tc,err_tc=extension_loader(TCVAE_WEIGHTS,get_temporal_cvae)
                        cv,err_cv=load_optional(CVAE_WEIGHTS,get_cvae)
                        if err_tc or err_cv:
                            st.error(str(err_tc or err_cv))
                        else:
                            observations=[{'image':Image.open(DEFAULT_MANIFEST.parent/r['image_path']).convert('RGB'),
                                           'stage':r['stage'],'capture_date':r['capture_date']} for r in history_rows]
                            try:
                                st.session_state['temporal_forecast'] = forecast_temporal_cvae(observations,future_h,tc,cv)
                                st.session_state['temporal_forecast_key'] = (key,future_h)
                            except Exception as exc:
                                st.error(f'Pronóstico no disponible: {exc}')
                if st.session_state.get('temporal_forecast') and st.session_state.get('temporal_forecast_key') == (key,future_h):
                    result_tc=st.session_state['temporal_forecast']
                    st.image(result_tc['synthetic_image'],caption='Simulación generativa, NO fotografía futura real',width=250)
                    st.write(f"**Estado futuro simulado:** {result_tc['future_stage']}")
                    st.bar_chart(pd.DataFrame({'probabilidad':result_tc['stage_probabilities']}))
        except Exception as exc:
            st.error(f'No se pudo leer el historial: {type(exc).__name__}: {exc}')

with tab_help:
    st.subheader("Flujo recomendado")
    st.markdown("""
**1. Preparación.** Descargue su dataset de arándanos con `data.yaml` y anotaciones YOLO. Compruebe las cuatro clases; verifique que el conjunto de test no contiene individuos ni sesiones del entrenamiento.

**2. Madurez.** Entrene o cargue pesos compatibles de YOLO. Confirme las métricas de detección y, si corresponde, segmentación sobre datos etiquetados.

**3. Normalidad.** Extraiga recortes con el notebook. Inspeccione manualmente y complete `normal=1` para ejemplares normales y `normal=0` para sospechosos. El conjunto test debe incluir ambos.

**4. CVAE.** Entrene con los **normales verificados** de train. Calibre los umbrales usando normales de validación. Mida sensibilidad, precisión, F1 y áreas ROC/PR en test etiquetado.

**5. Días hasta cosecha.** Solo entrene cuando haya `fruit_id`, `capture_date`, `harvest_date` reales y suficientes casos independientes. El regresor es un predictor por foto, no un seguimiento recurrente.

**6. Laboratorio generativo.** Visualice imágenes sintéticas del CVAE bajo cuatro condiciones y compare el efecto de madurez. La imagen generada no representa el estado futuro real de un fruto.

**7. Inspección y reporte.** Analice varias fotos; revise reconstrucciones, alertas y exporte CSV, JSON y ZIP con los resultados visuales.

**8. Integración opcional.** Use `uvicorn api:app --host 0.0.0.0 --port 8000` para consultar la inferencia por HTTP, una vez instaladas las dependencias.
""")
    st.info('**Extensiones v3:** Flow Matching y Normalizing Flow necesitan CVAE previamente entrenado; Temporal CVAE exige secuencias fechadas de al menos tres imágenes por fruto en train/val. Consulte README y train_extensions.py.')
    st.warning("Las alertas pueden ser producidas por sombras, reflejos, fondo, variedad, foco o cámaras distintas. No indican de forma fiable la causa del defecto.")
    st.caption("Los checkpoints no se incluyen. Las pantallas vacías o las funciones deshabilitadas indican ausencia de datos o pesos reales, no resultados ficticios.")
