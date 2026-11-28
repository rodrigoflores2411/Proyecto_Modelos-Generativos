"""Referencias bibliográficas y recomendaciones deterministas para arándanos.

NO es un modelo temporal, NO diagnostica enfermedades, NO determina aptitud
comercial de cosecha. Los rangos están condicionados por el cultivar y la etapa
fenológica observada y se muestran solo con sus límites de aplicabilidad.

Fuentes científicas y de extensión:
- Wu et al., Acta Horticulturae 926 (2012): https://doi.org/10.17660/ActaHortic.2012.926.50
- UGA Extension: https://extension.uga.edu/publications/detail.html?number=C1294
- UMD Extension: https://extension.umd.edu/resource/growing-blueberries-home-garden
"""
from __future__ import annotations

from nucleo.blueberry_core import normalize_stage

SOURCE_RIPENING = {
    "titulo": "Wu et al. (2012), A fruit ripening model and storage characteristics of blueberry",
    "url": "https://doi.org/10.17660/ActaHortic.2012.926.50",
}
SOURCE_UGA = {
    "titulo": "University of Georgia Extension, Blueberry Fruit Set, Development and Ripening",
    "url": "https://extension.uga.edu/publications/detail.html?number=C1294",
}
SOURCE_UMD = {
    "titulo": "University of Maryland Extension, Growing Blueberries in a Home Garden",
    "url": "https://extension.umd.edu/resource/growing-blueberries-home-garden",
}
VALID_CONTEXTS = ("no_especificado", "en_planta", "cosechado")


def estimar_referencia_agronomica(stage: str, contexto: str = "no_especificado") -> dict:
    """Estimación orientativa por categoría visual, NO aprendida de datos.

    Las duraciones de Wu et al. se refieren a cultivares concretos; semimaduro
    solamente admite el rango 3-6 días SI visualmente corresponde a azul-rosado.
    No se predice el momento óptimo de cosecha ni días después de cortar la fruta.
    """
    etapa = normalize_stage(stage)
    if contexto not in VALID_CONTEXTS:
        raise ValueError(f"contexto inválido: {contexto}; use {VALID_CONTEXTS}")

    common = {
        "etapa": etapa,
        "contexto": contexto,
        "tipo": "referencia_bibliografica_no_predictiva",
        "dias_min": None,
        "dias_max": None,
        "objetivo": "madurez_visual_en_planta",
        "aplicabilidad": "no_aplicable",
        "texto": "",
        "advertencia": "No es pronóstico individual ni criterio suficiente de cosecha.",
        "fuentes": [SOURCE_RIPENING, SOURCE_UGA, SOURCE_UMD],
    }
    if contexto == "cosechado":
        common.update({"texto": "No estimable en fruto cosechado",
                       "advertencia": "Los intervalos publicados describen evolución del fruto en planta; no aplicarlos después de cosecha."})
        return common
    if etapa == "inmaduro":
        common.update({
            "dias_min": 10, "dias_max": 26,
            "texto": "10–26 días hasta madurez, como referencia para verde inmaduro en los cultivares estudiados",
            "aplicabilidad": "orientativa_condicionada",
            "advertencia": "Solo frutos verdes inmaduros en planta; variedad, temperatura y microclima alteran el tiempo. No equivale a fecha de cosecha.",
        })
    elif etapa == "semimaduro":
        common.update({
            "dias_min": 3, "dias_max": 6,
            "texto": "3–6 días únicamente si el fruto corresponde a la etapa azul-rosada",
            "aplicabilidad": "condicional_verificar_subetapa",
            "advertencia": "La clase semimaduro del dataset no garantiza la subetapa azul-rosada; un inspector debe confirmarla. No es fecha exacta de cosecha.",
        })
    elif etapa == "maduro":
        common.update({
            "texto": "Madurez de color reconocida; momento óptimo de cosecha no determinado",
            "advertencia": "Una piel azul no acredita por sí sola dulzor, firmeza ni aptitud comercial.",
        })
    else:
        common.update({
            "texto": "Sobremadurez visual; no corresponde estimar días hasta madurez",
            "advertencia": "La etiqueta visual no demuestra deterioro interno ni obliga a descartar el fruto.",
        })
    if contexto == "no_especificado" and common["dias_min"] is not None:
        common["aplicabilidad"] = "condicional_contexto_desconocido"
        common["advertencia"] += " Confirmar que el fruto aún está en planta."
    return common


def recomendar_inspeccion(stage: str, contexto: str = "no_especificado",
                            alerta_cvae: bool | None = None,
                            alerta_flow: bool | None = None,
                            confianza_yolo: float | None = None) -> str:
    """Reglas conservadoras; no diagnósticos ni tratamientos fitosanitarios."""
    etapa = normalize_stage(stage)
    if alerta_cvae is True or alerta_flow is True:
        return "Priorizar revisión visual manual de la zona señalada; no atribuir una enfermedad sin evaluación especializada."
    if confianza_yolo is not None and confianza_yolo < 0.50:
        return "Repetir fotografía con buena iluminación y verificar manualmente la etapa; confianza visual limitada."
    if contexto == "cosechado":
        return "Realizar control poscosecha de apariencia y firmeza según el protocolo; no usar días de maduración en planta."
    if etapa == "inmaduro":
        return "Mantener seguimiento visual en planta; usar el intervalo solo para planificar una próxima revisión." 
    if etapa == "semimaduro":
        return "Confirmar si corresponde a azul-rosado y programar reinspección; no fijar fecha de cosecha con esta clase sola."
    if etapa == "maduro":
        return "Verificar coloración completa, firmeza y criterios de calidad del lote antes de decidir cosecha."
    return "Priorizar evaluación de calidad y segregación para revisión; no descartar automáticamente."
