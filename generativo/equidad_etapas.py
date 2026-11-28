"""Equidad entre etapas de madurez (dimensión D1 de la matriz EICE).

El sesgo del proyecto es el desbalance de clases: 'sobremaduro' tiene 63 recortes
de entrenamiento frente a miles de las otras etapas. Se mide, en el conjunto de
prueba, el recall de cada etapa y dos indicadores de equidad:

  * brecha de recall  = recall máximo - recall mínimo entre etapas (0 = equitativo)
  * razón de recall   = recall mínimo / recall máximo (1 = equitativo)

antes y después de cada mitigación. Mismo clasificador, mismas épocas y mismas
semillas que el experimento de utilidad de generative_lab.py / generative_nitidez.py.

Uso:  python -m generativo.equidad_etapas
Salida: resultados_generativos/equidad_etapas.json y fig_equidad_etapas.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from generativo import generative_nitidez as gn
from nucleo.blueberry_core import STAGES
from generativo.generative_lab import SOBRE, load_data, log, predict, to64, train_classifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'resultados_generativos'
SEEDS, EPOCHS = (0, 1, 2), 10


def stage_recall(pred: torch.Tensor, y: torch.Tensor) -> dict:
    rec = {st: float((pred[y == i] == i).float().mean()) for i, st in enumerate(STAGES)}
    values = list(rec.values())
    return {**rec, 'brecha_recall': max(values) - min(values),
            'razon_recall': min(values) / max(values) if max(values) > 0 else 0.0,
            'accuracy': float((pred == y).float().mean())}


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = load_data()
    xt, yt = to64(data['train']['x']), data['train']['y']
    xv, yv = to64(data['val']['x']), data['val']['y']
    xs, ys = to64(data['test']['x']), data['test']['y']
    counts = torch.bincount(yt, minlength=4)
    extra = max(0, int(counts.sort().values[1]) - int(counts[SOBRE]))
    y_extra = torch.full((extra,), SOBRE, dtype=torch.long)
    sob_idx = torch.nonzero(yt == SOBRE).flatten()
    dup = sob_idx[torch.randint(0, len(sob_idx), (extra,), generator=torch.Generator().manual_seed(77))]
    guidance = json.loads((OUT / gn.METRICS_NAME).read_text(encoding='utf-8'))['guia_seleccionada']
    ae, _ = gn.load_ae(ROOT / 'models' / gn.AE_NAME)
    net, ck = gn.load_fm(ROOT / 'models' / gn.FM_NAME)
    log(f'Generando {extra} sobremaduros sintéticos (guía {guidance})')
    synth = to64(gn.generate(ae, net, ck, y_extra, 77, guidance))
    half = extra // 2
    regimes = {
        'Sin mitigación (solo reales)': (xt, yt, False),
        'Mitigación A: sobremuestreo + aumento clásico': (torch.cat([xt, xt[dup]]), torch.cat([yt, y_extra]), True),
        'Mitigación B: sintéticos del generador nítido': (torch.cat([xt, synth]), torch.cat([yt, y_extra]), False),
        'Mitigación C: sobremuestreo + sintéticos nítidos + aumento': (
            torch.cat([xt, xt[dup[:half]], synth[half:]]), torch.cat([yt, y_extra]), True),
    }
    results = {}
    for name, (x, y, aug) in regimes.items():
        runs = {'test': [], 'val_test': []}
        for seed in SEEDS:
            clf = train_classifier(x, y, aug, seed, epochs=EPOCHS)
            pv, ps = predict(clf, xv), predict(clf, xs)
            runs['test'].append(stage_recall(ps, ys))
            runs['val_test'].append(stage_recall(torch.cat([pv, ps]), torch.cat([yv, ys])))
        results[name] = {part: {k: {'media': float(np.mean([r[k] for r in rs])), 'desv': float(np.std([r[k] for r in rs]))}
                                for k in rs[0]} for part, rs in runs.items()}
        log(name, {p: {k: round(v['media'], 3) for k, v in results[name][p].items()} for p in results[name]})
    payload = {'regimenes': results, 'semillas': list(SEEDS), 'epocas': EPOCHS,
               'muestras_por_etapa': {'train': {st: int(counts[i]) for i, st in enumerate(STAGES)},
                                      'test': {st: int((ys == i).sum()) for i, st in enumerate(STAGES)},
                                      'val_test': {st: int((torch.cat([yv, ys]) == i).sum()) for i, st in enumerate(STAGES)}},
               'sobremaduros_anadidos': extra,
               'definicion': 'brecha_recall = recall máximo - mínimo entre etapas; razon_recall = mínimo / máximo'}
    (OUT / 'equidad_etapas.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    width = 0.2
    for ax, part, title in ((axes[0], 'test', 'Recall por etapa en test'), (axes[1], 'val_test', 'Recall por etapa en validación + test')):
        for k, (name, res) in enumerate(results.items()):
            ax.bar(np.arange(4) + (k - 1.5) * width, [res[part][st]['media'] for st in STAGES], width,
                   yerr=[res[part][st]['desv'] for st in STAGES], capsize=2,
                   label=f"{name.split(':')[0]} (brecha {res[part]['brecha_recall']['media']:.2f})")
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(STAGES); ax.set_ylim(0, 1.05)
        ax.set_title(title); ax.set_ylabel('recall'); ax.legend(fontsize=8, loc='lower left')
    plt.tight_layout(); plt.savefig(OUT / 'fig_equidad_etapas.png', dpi=150); plt.close()
    log('Listo:', OUT / 'equidad_etapas.json')


if __name__ == '__main__':
    main()
