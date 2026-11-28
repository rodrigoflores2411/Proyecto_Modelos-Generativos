"""Estudio generativo de Blueberry Vision.

Convierte el proyecto en un estudio de MODELOS GENERATIVOS condicionados por
madurez, evaluado con métricas generativas y con un experimento de utilidad:

1. CVAE condicional entrenado con TODOS los recortes de train (no solo los 125
   revisados como normales): para generar por etapa basta la etiqueta de madurez.
2. Barrido de beta (compromiso reconstrucción / regularidad del latente).
3. Ablación VAE sin condición vs CVAE.
4. Tres formas de muestrear el latente: prior N(0,I), RealNVP invertido y
   Flow Matching (priors aprendidos).
5. FID y KID (Inception-v3 de torchvision) contra recortes reales no usados
   para ajustar pesos, y consistencia de la condición de madurez.
6. Utilidad: clasificador de madurez entrenado con datos reales, aumento
   clásico, sobremuestreo y sintéticos para la clase escasa (sobremaduro).

Uso:
    python -m generativo.generative_lab            # ejecuta todo, reutilizando lo ya hecho
    python -m generativo.generative_lab --quick    # prueba rápida de integridad
Los pesos anteriores (models/cvae_madurez.pt, etc.) NO se modifican.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from nucleo.blueberry_core import (STAGES, ConditionalVAE, UnconditionalVAE, load_cvae,
                            normalize_stage, read_manifest, seed_all)
from generativo.generative_extensions import (ConditionalRealNVP, LatentFlowMatching,
                                   conditional_fm_loss, _hash_file)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/crops/manifest.csv'
CACHE = ROOT / 'data/cache/crops_128.npz'
MODELS = ROOT / 'models'
OUT = ROOT / 'resultados_generativos'
BETAS = (5e-4, 5e-5, 5e-6)
SOBRE = STAGES.index('sobremaduro')


def log(*args):
    print(time.strftime('[%H:%M:%S]'), *args, flush=True)


try:  # consolas cp1252 de Windows: no fallar con símbolos como β
    import sys
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def load_data(manifest: Path = MANIFEST, cache: Path = CACHE) -> dict:
    """Carga todos los recortes en memoria: {split: {'x': uint8 N×3×128×128, 'y', 'normal'}}."""
    if cache.is_file():
        raw = np.load(cache)
        return {s: {'x': torch.from_numpy(raw[f'{s}_x']), 'y': torch.from_numpy(raw[f'{s}_y']),
                    'normal': torch.from_numpy(raw[f'{s}_n'])} for s in ('train', 'val', 'test')}
    rows = read_manifest(manifest)
    root = Path(manifest).parent

    def read(row):
        img = Image.open(root / row['image_path']).convert('RGB').resize((128, 128))
        return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()

    data, arrays = {}, {}
    for split in ('train', 'val', 'test'):
        part = [r for r in rows if r['split'] == split]
        log(f'Leyendo {len(part)} recortes de {split}...')
        with ThreadPoolExecutor(16) as pool:
            x = np.stack(list(pool.map(read, part)))
        y = np.array([STAGES.index(normalize_stage(r['stage'])) for r in part], dtype=np.int64)
        n = np.array([{'1': 1, '0': 0}.get(str(r.get('normal', '')).strip(), -1) for r in part], dtype=np.int8)
        arrays.update({f'{split}_x': x, f'{split}_y': y, f'{split}_n': n})
        data[split] = {'x': torch.from_numpy(x), 'y': torch.from_numpy(y), 'normal': torch.from_numpy(n)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return data


def balanced_indices(y: torch.Tensor, generator: torch.Generator, power: float = 0.5) -> torch.Tensor:
    """Muestreo con reemplazo ponderado por 1/frecuencia^power (0.5 = balanceo suave)."""
    counts = torch.bincount(y, minlength=4).float().clamp_min(1)
    weights = counts[y].pow(-power)
    return torch.multinomial(weights, len(y), replacement=True, generator=generator)


# ----------------------------------------------------------------------------
# CVAE entrenado con todos los recortes
# ----------------------------------------------------------------------------
def _elbo_terms(model, x, y, sample: bool):
    recon, mu, logvar = model(x, y, sample=sample)
    mse = (recon - x).pow(2).flatten(1).mean(1)
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
    return mse, kl


@torch.no_grad()
def evaluate_elbo(model, x: torch.Tensor, y: torch.Tensor, batch: int = 256):
    model.eval()
    mses, kls = [], []
    for i in range(0, len(x), batch):
        mse, kl = _elbo_terms(model, x[i:i + batch].float() / 255, y[i:i + batch], sample=False)
        mses.append(mse); kls.append(kl)
    return torch.cat(mses), torch.cat(kls)


def train_cvae_all(data: dict, out_path: Path, beta: float, conditioning: bool = True,
                   epochs: int = 30, batch: int = 64, lr: float = 5e-4, patience: int = 5,
                   latent_dim: int = 48):
    seed_all()
    gen = torch.Generator().manual_seed(42)
    xt, yt = data['train']['x'], data['train']['y']
    xv, yv = data['val']['x'], data['val']['y']
    model = ConditionalVAE(latent_dim) if conditioning else UnconditionalVAE(latent_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    history, best, best_state, best_epoch, wait = [], float('inf'), None, 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        idx = balanced_indices(yt, gen)
        tot = 0.0
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            x = xt[b].float() / 255
            flip = torch.rand(len(b), generator=gen) < 0.5
            x[flip] = x[flip].flip(-1)
            mse, kl = _elbo_terms(model, x, yt[b], sample=True)
            loss = mse.mean() + beta * kl.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        vmse, vkl = evaluate_elbo(model, xv, yv)
        val_loss = float(vmse.mean() + beta * vkl.mean())
        history.append({'epoch': epoch, 'train_loss': tot / len(idx), 'val_mse': float(vmse.mean()),
                        'val_kl': float(vkl.mean()), 'val_loss': val_loss})
        log(f'  beta={beta:g} cond={conditioning} época {epoch:02d}: train={tot/len(idx):.5f} '
            f'val_mse={float(vmse.mean()):.5f} val_kl={float(vkl.mean()):.1f} ({time.time()-t0:.0f}s)')
        if val_loss < best - 1e-7:
            best, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    # Umbral exploratorio de reconstrucción (compatibilidad con la inspección): p95 en normales revisados de val.
    normal_val = data['val']['normal'] == 1
    vmse, _ = evaluate_elbo(model, xv[normal_val], yv[normal_val])
    scores, stages = vmse.numpy(), yv[normal_val].numpy()
    per_stage = {str(i): float(np.quantile(scores[stages == i], .95)) for i in range(4) if (stages == i).sum() >= 8}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'latent_dim': latent_dim, 'stages': list(STAGES),
                'model_type': 'conditional' if conditioning else 'unconditional_baseline',
                'threshold_global': float(np.quantile(scores, .95)), 'threshold_by_stage': per_stage,
                'calibration_n': int(len(scores)),
                'calibration_method': '95th percentile of verified normal validation crops',
                'normal_review_required': False, 'history': history, 'best_epoch': best_epoch, 'beta': beta,
                'training_data': f'todos los recortes de train ({len(xt)}), muestreo balanceado suave y volteo horizontal'},
               out_path)
    return history


@torch.no_grad()
def encode_all(model, x, y, batch: int = 256):
    model.eval()
    mus, lvs = [], []
    for i in range(0, len(x), batch):
        mu, lv = model.encode(x[i:i + batch].float() / 255, y[i:i + batch])
        mus.append(mu); lvs.append(lv)
    return torch.cat(mus), torch.cat(lvs)


@torch.no_grad()
def decode_all(model, z, y, batch: int = 256) -> torch.Tensor:
    model.eval()
    out = [(model.decode(z[i:i + batch], y[i:i + batch]).clamp(0, 1) * 255).round().to(torch.uint8)
           for i in range(0, len(z), batch)]
    return torch.cat(out)


# ----------------------------------------------------------------------------
# Priors aprendidos sobre el latente: Flow Matching y RealNVP
# ----------------------------------------------------------------------------
def _latent_sets(model, data):
    mu_t, lv_t = encode_all(model, data['train']['x'], data['train']['y'])
    mu_v, lv_v = encode_all(model, data['val']['x'], data['val']['y'])
    # Estadísticos del posterior agregado (media de mu; varianza de mu + varianza media del posterior).
    center = mu_t.mean(0)
    spread = (mu_t.var(0, unbiased=False) + lv_t.exp().mean(0)).sqrt().clamp_min(0.05)
    return mu_t, lv_t, mu_v, lv_v, center, spread


def _posterior(mu, lv, center, spread, gen):
    """Muestra del posterior agregado q(z) = E_x q(z|x), estandarizada."""
    z = mu + torch.exp(0.5 * lv) * torch.randn(mu.shape, generator=gen)
    return (z - center) / spread


def train_latent_fm(model, data, cvae_path: Path, out_path: Path, epochs: int = 300,
                    batch: int = 256, lr: float = 1e-3, width: int = 256, patience: int = 40):
    seed_all()
    gen = torch.Generator().manual_seed(7)
    mu_t, lv_t, mu_v, lv_v, center, spread = _latent_sets(model, data)
    yt, yv = data['train']['y'], data['val']['y']
    zv = _posterior(mu_v, lv_v, center, spread, torch.Generator().manual_seed(11))
    net = LatentFlowMatching(mu_t.shape[1], width)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    history, best, state, wait = [], float('inf'), None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        idx = balanced_indices(yt, gen)
        zt = _posterior(mu_t, lv_t, center, spread, gen)
        tot = 0.0
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            loss = conditional_fm_loss(net, zt[b], yt[b])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
            tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(1984)
            vals = [float(conditional_fm_loss(net, zv, yv)) for _ in range(4)]
        vl = float(np.mean(vals))
        history.append({'epoch': epoch, 'train_velocity_mse': tot / len(idx), 'val_velocity_mse': vl})
        if vl < best - 1e-6:
            best, wait = vl, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    torch.save({'state_dict': net.state_dict(), 'model_type': 'conditional_latent_flow_matching',
                'latent_dim': mu_t.shape[1], 'width': width, 'latent_center': center, 'latent_spread': spread,
                'supported_stages': sorted(set(yt.tolist())), 'history': history,
                'cvae_sha256': _hash_file(cvae_path),
                'method': 'rectified linear probability path; Euler sampling; CVAE latent decoder; '
                          'entrenado sobre muestras del posterior agregado de todos los recortes de train'},
               out_path)
    return history


def train_latent_realnvp(model, data, cvae_path: Path, out_path: Path, epochs: int = 300,
                         batch: int = 256, lr: float = 5e-4, layers: int = 8, width: int = 192,
                         patience: int = 40):
    seed_all()
    gen = torch.Generator().manual_seed(7)
    mu_t, lv_t, mu_v, lv_v, center, spread = _latent_sets(model, data)
    yt, yv = data['train']['y'], data['val']['y']
    zv = _posterior(mu_v, lv_v, center, spread, torch.Generator().manual_seed(11))
    net = ConditionalRealNVP(mu_t.shape[1], layers, width)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    history, best, state, wait = [], float('inf'), None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        idx = balanced_indices(yt, gen)
        zt = _posterior(mu_t, lv_t, center, spread, gen)
        tot = 0.0
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            loss = net(zt[b], yt[b]).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
            tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            val_nll = net(zv, yv)
        vl = float(val_nll.mean())
        history.append({'epoch': epoch, 'train_nll': tot / len(idx), 'val_nll': vl})
        if vl < best - 1e-6:
            best, wait = vl, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        scores = net(zv, yv).numpy()
    stages = yv.numpy()
    torch.save({'state_dict': net.state_dict(), 'model_type': 'conditional_realnvp',
                'latent_dim': mu_t.shape[1], 'layers': layers, 'width': width,
                'latent_center': center, 'latent_spread': spread,
                'threshold_global': float(np.quantile(scores, .95)),
                'threshold_by_stage': {str(i): float(np.quantile(scores[stages == i], .95))
                                       for i in range(4) if (stages == i).sum() >= 8},
                'supported_stages': sorted(set(yt.tolist())), 'calibration_n': len(scores),
                'history': history, 'cvae_sha256': _hash_file(cvae_path),
                'calibration_method': 'p95 NLL en latentes de validación (todos los recortes)'}, out_path)
    return history


@torch.no_grad()
def sample_latents(kind: str, y: torch.Tensor, latent_dim: int, seed: int, bundle=None, steps: int = 50):
    """kind: 'prior' (N(0,I)), 'fm' (Flow Matching) o 'realnvp' (flujo invertido)."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((len(y), latent_dim), generator=gen)
    if kind == 'prior':
        return z
    net, ckpt = bundle
    net.eval()
    if kind == 'fm':
        for k in range(steps):
            t = torch.full((len(y), 1), (k + .5) / steps)
            z = z + net(z, t, y) / steps
    elif kind == 'realnvp':
        z = net.sample(z, y)
    else:
        raise ValueError(kind)
    return z * ckpt['latent_spread'] + ckpt['latent_center']


def load_latent_model(path: Path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['model_type'] == 'conditional_realnvp':
        net = ConditionalRealNVP(int(ckpt['latent_dim']), int(ckpt['layers']), int(ckpt['width']))
    else:
        net = LatentFlowMatching(int(ckpt['latent_dim']), int(ckpt['width']))
    net.load_state_dict(ckpt['state_dict']); net.eval()
    return net, ckpt


# ----------------------------------------------------------------------------
# Métricas generativas: FID y KID
# ----------------------------------------------------------------------------
_INCEPTION = None


@torch.no_grad()
def inception_features(x: torch.Tensor, batch: int = 64) -> np.ndarray:
    """Activaciones pool (2048) de Inception-v3 de torchvision (ImageNet).

    No es la red de pytorch-fid: los valores sirven para comparar modelos de
    este proyecto entre sí, no contra cifras publicadas.
    """
    global _INCEPTION
    if _INCEPTION is None:
        from torchvision.models import inception_v3, Inception_V3_Weights
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        net.fc = nn.Identity(); net.eval()
        _INCEPTION = net
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(x), batch):
        b = F.interpolate(x[i:i + batch].float() / 255, size=(299, 299), mode='bilinear', align_corners=False)
        feats.append(_INCEPTION((b - mean) / std).numpy())
    return np.concatenate(feats).astype(np.float64)


def fid_score(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1.dot(s2))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kid_score(a: np.ndarray, b: np.ndarray, subsets: int = 30, size: int = 500, seed: int = 0):
    """KID (MMD² insesgado, núcleo polinómico cúbico). Devuelve (media, desviación)×1000."""
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    m = min(size, len(a), len(b))
    if m < 4:
        return float('nan'), float('nan')
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals) * 1000), float(np.std(vals) * 1000)


# ----------------------------------------------------------------------------
# Experimento de utilidad: clasificador de madurez
# ----------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, prev = [], 3
        for ch in (32, 64, 128, 128):
            layers += [nn.Conv2d(prev, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            prev = ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(prev, 4))

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


def to64(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.interpolate(x[i:i + 512].float() / 255, size=(64, 64), mode='area')
                      for i in range(0, len(x), 512)])


def classic_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Aumento clásico: volteos, rotaciones de 90° y brillo ±15 %."""
    x = x.clone()
    flip = torch.rand(len(x), generator=gen) < 0.5
    x[flip] = x[flip].flip(-1)
    flip = torch.rand(len(x), generator=gen) < 0.5
    x[flip] = x[flip].flip(-2)
    k = int(torch.randint(0, 4, (1,), generator=gen))
    x = torch.rot90(x, k, (2, 3))
    gain = 0.85 + 0.30 * torch.rand((len(x), 1, 1, 1), generator=gen)
    return (x * gain).clamp(0, 1)


def train_classifier(x, y, augment: bool, seed: int, epochs: int = 12, batch: int = 128, lr: float = 2e-3):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = SmallCNN()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(x) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x), generator=gen)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb = classic_augment(x[b], gen) if augment else x[b]
            loss = F.cross_entropy(net(xb), y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, x, batch: int = 512):
    return torch.cat([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


def class_metrics(pred, y):
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    pred, y = pred.numpy(), y.numpy()
    rec = recall_score(y, pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    return {'accuracy': float(accuracy_score(y, pred)),
            'f1_macro': float(f1_score(y, pred, labels=[0, 1, 2, 3], average='macro', zero_division=0)),
            'recall_sobremaduro': float(rec[SOBRE])}


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def _grid(ax, images: torch.Tensor, cols: int):
    """Mosaico de imágenes uint8 N×3×H×W."""
    n, _, h, w = images.shape
    rows = math.ceil(n / cols)
    canvas = np.full((rows * h, cols * w, 3), 255, dtype=np.uint8)
    for k in range(n):
        r, c = divmod(k, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = images[k].permute(1, 2, 0).numpy()
    ax.imshow(canvas); ax.set_xticks([]); ax.set_yticks([])


def make_figures(data, best_path: Path, fm_path: Path, nvp_path: Path, metrics: dict, quick: bool):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    model, ckpt, _ = load_cvae(best_path, device=torch.device('cpu'))
    fm, nvp = load_latent_model(fm_path), load_latent_model(nvp_path)
    ld = model.latent_dim
    rng = np.random.default_rng(3)

    # 1. Reales vs muestreadores, por etapa
    n = 6
    fig, axes = plt.subplots(4, 4, figsize=(15, 10.4))
    titles = ['Recortes reales', 'CVAE · prior N(0,I)', 'CVAE + RealNVP', 'CVAE + Flow Matching']
    for s, stage in enumerate(STAGES):
        y = torch.full((n,), s, dtype=torch.long)
        pool = torch.nonzero(data['train']['y'] == s).flatten().numpy()
        real = data['train']['x'][rng.choice(pool, n, replace=False)]
        sets = [real] + [decode_all(model, sample_latents(k, y, ld, 100 + s, b), y)
                         for k, b in (('prior', None), ('realnvp', nvp), ('fm', fm))]
        for c, imgs in enumerate(sets):
            _grid(axes[s, c], imgs, n)
            if s == 0:
                axes[s, c].set_title(titles[c], fontsize=12)
        axes[s, 0].set_ylabel(stage.title(), fontsize=12)
    fig.suptitle('Generación condicionada por madurez: reales frente a tres formas de muestrear el latente', fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / 'fig_muestras_por_etapa.png', dpi=130); plt.close(fig)

    # 2. Reconstrucciones: CVAE anterior vs nuevo
    idx = torch.from_numpy(np.concatenate([rng.choice(torch.nonzero(data['test']['y'] == s).flatten().numpy(),
                                                      3 if s != SOBRE else 3, replace=False) for s in range(4)]))
    x, y = data['test']['x'][idx], data['test']['y'][idx]
    rows = [('Real (test)', x)]
    old_path = MODELS / 'cvae_madurez.pt'
    if old_path.is_file():
        old, _, _ = load_cvae(old_path, device=torch.device('cpu'))
        rows.append(('CVAE anterior\n(125 recortes)', decode_all(old, encode_all(old, x, y)[0], y)))
    rows.append((f'CVAE nuevo\n({len(data["train"]["x"])} recortes)', decode_all(model, encode_all(model, x, y)[0], y)))
    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 1.45 * len(rows) + .4))
    for ax, (name, imgs) in zip(axes, rows):
        _grid(ax, imgs, len(idx)); ax.set_ylabel(name, fontsize=10, rotation=0, ha='right', va='center')
    fig.suptitle('Reconstrucción de recortes de test no vistos', fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / 'fig_reconstrucciones.png', dpi=130); plt.close(fig)

    # 3. Mismo latente, cuatro condiciones de madurez (edición contrafactual)
    pick = torch.from_numpy(rng.choice(len(data['test']['x']), 6, replace=False))
    x, y = data['test']['x'][pick], data['test']['y'][pick]
    mu, _ = encode_all(model, x, y)
    fig, axes = plt.subplots(1, 5, figsize=(13, 7.6), gridspec_kw={'wspace': .05})
    _grid(axes[0], x, 1); axes[0].set_title('Real', fontsize=11)
    for s, stage in enumerate(STAGES):
        _grid(axes[s + 1], decode_all(model, mu, torch.full((len(mu),), s, dtype=torch.long)), 1)
        axes[s + 1].set_title(f'→ {stage}', fontsize=11)
    fig.suptitle('Mismo código latente decodificado con cada condición de madurez\n(imagen sintética; no es la evolución real del fruto)', fontsize=12)
    fig.savefig(OUT / 'fig_condicion_madurez.png', dpi=130, bbox_inches='tight'); plt.close(fig)

    # 4. Interpolación latente entre dos frutos reales
    steps = 9
    rows = []
    for s in (STAGES.index('inmaduro'), STAGES.index('maduro')):
        pool = torch.nonzero(data['test']['y'] == s).flatten().numpy()
        a, b = rng.choice(pool, 2, replace=False)
        ys = torch.tensor([s, s])
        mu, _ = encode_all(model, data['test']['x'][[a, b]], ys)
        alphas = torch.linspace(0, 1, steps)[:, None]
        z = (1 - alphas) * mu[0] + alphas * mu[1]
        rows.append(decode_all(model, z, torch.full((steps,), s, dtype=torch.long)))
    fig, axes = plt.subplots(2, 1, figsize=(13, 3.3))
    for ax, imgs, name in zip(axes, rows, ('Inmaduro', 'Maduro')):
        _grid(ax, imgs, steps); ax.set_ylabel(name, fontsize=11)
    fig.suptitle('Interpolación lineal en el espacio latente entre dos frutos reales de test', fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / 'fig_interpolacion.png', dpi=130); plt.close(fig)

    # 5. Curvas de entrenamiento
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for beta in BETAS:
        p = MODELS / f'gen_cvae_beta{beta:g}.pt'
        if p.is_file():
            h = torch.load(p, map_location='cpu', weights_only=True)['history']
            axes[0].plot([r['epoch'] for r in h], [r['val_mse'] for r in h], label=f'β={beta:g}')
    axes[0].set_title('CVAE: MSE de reconstrucción en validación'); axes[0].set_xlabel('época'); axes[0].legend()
    h = fm[1]['history']
    axes[1].plot([r['epoch'] for r in h], [r['train_velocity_mse'] for r in h], label='train')
    axes[1].plot([r['epoch'] for r in h], [r['val_velocity_mse'] for r in h], label='validación')
    axes[1].set_title('Flow Matching: error de velocidad'); axes[1].set_xlabel('época'); axes[1].legend()
    h = nvp[1]['history']
    axes[2].plot([r['epoch'] for r in h], [r['train_nll'] for r in h], label='train')
    axes[2].plot([r['epoch'] for r in h], [r['val_nll'] for r in h], label='validación')
    axes[2].set_title('RealNVP: log-verosimilitud negativa'); axes[2].set_xlabel('época'); axes[2].legend()
    fig.tight_layout(); fig.savefig(OUT / 'fig_curvas.png', dpi=130); plt.close(fig)

    # 6. FID por modelo
    table = metrics.get('calidad_generativa', {})
    if table:
        names = list(table)
        fig, ax = plt.subplots(figsize=(11, 0.42 * len(names) + 1.4))
        vals = [table[k]['fid'] for k in names]
        ax.barh(names[::-1], vals[::-1], color='#3d6fb6')
        for i, v in enumerate(vals[::-1]):
            ax.text(v, i, f' {v:.1f}', va='center', fontsize=9)
        ax.set_xlabel('FID frente a recortes reales de val+test (menor es mejor)')
        fig.tight_layout(); fig.savefig(OUT / 'fig_fid.png', dpi=130); plt.close(fig)

    # 7. Utilidad de sintéticos
    util = metrics.get('utilidad_sinteticos', {}).get('regimenes', {})
    if util:
        names = list(util)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        for ax, key, title in ((axes[0], 'f1_macro', 'F1 macro'), (axes[1], 'recall_sobremaduro', 'Recall de sobremaduro')):
            means = [util[k]['val_test'][key]['media'] for k in names]
            stds = [util[k]['val_test'][key]['desv'] for k in names]
            ax.bar(range(len(names)), means, yerr=stds, capsize=4, color='#3d6fb6')
            ax.set_xticks(range(len(names))); ax.set_xticklabels([k.replace(' + ', '\n+ ') for k in names], fontsize=8)
            ax.set_title(f'{title} en recortes reales de val+test'); ax.set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(OUT / 'fig_utilidad.png', dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------
# Orquestación
# ----------------------------------------------------------------------------
def _save(metrics: dict):
    OUT.mkdir(exist_ok=True)
    (OUT / 'metricas_generativas.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--quick', action='store_true', help='prueba de integridad con pocos datos y épocas')
    parser.add_argument('--force', action='store_true', help='reentrena aunque existan checkpoints')
    args = parser.parse_args()
    global MODELS, OUT
    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = load_data()
    if args.quick:
        MODELS, OUT = ROOT / 'models/_quick', ROOT / 'resultados_generativos/_quick'
        keep = torch.Generator().manual_seed(0)
        for split, n in (('train', 600), ('val', 300), ('test', 300)):
            d = data[split]
            sob = torch.nonzero(d['y'] == SOBRE).flatten()
            idx = torch.unique(torch.cat([torch.randperm(len(d['y']), generator=keep)[:n], sob]))
            data[split] = {k: v[idx] for k, v in d.items()}
    MODELS.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    cv_epochs, lat_epochs, n_gen, seeds, clf_epochs = (2, 8, 200, (0,), 2) if args.quick else (25, 300, 1000, (0, 1, 2), 10)
    betas = BETAS[:2] if args.quick else BETAS
    metrics_path = OUT / 'metricas_generativas.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8')) if metrics_path.is_file() and not args.force else {}
    metrics['datos'] = {s: {'recortes': int(len(data[s]['y'])),
                            'por_etapa': {st: int((data[s]['y'] == i).sum()) for i, st in enumerate(STAGES)}}
                        for s in ('train', 'val', 'test')}

    # --- 1. CVAE por beta + priors aprendidos ---------------------------------
    for beta in betas:
        cv = MODELS / f'gen_cvae_beta{beta:g}.pt'
        if args.force or not cv.is_file():
            log(f'Entrenando CVAE con todos los recortes, beta={beta:g}')
            train_cvae_all(data, cv, beta, True, epochs=cv_epochs)
        model, _, _ = load_cvae(cv, device=torch.device('cpu'))
        for name, fn in (('fm', train_latent_fm), ('realnvp', train_latent_realnvp)):
            p = MODELS / f'gen_{name}_beta{beta:g}.pt'
            if args.force or not p.is_file() or torch.load(p, map_location='cpu', weights_only=True)['cvae_sha256'] != _hash_file(cv):
                log(f'Entrenando {name} sobre latentes (beta={beta:g})')
                h = fn(model, data, cv, p, epochs=lat_epochs)
                log(f'  {name}: {len(h)} épocas, última {h[-1]}')
    abl_beta = betas[1]
    unc = MODELS / f'gen_vae_sin_condicion_beta{abl_beta:g}.pt'
    if args.force or not unc.is_file():
        log('Entrenando VAE sin condición (ablación)')
        train_cvae_all(data, unc, abl_beta, False, epochs=cv_epochs)

    # --- 2. Métricas generativas ----------------------------------------------
    ref_x = torch.cat([data['val']['x'], data['test']['x']])
    ref_y = torch.cat([data['val']['y'], data['test']['y']])
    g = torch.Generator().manual_seed(5)
    sub = torch.randperm(len(ref_y), generator=g)[:n_gen]
    gen_y = ref_y[sub]
    if 'calidad_generativa' not in metrics:
        log('Extrayendo activaciones Inception de recortes reales...')
        f_ref = inception_features(ref_x)
        # Subconjunto de train (todas las sobremaduras incluidas) para el piso real y el KID por etapa
        tr_keep = torch.unique(torch.cat([torch.randperm(len(data['train']['y']), generator=g)[:max(n_gen, 1500)],
                                          torch.nonzero(data['train']['y'] == SOBRE).flatten()]))
        f_train = inception_features(data['train']['x'][tr_keep])
        quality, elbo = {}, {}

        def score(name, images):
            f = inception_features(images)
            k, ks = kid_score(f, f_ref)
            quality[name] = {'fid': fid_score(f, f_ref), 'kid_x1000': k, 'kid_desv': ks, 'n': int(len(images))}
            log(f'  {name}: FID={quality[name]["fid"]:.2f} KID×1000={k:.2f}±{ks:.2f}')
            return f

        tsub = torch.randperm(len(f_train), generator=g)[:n_gen].numpy()
        k, ks = kid_score(f_train[tsub], f_ref)
        quality['Reales de train (piso de referencia)'] = {'fid': fid_score(f_train[tsub], f_ref), 'kid_x1000': k,
                                                           'kid_desv': ks, 'n': int(len(tsub))}
        log(f'  piso real: {quality["Reales de train (piso de referencia)"]}')
        old = MODELS.parent / 'cvae_madurez.pt' if args.quick else MODELS / 'cvae_madurez.pt'
        if old.is_file():
            om, _, _ = load_cvae(old, device=torch.device('cpu'))
            score('CVAE anterior (125 recortes) · prior', decode_all(om, sample_latents('prior', gen_y, om.latent_dim, 21), gen_y))
            score('CVAE anterior (125 recortes) · reconstrucción', decode_all(om, encode_all(om, ref_x[sub], gen_y)[0], gen_y))
            vm, vk = evaluate_elbo(om, data['test']['x'], data['test']['y'])
            elbo['CVAE anterior (125 recortes)'] = {'mse_test': float(vm.mean()), 'kl_test': float(vk.mean())}
        um, _, _ = load_cvae(unc, device=torch.device('cpu'))
        score(f'VAE sin condición β={abl_beta:g} · prior', decode_all(um, sample_latents('prior', gen_y, um.latent_dim, 21), gen_y))
        vm, vk = evaluate_elbo(um, data['test']['x'], data['test']['y'])
        elbo[f'VAE sin condición β={abl_beta:g}'] = {'mse_test': float(vm.mean()), 'kl_test': float(vk.mean())}
        for beta in betas:
            cv = MODELS / f'gen_cvae_beta{beta:g}.pt'
            m, _, _ = load_cvae(cv, device=torch.device('cpu'))
            vm, vk = evaluate_elbo(m, data['test']['x'], data['test']['y'])
            per = {st: float(vm[data['test']['y'] == i].mean()) for i, st in enumerate(STAGES)}
            elbo[f'CVAE β={beta:g}'] = {'mse_test': float(vm.mean()), 'kl_test': float(vk.mean()), 'mse_por_etapa': per}
            score(f'CVAE β={beta:g} · reconstrucción', decode_all(m, encode_all(m, ref_x[sub], gen_y)[0], gen_y))
            score(f'CVAE β={beta:g} · prior', decode_all(m, sample_latents('prior', gen_y, m.latent_dim, 21), gen_y))
            for kind in ('realnvp', 'fm'):
                bundle = load_latent_model(MODELS / f'gen_{kind}_beta{beta:g}.pt')
                label = 'RealNVP' if kind == 'realnvp' else 'Flow Matching'
                score(f'CVAE β={beta:g} · {label}', decode_all(m, sample_latents(kind, gen_y, m.latent_dim, 21, bundle), gen_y))
        best_beta = min(betas, key=lambda b: quality[f'CVAE β={b:g} · Flow Matching']['kid_x1000'])
        metrics.update({'calidad_generativa': quality, 'reconstruccion_test': elbo, 'beta_seleccionado': best_beta,
                        'criterio_seleccion': 'menor KID de las muestras de Flow Matching frente a val+test',
                        'referencia': f'{len(ref_y)} recortes reales de val+test; {n_gen} imágenes por conjunto generado, '
                                      'con la misma distribución de etapas; Inception-v3 de torchvision'})
        # KID por etapa del modelo seleccionado frente a TODOS los reales de esa etapa
        m, _, _ = load_cvae(MODELS / f'gen_cvae_beta{best_beta:g}.pt', device=torch.device('cpu'))
        all_y = torch.cat([data['train']['y'][tr_keep], ref_y]); f_all = np.concatenate([f_train, f_ref])
        per_stage = {}
        n_c = 60 if args.quick else 300
        for kind, label in (('prior', 'prior'), ('realnvp', 'RealNVP'), ('fm', 'Flow Matching')):
            bundle = None if kind == 'prior' else load_latent_model(MODELS / f'gen_{kind}_beta{best_beta:g}.pt')
            per_stage[label] = {}
            for s, stage in enumerate(STAGES):
                y = torch.full((n_c,), s, dtype=torch.long)
                f = inception_features(decode_all(m, sample_latents(kind, y, m.latent_dim, 31 + s, bundle), y))
                real = f_all[(all_y == s).numpy()]
                k, ks = kid_score(f, real, size=min(n_c, len(real)))
                per_stage[label][stage] = {'kid_x1000': k, 'kid_desv': ks, 'n_reales': int(len(real))}
            log(f'  KID por etapa ({label}): {per_stage[label]}')
        metrics['kid_por_etapa'] = per_stage
        _save(metrics)
    best_beta = metrics['beta_seleccionado']
    best = MODELS / f'gen_cvae_beta{best_beta:g}.pt'
    fm_path, nvp_path = MODELS / f'gen_fm_beta{best_beta:g}.pt', MODELS / f'gen_realnvp_beta{best_beta:g}.pt'
    if not args.quick:
        import shutil
        for src, dst in ((best, 'cvae_generativo.pt'), (fm_path, 'flow_matching_generativo.pt'),
                         (nvp_path, 'realnvp_generativo.pt')):
            shutil.copyfile(src, MODELS / dst)
        best, fm_path, nvp_path = (MODELS / n for n in ('cvae_generativo.pt', 'flow_matching_generativo.pt', 'realnvp_generativo.pt'))

    # --- 3. Utilidad de los sintéticos ---------------------------------------
    if 'utilidad_sinteticos' not in metrics:
        log('Experimento de utilidad: clasificador de madurez')
        model, _, _ = load_cvae(best, device=torch.device('cpu'))
        fm = load_latent_model(fm_path)
        xt, yt = to64(data['train']['x']), data['train']['y']
        xv, yv = to64(data['val']['x']), data['val']['y']
        xs, ys = to64(data['test']['x']), data['test']['y']
        counts = torch.bincount(yt, minlength=4)
        target = int(counts.sort().values[1]) if not args.quick else int(counts.max())
        extra = max(0, target - int(counts[SOBRE]))
        y_extra = torch.full((extra,), SOBRE, dtype=torch.long)
        synth = to64(decode_all(model, sample_latents('fm', y_extra, model.latent_dim, 77, fm), y_extra))
        sob_idx = torch.nonzero(yt == SOBRE).flatten()
        dup = sob_idx[torch.randint(0, len(sob_idx), (extra,), generator=torch.Generator().manual_seed(77))]
        regimes = {
            'Solo reales': (xt, yt, False),
            'Reales + aumento clásico': (xt, yt, True),
            'Reales + sobremuestreo + aumento clásico': (torch.cat([xt, xt[dup]]), torch.cat([yt, y_extra]), True),
            'Reales + sintéticos FM': (torch.cat([xt, synth]), torch.cat([yt, y_extra]), False),
            'Reales + sintéticos FM + aumento clásico': (torch.cat([xt, synth]), torch.cat([yt, y_extra]), True),
        }
        results, judge = {}, None
        for name, (x, y, aug) in regimes.items():
            runs = {'val': [], 'test': [], 'val_test': []}
            for seed in seeds:
                net = train_classifier(x, y, aug, seed, epochs=clf_epochs)
                pv, ps = predict(net, xv), predict(net, xs)
                runs['val'].append(class_metrics(pv, yv)); runs['test'].append(class_metrics(ps, ys))
                runs['val_test'].append(class_metrics(torch.cat([pv, ps]), torch.cat([yv, ys])))
                if name == 'Reales + aumento clásico' and seed == seeds[0]:
                    judge = net
            results[name] = {part: {k: {'media': float(np.mean([r[k] for r in rs])), 'desv': float(np.std([r[k] for r in rs]))}
                                    for k in rs[0]} for part, rs in runs.items()}
            log(f'  {name}: {results[name]["val_test"]}')
        metrics['utilidad_sinteticos'] = {
            'regimenes': results, 'semillas': list(seeds), 'sinteticos_sobremaduro_anadidos': extra,
            'sobremaduro_reales': {'train': int(counts[SOBRE]), 'val': int((yv == SOBRE).sum()), 'test': int((ys == SOBRE).sum())},
            'nota': 'Clasificador CNN pequeño (64×64) entrenado desde cero; mismas épocas y sin selección sobre test. '
                    'El recall de sobremaduro se apoya en muy pocos frutos reales.'}
        # Consistencia de la condición: ¿un clasificador entrenado con reales reconoce la etapa pedida?
        consistency = {}
        n_c = 60 if args.quick else 300
        y = torch.arange(4).repeat_interleave(n_c)
        for kind, label in (('prior', 'prior'), ('realnvp', 'RealNVP'), ('fm', 'Flow Matching')):
            bundle = None if kind == 'prior' else load_latent_model(nvp_path if kind == 'realnvp' else fm_path)
            pred = predict(judge, to64(decode_all(model, sample_latents(kind, y, model.latent_dim, 55, bundle), y)))
            consistency[label] = {'global': float((pred == y).float().mean()),
                                  **{st: float((pred[y == i] == i).float().mean()) for i, st in enumerate(STAGES)}}
        acc_real = float((predict(judge, torch.cat([xv, xs])) == torch.cat([yv, ys])).float().mean())
        metrics['consistencia_condicion'] = {'por_muestreador': consistency, 'exactitud_del_juez_en_reales': acc_real,
                                             'nota': 'Fracción de imágenes generadas que un clasificador entrenado solo con '
                                                     'reales asigna a la etapa solicitada.'}
        log(f'  consistencia: {consistency}')
        _save(metrics)

    # --- 4. Figuras -----------------------------------------------------------
    log('Generando figuras...')
    make_figures(data, best, fm_path, nvp_path, metrics, args.quick)
    _save(metrics)
    log('Listo. Resultados en', OUT)


if __name__ == '__main__':
    main()
