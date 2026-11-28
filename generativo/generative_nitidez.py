"""Generador nítido de Blueberry Vision (segunda versión del estudio generativo).

El CVAE de `generative_lab.py` produce imágenes borrosas por dos motivos:
comprime cada fruto en un vector de 48 números y se entrena con error
cuadrático, que promedia la textura. Este script cambia ambas cosas:

1. CVAE de latente ESPACIAL (8×8×12 = 768 valores) entrenado con pérdida L1,
   pérdida perceptual (VGG16, a 64×64) y, en la segunda mitad, pérdida adversaria
   (discriminador PatchGAN). La divergencia KL se mantiene con peso pequeño.
2. Flow Matching condicional sobre ese latente con una U-Net con atención,
   promedio móvil de pesos (EMA) y guía sin clasificador (classifier-free
   guidance) para reforzar la etapa pedida.
3. La misma evaluación del estudio anterior (FID, KID, consistencia de la
   condición, utilidad para sobremaduro) más una prueba de memorización.
   La selección de variantes se hace SOLO con validación.

Uso:
    python -m generativo.generative_nitidez            # ejecuta todo, reutilizando lo ya hecho
    python -m generativo.generative_nitidez --quick    # prueba rápida de integridad
    python -m generativo.generative_nitidez --bench    # mide velocidad de entrenamiento
No modifica los pesos ni las métricas del estudio anterior.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from generativo import generative_lab as gl
from nucleo.blueberry_core import STAGES, load_cvae, seed_all
from generativo.generative_lab import (SOBRE, balanced_indices, class_metrics, fid_score, inception_features,
                            kid_score, load_data, log, predict, to64, train_classifier)

ROOT = gl.ROOT
MODELS = ROOT / 'models'
OUT = ROOT / 'resultados_generativos'
FEATS = ROOT / 'data/cache/inception_feats.npz'
AE_NAME, FM_NAME, METRICS_NAME = 'nitido_autoencoder.pt', 'nitido_flow_matching.pt', 'metricas_nitidez.json'
ZC = 12            # canales del latente (8×8×12)
GUIDANCE = (1.0, 1.5, 2.5)


# ----------------------------------------------------------------------------
# Utilidades de imagen
# ----------------------------------------------------------------------------
def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    return x_uint8.float() / 127.5 - 1.0


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """Una de las 8 simetrías del cuadrado (rotaciones de 90° y volteo)."""
    x = torch.rot90(x, k % 4, (2, 3))
    return x.flip(-1) if k >= 4 else x


# ----------------------------------------------------------------------------
# Bloques
# ----------------------------------------------------------------------------
class Res(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Linear(emb, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.emb(e)[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(self.n2(h)))


class Attn(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        t = self.norm(x).flatten(2).transpose(1, 2)
        return x + self.attn(t, t, t, need_weights=False)[0].transpose(1, 2).reshape(b, c, h, w)


# ----------------------------------------------------------------------------
# 1. CVAE de latente espacial
# ----------------------------------------------------------------------------
class SpatialCVAE(nn.Module):
    """Imagen 3×128×128 en [-1, 1]  <->  latente ZC×8×8, condicionado por la etapa.

    Para que el entrenamiento sea viable en CPU, el codificador trabaja sobre la imagen
    reducida a 64×64 y el decodificador añade una última etapa ligera que sube a 128×128.
    """

    def __init__(self, zc: int = ZC, widths=(32, 64, 128, 128), hi: int = 16, emb: int = 64):
        super().__init__()
        self.zc, self.widths, self.hi, self.emb_dim = zc, tuple(widths), hi, emb
        self.stage = nn.Embedding(len(STAGES), emb)
        w = self.widths
        self.e_in = nn.Conv2d(3, w[0], 3, padding=1)
        self.e_res = nn.ModuleList([Res(w[0], w[0], emb)])
        self.e_down = nn.ModuleList()
        for a, b in zip(w[:-1], w[1:]):
            self.e_down.append(nn.Conv2d(a, b, 3, stride=2, padding=1))
            self.e_res.append(Res(b, b, emb))
        self.e_last = Res(w[-1], w[-1], emb)
        self.e_out = nn.Sequential(nn.GroupNorm(8, w[-1]), nn.SiLU(), nn.Conv2d(w[-1], 2 * zc, 3, padding=1))
        r = w[::-1] + (hi,)
        self.d_in = nn.Conv2d(zc, r[0], 3, padding=1)
        self.d_first = nn.ModuleList([Res(r[0], r[0], emb), Res(r[0], r[0], emb)])
        self.d_res = nn.ModuleList([Res(a, b, emb) for a, b in zip(r[:-1], r[1:])])
        self.d_out = nn.Sequential(nn.GroupNorm(8, r[-1]), nn.SiLU(), nn.Conv2d(r[-1], 3, 3, padding=1))

    def encode(self, x, y):
        e = self.stage(y)
        h = self.e_res[0](self.e_in(F.interpolate(x, scale_factor=0.5, mode='area')), e)
        for down, res in zip(self.e_down, self.e_res[1:]):
            h = res(down(h), e)
        mu, logvar = self.e_out(self.e_last(h, e)).chunk(2, dim=1)
        return mu, logvar.clamp(-20, 10)

    def decode(self, z, y):
        e = self.stage(y)
        h = self.d_in(z)
        for res in self.d_first:
            h = res(h, e)
        for res in self.d_res:
            h = res(F.interpolate(h, scale_factor=2.0, mode='nearest'), e)
        return self.d_out(h)

    def forward(self, x, y, sample: bool = True):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if sample else mu
        return self.decode(z, y), mu, logvar


class Perceptual(nn.Module):
    """Distancia en activaciones de VGG16 (relu1_2, relu2_2, relu3_3), al estilo LPIPS sin pesos aprendidos."""

    def __init__(self, upto: int = 16):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        net = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:upto].eval()
        for m in net:
            if isinstance(m, nn.ReLU):
                m.inplace = False
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self.taps = [i for i in (3, 8, 15) if i < upto]
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def feats(self, x):
        h, out = ((x + 1) / 2 - self.mean) / self.std, []
        for i, layer in enumerate(self.net):
            h = layer(h)
            if i in self.taps:
                out.append(F.normalize(h, dim=1))
        return out

    def forward(self, fake, real):
        fake, real = (F.interpolate(v, scale_factor=0.5, mode='area') for v in (fake, real))   # 64×64: 4 veces más barato
        with torch.no_grad():
            fr = self.feats(real)
        return sum((a - b).pow(2).sum(1).mean() for a, b in zip(self.feats(fake), fr))


class PatchD(nn.Module):
    def __init__(self, ch: int = 48):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, ch, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 4, 1, 3, 1, 1)))

    def forward(self, x):
        return self.net(x)


def _shift(x: torch.Tensor, dx: int, dy: int, pad: int = 8) -> torch.Tensor:
    """Traslación con relleno negro (aumento para el discriminador; fondo de los recortes = negro)."""
    p = F.pad(x, (pad, pad, pad, pad), value=-1.0)
    return p[:, :, dy:dy + x.shape[2], dx:dx + x.shape[3]]


def kl_sum(mu, logvar):
    return 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).flatten(1).sum(1).mean()


def save_ae(ae: SpatialCVAE, path: Path, history: list, extra: dict | None = None):
    torch.save({'model_type': 'SpatialCVAE', 'state_dict': ae.state_dict(), 'zc': ae.zc, 'widths': list(ae.widths), 'hi': ae.hi,
                'emb': ae.emb_dim, 'stages': list(STAGES), 'history': history, **(extra or {})}, path)


def load_ae(path: Path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    ae = SpatialCVAE(ck['zc'], ck['widths'], ck['hi'], ck['emb'])
    ae.load_state_dict(ck['state_dict']); ae.eval()
    return ae, ck


@torch.no_grad()
def ae_encode(ae, x_uint8, y, batch: int = 128, k: int = 0):
    mus, lvs = [], []
    for i in range(0, len(x_uint8), batch):
        mu, lv = ae.encode(dihedral(to_float(x_uint8[i:i + batch]), k), y[i:i + batch])
        mus.append(mu); lvs.append(lv)
    return torch.cat(mus), torch.cat(lvs)


@torch.no_grad()
def ae_decode(ae, z, y, batch: int = 128) -> torch.Tensor:
    return torch.cat([to_uint8(ae.decode(z[i:i + batch], y[i:i + batch])) for i in range(0, len(z), batch)])


def train_autoencoder(data, out_path: Path, epochs: int, gan_start: int, batch: int = 16, lr: float = 2e-4,
                      perc_w: float = 1.0, kl_w: float = 1e-6, adv_w: float = 0.1, max_batches: int | None = None):
    seed_all()
    gen = torch.Generator().manual_seed(42)
    xt, yt = data['train']['x'], data['train']['y']
    xv, yv = data['val']['x'][:512], data['val']['y'][:512]
    ae, disc, perc = SpatialCVAE(), PatchD(), Perceptual()
    opt_g = torch.optim.Adam(ae.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.9))
    history, pre_gan = [], out_path.with_name(out_path.stem + '_sin_gan.pt')
    partial = out_path.with_name(out_path.stem + '_parcial.pt')
    start = 0
    if partial.is_file():  # reanudar
        ck = torch.load(partial, map_location='cpu', weights_only=False)
        ae.load_state_dict(ck['state_dict']); disc.load_state_dict(ck['disc']); opt_g.load_state_dict(ck['opt_g'])
        opt_d.load_state_dict(ck['opt_d']); history = ck['history']; start = len(history)
        log(f'  Reanudando autoencoder desde la época {start + 1}')
    for epoch in range(start, epochs):
        t0 = time.time()
        use_gan = epoch >= gan_start
        if use_gan and epoch == gan_start:
            save_ae(ae, pre_gan, history)
        ae.train(); disc.train()
        idx = balanced_indices(yt, gen)
        tot = {'l1': 0.0, 'perc': 0.0, 'kl': 0.0, 'g': 0.0, 'd': 0.0}; n = 0
        for bi, i in enumerate(range(0, len(idx), batch)):
            if max_batches and bi >= max_batches:
                break
            b = idx[i:i + batch]
            x = dihedral(to_float(xt[b]), int(torch.randint(0, 8, (1,), generator=gen)))
            y = yt[b]
            recon, mu, lv = ae(x, y)
            l1, p, kl = (recon - x).abs().mean(), perc(recon, x), kl_sum(mu, lv)
            loss = l1 + perc_w * p + kl_w * kl
            dx, dy = (int(v) for v in torch.randint(0, 17, (2,), generator=gen))
            if use_gan:
                for q in disc.parameters():
                    q.requires_grad_(False)
                g = -disc(_shift(recon, dx, dy)).mean()
                loss = loss + adv_w * g
                tot['g'] += g.item()
            opt_g.zero_grad(set_to_none=True); loss.backward(); opt_g.step()
            if use_gan:
                for q in disc.parameters():
                    q.requires_grad_(True)
                d = (F.relu(1 - disc(_shift(x, dx, dy))).mean() + F.relu(1 + disc(_shift(recon.detach(), dx, dy))).mean())
                opt_d.zero_grad(set_to_none=True); d.backward(); opt_d.step()
                tot['d'] += d.item()
            tot['l1'] += l1.item(); tot['perc'] += p.item(); tot['kl'] += kl.item(); n += 1
        ae.eval()
        with torch.no_grad():
            vl1 = vp = vkl = 0.0; m = 0
            for i in range(0, len(xv), 64):
                x, y = to_float(xv[i:i + 64]), yv[i:i + 64]
                recon, mu, lv = ae(x, y, sample=False)
                vl1 += (recon - x).abs().mean().item(); vp += perc(recon, x).item(); vkl += kl_sum(mu, lv).item(); m += 1
        row = {'epoch': epoch + 1, 'gan': use_gan, **{f'train_{k}': v / max(n, 1) for k, v in tot.items()},
               'val_l1': vl1 / m, 'val_perc': vp / m, 'val_kl': vkl / m}
        history.append(row)
        log(f"  AE época {epoch + 1:02d}{' +GAN' if use_gan else ''}: l1={row['train_l1']:.4f} perc={row['train_perc']:.4f} "
            f"val_l1={row['val_l1']:.4f} val_perc={row['val_perc']:.4f} val_kl={row['val_kl']:.0f} "
            f"d={row['train_d']:.3f} ({time.time() - t0:.0f}s)")
        torch.save({'state_dict': ae.state_dict(), 'disc': disc.state_dict(), 'opt_g': opt_g.state_dict(),
                    'opt_d': opt_d.state_dict(), 'history': history}, partial)
    save_ae(ae, out_path, history, {'perc_w': perc_w, 'kl_w': kl_w, 'adv_w': adv_w, 'gan_start': gan_start,
                                    'training_data': f'{len(yt)} recortes de train (todas las etapas)'})
    partial.unlink(missing_ok=True)
    return history


# ----------------------------------------------------------------------------
# 2. Flow Matching condicional sobre el latente espacial
# ----------------------------------------------------------------------------
class LatentUNet(nn.Module):
    """Campo de velocidad v(z_t, t, etapa) para latentes ZC×8×8. La clase 4 es «sin condición»."""

    def __init__(self, zc: int = ZC, ch: int = 128, emb: int = 256):
        super().__init__()
        self.zc, self.ch, self.emb_dim = zc, ch, emb
        self.t_mlp = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.y_emb = nn.Embedding(len(STAGES) + 1, emb)
        self.inp = nn.Conv2d(zc, ch, 3, padding=1)
        self.d1, self.a1, self.d2, self.a2 = Res(ch, ch, emb), Attn(ch), Res(ch, ch, emb), Attn(ch)
        self.down = nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1)
        self.m1, self.ma, self.m2, self.mb, self.m3 = (Res(2 * ch, 2 * ch, emb), Attn(2 * ch), Res(2 * ch, 2 * ch, emb),
                                                       Attn(2 * ch), Res(2 * ch, 2 * ch, emb))
        self.up = nn.Conv2d(2 * ch, ch, 3, padding=1)
        self.u1, self.ua, self.u2, self.ub = Res(2 * ch, ch, emb), Attn(ch), Res(2 * ch, ch, emb), Attn(ch)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, zc, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, t, y):
        half = self.ch // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half) / half)
        ang = t[:, None] * 1000.0 * freqs[None]
        e = self.t_mlp(torch.cat([ang.sin(), ang.cos()], 1)) + self.y_emb(y)
        h0 = self.inp(z)
        h1 = self.a1(self.d1(h0, e))
        h2 = self.a2(self.d2(h1, e))
        m = self.m3(self.mb(self.m2(self.ma(self.m1(self.down(h2), e)), e)), e)
        u = self.up(F.interpolate(m, scale_factor=2.0, mode='nearest'))
        u = self.ua(self.u1(torch.cat([u, h2], 1), e))
        u = self.ub(self.u2(torch.cat([u, h1], 1), e))
        return self.out(u)


def load_fm(path: Path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = LatentUNet(ck['zc'], ck['ch'], ck['emb'])
    net.load_state_dict(ck['state_dict']); net.eval()
    return net, ck


@torch.no_grad()
def sample_fm(net: LatentUNet, ck: dict, y: torch.Tensor, seed: int, guidance: float = 1.0, steps: int = 50,
              batch: int = 250) -> torch.Tensor:
    """Integra dz/dt = v desde ruido (t=0) hasta el latente (t=1) con Euler. Devuelve latentes ya desescalados."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((len(y), net.zc, 8, 8), generator=gen)
    null = torch.full_like(y, len(STAGES))
    out = []
    for i in range(0, len(y), batch):
        zb, yb, nb = z[i:i + batch], y[i:i + batch], null[i:i + batch]
        for s in range(steps):
            t = torch.full((len(zb),), s / steps)
            v = net(zb, t, yb)
            if guidance != 1.0:
                vu = net(zb, t, nb)
                v = vu + guidance * (v - vu)
            zb = zb + v / steps
        out.append(zb)
    return torch.cat(out) * ck['latent_std'] + ck['latent_mean']


def generate(ae, net, ck, y, seed: int, guidance: float, steps: int = 50) -> torch.Tensor:
    """Imágenes uint8 N×3×128×128 de las etapas pedidas."""
    return ae_decode(ae, sample_fm(net, ck, y, seed, guidance, steps), y)


def train_flow(ae, data, ae_path: Path, out_path: Path, steps: int, batch: int = 128, lr: float = 3e-4,
               ch: int = 128, p_uncond: float = 0.1, ema_decay: float = 0.999, eval_every: int = 250):
    seed_all()
    gen = torch.Generator().manual_seed(7)
    xt, yt = data['train']['x'], data['train']['y']
    log('  Codificando recortes de train con sus 8 simetrías...')
    enc = [ae_encode(ae, xt, yt, k=k) for k in range(8)]
    mu, lv = torch.cat([e[0] for e in enc]), torch.cat([e[1] for e in enc])
    y_all = yt.repeat(8)
    mean = mu.mean((0, 2, 3), keepdim=True)
    std = (mu.var((0, 2, 3), keepdim=True) + lv.exp().mean((0, 2, 3), keepdim=True)).sqrt()
    vmu, vlv = ae_encode(ae, data['val']['x'], data['val']['y'])
    vz = (vmu - mean) / std
    vy = data['val']['y']
    vgen = torch.Generator().manual_seed(11)
    vt, vn = torch.rand(len(vz), generator=vgen), torch.randn(vz.shape, generator=vgen)
    weights = torch.bincount(y_all, minlength=4).float().clamp_min(1)[y_all].pow(-0.5)
    net = LatentUNet(ae.zc, ch)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    history, run, t0 = [], 0.0, time.time()
    for step in range(1, steps + 1):
        net.train()
        b = torch.multinomial(weights, batch, replacement=True, generator=gen)
        z1 = ((mu[b] + torch.randn(mu[b].shape, generator=gen) * (0.5 * lv[b]).exp()) - mean) / std
        y = y_all[b].clone()
        y[torch.rand(batch, generator=gen) < p_uncond] = len(STAGES)
        t = torch.rand(batch, generator=gen)
        z0 = torch.randn(z1.shape, generator=gen)
        tt = t[:, None, None, None]
        loss = (net((1 - tt) * z0 + tt * z1, t, y) - (z1 - z0)).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        decay = min(ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(decay).add_(pn.detach(), alpha=1 - decay)
        run += loss.item()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                vl = 0.0
                for i in range(0, len(vz), 256):
                    tt = vt[i:i + 256, None, None, None]
                    vl += (ema((1 - tt) * vn[i:i + 256] + tt * vz[i:i + 256], vt[i:i + 256], vy[i:i + 256])
                           - (vz[i:i + 256] - vn[i:i + 256])).pow(2).sum().item()
            k = eval_every if step % eval_every == 0 else (step % eval_every)
            row = {'step': step, 'train_velocity_mse': run / k, 'val_velocity_mse': vl / vz.numel()}
            history.append(row); run = 0.0
            log(f"  FM paso {step}/{steps}: train={row['train_velocity_mse']:.4f} val(EMA)={row['val_velocity_mse']:.4f} "
                f"({(time.time() - t0) / 60:.1f} min)")
            torch.save({'model_type': 'LatentUNetFlowMatching', 'state_dict': ema.state_dict(), 'zc': ae.zc, 'ch': ch,
                        'emb': net.emb_dim, 'latent_mean': mean, 'latent_std': std, 'history': history, 'steps': step,
                        'autoencoder_sha256': gl._hash_file(ae_path), 'supported_stages': list(STAGES),
                        'method': 'Flow Matching condicional (trayectoria lineal), EMA, guía sin clasificador'}, out_path)
    return history


# ----------------------------------------------------------------------------
# 3. Evaluación
# ----------------------------------------------------------------------------
def cached_features(data) -> dict:
    if FEATS.is_file():
        raw = np.load(FEATS)
        if all(len(raw[s]) == len(data[s]['y']) for s in ('train', 'val', 'test')):
            return {s: raw[s] for s in ('train', 'val', 'test')}
    log('Extrayendo activaciones Inception de todos los recortes reales (una sola vez)...')
    feats = {s: inception_features(data[s]['x']) for s in ('train', 'val', 'test')}
    np.savez_compressed(FEATS, **feats)
    return feats


def nn_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distancia euclídea de cada fila de `a` a su vecina más cercana en `b` (espacio Inception)."""
    a, b = torch.from_numpy(a).float(), torch.from_numpy(b).float()
    return torch.cat([torch.cdist(a[i:i + 256], b).min(1).values for i in range(0, len(a), 256)]).numpy()


def nearest_train(images: torch.Tensor, stage: int, data: dict | None = None):
    """Explicabilidad: para cada imagen generada, el recorte REAL de entrenamiento de la misma etapa
    más parecido (espacio Inception) y su distancia. Permite ver de qué ejemplos reales se nutre
    cada imagen sintética y detectar copias."""
    data = data or load_data()
    feats = cached_features(data)['train']
    idx = torch.nonzero(data['train']['y'] == stage).flatten()
    d = torch.cdist(torch.from_numpy(inception_features(images)).float(), torch.from_numpy(feats[idx.numpy()]).float())
    dist, j = d.min(1)
    return data['train']['x'][idx[j]], dist.numpy()


def _save(metrics: dict):
    (OUT / METRICS_NAME).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')


def _grid(images: torch.Tensor, cols: int) -> np.ndarray:
    images = images[: (len(images) // cols) * cols]
    rows = [torch.cat(list(images[r:r + cols]), dim=2) for r in range(0, len(images), cols)]
    return torch.cat(rows, dim=1).permute(1, 2, 0).numpy()


def make_figures(data, ae, net, ck, metrics, old, guidance: float):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = 6
    # --- muestras por etapa: reales / generador anterior / generador nítido
    fig, axes = plt.subplots(4, 3, figsize=(15, 9.2))
    for s, stage in enumerate(STAGES):
        y = torch.full((cols,), s, dtype=torch.long)
        real = data['test']['x'][data['test']['y'] == s]
        if len(real) < cols:
            real = torch.cat([real, data['val']['x'][data['val']['y'] == s]])
        panels = [real[:cols], None, generate(ae, net, ck, y, 100 + s, guidance)]
        if old:
            om, bundle = old
            panels[1] = gl.decode_all(om, gl.sample_latents('fm', y, om.latent_dim, 100 + s, bundle), y)
        for c, (img, title) in enumerate(zip(panels, ('Recortes reales', 'Generador anterior (CVAE vectorial + FM)',
                                                      'Generador nítido (CVAE espacial + FM)'))):
            ax = axes[s, c]
            if img is not None:
                ax.imshow(_grid(img, cols))
            ax.set_xticks([]); ax.set_yticks([])
            if s == 0:
                ax.set_title(title, fontsize=12)
            if c == 0:
                ax.set_ylabel(stage.capitalize(), fontsize=12)
    fig.suptitle('Generación condicionada por madurez: antes y después', fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / 'fig_nitidez_muestras.png', dpi=130); plt.close(fig)

    # --- una fila más grande por etapa solo con el generador nítido
    fig, axes = plt.subplots(4, 1, figsize=(13, 9.6))
    for s, stage in enumerate(STAGES):
        y = torch.full((10,), s, dtype=torch.long)
        axes[s].imshow(_grid(generate(ae, net, ck, y, 300 + s, guidance), 10))
        axes[s].set_xticks([]); axes[s].set_yticks([]); axes[s].set_ylabel(stage.capitalize(), fontsize=12)
    fig.suptitle('Frutos generados por el modelo nítido (ninguno es una fotografía real)', fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / 'fig_nitidez_galeria.png', dpi=130); plt.close(fig)

    # --- reconstrucciones
    pick = torch.cat([torch.nonzero(data['test']['y'] == s).flatten()[:3] for s in range(4)])
    x, y = data['test']['x'][pick], data['test']['y'][pick]
    rows = [('Real (test)', x)]
    if old:
        rows.append(('CVAE anterior\n(vector de 48)', gl.decode_all(old[0], gl.encode_all(old[0], x, y)[0], y)))
    rows.append(('CVAE nítido\n(latente 8×8×12)', ae_decode(ae, ae_encode(ae, x, y)[0], y)))
    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 2.1 * len(rows)))
    for ax, (label, img) in zip(axes, rows):
        ax.imshow(_grid(img, len(pick))); ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=10)
    fig.suptitle('Reconstrucción de recortes de test no vistos', fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / 'fig_nitidez_reconstrucciones.png', dpi=130); plt.close(fig)

    # --- memorización: generados de sobremaduro y su vecino real más cercano de train
    mem = metrics.get('vecinos_sobremaduro_train')
    if mem and (OUT / 'nitidez_vecinos_generados.npy').is_file():
        fig, axes = plt.subplots(2, 1, figsize=(13, 3.6))
        axes[0].imshow(_grid(torch.from_numpy(np.load(OUT / 'nitidez_vecinos_generados.npy')), 8))
        axes[1].imshow(_grid(data['train']['x'][torch.tensor(mem)], 8))
        for ax, label in zip(axes, ('Generado', 'Real de train\nmás parecido')):
            ax.set_xticks([]); ax.set_yticks([]); ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=10)
        fig.suptitle('Sobremaduro: cada generado frente a su vecino real más cercano (espacio Inception)', fontsize=12)
        fig.tight_layout(); fig.savefig(OUT / 'fig_nitidez_vecinos.png', dpi=130); plt.close(fig)

    # --- curvas
    ae_h, fm_h = metrics['historial']['autoencoder'], metrics['historial']['flow_matching']
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    ep = [h['epoch'] for h in ae_h]
    axes[0].plot(ep, [h['val_l1'] for h in ae_h]); axes[0].set_title('CVAE nítido: L1 en validación')
    axes[1].plot(ep, [h['val_perc'] for h in ae_h]); axes[1].set_title('CVAE nítido: pérdida perceptual en validación')
    g0 = next((h['epoch'] for h in ae_h if h['gan']), None)
    for ax in axes[:2]:
        ax.set_xlabel('época')
        if g0:
            ax.axvline(g0 - 0.5, color='gray', ls='--', lw=1); ax.text(g0 - 0.4, ax.get_ylim()[1], ' +GAN', va='top', fontsize=8)
    st = [h['step'] for h in fm_h]
    axes[2].plot(st, [h['train_velocity_mse'] for h in fm_h], label='train')
    axes[2].plot(st, [h['val_velocity_mse'] for h in fm_h], label='validación (EMA)')
    axes[2].set_title('Flow Matching: error de velocidad'); axes[2].set_xlabel('paso'); axes[2].legend()
    fig.tight_layout(); fig.savefig(OUT / 'fig_nitidez_curvas.png', dpi=130); plt.close(fig)

    # --- comparación de FID / KID
    q = metrics['calidad_generativa']
    names = list(q)
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.42 * len(names) + 1.6))
    for ax, key, title in zip(axes, ('fid', 'kid_x1000'), ('FID (menor es mejor)', 'KID×1000 (menor es mejor)')):
        vals = [q[n][key] for n in names]
        bars = ax.barh(names, vals, color=['#9aa5b1' if 'anterior' in n or 'Reales' in n else '#2f5c9a' for n in names])
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=9); ax.invert_yaxis(); ax.set_title(title)
        if ax is axes[1]:
            ax.set_yticklabels([])
    fig.tight_layout(); fig.savefig(OUT / 'fig_nitidez_fid.png', dpi=130); plt.close(fig)


def bench():
    torch.manual_seed(0)
    x, y = torch.rand(32, 3, 128, 128) * 2 - 1, torch.randint(0, 4, (32,))
    ae, disc = SpatialCVAE(), PatchD()
    print('parámetros AE:', sum(p.numel() for p in ae.parameters()), '| D:', sum(p.numel() for p in disc.parameters()))
    opt = torch.optim.Adam(ae.parameters(), 1e-4)
    for upto in (16,):
        perc = Perceptual(upto)
        for gan in (False, True):
            t0 = time.time()
            for _ in range(3):
                recon, mu, lv = ae(x, y)
                loss = (recon - x).abs().mean() + perc(recon, x) + 1e-6 * kl_sum(mu, lv)
                if gan:
                    loss = loss - 0.1 * disc(recon).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if gan:
                    d = F.relu(1 - disc(x)).mean() + F.relu(1 + disc(recon.detach())).mean()
                    d.backward()
            dt = (time.time() - t0) / 3
            print(f'AE vgg[:{upto}] gan={gan}: {dt:.2f} s/lote de 32 -> {32 / dt:.1f} img/s -> {5109 / 32 * dt / 60:.1f} min/época')
    for ch in (96, 128):
        net = LatentUNet(ZC, ch)
        opt = torch.optim.AdamW(net.parameters(), 1e-4)
        z, t, yy = torch.randn(128, ZC, 8, 8), torch.rand(128), torch.randint(0, 5, (128,))
        t0 = time.time()
        for _ in range(5):
            loss = net(z, t, yy).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        dt = (time.time() - t0) / 5
        print(f'UNet ch={ch}: {sum(p.numel() for p in net.parameters())} parámetros, {dt:.2f} s/paso de 128 -> {3600 / dt:.0f} pasos/hora')
        with torch.no_grad():
            t0 = time.time(); net(torch.randn(250, ZC, 8, 8), torch.rand(250), torch.randint(0, 4, (250,)))
            print(f'  muestreo: {time.time() - t0:.2f} s por evaluación de 250')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--quick', action='store_true'); parser.add_argument('--bench', action='store_true')
    parser.add_argument('--ae-epochs', type=int, default=12); parser.add_argument('--gan-start', type=int, default=6)
    parser.add_argument('--fm-steps', type=int, default=6000); parser.add_argument('--fm-width', type=int, default=96)
    args = parser.parse_args()
    if args.bench:
        return bench()
    global MODELS, OUT, FEATS
    data = load_data()
    n_gen, seeds, clf_epochs, n_c = 1000, (0, 1, 2), 10, 300
    if args.quick:
        MODELS, OUT, FEATS = ROOT / 'models/_quick', ROOT / 'resultados_generativos/_quick', ROOT / 'data/cache/_quick_feats.npz'
        keep = torch.Generator().manual_seed(0)
        for split, n in (('train', 300), ('val', 150), ('test', 150)):
            d = data[split]
            idx = torch.unique(torch.cat([torch.randperm(len(d['y']), generator=keep)[:n], torch.nonzero(d['y'] == SOBRE).flatten()]))
            data[split] = {k: v[idx] for k, v in d.items()}
        args.ae_epochs, args.gan_start, args.fm_steps, args.fm_width = 2, 1, 40, 96
        n_gen, seeds, clf_epochs, n_c = 120, (0,), 1, 24
    MODELS.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    ae_path, fm_path, mpath = MODELS / AE_NAME, MODELS / FM_NAME, OUT / METRICS_NAME
    metrics = json.loads(mpath.read_text(encoding='utf-8')) if mpath.is_file() else {}
    prev_path = ROOT / 'resultados_generativos/metricas_generativas.json'
    prev = json.loads(prev_path.read_text(encoding='utf-8')) if prev_path.is_file() else {}

    # --- 1. CVAE espacial ------------------------------------------------------
    if not ae_path.is_file():
        log(f'Entrenando CVAE de latente espacial ({args.ae_epochs} épocas, GAN desde la {args.gan_start + 1})')
        train_autoencoder(data, ae_path, args.ae_epochs, args.gan_start, max_batches=6 if args.quick else None)
    feats = cached_features(data)
    f_ref = np.concatenate([feats['val'], feats['test']])
    ref_x = torch.cat([data['val']['x'], data['test']['x']]); ref_y = torch.cat([data['val']['y'], data['test']['y']])
    g = torch.Generator().manual_seed(5)
    sub = torch.randperm(len(ref_y), generator=g)[:n_gen]      # mismo subconjunto que el estudio anterior
    gen_y = ref_y[sub]
    quality = metrics.setdefault('calidad_generativa', {})

    def score(name, images, store=True):
        f = inception_features(images)
        k, ks = kid_score(f, f_ref); kv, _ = kid_score(f, feats['val'])
        row = {'fid': fid_score(f, f_ref), 'kid_x1000': k, 'kid_desv': ks, 'kid_x1000_solo_val': kv, 'n': int(len(images))}
        if store:
            quality[name] = row
        log(f'  {name}: FID={row["fid"]:.2f} KID×1000={k:.2f}±{ks:.2f} (solo val {kv:.2f})')
        return f, row

    if 'autoencoder_elegido' not in metrics:
        log('Comparando el autoencoder con y sin pérdida adversaria (reconstrucción, solo validación)')
        cands = {'con GAN': ae_path, 'sin GAN': ae_path.with_name(ae_path.stem + '_sin_gan.pt')}
        res = {}
        vsel = torch.randperm(len(data['val']['y']), generator=torch.Generator().manual_seed(3))[:min(600, len(data['val']['y']))]
        for label, p in cands.items():
            if p.is_file():
                a, _ = load_ae(p)
                xs, ys = data['val']['x'][vsel], data['val']['y'][vsel]
                f = inception_features(ae_decode(a, ae_encode(a, xs, ys)[0], ys))
                res[label] = {'kid_x1000_val': kid_score(f, feats['val'], size=300)[0]}
                log(f'  reconstrucción {label}: KID×1000 (val) = {res[label]["kid_x1000_val"]:.2f}')
        choice = min(res, key=lambda k: res[k]['kid_x1000_val'])
        metrics['autoencoder_elegido'] = {'variante': choice, 'candidatos': res, 'criterio': 'menor KID de reconstrucción en validación'}
        if choice == 'sin GAN':
            import shutil
            shutil.copyfile(ae_path, ae_path.with_name(ae_path.stem + '_con_gan.pt'))
            shutil.copyfile(cands['sin GAN'], ae_path)
        _save(metrics)
    ae, ae_ck = load_ae(ae_path)

    # --- 2. Flow Matching ------------------------------------------------------
    if not fm_path.is_file() or torch.load(fm_path, map_location='cpu', weights_only=False).get('steps', 0) < args.fm_steps \
            or torch.load(fm_path, map_location='cpu', weights_only=False)['autoencoder_sha256'] != gl._hash_file(ae_path):
        log(f'Entrenando Flow Matching sobre el latente espacial ({args.fm_steps} pasos)')
        train_flow(ae, data, ae_path, fm_path, args.fm_steps, ch=args.fm_width, eval_every=20 if args.quick else 250)
    net, ck = load_fm(fm_path)
    metrics['historial'] = {'autoencoder': ae_ck['history'], 'flow_matching': ck['history']}
    metrics['modelo'] = {'autoencoder_parametros': sum(p.numel() for p in ae.parameters()),
                         'flow_matching_parametros': sum(p.numel() for p in net.parameters()),
                         'latente': f'{ae.zc}×8×8 = {ae.zc * 64} valores', 'pasos_flow_matching': ck['steps'],
                         'epocas_autoencoder': len(ae_ck['history'])}

    # --- 3. Calidad ------------------------------------------------------------
    if 'guia_seleccionada' not in metrics:
        log('Calidad generativa del modelo nítido')
        x_t, y_t = data['test']['x'], data['test']['y']
        with torch.no_grad():
            rec = ae_decode(ae, ae_encode(ae, x_t, y_t)[0], y_t)
        metrics['reconstruccion_test'] = {'CVAE nítido (latente espacial)': {
            'mse_test': float(((rec.float() - x_t.float()) / 255).pow(2).mean()),
            'l1_test': float(((rec.float() - x_t.float()) / 255).abs().mean())}}
        for k in ('Reales de train (piso de referencia)', 'CVAE anterior (125 recortes) · prior'):
            if k in prev.get('calidad_generativa', {}):
                quality[k] = prev['calidad_generativa'][k]
        if prev:
            b = prev['beta_seleccionado']
            for kind in ('reconstrucción', 'Flow Matching'):
                quality[f'Generador anterior (CVAE vectorial) · {kind}'] = prev['calidad_generativa'][f'CVAE β={b:g} · {kind}']
            metrics['reconstruccion_test']['CVAE anterior (vector de 48)'] = prev['reconstruccion_test'][f'CVAE β={b:g}']
        score('Generador nítido · reconstrucción', ae_decode(ae, ae_encode(ae, ref_x[sub], gen_y)[0], gen_y))
        rows = {}
        for w in GUIDANCE:
            _, rows[w] = score(f'Generador nítido · Flow Matching (guía {w:g})', generate(ae, net, ck, gen_y, 21, w))
        best_w = min(rows, key=lambda w: rows[w]['kid_x1000_solo_val'])
        metrics['guia_seleccionada'] = best_w
        metrics['criterio_seleccion'] = 'menor KID frente a validación (el conjunto de prueba no interviene en la selección)'
        metrics['referencia'] = (f'{len(ref_y)} recortes reales de val+test; {n_gen} imágenes por conjunto generado, con la misma '
                                 'distribución de etapas y el mismo subconjunto que el estudio anterior; Inception-v3 de torchvision')
        _save(metrics)
    best_w = metrics['guia_seleccionada']

    if 'kid_por_etapa' not in metrics:
        log('KID por etapa y prueba de memorización')
        f_all = np.concatenate([feats['train'], f_ref]); y_all = torch.cat([data['train']['y'], ref_y]).numpy()
        per, mem = {}, {}
        d_real = nn_dist(feats['val'], feats['train'])
        yv = data['val']['y'].numpy()
        for s, stage in enumerate(STAGES):
            y = torch.full((n_c,), s, dtype=torch.long)
            imgs = generate(ae, net, ck, y, 31 + s, best_w)
            f = inception_features(imgs)
            real = f_all[y_all == s]
            k, ks = kid_score(f, real, size=min(n_c, len(real)))
            per[stage] = {'kid_x1000': k, 'kid_desv': ks, 'n_reales': int(len(real))}
            tr = feats['train'][data['train']['y'].numpy() == s]
            d_gen = nn_dist(f, tr)
            ref_d = nn_dist(feats['val'][yv == s], tr) if (yv == s).sum() else np.array([float('nan')])
            mem[stage] = {'dist_mediana_generado_a_train': float(np.median(d_gen)),
                          'dist_mediana_real_val_a_train': float(np.median(ref_d)),
                          'fraccion_generados_mas_cerca_que_la_mediana_real': float((d_gen < np.median(ref_d)).mean()),
                          'reales_train': int(len(tr))}
            if s == SOBRE:
                tr_idx = torch.nonzero(data['train']['y'] == s).flatten()
                a, b = torch.from_numpy(f[:8]).float(), torch.from_numpy(tr).float()
                np.save(OUT / 'nitidez_vecinos_generados.npy', imgs[:8].numpy())
                metrics['vecinos_sobremaduro_train'] = tr_idx[torch.cdist(a, b).argmin(1)].tolist()
            log(f'  {stage}: KID={k:.1f} | memorización {mem[stage]}')
        metrics['kid_por_etapa'] = per
        metrics['memorizacion'] = {'por_etapa': mem, 'dist_mediana_real_val_a_train_global': float(np.median(d_real)),
                                   'nota': 'Distancia euclídea al vecino más cercano de train en activaciones Inception. Si los '
                                           'generados quedan mucho más cerca de train que los reales de validación, el modelo copia.'}
        _save(metrics)

    # --- 4. Consistencia y utilidad -------------------------------------------
    if 'utilidad_sinteticos' not in metrics:
        log('Consistencia de la condición y utilidad de los sintéticos nítidos')
        xt, yt = to64(data['train']['x']), data['train']['y']
        xv, yv = to64(data['val']['x']), data['val']['y']
        xs, ys = to64(data['test']['x']), data['test']['y']
        judge = train_classifier(xt, yt, True, seeds[0], epochs=clf_epochs)   # mismo juez que el estudio anterior
        y = torch.arange(4).repeat_interleave(n_c)
        cons = {}
        for w in sorted({1.0, best_w}):
            pred = predict(judge, to64(generate(ae, net, ck, y, 55, w)))
            cons[f'Flow Matching nítido (guía {w:g})'] = {'global': float((pred == y).float().mean()),
                                                         **{st: float((pred[y == i] == i).float().mean()) for i, st in enumerate(STAGES)}}
        pr = predict(judge, torch.cat([xv, xs])); yr = torch.cat([yv, ys])
        metrics['consistencia_condicion'] = {
            'por_muestreador': cons, 'exactitud_del_juez_en_reales': float((pr == yr).float().mean()),
            'recall_del_juez_por_etapa_en_reales': {st: float((pr[yr == i] == i).float().mean()) for i, st in enumerate(STAGES)},
            'anterior': prev.get('consistencia_condicion', {}).get('por_muestreador', {}).get('Flow Matching')}
        log(f'  consistencia: {cons}')
        counts = torch.bincount(yt, minlength=4)
        extra = max(0, int(counts.sort().values[1]) - int(counts[SOBRE])) if not args.quick else 60
        y_extra = torch.full((extra,), SOBRE, dtype=torch.long)
        synth = to64(generate(ae, net, ck, y_extra, 77, best_w))
        regimes = {'Reales + sintéticos nítidos': (torch.cat([xt, synth]), torch.cat([yt, y_extra]), False),
                   'Reales + sintéticos nítidos + aumento clásico': (torch.cat([xt, synth]), torch.cat([yt, y_extra]), True)}
        results = dict(prev.get('utilidad_sinteticos', {}).get('regimenes', {})) if not args.quick else {}
        for name, (x, yy, aug) in regimes.items():
            runs = {'val': [], 'test': [], 'val_test': []}
            for seed in seeds:
                clf = train_classifier(x, yy, aug, seed, epochs=clf_epochs)
                pv, ps = predict(clf, xv), predict(clf, xs)
                runs['val'].append(class_metrics(pv, yv)); runs['test'].append(class_metrics(ps, ys))
                runs['val_test'].append(class_metrics(torch.cat([pv, ps]), torch.cat([yv, ys])))
            results[name] = {part: {k: {'media': float(np.mean([r[k] for r in rs])), 'desv': float(np.std([r[k] for r in rs]))}
                                    for k in rs[0]} for part, rs in runs.items()}
            log(f'  {name}: {results[name]["val_test"]}')
        metrics['utilidad_sinteticos'] = {'regimenes': results, 'semillas': list(seeds), 'sinteticos_sobremaduro_anadidos': extra,
                                          'nota': 'Los regímenes sin «nítidos» provienen del estudio anterior (mismas semillas, '
                                                  'mismo clasificador y mismas épocas).'}
        _save(metrics)

    # --- 5. Figuras ------------------------------------------------------------
    log('Generando figuras...')
    old = None
    if not args.quick and (ROOT / 'models/cvae_generativo.pt').is_file():
        om, _, _ = load_cvae(ROOT / 'models/cvae_generativo.pt', device=torch.device('cpu'))
        old = (om, gl.load_latent_model(ROOT / 'models/flow_matching_generativo.pt'))
    make_figures(data, ae, net, ck, metrics, old, best_w)
    _save(metrics)
    log('Listo. Resultados en', OUT)


if __name__ == '__main__':
    main()
