"""Extensiones generativas de Blueberry Vision v3.

- Conditional Flow Matching en el espacio latente de un CVAE congelado.
- RealNVP condicional (Normalizing Flow) sobre latentes de frutos normales.
- Temporal CVAE: pronóstico de etapa y muestra futura a partir de secuencias fechadas.

Ninguno de estos modelos incluye pesos entrenados. Las salidas sintéticas no son
fotografías futuras reales ni diagnósticos agrícolas.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
import math
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from nucleo.blueberry_core import STAGES, load_cvae, normalize_stage, read_manifest, seed_all


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _hash_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def _safe_image(root: Path, rel: str) -> Path:
    root = root.resolve()
    path = (root / str(rel)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Ruta fuera del dataset: {rel}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _validate_group_splits(rows: list[dict]):
    """Impedir fuga entre split por fotografía fuente y fruit_id."""
    for key in ('fruit_id', 'source_image', 'image_path'):
        groups = defaultdict(set)
        for row in rows:
            value = str(row.get(key, '')).strip()
            if value:
                groups[value].add(str(row.get('split', '')).strip())
        crossed = [g for g, splits in groups.items() if len(splits) > 1]
        if crossed:
            raise ValueError(f'Fuga train/val/test: {key} aparece en varias particiones ({crossed[:3]}).')


def _normal_rows(manifest: Path, split: str):
    all_rows = read_manifest(manifest)
    _validate_group_splits(all_rows)
    rows = [r for r in all_rows if str(r.get('split', '')).strip() == split and
            str(r.get('normal', '')).strip() == '1']
    if not rows:
        raise ValueError(f'Faltan imágenes verificadas como normales (normal=1) en {split}.')
    for r in rows:
        normalize_stage(r['stage'])
    return rows


def _encode_rows(rows: list[dict], manifest: Path, cvae_bundle, batch_size: int = 32):
    model, ckpt, device = cvae_bundle
    model.eval()
    feats, stages = [], []
    root = Path(manifest).parent
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            images = [np.asarray(Image.open(_safe_image(root, r['image_path'])).convert('RGB').resize((128, 128)),
                                 dtype=np.float32).transpose(2, 0, 1).copy() / 255 for r in chunk]
            labels = torch.tensor([STAGES.index(normalize_stage(r['stage'])) for r in chunk],
                                  dtype=torch.long, device=device)
            x = torch.from_numpy(np.stack(images)).to(device)
            means, _ = model.encode(x, labels)
            feats.append(means.detach().cpu())
            stages.append(labels.cpu())
    return torch.cat(feats), torch.cat(stages)


def _latent_splits(manifest: Path, cvae_path: Path):
    cvae = load_cvae(cvae_path)
    train_rows = _normal_rows(manifest, 'train')
    val_rows = _normal_rows(manifest, 'val')
    tr_x, tr_y = _encode_rows(train_rows, manifest, cvae)
    va_x, va_y = _encode_rows(val_rows, manifest, cvae)
    center = tr_x.mean(0)
    spread = tr_x.std(0, unbiased=False).clamp_min(0.05)
    return (tr_x - center) / spread, tr_y, (va_x - center) / spread, va_y, center, spread, cvae


def _stats(centering: torch.Tensor, scaling: torch.Tensor, device):
    return centering.to(device).float(), scaling.to(device).float()


def _validate_parent(checkpoint: dict, cvae_path: Path):
    if checkpoint.get('cvae_sha256') != _hash_file(cvae_path):
        raise ValueError('Los pesos CVAE usados no coinciden con los utilizados para entrenar la extensión.')


# -----------------------------------------------------------------------------
# A. NORMALIZING FLOWS: RealNVP con cuatro condiciones visuales de madurez
# -----------------------------------------------------------------------------
class AffineCoupling(nn.Module):
    def __init__(self, dim: int, mask: torch.Tensor, width: int = 128):
        super().__init__()
        self.register_buffer('mask', mask.float())
        self.net = nn.Sequential(nn.Linear(dim + 4, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, dim * 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, stage: torch.Tensor):
        x_fixed = x * self.mask
        cond = F.one_hot(stage.long(), num_classes=4).float()
        s_raw, shift = self.net(torch.cat([x_fixed, cond], 1)).chunk(2, dim=1)
        log_scale = 1.5 * torch.tanh(s_raw) * (1 - self.mask)
        shift = shift * (1 - self.mask)
        z = x_fixed + (1 - self.mask) * (x * torch.exp(log_scale) + shift)
        return z, log_scale.sum(1)

    def inverse(self, z: torch.Tensor, stage: torch.Tensor):
        """Inversa exacta de la capa: permite MUESTREAR desde el flujo."""
        z_fixed = z * self.mask
        cond = F.one_hot(stage.long(), num_classes=4).float()
        s_raw, shift = self.net(torch.cat([z_fixed, cond], 1)).chunk(2, dim=1)
        log_scale = 1.5 * torch.tanh(s_raw) * (1 - self.mask)
        shift = shift * (1 - self.mask)
        return z_fixed + (1 - self.mask) * ((z - shift) * torch.exp(-log_scale))


class ConditionalRealNVP(nn.Module):
    """Densidad exacta condicional en el espacio latente del CVAE (no en píxeles)."""
    def __init__(self, latent_dim: int = 48, layers: int = 6, width: int = 128):
        super().__init__()
        if latent_dim < 2 or layers < 2:
            raise ValueError('RealNVP requiere latent_dim>=2 y layers>=2')
        self.latent_dim, self.layers, self.width = latent_dim, layers, width
        base_mask = (torch.arange(latent_dim) % 2).float()
        self.couplings = nn.ModuleList([AffineCoupling(latent_dim,
                                         base_mask if i % 2 == 0 else 1 - base_mask, width)
                                         for i in range(layers)])

    def log_prob(self, x: torch.Tensor, stage: torch.Tensor):
        z, logdet = x, torch.zeros(x.size(0), device=x.device)
        for layer in self.couplings:
            z, ld = layer(z, stage)
            logdet = logdet + ld
        return (-0.5 * (z.square() + math.log(2 * math.pi)).sum(1)) + logdet

    def forward(self, x, stage):
        return -self.log_prob(x, stage)

    def sample(self, noise: torch.Tensor, stage: torch.Tensor):
        """Genera latentes: ruido gaussiano -> espacio latente (flujo invertido)."""
        x = noise
        for layer in reversed(self.couplings):
            x = layer.inverse(x, stage)
        return x


def train_normalizing_flow(manifest_path: Path, cvae_path: Path, output_path: Path,
                           epochs: int = 35, batch_size: int = 64, learning_rate: float = 5e-4,
                           layers: int = 6, width: int = 128, patience: int = 8):
    """Calibra umbrales por NLL solo con validación normal revisada."""
    if min(epochs, batch_size, patience) < 1:
        raise ValueError('epochs, batch_size y patience deben ser positivos')
    seed_all()
    tr_x, tr_y, va_x, va_y, center, spread, cvae = _latent_splits(manifest_path, cvae_path)
    supported = sorted(set(tr_y.tolist()))
    if not set(va_y.tolist()).issubset(set(supported)):
        raise ValueError('Hay etapas en validación ausentes de train; no se puede calibrar el flujo.')
    device = _device()
    model = ConditionalRealNVP(tr_x.shape[1], layers, width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=batch_size, shuffle=True)
    val_x, val_y = va_x.to(device), va_y.to(device)
    history, best, state, strikes = [], float('inf'), None, 0
    for epoch in range(epochs):
        model.train(); losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(x, y).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('RealNVP NLL no finita. Revise datos y tasa de aprendizaje.')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append((float(loss.detach()), len(x)))
        model.eval()
        with torch.no_grad():
            val_nll = model(val_x, val_y)
            val_loss = float(val_nll.mean())
        history.append({'epoch': epoch + 1, 'train_nll': sum(a*b for a,b in losses)/len(tr_x),
                        'val_nll': val_loss})
        if val_loss < best - 1e-6:
            best, strikes = val_loss, 0
            state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            strikes += 1
        if strikes >= patience:
            break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        scores = model(val_x, val_y).cpu().numpy()
    val_stages = va_y.numpy()
    per_stage = {str(i): float(np.quantile(scores[val_stages == i], .95)) for i in supported
                 if int((val_stages == i).sum()) >= 8}
    checkpoint = {'state_dict': model.cpu().state_dict(), 'model_type': 'conditional_realnvp',
                  'latent_dim': tr_x.shape[1], 'layers': layers, 'width': width,
                  'latent_center': center, 'latent_spread': spread,
                  'threshold_global': float(np.quantile(scores, .95)),
                  'threshold_by_stage': per_stage, 'supported_stages': supported,
                  'calibration_n': len(scores), 'history': history, 'cvae_sha256': _hash_file(cvae_path),
                  'calibration_method': 'p95 negative log-likelihood on verified normal validation latents'}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    return output_path, history


def load_normalizing_flow(path: Path, cvae_path: Path, device=None):
    ckpt = torch.load(Path(path), map_location='cpu', weights_only=True)
    if ckpt.get('model_type') != 'conditional_realnvp':
        raise ValueError('Checkpoint no corresponde a ConditionalRealNVP')
    _validate_parent(ckpt, cvae_path)
    device = device or _device()
    model = ConditionalRealNVP(int(ckpt['latent_dim']), int(ckpt['layers']), int(ckpt['width'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt, device


def inspect_flow_crop(crop: Image.Image, stage: str, flow_bundle, cvae_bundle):
    flow, ckpt, device = flow_bundle
    cvae, _, cvae_device = cvae_bundle
    idx = STAGES.index(normalize_stage(stage))
    if idx not in ckpt['supported_stages']:
        raise ValueError('Etapa no representada en entrenamiento de Normalizing Flow.')
    x = torch.from_numpy(np.asarray(crop.convert('RGB').resize((128, 128)), np.float32)
                         .transpose(2,0,1).copy()[None] / 255).to(cvae_device)
    label = torch.tensor([idx], dtype=torch.long, device=cvae_device)
    cvae.eval(); flow.eval()
    with torch.no_grad():
        latent, _ = cvae.encode(x, label)
        center, spread = _stats(ckpt['latent_center'], ckpt['latent_spread'], cvae_device)
        z = ((latent - center) / spread).to(device)
        nll = float(flow(z, label.to(device))[0])
    threshold = float(ckpt.get('threshold_by_stage', {}).get(str(idx), ckpt['threshold_global']))
    return {'score': nll, 'threshold': threshold, 'review': nll > threshold}


def evaluate_flow_test(manifest_path: Path, cvae_path: Path, flow_path: Path):
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
    cvae_bundle = load_cvae(cvae_path)
    flow_bundle = load_normalizing_flow(flow_path, cvae_path)
    rows = read_manifest(manifest_path)
    _validate_group_splits(rows)
    rows = [r for r in rows if r.get('split') == 'test' and r.get('normal') in ('0','1')]
    if {r['normal'] for r in rows} != {'0','1'}:
        raise ValueError('El test de Normalizing Flow requiere frutos reales normales y anómalos revisados.')
    score, labels, alerts = [], [], []
    for row in rows:
        crop = Image.open(_safe_image(Path(manifest_path).parent, row['image_path']))
        result = inspect_flow_crop(crop, row['stage'], flow_bundle, cvae_bundle)
        score.append(result['score']); alerts.append(int(result['review']))
        labels.append(int(row['normal'] == '0'))
    p,r,f1,_ = precision_recall_fscore_support(labels, alerts, average='binary', zero_division=0)
    return {'n_test':len(labels), 'roc_auc':float(roc_auc_score(labels, score)),
            'pr_auc':float(average_precision_score(labels, score)),
            'precision':float(p), 'recall':float(r), 'f1':float(f1)}


# -----------------------------------------------------------------------------
# B. FLOW MATCHING CONDICIONAL: generador sobre latentes CVAE
# -----------------------------------------------------------------------------
class LatentFlowMatching(nn.Module):
    def __init__(self, latent_dim: int = 48, width: int = 192):
        super().__init__()
        if latent_dim < 2:
            raise ValueError('latent_dim >= 2')
        self.latent_dim, self.width = latent_dim, width
        self.net = nn.Sequential(nn.Linear(latent_dim + 4 + 9, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, latent_dim))

    def forward(self, x, t, stage):
        if t.ndim == 1:
            t = t[:, None]
        frequencies = torch.tensor([1.,2.,4.,8.], device=x.device)[None, :]
        angles = 2 * math.pi * t * frequencies
        te = torch.cat([t, torch.sin(angles), torch.cos(angles)], dim=1)
        labels = F.one_hot(stage.long(), 4).float()
        return self.net(torch.cat([x, te, labels], dim=1))


def conditional_fm_loss(model: LatentFlowMatching, targets: torch.Tensor, stages: torch.Tensor):
    z0 = torch.randn_like(targets)
    t = torch.rand(targets.size(0), 1, device=targets.device)
    zt = (1 - t) * z0 + t * targets
    vector = targets - z0
    return F.mse_loss(model(zt, t, stages), vector)


def train_flow_matching(manifest_path: Path, cvae_path: Path, output_path: Path,
                        epochs: int = 35, batch_size: int = 64, learning_rate: float = 3e-4,
                        width: int = 192, patience: int = 8):
    """Entrena FM en representación latente, no sobre píxeles ni defectos ficticios."""
    if min(epochs, batch_size, patience) < 1:
        raise ValueError('epochs, batch_size y patience deben ser positivos')
    seed_all()
    tr_x, tr_y, va_x, va_y, center, spread, _ = _latent_splits(manifest_path, cvae_path)
    device = _device()
    model = LatentFlowMatching(tr_x.shape[1], width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=batch_size, shuffle=True)
    val_x, val_y = va_x.to(device), va_y.to(device)
    history, best, state, strikes = [], float('inf'), None, 0
    for epoch in range(epochs):
        model.train(); losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = conditional_fm_loss(model, x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append((float(loss.detach()), len(x)))
        model.eval()
        with torch.no_grad():
            # Para comparar épocas, el flujo aleatorio de val se fija con semilla.
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if device.type == 'cuda' else []):
                torch.manual_seed(1984)
                vl = float(conditional_fm_loss(model, val_x, val_y))
        history.append({'epoch':epoch+1, 'train_velocity_mse':sum(a*b for a,b in losses)/len(tr_x),
                        'val_velocity_mse':vl})
        if vl < best - 1e-6:
            best, strikes = vl, 0
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            strikes += 1
        if strikes >= patience:
            break
    model.load_state_dict(state)
    checkpoint = {'state_dict':model.cpu().state_dict(), 'model_type':'conditional_latent_flow_matching',
                  'latent_dim':tr_x.shape[1], 'width':width, 'latent_center':center,
                  'latent_spread':spread, 'supported_stages':sorted(set(tr_y.tolist())),
                  'history':history, 'cvae_sha256':_hash_file(cvae_path),
                  'method':'rectified linear probability path; Euler sampling; CVAE latent decoder'}
    output_path = Path(output_path);output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint,output_path)
    return output_path, history


def load_flow_matching(path: Path, cvae_path: Path, device=None):
    ckpt = torch.load(Path(path),map_location='cpu',weights_only=True)
    if ckpt.get('model_type') != 'conditional_latent_flow_matching':
        raise ValueError('Checkpoint no corresponde a Flow Matching latente')
    _validate_parent(ckpt,cvae_path)
    device = device or _device()
    model = LatentFlowMatching(int(ckpt['latent_dim']), int(ckpt['width'])).to(device)
    model.load_state_dict(ckpt['state_dict']);model.eval()
    return model, ckpt, device


def generate_flow_matching_samples(flow_bundle, cvae_bundle, stage: str,
                                   count: int = 4, steps: int = 40, seed: int = 42):
    """Genera recortes sintéticos de aspecto NORMAL, NO manchas ni pronósticos."""
    if not (1 <= count <= 16 and 4 <= steps <= 250):
        raise ValueError('count 1..16, steps 4..250')
    model, ckpt, device = flow_bundle
    cvae, _, cvae_device = cvae_bundle
    idx = STAGES.index(normalize_stage(stage))
    if idx not in ckpt['supported_stages']:
        raise ValueError('Etapa no representada en entrenamiento.')
    rng = torch.Generator(device='cpu').manual_seed(int(seed))
    z = torch.randn((count, model.latent_dim), generator=rng).to(device)
    y = torch.full((count,), idx, device=device, dtype=torch.long)
    model.eval();cvae.eval()
    with torch.no_grad():
        for k in range(steps):
            t = torch.full((count, 1), (k + .5) / steps, dtype=z.dtype, device=device)
            z = z + model(z,t,y) / steps
        center, spread = _stats(ckpt['latent_center'],ckpt['latent_spread'],device)
        latent = (z * spread + center).to(cvae_device)
        images = cvae.decode(latent, y.to(cvae_device)).permute(0,2,3,1).cpu().numpy()
    return [Image.fromarray(np.uint8(np.clip(image * 255,0,255))) for image in images]


# -----------------------------------------------------------------------------
# C. TEMPORAL CVAE: secuencias verdaderas del mismo fruto, con días reales
# -----------------------------------------------------------------------------
def build_temporal_windows(rows: list[dict], max_context: int = 4,
                           max_gap_days: int = 7, include_test: bool = False):
    """Genera ventanas (contexto, objetivo) con >=2 fotos previas del MISMO fruto.

    `normal=1` únicamente; `test` nunca se utiliza para entrenar/seleccionar.
    Rechaza duplicados por fecha para no inferir un orden no observado.
    """
    _validate_group_splits(rows)
    if max_context < 2 or max_gap_days < 1:
        raise ValueError('max_context>=2; max_gap_days>=1')
    splits = ('train','val','test') if include_test else ('train','val')
    by_split = defaultdict(lambda: defaultdict(list))
    for row in rows:
        split = str(row.get('split','')).strip()
        if split not in splits or str(row.get('normal','')).strip() != '1':
            continue
        fid = str(row.get('fruit_id','')).strip()
        timestamp = str(row.get('capture_date','')).strip()
        if not fid or not timestamp:
            continue
        try:
            observed = date.fromisoformat(timestamp)
            normalize_stage(row['stage'])
        except ValueError:
            continue
        by_split[split][fid].append((observed,row))
    windows = {split: [] for split in splits}
    for split, fruits in by_split.items():
        for fid, records in fruits.items():
            records.sort(key=lambda item: item[0])
            dates = [p[0] for p in records]
            if len(set(dates)) != len(dates):
                raise ValueError(f'Capturas duplicadas el mismo día para fruit_id={fid}. Seleccione una vista.')
            # El objetivo es la siguiente fecha observada (sin inventar días).
            for target_idx in range(2,len(records)):
                subset = records[max(0,target_idx-max_context):target_idx]
                day_gap = (records[target_idx][0]-subset[-1][0]).days
                if not 1 <= day_gap <= max_gap_days:
                    continue
                # Saltos extremos dentro del contexto no se consideran continuos.
                if any((subset[i][0]-subset[i-1][0]).days > max_gap_days for i in range(1,len(subset))):
                    continue
                windows[split].append({'fruit_id':fid, 'context_rows':[r for _,r in subset],
                                       'target_row':records[target_idx][1], 'horizon_days':day_gap})
    return windows


class TemporalConditionalVAE(nn.Module):
    """Posterior variacional GRU y dos cabezales (latente siguiente, madurez siguiente).

    El futuro se genera en el espacio CVAE; no supone una dinámica biológica exacta.
    """
    def __init__(self, latent_dim: int = 48, hidden: int = 96, future_z: int = 24):
        super().__init__()
        self.latent_dim,self.hidden,self.future_z = latent_dim,hidden,future_z
        self.gru=nn.GRU(latent_dim+5,hidden,batch_first=True)
        self.mu=nn.Linear(hidden,future_z)
        self.logvar=nn.Linear(hidden,future_z)
        self.head=nn.Sequential(nn.Linear(future_z+4+1,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.next_latent=nn.Linear(hidden,latent_dim)
        self.next_stage=nn.Linear(hidden,4)

    def forward(self, context: torch.Tensor, lengths: torch.Tensor, horizon_days: torch.Tensor,
                sample: bool = True):
        packed=nn.utils.rnn.pack_padded_sequence(context,lengths.cpu(),batch_first=True,
                                                 enforce_sorted=False)
        _,hidden=self.gru(packed)
        mu=self.mu(hidden[-1]);logvar=self.logvar(hidden[-1]).clamp(-12,8)
        z=mu + torch.exp(.5*logvar)*torch.randn_like(mu) if sample else mu
        # La etiqueta más reciente está en features[:,-5:-1]
        inds=(lengths-1).to(context.device)
        last_stages=context[torch.arange(len(inds),device=context.device),inds,-5:-1]
        h=self.head(torch.cat([z,last_stages,horizon_days[:,None]/7.],1))
        return self.next_latent(h),self.next_stage(h),mu,logvar


def _sequence_example(window: dict, manifest: Path, cvae_bundle):
    model, _, device = cvae_bundle
    combined = window['context_rows']+[window['target_row']]
    feats, labels = _encode_rows(combined, manifest, cvae_bundle, batch_size=len(combined))
    dates=[date.fromisoformat(r['capture_date']) for r in combined]
    context=[]
    for i in range(len(combined)-1):
        gap=0 if i == 0 else (dates[i]-dates[i-1]).days
        onehot=F.one_hot(labels[i],4).float()
        context.append(torch.cat([feats[i],onehot,torch.tensor([gap/7.])]))
    return torch.stack(context),feats[-1],labels[-1],float(window['horizon_days'])


def _collate_temporal(examples):
    seqs, targets, stages, horizon=zip(*examples)
    lengths=torch.tensor([len(s) for s in seqs],dtype=torch.long)
    x=nn.utils.rnn.pad_sequence(seqs,batch_first=True)
    return x,lengths,torch.stack(targets),torch.stack(stages),torch.tensor(horizon,dtype=torch.float32)


def temporal_cvae_loss(predicted, stage_logits, mu, logvar, target, target_stage,
                       beta: float = 0.0001):
    recon=F.smooth_l1_loss(predicted,target)
    stage=F.cross_entropy(stage_logits,target_stage)
    kl=(-.5*(1+logvar-mu.square()-logvar.exp()).sum(1)).mean()
    return recon + .5*stage + beta*kl, float(recon.detach()), float(stage.detach())


def train_temporal_cvae(manifest_path: Path, cvae_path: Path, output_path: Path,
                        epochs: int = 45, batch_size: int = 16, hidden: int = 96,
                        future_z: int = 24, max_context: int = 4, max_gap_days: int = 7,
                        min_train_fruits: int = 5, min_val_fruits: int = 3,
                        learning_rate: float = 3e-4, patience: int = 10):
    """Sin historial longitudinal no entrena: nunca crea fechas de ejemplo ocultamente."""
    if min(epochs,batch_size,patience,min_train_fruits,min_val_fruits) < 1:
        raise ValueError('Parámetros temporales deben ser positivos.')
    seed_all()
    rows=read_manifest(manifest_path)
    windows=build_temporal_windows(rows,max_context,max_gap_days)
    for split,minimum in (('train',min_train_fruits),('val',min_val_fruits)):
        observed=len({w['fruit_id'] for w in windows[split]})
        if observed<minimum:
            raise ValueError(f'Temporal CVAE requiere {minimum} frutos con >=3 fotos fechadas en {split}; hay {observed}.')
    cvae=load_cvae(cvae_path)
    train=[_sequence_example(w,manifest_path,cvae) for w in windows['train']]
    val=[_sequence_example(w,manifest_path,cvae) for w in windows['val']]
    device=_device()
    model=TemporalConditionalVAE(cvae[0].latent_dim,hidden,future_z).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    loader=DataLoader(train,batch_size=batch_size,shuffle=True,collate_fn=_collate_temporal)
    vloader=DataLoader(val,batch_size=batch_size,shuffle=False,collate_fn=_collate_temporal)
    history,best,best_state,strikes=[],float('inf'),None,0
    for epoch in range(epochs):
        model.train(); acc=0.
        for context,lengths,target,stages,horizon in loader:
            context,target,stages,horizon=context.to(device),target.to(device),stages.to(device),horizon.to(device)
            opt.zero_grad(set_to_none=True)
            pred,logits,mu,logvar=model(context,lengths,horizon)
            loss,_,_=temporal_cvae_loss(pred,logits,mu,logvar,target,stages)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();acc+=float(loss.detach())*len(stages)
        model.eval();vloss=0.; correct=0;nval=0
        with torch.no_grad():
            for context,lengths,target,stages,horizon in vloader:
                context,target,stages,horizon=context.to(device),target.to(device),stages.to(device),horizon.to(device)
                pred,logits,mu,logvar=model(context,lengths,horizon,sample=False)
                loss,_,_=temporal_cvae_loss(pred,logits,mu,logvar,target,stages)
                vloss+=float(loss)*len(stages);correct+=int((logits.argmax(1)==stages).sum());nval+=len(stages)
        vloss/=nval
        history.append({'epoch':epoch+1,'train_loss':acc/len(train),
                        'val_loss':vloss,'val_stage_accuracy':correct/nval})
        if vloss<best-1e-6:
            best,strikes=vloss,0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: strikes+=1
        if strikes>=patience:break
    model.load_state_dict(best_state)
    checkpoint={'state_dict':model.cpu().state_dict(), 'model_type':'temporal_cvae_gru',
                'latent_dim':cvae[0].latent_dim, 'hidden':hidden,'future_z':future_z,
                'max_context':max_context,'max_gap_days':max_gap_days,
                'n_train_windows':len(train),'n_val_windows':len(val),
                'min_trained_horizon_days':min(w['horizon_days'] for w in windows['train']),
                'max_trained_horizon_days':max(w['horizon_days'] for w in windows['train']),
                'train_fruits':len({w['fruit_id'] for w in windows['train']}),
                'val_fruits':len({w['fruit_id'] for w in windows['val']}),
                'history':history,'cvae_sha256':_hash_file(cvae_path),
                'note':'Forecast stage and synthetic image conditioned on observed sequence, not real harvest date'}
    output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(checkpoint,output_path)
    return output_path,history


def load_temporal_cvae(path: Path, cvae_path: Path, device=None):
    ckpt=torch.load(Path(path),map_location='cpu',weights_only=True)
    if ckpt.get('model_type') != 'temporal_cvae_gru':
        raise ValueError('Checkpoint no corresponde a Temporal CVAE')
    _validate_parent(ckpt,cvae_path)
    device=device or _device()
    model=TemporalConditionalVAE(int(ckpt['latent_dim']),int(ckpt['hidden']),
                                  int(ckpt['future_z'])).to(device)
    model.load_state_dict(ckpt['state_dict']);model.eval()
    return model,ckpt,device


def forecast_temporal_cvae(observations: list[dict], horizon_days: int,
                           temporal_bundle, cvae_bundle):
    """Observaciones: [{image: PIL.Image, stage: str, capture_date: ISO}].

    Exige al menos dos imágenes anteriores cronológicamente y un horizonte dentro
    del intervalo realmente utilizado para entrenar; la imagen es SIMULADA.
    """
    model,ckpt,device=temporal_bundle
    cvae,_,cvae_device=cvae_bundle
    low = int(ckpt.get('min_trained_horizon_days', 1))
    high = int(ckpt.get('max_trained_horizon_days', ckpt['max_gap_days']))
    if not (low <= horizon_days <= high):
        raise ValueError(f'Horizonte fuera del rango de entrenamiento ({low}..{high} días).')
    if len(observations)<2:
        raise ValueError('Se necesitan dos o más fotografías reales del MISMO fruto.')
    if len(observations)>int(ckpt['max_context']):
        observations=observations[-int(ckpt['max_context']):]
    dates=[date.fromisoformat(item['capture_date']) for item in observations]
    if any((dates[i]-dates[i-1]).days<1 or (dates[i]-dates[i-1]).days>int(ckpt['max_gap_days'])
           for i in range(1,len(dates))):
        raise ValueError('Fechas no cronológicas o fuera del rango del entrenamiento.')
    arr=np.stack([np.asarray(item['image'].convert('RGB').resize((128,128)),np.float32)
                  .transpose(2,0,1).copy()/255 for item in observations])
    labels=torch.tensor([STAGES.index(normalize_stage(item['stage'])) for item in observations],
                        dtype=torch.long,device=cvae_device)
    with torch.no_grad():
        features,_=cvae.encode(torch.from_numpy(arr).to(cvae_device),labels)
        one_hot=F.one_hot(labels,4).float()
        gaps=torch.tensor([0]+[(dates[i]-dates[i-1]).days for i in range(1,len(dates))],
                          device=cvae_device,dtype=torch.float32)[:,None]/7.
        context=torch.cat([features,one_hot,gaps],1)[None].to(device)
        horizon=torch.tensor([horizon_days],device=device,dtype=torch.float32)
        pred,logits,_,_=model(context,torch.tensor([len(observations)]),horizon,sample=False)
        probabilities=logits.softmax(1)[0].detach().cpu().numpy()
        selected=int(probabilities.argmax())
        # Este resultado ES una imagen hipotética, no una foto observada del fruto.
        image=cvae.decode(pred.to(cvae_device),torch.tensor([selected],device=cvae_device))
        rgb=np.uint8(np.clip(image[0].permute(1,2,0).cpu().numpy()*255,0,255))
    return {'future_stage':STAGES[selected],
            'stage_probabilities':{label:float(probabilities[i]) for i,label in enumerate(STAGES)},
            'synthetic_image':Image.fromarray(rgb), 'horizon_days':horizon_days,
            'note':'Simulación generativa; no equivale a fecha de cosecha ni a evolución observada.'}


def evaluate_temporal_cvae_test(manifest_path: Path, cvae_path: Path, temporal_path: Path):
    """Mide pronóstico de etapa del siguiente instante, en individuos test no vistos.

    El test debe tener >=3 fotografías fechadas y normal=1 del mismo fruto.
    No mide días hasta cosecha ni presenta resultados sobre imágenes ficticias.
    """
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    tc_bundle=load_temporal_cvae(temporal_path,cvae_path)
    cv_bundle=load_cvae(cvae_path)
    model,ckpt,device=tc_bundle
    rows=read_manifest(manifest_path)
    windows=build_temporal_windows(rows, ckpt['max_context'], ckpt['max_gap_days'], include_test=True)['test']
    if not windows:
        raise ValueError('Test longitudinal vacío: se necesitan >=3 capturas normales por fruto.')
    examples=[_sequence_example(win,manifest_path,cv_bundle) for win in windows]
    loader=DataLoader(examples,batch_size=16,shuffle=False,collate_fn=_collate_temporal)
    expected,predicted,latent_errors=[],[],[]
    model.eval()
    with torch.no_grad():
        for context,lengths,target,stages,horizon in loader:
            context,target,stages,horizon=context.to(device),target.to(device),stages.to(device),horizon.to(device)
            latent,logits,_,_=model(context,lengths,horizon,sample=False)
            predicted.extend(logits.argmax(1).cpu().tolist());expected.extend(stages.cpu().tolist())
            latent_errors.extend((latent-target).abs().mean(1).cpu().tolist())
    return {'n_windows_test':len(expected),'n_fruits_test':len({w['fruit_id'] for w in windows}),
            'accuracy_next_stage':float(accuracy_score(expected,predicted)),
            'f1_macro_next_stage':float(f1_score(expected,predicted,labels=[0,1,2,3],average='macro',zero_division=0)),
            'latent_mae':float(np.mean(latent_errors)),
            'confusion_matrix_stage_order':confusion_matrix(expected,predicted,labels=[0,1,2,3]).tolist(),
            'stages':list(STAGES)}
