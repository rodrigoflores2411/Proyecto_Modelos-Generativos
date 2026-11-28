"""Pipeline de arándanos: YOLO (madurez) + CVAE condicional (inspección visual)
+ regresión temporal opcional con fechas observadas.

No asume que el dataset original tiene anotaciones de anomalías ni fechas reales.
"""
from __future__ import annotations

import csv
import json
import random
from datetime import date
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

STAGES = ("inmaduro", "semimaduro", "maduro", "sobremaduro")
STAGE_LABELS = ("Inmaduro", "Semimaduro", "Maduro", "Sobremaduro")
ALIASES = {
    "immature": "inmaduro", "inmaduro": "inmaduro", "unripe": "inmaduro",
    "semi-mature": "semimaduro", "semi_mature": "semimaduro",
    "semimature": "semimaduro", "semimaduro": "semimaduro", "half-ripe": "semimaduro",
    "mature": "maduro", "ripe": "maduro", "maduro": "maduro",
    "overmature": "sobremaduro", "over-mature": "sobremaduro",
    "overripe": "sobremaduro", "sobremaduro": "sobremaduro",
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_stage(name: str) -> str:
    value = str(name).strip().lower().replace(" ", "-")
    if value not in ALIASES:
        raise ValueError(f"Etiqueta de madurez desconocida: {name!r}. Configure aliases.")
    return ALIASES[value]


def get_names(names) -> dict[int, str]:
    if isinstance(names, list):
        names = dict(enumerate(names))
    mapped = {int(k): normalize_stage(v) for k, v in names.items()}
    if set(mapped.values()) != set(STAGES) or len(mapped) != 4:
        raise ValueError(f"Se requieren exactamente 4 estados de madurez: {STAGES}. Encontrado: {mapped}")
    return mapped


def image_folder(root: Path, split: str) -> Optional[Path]:
    names = ("valid", "val") if split == "val" else (split,)
    for name in names:
        for path in (root / name / "images", root / "images" / name, root / name):
            if path.is_dir() and any(f.suffix.lower() in IMG_EXT for f in path.iterdir() if f.is_file()):
                return path
    return None


def label_folder(root: Path, split: str, img_dir: Path) -> Optional[Path]:
    candidates = [img_dir.parent / "labels", root / "labels" / img_dir.name, root / "labels" / ("valid" if split=="val" else split),
                  root / split / "labels", root / ("valid" if split == "val" else split) / "labels"]
    return next((p for p in candidates if p.is_dir()), None)


def make_yolo_yaml(dataset_root: Path, output_path: Path) -> Path:
    """Crea YAML con rutas absolutas verificadas, sin adivinar el orden de clases."""
    import yaml
    dataset_root = Path(dataset_root).expanduser().resolve()
    source = next((p for p in (dataset_root / "data.yaml", dataset_root / "dataset.yaml") if p.is_file()), None)
    if source is None:
        raise FileNotFoundError("Falta data.yaml/dataset.yaml de Roboflow. No inventamos ids de clase.")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    class_map = get_names(data.get("names", {}))
    train = image_folder(dataset_root, "train")
    val = image_folder(dataset_root, "val")
    if not train or not val:
        raise FileNotFoundError("Se necesitan train/images y valid/images (o val/images) con fotografías.")
    config = {"path": str(dataset_root), "train": str(train), "val": str(val),
              "nc": 4, "names": {i: data["names"][i] if isinstance(data["names"],list) else data["names"].get(i, data["names"].get(str(i))) for i in class_map}}
    test = image_folder(dataset_root, "test")
    if test:
        config["test"] = str(test)  # No asignamos train como test.
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return Path(output_path)


def parse_yolo_object(line: str, width: int, height: int):
    """Devuelve (class_id, máscara, bbox, tipo_etiqueta). Soporta polígonos y cajas."""
    values = [float(v) for v in line.strip().split()]
    if len(values) < 5:
        raise ValueError("Etiqueta YOLO incompleta.")
    cls = int(values[0])
    if values[0] != cls:
        raise ValueError("Class ID debe ser entero.")
    coords = np.asarray(values[1:], dtype=np.float32)
    if not np.isfinite(coords).all() or (coords < 0).any() or (coords > 1).any():
        raise ValueError("Coordenadas YOLO deben estar normalizadas en [0, 1].")
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(coords) == 4:
        cx, cy, bw, bh = coords
        x1 = max(0, int(np.floor((cx - bw / 2) * width)))
        x2 = min(width, int(np.ceil((cx + bw / 2) * width)))
        y1 = max(0, int(np.floor((cy - bh / 2) * height)))
        y2 = min(height, int(np.ceil((cy + bh / 2) * height)))
        if x2 <= x1 or y2 <= y1: raise ValueError("Caja vacía.")
        mask[y1:y2, x1:x2] = 1
        kind = "bbox"
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        points = coords.reshape(-1, 2) * np.asarray([width, height], dtype=np.float32)
        points = np.rint(points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width-1)
        points[:, 1] = np.clip(points[:, 1], 0, height-1)
        cv2.fillPoly(mask, [points], 1)
        kind = "polygon"
    else:
        raise ValueError("Etiqueta no corresponde a bbox o polígono YOLO.")
    ys, xs = np.where(mask)
    if not len(xs): raise ValueError("Máscara vacía.")
    return cls, mask, (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)), kind


def crop_fruit(rgb: np.ndarray, box, mask: Optional[np.ndarray] = None, margin: float = 0.08, size: int = 128):
    """Normaliza la apariencia de un fruto y el fondo; el enmascarado es opcional."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    extra = int(max(x2-x1, y2-y1) * margin)
    x1, x2 = max(0, x1-extra), min(w, x2+extra)
    y1, y2 = max(0, y1-extra), min(h, y2+extra)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Coordenadas de fruto inválidas")
    cropped = rgb[y1:y2, x1:x2].copy()
    if mask is not None:
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        roi_mask = mask[y1:y2, x1:x2] > 0
        cropped[~roi_mask] = 24
    return Image.fromarray(cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA))


def generate_crop_manifest(dataset_root: Path, out_dir: Path, min_size: int = 12) -> Path:
    """Extrae cada fruto de anotaciones YOLO existentes y prepara CSV para auditoría humana.

    normal es intencionalmente vacío (NO se inventan etiquetas de normalidad).
    Las fechas y los IDs individuales también quedan vacíos.
    """
    import yaml
    root = Path(dataset_root).expanduser().resolve()
    src = next((f for f in (root/"data.yaml", root/"dataset.yaml") if f.is_file()), None)
    if src is None: raise FileNotFoundError("Falta data.yaml / dataset.yaml")
    names = get_names(yaml.safe_load(src.read_text(encoding="utf-8"))["names"])
    output = Path(out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, problems, box_count = [], [], 0
    for split in ("train", "val", "test"):
        img_dir = image_folder(root, split)
        if img_dir is None: continue
        label_dir = label_folder(root, split, img_dir)
        if label_dir is None: raise FileNotFoundError(f"No se encuentran etiquetas de {split}.")
        for file in sorted(img_dir.iterdir()):
            if file.suffix.lower() not in IMG_EXT: continue
            labels_path = label_dir/(file.stem+".txt")
            if not labels_path.is_file():
                problems.append(f"Sin etiquetas: {file}")
                continue
            rgb = np.array(Image.open(file).convert("RGB"))
            h,w = rgb.shape[:2]
            for index,line in enumerate(labels_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip(): continue
                try:
                    class_id, mask, box, kind = parse_yolo_object(line,w,h)
                    if class_id not in names: raise ValueError(f"Clase {class_id} fuera de YAML")
                    if min(box[2]-box[0],box[3]-box[1]) < min_size: continue
                    if kind == "bbox": box_count += 1
                    crop = crop_fruit(rgb, box, mask, size=128)
                    target = output/split/f"{file.stem}__{index:03}.png"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(target)
                    rows.append({"image_path": str(target.relative_to(output)), "split":split,
                                 "stage":names[class_id], "source_image":str(file),
                                 "object_index":index, "normal":"", "fruit_id":"",
                                 "capture_date":"", "harvest_date":""})
                except Exception as exc:
                    problems.append(f"{labels_path.name} objeto {index}: {exc}")
    if not rows: raise ValueError("No se pudieron extraer frutos anotados. Revise las etiquetas.")
    manifest = output/"manifest.csv"
    fields = ["image_path","split","stage","source_image","object_index","normal","fruit_id","capture_date","harvest_date"]
    with manifest.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (output/"extraction_report.json").write_text(json.dumps({"total_crops":len(rows), "bbox_crops":box_count,"warnings":problems[:100]},ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Extracción: {len(rows)} frutos, {box_count} sin máscara poligonal, {len(problems)} incidencias.")
    return manifest


def read_manifest(path: Path):
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


class FruitCropDataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, verified_normal_only: bool = True):
        self.manifest_path = Path(manifest_path)
        rows = read_manifest(self.manifest_path)
        self.rows = [r for r in rows if r["split"]==split and
                     (not verified_normal_only or r.get("normal","").strip()=="1")]
        self.root = self.manifest_path.parent

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(self.root / r["image_path"]).convert("RGB").resize((128,128))
        arr = np.asarray(img, dtype=np.float32).transpose(2,0,1).copy()/255.0
        return torch.from_numpy(arr), torch.tensor(STAGES.index(normalize_stage(r["stage"])),dtype=torch.long)


class ConditionalVAE(nn.Module):
    """CVAE 128x128 RGB condicionado por etapa de madurez, no simple VAE."""
    def __init__(self, latent_dim: int = 48, n_stages: int = 4):
        super().__init__()
        self.latent_dim, self.n_stages = latent_dim, n_stages
        dims = (3+n_stages,32,64,96,128,128)
        layers=[]
        for a,b in zip(dims[:-1], dims[1:]):
            layers += [nn.Conv2d(a,b,4,2,1),nn.ReLU(inplace=True)]
        self.encoder=nn.Sequential(*layers,nn.Flatten())  # 128 -> 4
        self.mu=nn.Linear(128*4*4,latent_dim)
        self.logvar=nn.Linear(128*4*4,latent_dim)
        self.from_latent=nn.Linear(latent_dim+n_stages,128*4*4)
        rev=(128,128,96,64,32,3)
        d=[]
        for i,(a,b) in enumerate(zip(rev[:-1], rev[1:])):
            d += [nn.ConvTranspose2d(a,b,4,2,1)]
            d += [nn.Sigmoid() if i == len(rev)-2 else nn.ReLU(inplace=True)]
        self.decoder=nn.Sequential(*d)

    def _onehot(self,stage:torch.Tensor):
        return torch.nn.functional.one_hot(stage.long(),num_classes=self.n_stages).float()

    def encode(self,x,stage):
        onehot=self._onehot(stage)[:,:,None,None].expand(-1,-1,x.shape[-2],x.shape[-1])
        feat=self.encoder(torch.cat([x,onehot],dim=1))
        return self.mu(feat),self.logvar(feat)

    def decode(self,z,stage):
        zc=torch.cat([z,self._onehot(stage)],dim=1)
        return self.decoder(self.from_latent(zc).view(-1,128,4,4))

    def forward(self,x,stage,sample:bool=True):
        mu,logvar=self.encode(x,stage)
        z=mu+torch.randn_like(mu)*torch.exp(0.5*logvar) if sample else mu
        return self.decode(z,stage),mu,logvar


class UnconditionalVAE(ConditionalVAE):
    """Control de ablación: arquitectura equivalente, sin información de la etapa."""
    def __init__(self, latent_dim: int = 48):
        super().__init__(latent_dim=latent_dim, n_stages=1)

    def _onehot(self, stage: torch.Tensor):
        return torch.zeros((stage.shape[0], 1), dtype=torch.float32, device=stage.device)


def cvae_loss(recon,x,mu,logvar,beta:float=0.0005):
    pixel_mse=(recon-x).pow(2).flatten(1).mean(1).mean()
    kl=-0.5*(1+logvar-mu.pow(2)-logvar.exp()).sum(dim=1).mean()
    return pixel_mse+beta*kl, float(pixel_mse.detach()), float(kl.detach())


def batch_errors(model, loader, device):
    model.eval(); scores=[]; classes=[]
    with torch.no_grad():
        for x,stage in loader:
            x=x.to(device); stage=stage.to(device)
            recon,_,_=model(x,stage,sample=False)
            scores.extend((recon-x).pow(2).flatten(1).mean(1).cpu().tolist())
            classes.extend(stage.cpu().tolist())
    return np.asarray(scores,dtype=float), np.asarray(classes,dtype=int)


def train_cvae(manifest_path: Path, output_path: Path, epochs: int = 50,
               batch_size: int = 24, learning_rate: float = 2e-4, beta: float = 0.0005,
               latent_dim: int = 48, patience: int = 12, conditioning: bool = True):
    """Entrena exclusivamente con frutos revisados 'normal=1' y calibra con validación normal.

    Sin anotación 'normal' en train y val se rechaza el entrenamiento.
    """
    seed_all()
    train_ds=FruitCropDataset(manifest_path,"train",True)
    val_ds=FruitCropDataset(manifest_path,"val",True)
    if len(train_ds)<20 or len(val_ds)<10:
        raise ValueError(f"Faltan anotaciones humanas: train normal={len(train_ds)}, val normal={len(val_ds)}. Mínimo orientativo: 20 y 10. Complete normal=1/0 en manifest.csv.")
    seen={STAGES.index(normalize_stage(row["stage"])) for row in train_ds.rows}  # clases presentes
    if len(seen)<4:
        raise ValueError(f"CVAE requiere muestras normales verificadas de las 4 clases. Presentes: {sorted(seen)}")
    # Si hay un fruto identificado en ambos sets, abortar (evitar fuga de identidad temporal).
    tr_ids={r["fruit_id"] for r in train_ds.rows if r.get("fruit_id","").strip()}
    va_ids={r["fruit_id"] for r in val_ds.rows if r.get("fruit_id","").strip()}
    if tr_ids & va_ids:
        raise ValueError(f"Fuga de datos: fruit_id presente en entrenamiento y validación: {sorted(tr_ids & va_ids)[:5]}")
    # Una imagen fuente no debe aparecer a ambos lados, incluso sin fruit_id.
    tr_sources = {r.get("source_image", "").strip() for r in train_ds.rows if r.get("source_image", "").strip()}
    va_sources = {r.get("source_image", "").strip() for r in val_ds.rows if r.get("source_image", "").strip()}
    if tr_sources & va_sources:
        raise ValueError(f"Fuga de datos: source_image compartida: {sorted(tr_sources & va_sources)[:5]}")
    if latent_dim < 2 or epochs < 1 or batch_size < 1 or patience < 1 or beta < 0:
        raise ValueError("Parámetros CVAE inválidos: latent_dim>=2, epochs>=1, batch_size>=1, patience>=1, beta>=0")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=(ConditionalVAE(latent_dim=latent_dim) if conditioning else UnconditionalVAE(latent_dim=latent_dim)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    tr_loader=DataLoader(train_ds,batch_size=batch_size,shuffle=True,num_workers=0)
    va_loader=DataLoader(val_ds,batch_size=batch_size,shuffle=False,num_workers=0)
    history=[]; best=float("inf"); best_weights=None; wait=0; best_epoch=0
    for epoch in range(epochs):
        model.train(); total=0.
        for x,stage in tr_loader:
            x=x.to(device);stage=stage.to(device)
            opt.zero_grad(set_to_none=True)
            recon,mu,logvar=model(x,stage)
            loss,rec,kl=cvae_loss(recon,x,mu,logvar,beta)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step(); total+=loss.item()*x.size(0)
        scores,_=batch_errors(model,va_loader,device)
        val=float(scores.mean()); train=float(total/len(train_ds))
        history.append({"epoch":epoch+1,"train_loss":train,"val_mse":val})
        if val < best - 1e-8:
            best=val;best_epoch=epoch+1;wait=0
            best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            wait+=1
        if epoch==0 or (epoch+1)%5==0:
            print(f"Época {epoch+1:03}/{epochs}: pérdida train={train:.5f}, MSE val={val:.5f}")
        if wait >= patience:
            print(f"Parada temprana en época {epoch+1}; mejor validación en época {best_epoch}")
            break
    model.load_state_dict(best_weights)
    scores,stages=batch_errors(model,va_loader,device)
    # Percentil en normales verificados; umbral por clase solo si hay suficiente soporte.
    per_stage={str(i):float(np.quantile(scores[stages==i],0.95)) for i in range(4) if np.sum(stages==i)>=8}
    global_threshold=float(np.quantile(scores,0.95))
    output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.cpu().state_dict(),"latent_dim":model.latent_dim,
                "threshold_global":global_threshold,"threshold_by_stage":per_stage,
                "calibration_n":len(scores),"calibration_method":"95th percentile of verified normal validation crops",
                "normal_review_required":True,"history":history,"stages":list(STAGES),
                "model_type":"conditional" if conditioning else "unconditional_baseline",
                "best_epoch":best_epoch,"latent_dim":latent_dim,"beta":beta},output_path)
    print(f"CVAE guardado: {output_path} | n_val={len(scores)} | umbral global={global_threshold:.5f}")
    return output_path,history


def load_cvae(path:Path,device=None):
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint=torch.load(Path(path),map_location="cpu",weights_only=True)
    if checkpoint.get("stages")!=list(STAGES):
        raise ValueError("Checkpoint incompatible con el orden de etapas del proyecto")
    cls = UnconditionalVAE if checkpoint.get("model_type") == "unconditional_baseline" else ConditionalVAE
    model=cls(latent_dim=int(checkpoint["latent_dim"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model,checkpoint,device


def inspect_crop(crop:Image.Image,stage:str,model,checkpoint,device):
    """Retorna error y mapa de diferencias. La alerta es cribado, no diagnóstico."""
    idx=STAGES.index(normalize_stage(stage))
    arr=np.asarray(crop.convert("RGB").resize((128,128)),dtype=np.float32)/255
    x=torch.from_numpy(arr.transpose(2,0,1).copy())[None].to(device)
    label=torch.tensor([idx],dtype=torch.long,device=device)
    with torch.no_grad():
        recon,_,_=model(x,label,sample=False)
    rec=recon[0].permute(1,2,0).cpu().numpy()
    heat=((arr-rec)**2).mean(axis=2)
    score=float(heat.mean())
    threshold=checkpoint.get("threshold_by_stage",{}).get(str(idx),checkpoint["threshold_global"])
    threshold=float(threshold)
    # Paleta solo visual; no afirmar localización precisa de lesión.
    heat_u8=(255*np.clip(heat/max(np.quantile(heat,0.99),1e-7),0,1)).astype(np.uint8)
    colormap=cv2.applyColorMap(heat_u8,cv2.COLORMAP_TURBO)
    heat_rgb=cv2.cvtColor(colormap,cv2.COLOR_BGR2RGB)
    return {"score":score,"threshold":threshold,"review":score>threshold,
            "reconstruction":Image.fromarray(np.clip(rec*255,0,255).astype(np.uint8)),
            "heatmap":Image.fromarray(heat_rgb)}


def temporal_features(crop:Image.Image,stage:str) -> np.ndarray:
    rgb=np.asarray(crop.convert("RGB").resize((128,128)),dtype=np.uint8)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    samples=[rgb.reshape(-1,3),hsv.reshape(-1,3),lab.reshape(-1,3)]
    feat=[]
    for s in samples:
        feat.extend(s.mean(axis=0)/255)
        feat.extend(s.std(axis=0)/255)
    for channel in range(3):
        hist=np.histogram(hsv[...,channel],bins=8,range=(0,256))[0].astype(np.float32)
        hist/=max(hist.sum(),1)
        feat.extend(hist)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    feat.append(float(np.log1p(cv2.Laplacian(gray,cv2.CV_64F).var())/15))
    feat.extend([float(i==STAGES.index(normalize_stage(stage))) for i in range(4)])
    return np.array(feat,dtype=np.float32)


def train_temporal(manifest_path:Path,model_path:Path,min_fruits:int=12):
    """Regresión por imagen; solo con IDs individuales y fecha de captura/cosecha reales.

    Predicción observacional aproximada, no modelo de evolución longitudinal.
    """
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import mean_absolute_error
    rows=read_manifest(manifest_path)
    data=[];targets=[];groups=[];group_split=[]
    for r in rows:
        if r.get("split") == "test":
            continue  # nunca usar el holdout test en el ajuste ni al seleccionar el modelo
        fruit=r.get("fruit_id","").strip()
        cap=r.get("capture_date","").strip();harvest=r.get("harvest_date","").strip()
        if not fruit or not cap or not harvest: continue
        try:
            d=(date.fromisoformat(harvest)-date.fromisoformat(cap)).days
        except ValueError: continue
        if d<0 or d>90:continue
        path=Path(manifest_path).parent/r["image_path"]
        if not path.is_file():continue
        data.append(temporal_features(Image.open(path),r["stage"]))
        targets.append(d);groups.append(fruit);group_split.append(r["split"])
    if len(set(groups))<min_fruits:
        raise ValueError(f"Sin históricos longitudinales suficientes: {len(set(groups))} frutos únicos; se requieren al menos {min_fruits} con fechas verificadas.")
    # Separar por fruit_id: todas las fotos de un mismo fruto en un solo grupo.
    X=np.stack(data); y=np.array(targets,dtype=float); groups=np.array(groups)
    # Se recomputa la separación agrupada para evitar filtraciones entre particiones del origen.
    gss=GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=42)
    tr,va=next(gss.split(X,y,groups))
    if len(set(groups[tr]))<5 or len(set(groups[va]))<3:
        raise ValueError("No hay suficientes individuos diferentes para entrenamiento/validación")
    model=RandomForestRegressor(n_estimators=160,min_samples_leaf=2,random_state=42,n_jobs=-1)
    model.fit(X[tr],y[tr]); predictions=model.predict(X[va]); mae=float(mean_absolute_error(y[va],predictions))
    model_path=Path(model_path);model_path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"mae_days":mae,"n_fruits":len(set(groups)),
                 "train_fruits":len(set(groups[tr])),"val_fruits":len(set(groups[va])),
                 "input":"single-crop image with actual capture/harvest dates; grouped split"},model_path)
    print(f"Regresión temporal guardada: {model_path}; MAE validación={mae:.2f} días")
    return model_path,mae


def predict_temporal(crop,stage,regressor_bundle):
    x=temporal_features(crop,stage).reshape(1,-1)
    return max(0.,float(regressor_bundle["model"].predict(x)[0]))


def detect_fruits(image:Image.Image,yolo,conf:float=0.25,imgsz:int=640):
    """Predice por fruto; asigna la condición al resultado de YOLO, nunca al CVAE."""
    photo=image.convert("RGB")
    rgb=np.asarray(photo)
    # Ultralytics interpreta ndarray como BGR y PIL como RGB. Mantener PIL
    # evita invertir rojo/azul, especialmente relevante para la madurez.
    # No heredar imgsz=320 del entrenamiento al analizar fotos grandes.
    # retina_masks devuelve máscaras en coordenadas de la foto original.
    result=yolo.predict(source=photo,conf=conf,imgsz=imgsz,retina_masks=True,verbose=False)[0]
    class_map=get_names(yolo.names)
    detections=[]
    if result.boxes is None: return detections
    for k,box in enumerate(result.boxes):
        cls=int(box.cls[0].item())
        if cls not in class_map:continue
        x1,y1,x2,y2=map(float,box.xyxy[0].tolist())
        mask=None
        if result.masks is not None and k<len(result.masks.data):
            mask=result.masks.data[k].detach().cpu().numpy().astype(np.uint8)
            mask=cv2.resize(mask,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
        crop=crop_fruit(rgb,(x1,y1,x2,y2),mask)
        detections.append({"stage":class_map[cls],"confidence":float(box.conf[0]),
                           "bbox":(int(x1),int(y1),int(x2),int(y2)),"crop":crop})
    return detections


def evaluate_cvae_test(manifest_path: Path, checkpoint_path: Path) -> dict:
    """Evalúa alertas contra normal=0/1 REVISADO en el split test independiente.

    normal=0 representa positivo (anomalía); normal=1 representa negativo.
    Sin una clase positiva y otra negativa no son válidos ROC-AUC ni PR-AUC.
    """
    from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                                 f1_score, roc_auc_score, average_precision_score)
    manifest_path = Path(manifest_path)
    rows = [r for r in read_manifest(manifest_path)
            if r["split"] == "test" and r.get("normal", "").strip() in ("0", "1")]
    if not rows:
        raise ValueError("No hay ejemplos revisados (normal=0/1) en el conjunto test.")
    model, checkpoint, device = load_cvae(checkpoint_path)
    scores, labels, alarms, thresholds = [], [], [], []
    for row in rows:
        crop = Image.open(manifest_path.parent / row["image_path"]).convert("RGB")
        r = inspect_crop(crop, row["stage"], model, checkpoint, device)
        scores.append(r["score"])
        labels.append(int(row["normal"] == "0"))
        alarms.append(int(r["review"]))
        thresholds.append(r["threshold"])
    if len(set(labels)) < 2:
        raise ValueError("Para calcular sensibilidad/especificidad y AUC se requieren frutos normales y anómalos en test.")
    tn, fp, fn, tp = confusion_matrix(labels, alarms, labels=[0,1]).ravel()
    return {"total_test": len(rows),"anomaly_cases":int(sum(labels)),
            "precision_anomaly":float(precision_score(labels, alarms, zero_division=0)),
            "recall_anomaly":float(recall_score(labels, alarms, zero_division=0)),
            "f1_anomaly":float(f1_score(labels, alarms, zero_division=0)),
            "specificity_normal":float(tn/(tn+fp)) if tn+fp else None,
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "roc_auc_score_raw_mse":float(roc_auc_score(labels,scores)),
            "average_precision_raw_mse":float(average_precision_score(labels,scores)),
            "threshold_source":checkpoint.get("calibration_method"),
            "warning":"La puntuación mide desviación visual, no identifica la causa patológica."}


def run_cvae_ablation(manifest_path: Path, output_dir: Path, epochs: int = 30,
                      latent_dim: int = 48, beta: float = 0.0005) -> Path:
    """Experimento reproducible con y sin condición de madurez, usando igual train/val.

    No observa el conjunto test ni decide qué variante es mejor en general.
    El test independiente debe abrirse solo tras fijar las configuraciones.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for conditioning, label in ((False, "vae_sin_condicion"), (True, "cvae_condicional")):
        path = output_dir / (label + ".pt")
        _, history = train_cvae(manifest_path, path, epochs=epochs, latent_dim=latent_dim,
                                beta=beta, conditioning=conditioning)
        records.append({"modelo": label, "epocas": len(history),
                        "mejor_mse_validacion": min(h["val_mse"] for h in history),
                        "checkpoint": str(path), "con_condicion": conditioning,
                        "evaluacion": "validación interna; no test"})
    csv_path = output_dir / "ablacion_validacion.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    return csv_path
