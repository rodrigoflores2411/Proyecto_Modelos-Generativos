# 🫐 Blueberry Vision — v5 | Generación de arándanos condicionada por madurez (CVAE espacial + Flow Matching)

**Sistema de apoyo a inspecciones agroindustriales con visión por computadora y modelos generativos.** Se parte del proyecto anterior de clasificación de arándanos, se mantiene YOLO para los cuatro estados visuales de madurez y se incorpora un **Autoencoder Variacional Condicional (CVAE)** entrenado con frutos normales revisados para obtener reconstrucciones y alertas de desviación visual.

> **No es un diagnóstico agronómico.** El sistema no identifica la causa de una mancha o lesión, no mide composición interna y tampoco garantiza aptitud de cosecha. Las predicciones de días solo son válidas si se entrena con fechas históricas reales y se valida sobre frutos independientes. El repositorio incluye el código, los pesos entrenados (`models/`), las métricas y las figuras. **No incluye las imágenes del dataset** (`data/raw`, `data/crops`, `data/cache`): se descargan y regeneran con `recuperar_dataset_yolo.ipynb` y el notebook principal. Sin ellas la aplicación genera imágenes y analiza fotografías con normalidad; solo quedan desactivadas la explicación por recorte real más parecido y la auditoría del dataset.

## Novedades de la v5: generador nítido, equidad, privacidad y explicabilidad

**Generador nítido (`generativo/generative_nitidez.py`).** El primer generador producía frutos borrosos. El nuevo combina un **CVAE de latente espacial 12×8×8** (pérdidas L1 + perceptual VGG16 + PatchGAN) con **Flow Matching condicional** sobre ese latente y **guía sin clasificador**. Se entrena en CPU en unas 2.5 horas.

| Medida (frente a 2447 recortes reales de validación + prueba) | Generador anterior | Generador nítido |
|---|---|---|
| FID de las imágenes generadas | 232.9 | 100.1 |
| KID ×1000 | 208.0 | 65.3 |
| Imágenes que el clasificador juez reconoce en la etapa pedida | 50 % | 83 % |
| Error cuadrático de reconstrucción en prueba | 0.0049 | 0.0015 |

Límites medidos: la etapa sobremadura (63 recortes de entrenamiento) es la peor generada (KID ×1000 de 157.7, consistencia 32 %) y sus sintéticos suben el recall del clasificador de 0.21 a 0.35, menos que el sobremuestreo clásico (0.81). La prueba de vecinos más cercanos no encuentra copia del conjunto de entrenamiento.

```bash
python -m generativo.generative_nitidez --quick   # prueba de integridad
python -m generativo.generative_nitidez           # entrenamiento y evaluación completos (reutiliza lo ya hecho)
python -m generativo.equidad_etapas               # recall por etapa y brecha de equidad antes y después de mitigar
```

Genera `models/nitido_autoencoder.pt`, `models/nitido_flow_matching.pt`, `resultados_generativos/metricas_nitidez.json`, `equidad_etapas.json` y las figuras `fig_nitidez_*.png`. La sección 23 del cuaderno muestra las tablas, el historial de entrenamiento y una generación en vivo.

**Ética y cumplimiento (matriz EICE).**

- **Equidad:** `generativo/equidad_etapas.py` mide el recall de cada etapa y la brecha entre la mejor y la peor, antes y después de cada mitigación. En el conjunto de prueba la brecha baja de 0.49 a 0.24 con sobremuestreo y aumento clásico; con solo sintéticos no mejora (0.49). En validación + prueba: 0.78 sin mitigar, 0.19 con sobremuestreo, 0.64 con sintéticos y 0.34 combinando ambos.
- **Privacidad (Ley N.° 29733):** al cargar una fotografía se eliminan sus metadatos EXIF/GPS (`nucleo/analysis_service.py`, función `strip_metadata`, con prueba automática); las fotografías se procesan en memoria y no se guardan ni se envían a terceros.
- **Transparencia y explicabilidad:** cada galería sintética lleva un aviso de contenido generado por IA y, junto a cada imagen, el recorte real de entrenamiento más parecido con su distancia (`generativo/generative_nitidez.py`, función `nearest_train`).
- **Supervisión humana:** la recomendación de cosecha se obtiene con reglas explícitas y debe confirmarla el responsable de cosecha.

## Novedades de la v4: enfoque generativo y reporte agronómico de lote

**Estudio generativo (`generativo/generative_lab.py`).** El centro del proyecto pasa a ser la generación de arándanos sintéticos condicionada por madurez, evaluada con métricas generativas:

- El CVAE se entrena con **todos los recortes de train** (para generar por etapa basta la etiqueta de madurez), con un barrido de β y la ablación VAE sin condición.
- Sobre su espacio latente se entrenan dos priors aprendidos, **RealNVP** (que ahora también muestrea, invirtiendo el flujo) y **Flow Matching**, y se comparan con el prior N(0,I).
- Se calculan **FID y KID** frente a recortes reales de validación y prueba, la consistencia de la condición de madurez y un experimento de utilidad: clasificador entrenado con reales, aumento clásico, sobremuestreo y sintéticos para la clase escasa (sobremaduro).

```bash
python -m generativo.generative_lab --quick   # prueba de integridad (unos 9 minutos en CPU)
python -m generativo.generative_lab           # estudio completo; reutiliza los checkpoints ya entrenados
```

Genera `models/cvae_generativo.pt`, `models/flow_matching_generativo.pt`, `models/realnvp_generativo.pt` y la carpeta `resultados_generativos/` (métricas en JSON, figuras y registro). Los pesos piloto anteriores no se modifican. FID y KID usan la Inception-v3 de torchvision: sirven para comparar los modelos de este proyecto entre sí, no contra cifras publicadas.

**Reporte agronómico de lote (`nucleo/lot_report.py`).** En la pestaña *Inspección y reporte de lote* se suben varias fotografías y se obtiene, por fotografía y para el lote: número de arándanos detectados, conteo por etapa, etapa más avanzada presente y una recomendación de cosecha (general, selectiva, prioritaria o esperar), descargable en HTML imprimible a PDF y en CSV. La recomendación aplica **reglas con umbrales configurables** en la barra lateral; no es un modelo aprendido y debe confirmarla un responsable agronómico.

## Recuperar dataset y reentrenar YOLO tras perder los pesos

El archivo [`recuperar_dataset_yolo.ipynb`](recuperar_dataset_yolo.ipynb) permite descargar desde Roboflow la **versión 1** del dataset original `blueberry-images-seg-m9iwk`, confirmar la estructura de las etiquetas, utilizar GPU CUDA y generar un nuevo `models/yolo_madurez.pt`. La descarga **no recupera los pesos locales borrados**. Para detalles y advertencias de seguridad consulta [`docs/RECUPERACION_YOLO.md`](docs/RECUPERACION_YOLO.md).

## Novedades de la v3

Se incorporaron **tres modelos generativos entrenables**, integrados con el CVAE original y con la interfaz de Streamlit. En esta entrega **solo se incluye el código y tests con datos sintéticos**, no pesos ajustados a fotografías de arándanos.

| Modelo nuevo | Función | Requisitos |
|---|---|---|
| **Conditional RealNVP — Normalizing Flows** | Detección complementaria de anomalías mediante NLL latente y umbral calibrado | CVAE entrenado + muestras normales revisadas train/val; test etiquetado para rendimiento |
| **Latent Conditional Flow Matching** | Generación sintética de recortes visualmente normales por etapa de madurez | CVAE entrenado + fotografías normales revisadas |
| **Temporal CVAE con GRU** | Pronóstico experimental de siguiente etapa y fotografía futura **simulada** | CVAE entrenado + historial real de >=3 capturas por fruto; fechas y IDs independientes |

**Instrucciones, ecuaciones, diagramas, argumentos de entrenamiento y límites:** [`docs/EXTENSIONES_V3.md`](docs/EXTENSIONES_V3.md).

### Entrenamiento rápido de las extensiones

```bash
python -m generativo.train_extensions --model flow --epochs 35 --batch-size 64
python -m generativo.train_extensions --model matching --epochs 35 --batch-size 64
# SOLO con fechas e identidades verdaderas:
python -m generativo.train_extensions --model temporal --epochs 45 --batch-size 16
```

Cada comando necesita un `models/cvae_madurez.pt` entrenado y un `data/crops/manifest.csv` revisado. Si faltan, **se detiene**. Se guarda un hash de los pesos CVAE para garantizar compatibilidad con las extensiones. Las pruebas se ejecutan con `python -m unittest discover -s tests -v`.

## Funcionalidades reales del código

| Módulo | Qué incorpora | Condición para usarlo |
|---|---|---|
| **YOLO** | Detección/segmentación y clasificación inmaduro, semimaduro, maduro y sobremaduro | Dataset y checkpoint compatibles |
| **CVAE condicional** | Codificación de 128×128 RGB con condición de madurez, reconstrucción y diferencias por píxel | Recortes normales verificados en train/val, checkpoint entrenado |
| **Alertas** | Umbral calibrado con percentil 95 de error en val normal y visualización de mapa de error | Calibración; test independiente para afirmar rendimiento |
| **Predicción temporal** | Regresión por fotografía de días hasta cosecha, métricas MAE con separación por `fruit_id` | `capture_date`, `harvest_date` y `fruit_id` reales |
| **Análisis de lotes** | Subir hasta 15 fotos, resultados por fruto, filtros y resumen de etapas | YOLO entrenado (CVAE/temporal opcionales) |
| **Informes exportables** | CSV, JSON y ZIP con detecciones anotadas, crops, reconstrucciones y mapas | Haber ejecutado un lote |
| **Auditoría de dataset** | Conteos, distribución por etapas/splits, fechas inválidas, etiquetas faltantes, fugas de identidad/fuente | `manifest.csv` local o subido |
| **Etiquetado asistido** | Revisar recortes, guardar decisión de normalidad en sesión y descargar CSV editado | Imágenes de recortes locales para revisión visual |
| **Evaluación** | Historial CVAE, evaluación en test etiquetado, métricas YOLO en partición declarada y MAE guardado | Modelos, anotaciones reales y test suficiente |
| **Laboratorio generativo** | Muestras sintéticas condicionadas por etapa a partir de la misma variable latente | CVAE condicional entrenado |
| **API REST** | `GET /health`, `POST /predict`, JSON por fruto | FastAPI, dependencias y YOLO entrenado |
| **Experimento de ablación** | Comparación VAE sin condición versus CVAE con condición, misma partición y configuración | Manifest con muestras normales de train y val |

## 1. Estructura del proyecto

```text
blueberry_cvae_proyecto/
├── app.py                        # Aplicación web Streamlit (demo en vivo)
├── api.py                        # API REST FastAPI (opcional)
├── iniciar_windows.bat           # Abre la aplicación con doble clic
├── Blueberry_Vision_v3_3_Notebook_Corregido.ipynb   # Notebook principal con todas las salidas
├── recuperar_dataset_yolo.ipynb  # Descarga del dataset y reentrenamiento de YOLO
├── nucleo/                       # Detección, análisis de fotos y reporte de lote
│   ├── blueberry_core.py         # YOLO + VAE/CVAE + entrenamiento + métricas
│   ├── analysis_service.py       # Carga de fotos (sin metadatos), inferencia de lotes, exportes
│   ├── lot_report.py             # Reporte agronómico de lote con reglas explícitas
│   ├── dataset_audit.py          # Auditoría del manifest y fugas entre particiones
│   ├── agronomic_estimator.py    # Referencias agronómicas orientativas
│   └── visual_labeler.py         # Etiquetado asistido de recortes (notebook)
├── generativo/                   # Modelos generativos y su evaluación
│   ├── generative_nitidez.py     # Generador nítido: CVAE espacial + Flow Matching con guía
│   ├── generative_lab.py         # Primer estudio: barrido de β, RealNVP, Flow Matching, FID/KID
│   ├── generative_extensions.py  # RealNVP, Flow Matching y CVAE temporal (v3)
│   ├── equidad_etapas.py         # Recall por etapa y brecha de equidad
│   └── train_extensions.py       # Entrenamiento rápido de las extensiones v3
├── tests/                        # 25 pruebas automáticas
├── models/                       # Pesos entrenados
├── data/                         # Dataset, recortes y caché
├── resultados_generativos/       # Métricas JSON, figuras y registros
├── resultados_inferencia/        # Ejemplos de detección y reporte de lote
├── informe/                      # Informe IEEE (DOCX, PDF) y su generador
├── docs/                         # EXTENSIONES_V3.md y RECUPERACION_YOLO.md
├── notebooks_antiguos/           # Versiones anteriores del notebook (no actualizadas)
├── requirements.txt
└── Dockerfile
```

Cuando se creen en su equipo, los archivos se guardarán en:

```text
data/raw/blueberry/             # Dataset descargado con data.yaml, imágenes y etiquetas
   train/images/  train/labels/
   valid/images/  valid/labels/
   test/images/   test/labels/
data/crops/manifest.csv         # Frutos extraídos; revisar normal=1 o normal=0
models/yolo_madurez.pt          # YOLO compatible con clases y formato
models/cvae_madurez.pt          # CVAE condicionado, calibrado
models/temporal_regressor.joblib # Regresor anterior con fechas reales (opcional)
models/normalizing_flow.pt       # RealNVP con calibración normal val
models/flow_matching.pt          # Generador latente de frutos normales
models/temporal_cvae.pt          # GRU-CVAE con secuencias longitudinales reales
```

## 2. Instalación y puesta en marcha

Se recomienda **Python 3.10–3.12** y entorno virtual. Con una GPU NVIDIA instale primero PyTorch con soporte CUDA conforme a su versión de controlador (en vez de forzar la compilación CPU). Instrucciones oficiales: https://pytorch.org/get-started/locally/

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

En Windows también puede abrir `iniciar_windows.bat` con doble clic, **después de instalar las dependencias**. En Linux o macOS ejecute `python -m streamlit run app.py` desde la carpeta del proyecto.

**API opcional**, disponible en `http://127.0.0.1:8000/docs`:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
curl -X POST "http://127.0.0.1:8000/predict?confidence=0.3" \
  -F "file=@foto_arandanos.jpg"
```

`GET /health` confirma presencia de archivos; **no valida científicamente** modelos o precisión. `POST /predict` devuelve por fruto etapa, confianza, caja, score CVAE, umbral, alerta y días si el modelo opcional está disponible. La API no incluye autenticación ni rate limit: **no debe exponerse públicamente tal como está**.

## 3. Datos y normalización de etiquetas

El notebook no descarga automáticamente ningún dataset de terceros. Configure su ruta en `DATASET_DIR`, por ejemplo `data/raw/blueberry`. El conjunto debe contener `data.yaml` y las anotaciones YOLO originales. El programa verifica que existan exactamente cuatro etapas aunque su orden en el YAML sea diferente. Acepta nombres comunes en inglés y español (`immature`, `semi-mature`, `mature`, `overmature`, etc.).

Si las etiquetas incluyen polígonos YOLO (coordenadas de vértices), entrene `yolov8n-seg.pt`. Si incluyen únicamente bbox XYWH, use un modelo de detección, no uno de segmentación. El sistema genera recortes por cada objeto detectado o anotado. El fondo se normaliza para polígonos; con bbox habrá píxeles de fondo dentro del recorte.

Generación de recortes desde el notebook:

```python
from pathlib import Path
from blueberry_core import generate_crop_manifest
manifest = generate_crop_manifest(Path('data/raw/blueberry'), Path('data/crops'))
```

Complete **manualmente** los campos del `manifest.csv`:

- `normal=1`: fruto normal para su etapa, verificado por un revisor.
- `normal=0`: caso sospechoso/anómalo, verificado por un revisor.
- `normal` vacío: todavía sin revisar; **no** ingresa al entrenamiento del CVAE.
- `fruit_id`: identificador individual consistente entre fotografías y fechas.
- `capture_date`, `harvest_date`: fechas **reales**, ISO `AAAA-MM-DD`.
- `split`: `train`, `val`, `test`. Evite repartir fotos del mismo fruto/fuente/lote entre particiones.

En la pestaña **Auditoría** se pueden revisar etiquetas y descargar un manifiesto editado. La descarga **no modifica automáticamente** el fichero local: sustituya el CSV de trabajo antes de entrenar.

## 4. Entrenamiento de modelos

**YOLO.** El notebook incluye preparación YAML, entrenamiento opcional y evaluación posterior. Configure `RUN_YOLO_TRAINING = True` cuando el dataset esté disponible. Copie el mejor checkpoint a `models/yolo_madurez.pt`.

**CVAE.** Arquitectura: entrada RGB 128×128 + one-hot de madurez; codificador convolucional, medias y logvar de distribución latente, muestreo reparametrizado, decodificador condicionado, pérdida MSE + β·KL. Entrene solo en registros `normal=1` de train. Valide con normales distintos en val.

```python
from pathlib import Path
from blueberry_core import train_cvae
modelo, historial = train_cvae(
    Path('data/crops/manifest.csv'), Path('models/cvae_madurez.pt'),
    epochs=50, batch_size=24, latent_dim=48, beta=0.0005, patience=12
)
```

Los mínimos funcionales implementados (20 normales train, 10 normales val y 4 etapas en train) son para ejecutar el código: **no prueban suficiencia estadística**. Con pocos ejemplos hay riesgo severo de sobreajuste.

**Estimar días.** Entrene el regresor solo con al menos 12 frutos identificados con fechas reales. Es un Random Forest sobre rasgos visuales de **una fotografía**, no un modelo recurrente. El resultado es aproximado y necesita validación independiente por lote y variedad.

```python
from blueberry_core import train_temporal
train_temporal(Path('data/crops/manifest.csv'), Path('models/temporal_regressor.joblib'))
```

**Ablación.** Compare control VAE y CVAE para observar si la madurez condicionada mejora la reconstrucción en validación. Mantenga test independiente, sin selección de hiperparámetros a partir de él.

```python
from blueberry_core import run_cvae_ablation
run_cvae_ablation(Path('data/crops/manifest.csv'), Path('models/ablation'), epochs=30)
```

## 5. Evaluación y limitaciones científicas

- **Madurez YOLO:** métricas `mAP50`, `mAP50-95` de cajas y máscaras según su tarea, evaluación en imágenes independientes, matriz de confusión si se generan predicciones etiquetadas por clase.
- **CVAE:** calibración de percentil 95 en normales de val y evaluación únicamente en test con normales y anómalos revisados: precisión, recall/sensibilidad, F1, especificidad, ROC-AUC y AP. El color del mapa solo representa **error de reconstrucción**; no es segmentación de manchas o enfermedades.
- **Temporal:** MAE guardado sobre identidades de validación separadas. No extrapolar a otras variedades o estaciones sin validación.
- **Robustez:** probar cámaras, exposición, sombras, superficie cérea de los frutos, fondos, oclusión, lotes y variedades. Revisar por separado los falsos positivos y los defectos no detectados.
- **Buenas prácticas:** conservar un test independiente, inspección experta de las etiquetas, trazabilidad de versiones, minimización de datos e imágenes y control de acceso al desplegar.

### Diagrama de procesamiento

```mermaid
flowchart TD
  A[Fotografía o lote] --> B[YOLO detecta y clasifica madurez]
  B --> C[Recortes individuales]
  C --> D[CVAE condicionado por clase]
  C --> E[Regresión opcional de días]
  D --> F[Reconstrucción y error vs umbral]
  F --> G[Alerta de revisión visual]
  E --> H[Días solo si hay históricos reales]
  B --> I[Dashboard y reportes por fruto]
  G --> I
  H --> I
  I --> J[CSV / JSON / ZIP / API]
```

## 6. Pruebas y archivos entregados

Ejecute `python -m unittest discover -s tests -v`. Las pruebas usan datos artificiales **para validar integridad del código** y no miden precisión del clasificador ni la capacidad real de detectar anomalías. El notebook configura `RUN_* = False` por defecto para evitar entrenar sin datos y sin revisión.

### Referencias técnicas oficiales

- [Ultralytics — formato YOLO de segmentación](https://docs.ultralytics.com/datasets/segment/)
- [Ultralytics — entrenamiento](https://docs.ultralytics.com/modes/train/)
- [PyTorch — instalación](https://pytorch.org/get-started/locally/)
- [Streamlit — documentación](https://docs.streamlit.io/)
- [FastAPI — documentación](https://fastapi.tiangolo.com/)
