"""Pruebas sintéticas: verifican exportación, API, auditoría y ablación (no desempeño)."""
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image

from nucleo.analysis_service import (InvalidPhoto, MAX_BYTES, analyze_image, build_report_zip,
                              open_photo, safe_name, summarize, to_csv_bytes,
                              to_json_bytes)
from nucleo.dataset_audit import audit_manifest_rows
from nucleo.blueberry_core import UnconditionalVAE, read_manifest


class Box:
    def __init__(self, cls, confidence, bbox):
        self.cls = torch.tensor([cls])
        self.conf = torch.tensor([confidence])
        self.xyxy = torch.tensor([bbox], dtype=torch.float32)


class FakeYOLO:
    names = ['immature', 'semi-mature', 'mature', 'overmature']
    def predict(self, source, conf, verbose, **kwargs):
        class Output:
            boxes = [Box(0, 0.91, [5, 5, 70, 70]), Box(2, 0.78, [78, 5, 145, 70])]
            masks = None
        return [Output()]


class TestExtended(unittest.TestCase):
    def setUp(self):
        self.photo = Image.fromarray(np.full((100, 155, 3), 115, dtype=np.uint8))

    def test_image_validation_and_orientation(self):
        out = BytesIO(); self.photo.save(out, 'PNG')
        self.assertEqual(open_photo(out.getvalue()).size, self.photo.size)
        with self.assertRaises(InvalidPhoto):
            open_photo(b'not an image')
        with self.assertRaises(InvalidPhoto):
            open_photo(b'\x00' * (MAX_BYTES + 1))

    def test_yolo_receives_rgb_photo_and_explicit_resolution(self):
        # Un color asimétrico descubre la inversión RGB/BGR que las fotos
        # grises de las pruebas de exportación no podían detectar.
        photo = Image.new('RGB', (155, 100), (210, 35, 70))
        class RecordingYOLO(FakeYOLO):
            def predict(inner, source, conf, verbose, **kwargs):
                self.assertIsInstance(source, Image.Image)
                self.assertEqual(source.getpixel((10, 10)), (210, 35, 70))
                self.assertEqual(kwargs['imgsz'], 960)
                self.assertTrue(kwargs['retina_masks'])
                return super().predict(source, conf, verbose, **kwargs)
        result = analyze_image(photo, 'rgb.png', RecordingYOLO(), image_size=960)
        self.assertEqual(result['visuals'][0]['crop'].getpixel((10, 10)), (210, 35, 70))
        self.assertEqual(result['detection_settings']['image_size'], 960)

    def test_invalid_detection_resolution(self):
        with self.assertRaisesRegex(ValueError, 'YOLO'):
            analyze_image(self.photo, 'photo.png', FakeYOLO(), image_size=777)

    def test_inference_and_reports_without_auxiliary_models(self):
        analysis = analyze_image(self.photo, '../reporte.png', FakeYOLO(), confidence=0.3)
        self.assertEqual(len(analysis['items']), 2)
        self.assertEqual([r['madurez'] for r in analysis['items']], ['inmaduro', 'maduro'])
        self.assertTrue(all(r['requiere_revision'] is None for r in analysis['items']))
        self.assertEqual(summarize([analysis])['evaluados_cvae'], 0)
        self.assertEqual(summarize([analysis])['alertas'], 0)
        rows = list(csv.DictReader(to_csv_bytes([analysis]).decode('utf-8-sig').splitlines()))
        self.assertEqual(len(rows), 2)
        self.assertEqual(json.loads(to_json_bytes([analysis]))['resumen']['frutos'], 2)
        with ZipFile(BytesIO(build_report_zip([analysis]))) as archive:
            names = archive.namelist()
            self.assertIn('resultados.json', names)
            self.assertIn('resultados.csv', names)
            self.assertTrue(any(n.endswith('_anotada.png') for n in names))
            self.assertFalse(any('reconstruccion' in n for n in names))
            self.assertTrue(all('..' not in n for n in names))
        self.assertNotIn('/', safe_name('../../x.jpg'))

    def test_audit_flags_leakage_invalid_dates_and_missing_review(self):
        rows = [
            {'image_path': 'train/a.png', 'split': 'train', 'stage':'inmaduro', 'normal':'1',
             'fruit_id':'fr01','source_image':'a.jpg','capture_date':'2026-01-05','harvest_date':'2026-01-07'},
            {'image_path': 'val/a.png', 'split': 'val', 'stage':'maduro', 'normal':'',
             'fruit_id':'fr01','source_image':'a.jpg','capture_date':'2026-01-10','harvest_date':'2026-01-08'},
            {'image_path': 'test/a.png', 'split':'test', 'stage':'maduro', 'normal':'0', 'fruit_id':'fr03'},
        ]
        r = audit_manifest_rows(rows)
        self.assertGreaterEqual(r['errores'], 3)
        self.assertFalse(r['evaluacion_cvae_apta']) # falta normal=1 en test
        self.assertEqual(r['historial_fechado_frutos'], 1)
        self.assertEqual(r['normalidad']['sin_revisar'], 1)

    def test_unconditional_vae_invariant_to_labels(self):
        torch.manual_seed(8)
        model = UnconditionalVAE(latent_dim=4).eval()
        x = torch.rand(1, 3, 128, 128)
        with torch.no_grad():
            a = model(x, torch.tensor([0]), sample=False)[0]
            b = model(x, torch.tensor([3]), sample=False)[0]
        self.assertTrue(torch.allclose(a,b))

    def test_manifest_bom_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'manifest.csv'
            p.write_text('\ufeffimage_path,split,stage,normal\ntrain/a.png,train,maduro,1\n', encoding='utf-8')
            self.assertEqual(read_manifest(p)[0]['image_path'],'train/a.png')


if __name__ == '__main__':
    unittest.main()

class TestAPI(unittest.TestCase):
    def test_health_and_missing_yolo(self):
        try:
            from fastapi.testclient import TestClient
            import api
        except ImportError:
            self.skipTest('Dependencias FastAPI opcionales ausentes')
        with TestClient(api.app) as client:
            self.assertEqual(client.get('/health').status_code, 200)
            if not api.YOLO_PATH.is_file():
                response = client.post('/predict', files={'file': ('a.png', b'xx', 'image/png')})
                self.assertEqual(response.status_code, 503)

    def test_gallery_generates_per_stage(self):
        from nucleo.analysis_service import generate_conditioned_samples
        from nucleo.blueberry_core import ConditionalVAE, STAGES
        model = ConditionalVAE(latent_dim=4).eval()
        loaded = (model, {'model_type':'conditional'}, torch.device('cpu'))
        result = generate_conditioned_samples(loaded, seed=8, samples_per_stage=2)
        self.assertEqual(set(result), set(STAGES))
        self.assertEqual(result['maduro'][0].size, (128,128))
        self.assertEqual(np.asarray(result['maduro'][0]).shape, (128,128,3))

class TestAPIActual(unittest.TestCase):
    def test_predict_with_stub_yolo_does_not_invent_optional_results(self):
        try:
            from fastapi.testclient import TestClient
            import api
            from unittest.mock import patch
        except ImportError:
            self.skipTest('Dependencias FastAPI opcionales ausentes')
        buf = BytesIO()
        Image.new('RGB', (155, 100), (115,115,115)).save(buf, format='PNG')
        with tempfile.TemporaryDirectory() as tmp:
            placeholder = Path(tmp) / 'fake_weights.pt'
            placeholder.write_bytes(b'placeholder test')
            def model_stub(path, loader):
                if path == placeholder:
                    return FakeYOLO(), None
                return None, 'pesos no disponibles'
            with patch.object(api, 'YOLO_PATH', placeholder), patch.object(api, '_optional', side_effect=model_stub):
                with TestClient(api.app) as client:
                    r = client.post('/predict', files={'file':('fruit.png',buf.getvalue(),'image/png')})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()['resultado']['cantidad_frutos'], 2)
            self.assertEqual(r.json()['resultado']['frutos'][0]['estado_anomalia'], 'no_evaluado')
