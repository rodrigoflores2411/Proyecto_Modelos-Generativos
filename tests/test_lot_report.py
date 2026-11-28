"""Pruebas de las reglas del reporte agronómico por lote (datos artificiales)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image

from nucleo.lot_report import HarvestRules, build_lot_report, lot_report_csv, lot_report_html


def analysis(name, **counts):
    items = [{"madurez": stage, "confianza_yolo": 0.9, "requiere_revision": None}
             for stage, n in counts.items() for _ in range(n)]
    return {"filename": name, "items": items, "annotated": Image.new("RGB", (64, 48), "white")}


class TestLotReport(unittest.TestCase):
    def test_counts_and_most_advanced_stage(self):
        report = build_lot_report([analysis("a.jpg", inmaduro=6, semimaduro=2, maduro=2),
                                   analysis("b.jpg", inmaduro=10)])
        first, second = report["fotografias"]
        self.assertEqual(first["frutos"], 10)
        self.assertEqual(first["etapa_mas_avanzada"], "maduro")
        self.assertEqual(first["etapa_dominante"], "inmaduro")
        self.assertEqual(second["etapa_mas_avanzada"], "inmaduro")
        self.assertEqual(report["resumen"]["frutos"], 20)
        self.assertEqual(report["resumen"]["conteo"]["inmaduro"], 16)

    def test_decisions(self):
        cases = [(dict(maduro=18, semimaduro=2), "cosecha_general", "Sí"),
                 (dict(maduro=10, inmaduro=10), "cosecha_selectiva", "Parcial"),
                 (dict(maduro=2, inmaduro=18), "esperar", "No"),
                 (dict(maduro=14, sobremaduro=6), "cosecha_prioritaria", "Sí, con prioridad"),
                 (dict(maduro=3), "sin_datos", "Sin datos suficientes")]
        for counts, decision, answer in cases:
            summary = build_lot_report([analysis("x.jpg", **counts)])["resumen"]
            self.assertEqual((summary["decision"], summary["cosechar_todo"]), (decision, answer), counts)

    def test_heterogeneous_lot_and_exports(self):
        analyses = [analysis("listo.jpg", maduro=20), analysis("verde.jpg", inmaduro=20)]
        report = build_lot_report(analyses, lote="Lote <7>")
        self.assertTrue(report["resumen"]["lote_heterogeneo"])
        self.assertEqual(report["resumen"]["decision"], "cosecha_selectiva")
        page = lot_report_html(report, analyses).decode("utf-8")
        self.assertIn("Lote &lt;7&gt;", page)
        self.assertIn("data:image/jpeg;base64,", page)
        self.assertIn("TOTAL DEL LOTE", lot_report_csv(report).decode("utf-8-sig"))

    def test_invalid_rules_and_harvested_context(self):
        with self.assertRaises(ValueError):
            build_lot_report([], HarvestRules(general_pct=20, selectiva_pct=30))
        report = build_lot_report([analysis("c.jpg", maduro=25)], contexto="cosechado")
        self.assertEqual(report["resumen"]["cosechar_todo"], "No aplica")


if __name__ == "__main__":
    unittest.main()


class StripMetadataTest(unittest.TestCase):
    def test_open_photo_descarta_exif_y_gps(self):
        from io import BytesIO
        from PIL import Image
        from nucleo.analysis_service import open_photo
        exif = Image.Exif()
        exif[0x010F] = "CamaraDePrueba"                      # fabricante
        exif[0x8825] = {1: "S", 2: (8.0, 6.0, 0.0)}          # bloque GPS
        buffer = BytesIO()
        Image.new("RGB", (40, 30), (10, 120, 200)).save(buffer, "JPEG", exif=exif)
        with Image.open(BytesIO(buffer.getvalue())) as original:
            self.assertTrue(len(original.getexif()) > 0)
        photo = open_photo(buffer.getvalue())
        self.assertEqual(photo.size, (40, 30))
        self.assertEqual(len(photo.getexif()), 0)
        self.assertEqual(photo.info, {})
