import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import ezdxf

import gui


class GuiLayoutAndDefaultsTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:  # pragma: no cover - only on a display-less CI host
            self.skipTest(f"Tk display unavailable: {exc}")
        self.root.withdraw()
        self.app = gui.AirfoilConverterApp(self.root)
        self.root.update_idletasks()

    def tearDown(self):
        self.root.destroy()

    @staticmethod
    def _row(widget):
        return int(widget.grid_info()["row"])

    def test_defaults_are_1_percent_cut_and_all_optional_overlays_off(self):
        app = self.app
        self.assertEqual(app.truncate_mode.get(), "按弦长百分比")
        self.assertEqual(app.truncate_value.get(), "1")
        self.assertEqual(str(app.truncate_entry.cget("state")), "normal")
        self.assertEqual(app.truncate_unit.cget("text"), "%")
        self.assertFalse(app.le_circle_var.get())
        self.assertFalse(app.le_tangent_var.get())
        self.assertFalse(app.section_markers_var.get())
        self.assertTrue(app.jpg_var.get())  # JPG stays enabled by default.
        self.assertEqual(str(app.tangent_entry.cget("state")), "disabled")
        self.assertEqual(str(app.tangent_unit_box.cget("state")), "disabled")
        self.assertEqual(str(app.tangent_direction_box.cget("state")), "disabled")

    def test_top_to_bottom_order_is_name_preview_results_then_bottom_actions(self):
        rows = {
            "name": self._row(self.app.name_label),
            "preview": self._row(self.app.preview_shell),
            "results": self._row(self.app.result_frame),
            "confirm": self._row(self.app.confirm_button),
            "log": self._row(self.app.log),
        }
        self.assertEqual(rows["name"], 0)
        self.assertLess(rows["name"], rows["preview"])
        self.assertLess(rows["preview"], rows["results"])
        self.assertLess(rows["results"], rows["confirm"])
        self.assertLess(rows["confirm"], rows["log"])
        self.assertEqual(rows["confirm"], rows["log"] - 1)
        # The actual preview label lives inside the fixed-size top preview frame.
        self.assertIs(self.app.preview_label.master, self.app.preview_shell)
        # The result panel is above the parameter rows, which start at row 4.
        self.assertLess(rows["results"], 3)
        # Window geometry must accommodate the full stacked layout, including
        # the loaded 500x300 preview thumbnail, without clipping the bottom log.
        self.root.update_idletasks()
        self.assertGreaterEqual(int(self.root.geometry().split("x")[1].split("+")[0]),
                                self.root.winfo_reqheight())

    def test_default_gui_conversion_uses_cut1pct_and_draws_no_optional_layers(self):
        app = self.app
        source = Path("Airfoils/S8036.dat").resolve()
        with tempfile.TemporaryDirectory() as tmpdir:
            app.input_var.set(str(source))
            app.outdir_var.set(tmpdir)
            self.root.update_idletasks()
            self.assertIn("S8036", app.airfoil_name_var.get())
            with patch.object(gui.messagebox, "showinfo") as info, \
                    patch.object(gui.messagebox, "showerror") as error:
                app._on_convert()
                self.root.update_idletasks()
            self.assertEqual(info.call_count, 1)
            self.assertEqual(error.call_count, 0)
            output = Path(tmpdir) / "S8036_100mm_cut1pct.dxf"
            self.assertTrue(output.is_file(), f"expected default cut1pct output, got "
                                               f"{[p.name for p in Path(tmpdir).iterdir()]}")
            report_path = output.with_suffix(".report.json")
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["truncation"]["truncate_percent"], 1.0)
            display = report["display_options"]
            self.assertFalse(display["le_osculating_circle"]["enabled"])
            self.assertFalse(display["le_tangent_lines"]["enabled"])
            self.assertFalse(display["section_markers"]["enabled"])
            self.assertEqual(display["le_tangent_lines"]["ray_count"], 0)
            self.assertEqual(report["coordinate_frame"]["truncated_trailing_edge"],
                             "vertical line x = chord_mm")
            self.assertEqual(report["files"]["input"], str(source))
            self.assertNotEqual(app.deviation_mm_var.get(), "-- mm")
            self.assertIn("未绘制", app.circle_metric_var.get())
            self.assertIn("未绘制", app.tangent_metric_var.get())
            self.assertIn("最大弯度", app.camber_metric_var.get())
            self.assertEqual(app.preview_img.width(), 500)
            self.assertEqual(app.preview_img.height(), 300)
            self.root.update_idletasks()
            self.assertGreaterEqual(int(self.root.geometry().split("x")[1].split("+")[0]),
                                    self.root.winfo_reqheight())
            doc = ezdxf.readfile(output)
            self.assertEqual(len(doc.audit().errors), 0)
            msp = doc.modelspace()
            self.assertFalse(doc.layers.has_entry("AIRFOIL_LE_CIRCLE"))
            self.assertFalse(doc.layers.has_entry("AIRFOIL_LE_TANGENT"))
            self.assertFalse(doc.layers.has_entry("AIRFOIL_CAMBER_LINE"))
            self.assertFalse(doc.layers.has_entry("AIRFOIL_MAX_THICKNESS"))
            te = list(msp.query("LINE[layer=='AIRFOIL_TRAILING_EDGE']"))[0]
            self.assertAlmostEqual(te.dxf.start.x, 100.0, places=6)
            self.assertAlmostEqual(te.dxf.end.x, 100.0, places=6)
            chord = list(msp.query("LINE[layer=='CHORD_LINE']"))[0]
            self.assertEqual((chord.dxf.start.x, chord.dxf.start.y), (0.0, 0.0))
            self.assertEqual((chord.dxf.end.x, chord.dxf.end.y), (100.0, 0.0))


if __name__ == "__main__":
    unittest.main()
