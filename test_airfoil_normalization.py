import json
import math
import tempfile
import unittest
from pathlib import Path

import ezdxf

from airfoil_to_dxf import (
    _prepare_airfoil_geometry,
    convert_airfoil_dat_detailed,
    parse_airfoil_dat,
)


class LeadingEdgeOriginNormalizationTests(unittest.TestCase):
    def test_translation_and_uniform_scaling_put_actual_le_at_origin(self):
        raw = parse_airfoil_dat(Path("Airfoils/S8036.dat"))
        normalized, original = _prepare_airfoil_geometry(raw, 200.0)
        self.assertEqual(original, [])
        le_index = min(range(len(raw)), key=lambda i: raw[i][0])
        x_le, y_le = raw[le_index]
        span = max(x for x, _ in raw) - x_le
        self.assertEqual(len(normalized), len(raw))
        self.assertEqual(normalized[le_index], (0.0, 0.0))
        self.assertAlmostEqual(min(x for x, _ in normalized), 0.0, places=15)
        self.assertAlmostEqual(max(x for x, _ in normalized), 1.0, places=15)
        for (raw_x, raw_y), (norm_x, norm_y) in zip(raw, normalized):
            self.assertAlmostEqual(norm_x, (raw_x - x_le) / span, places=14)
            self.assertAlmostEqual(norm_y, (raw_y - y_le) / span, places=14)
        # Both axes get exactly the same positive factor and zero rotation.
        for index, ((ax, ay), (bx, by)) in enumerate(zip(raw, raw[1:])):
            a = normalized[index]
            b = normalized[index + 1]
            self.assertAlmostEqual(b[0] - a[0], (bx - ax) / span, places=14)
            self.assertAlmostEqual(b[1] - a[1], (by - ay) / span, places=14)
        # The raw S8036 trailing edge has y=0 while its actual leading-edge
        # sample has y=0.00054: y is translated, not rotated or forced to be
        # symmetric about the chord.  The common TE therefore lies slightly
        # below y=0 after the LE is placed at the origin.
        self.assertAlmostEqual(normalized[0][1], -0.00054 / span, places=14)
        self.assertAlmostEqual(normalized[-1][1], -0.00054 / span, places=14)

    def test_uncut_trailing_edge_keeps_arbitrary_positive_y_values(self):
        # LE raw (5,2), rightmost x=6.  Both TE endpoints are above the LE y;
        # their normalized y values are positive and their midpoint is not on
        # the chord line.  The new normalization must preserve that datum.
        raw = [
            (6.0, 2.30), (5.5, 2.15), (5.0, 2.00),
            (5.5, 1.92), (6.0, 2.10),
        ]
        normalized, _ = _prepare_airfoil_geometry(raw, 100.0)
        self.assertEqual(normalized[2], (0.0, 0.0))
        self.assertAlmostEqual(normalized[0][0], 1.0)
        self.assertAlmostEqual(normalized[-1][0], 1.0)
        self.assertAlmostEqual(normalized[0][1], 0.30, places=14)
        self.assertAlmostEqual(normalized[-1][1], 0.10, places=14)
        self.assertAlmostEqual((normalized[0][1] + normalized[-1][1]) / 2.0,
                               0.20, places=14)
        self.assertNotAlmostEqual(normalized[-1][1], -normalized[0][1], places=3)

    def test_no_rotation_is_introduced_for_an_offset_data_set(self):
        raw = [
            (11.0, 5.30), (10.5, 5.15), (10.0, 5.00),
            (10.5, 4.92), (11.0, 5.10),
        ]
        normalized, _ = _prepare_airfoil_geometry(raw, 100.0)
        le = raw[2]
        before = math.degrees(math.atan2(raw[0][1] - le[1], raw[0][0] - le[0]))
        after = math.degrees(math.atan2(normalized[0][1], normalized[0][0]))
        self.assertAlmostEqual(before, after, places=12)
        self.assertAlmostEqual(math.hypot(normalized[0][0], normalized[0][1]),
                               math.hypot(raw[0][0] - le[0], raw[0][1] - le[1]), places=12)
        # The original rightmost x maps to exactly 1, not to |LE->TE|: this is
        # an x-alignment / uniform scaling operation, never an orientation fix.
        self.assertAlmostEqual(normalized[0][0], 1.0, places=14)
        self.assertFalse(math.isclose(normalized[0][1], 0.0, abs_tol=1e-6))

    def test_truncated_cut_is_vertical_x_one_but_midpoint_is_not_centered(self):
        raw = parse_airfoil_dat(Path("Airfoils/S8037.dat"))
        outline, original = _prepare_airfoil_geometry(raw, 200.0, truncate_percent=2)
        self.assertAlmostEqual(outline[0][0], 1.0, places=14)
        self.assertAlmostEqual(outline[-1][0], 1.0, places=14)
        self.assertAlmostEqual(max(x for x, _ in outline), 1.0, places=14)
        self.assertAlmostEqual(min(x for x, _ in outline), 0.0, places=14)
        self.assertGreater(abs(outline[0][1] - outline[-1][1]) * 200.0, 0.1)
        midpoint_y = (outline[0][1] + outline[-1][1]) / 2.0
        # The cut is x-aligned only; it is NOT shifted to force its midpoint
        # onto y=0.  With translation-only normalization it stays off-centre.
        self.assertLess(midpoint_y, -0.001)
        # Original points are in the same frame: same translation, same common
        # scale as the final cut, in DAT order, and extend beyond x=1.
        le_index = min(range(len(raw)), key=lambda i: raw[i][0])
        x_le, y_le = raw[le_index]
        span = max(x for x, _ in raw) - x_le
        cut = 0.98
        self.assertEqual(len(original), len(raw))
        for (raw_x, raw_y), (orig_x, orig_y) in zip(raw, original):
            self.assertAlmostEqual(orig_x, (raw_x - x_le) / span / cut, places=14)
            self.assertAlmostEqual(orig_y, (raw_y - y_le) / span / cut, places=14)
        self.assertAlmostEqual(original[le_index][0], 0.0, places=14)
        self.assertAlmostEqual(original[le_index][1], 0.0, places=14)
        self.assertGreater(max(x for x, _ in original), 1.0)

    def test_exported_chord_circle_tangent_and_curves_share_the_origin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "normalized.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", output, chord_mm=200.0,
                include_le_circle=True, include_le_tangent=True,
                tangent_direction="both", include_section_markers=False)
            fitting = converted.fitting
            self.assertAlmostEqual(fitting.le[0], 0.0, places=14)
            self.assertAlmostEqual(fitting.le[1], 0.0, places=14)
            doc = ezdxf.readfile(converted.dxf_path)
            self.assertEqual(len(doc.audit().errors), 0)
            msp = doc.modelspace()
            chord = list(msp.query("LINE[layer=='CHORD_LINE']"))[0]
            self.assertEqual((chord.dxf.start.x, chord.dxf.start.y), (0.0, 0.0))
            self.assertEqual((chord.dxf.end.x, chord.dxf.end.y), (200.0, 0.0))
            for layer in ("AIRFOIL_UPPER", "AIRFOIL_LOWER"):
                spline = next(e for e in msp.query("SPLINE") if e.dxf.layer == layer)
                first = spline.control_points[0]
                self.assertAlmostEqual(first[0], 0.0, places=10)
                self.assertAlmostEqual(first[1], 0.0, places=10)
                self.assertAlmostEqual(spline.control_points[-1][0], 200.0, places=6)
            points = list(msp.query("POINT[layer=='AIRFOIL_POINTS']"))
            self.assertTrue(any(abs(p.dxf.location.x) < 1e-12
                                and abs(p.dxf.location.y) < 1e-12 for p in points))
            tangents = list(msp.query("LINE[layer=='AIRFOIL_LE_TANGENT']"))
            self.assertEqual(len(tangents), 2)
            for line in tangents:
                self.assertAlmostEqual(line.dxf.start.x, 0.0, places=9)
                self.assertAlmostEqual(line.dxf.start.y, 0.0, places=9)
            circle = next(iter(msp.query("CIRCLE")))
            self.assertAlmostEqual(circle.dxf.center.x, circle.dxf.radius, places=9)
            self.assertAlmostEqual(circle.dxf.center.y, 0.0, places=9)
            self.assertAlmostEqual(circle.dxf.center.x - circle.dxf.radius, 0.0, places=9)
            report = json.loads(converted.report_path.read_text(encoding="utf-8"))
            frame = report["coordinate_frame"]
            self.assertEqual(frame["leading_edge_origin_mm"], [0.0, 0.0])
            self.assertFalse(frame["rotation_applied"])
            self.assertEqual(frame["rotation_deg"], 0.0)
            self.assertTrue(frame["uniform_scale_x_and_y"])
            self.assertTrue(frame["trailing_edge_x_aligned"])
            self.assertFalse(frame["trailing_edge_midpoint_on_chord_required"])
            self.assertEqual(frame["truncated_trailing_edge"], None)

    def test_flat_cut_line_is_vertical_at_x_chord_with_off_centre_y(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "normalized_truncated.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8037.dat", output, chord_mm=200.0, truncate_percent=2,
                include_le_circle=True, include_le_tangent=True,
                tangent_direction="both", include_section_markers=False)
            doc = ezdxf.readfile(converted.dxf_path)
            self.assertEqual(len(doc.audit().errors), 0)
            msp = doc.modelspace()
            te = list(msp.query("LINE[layer=='AIRFOIL_TRAILING_EDGE']"))[0]
            self.assertAlmostEqual(te.dxf.start.x, 200.0, places=6)
            self.assertAlmostEqual(te.dxf.end.x, 200.0, places=6)
            self.assertGreater(abs(te.dxf.end.y - te.dxf.start.y), 1.0)
            self.assertLess((te.dxf.start.y + te.dxf.end.y) / 2.0, -0.1)
            chord = list(msp.query("LINE[layer=='CHORD_LINE']"))[0]
            self.assertEqual((chord.dxf.start.x, chord.dxf.start.y), (0.0, 0.0))
            self.assertEqual((chord.dxf.end.x, chord.dxf.end.y), (200.0, 0.0))
            upper = next(e for e in msp.query("SPLINE") if e.dxf.layer == "AIRFOIL_UPPER")
            lower = next(e for e in msp.query("SPLINE") if e.dxf.layer == "AIRFOIL_LOWER")
            for spline in (upper, lower):
                self.assertAlmostEqual(spline.control_points[0][0], 0.0, places=9)
                self.assertAlmostEqual(spline.control_points[0][1], 0.0, places=9)
                self.assertAlmostEqual(spline.control_points[-1][0], 200.0, places=5)
            report = json.loads(converted.report_path.read_text(encoding="utf-8"))
            frame = report["coordinate_frame"]
            self.assertFalse(frame["rotation_applied"])
            self.assertTrue(frame["trailing_edge_x_aligned"])
            self.assertEqual(frame["truncated_trailing_edge"], "vertical line x = chord_mm")


if __name__ == "__main__":
    unittest.main()
