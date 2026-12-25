import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ezdxf
from PIL import Image

from airfoil_curves import (
    FIT_METHOD_POINT_CLOUD,
    FIT_METHOD_THROUGH_POINTS,
    TANGENT_DIRECTION_BOTH,
    TANGENT_DIRECTION_DOWN,
    TANGENT_DIRECTION_UP,
    TANGENT_UNIT_MM,
    TANGENT_UNIT_PERCENT,
    build_airfoil_curves,
    normalize_tangent_length_unit,
    normalize_tangent_direction,
    resolve_tangent_length,
    sample_camber_line,
    tangent_ray_directions,
)
from airfoil_to_dxf import (
    convert_airfoil_dat_detailed,
    parse_airfoil_dat,
)


def naca4(camber, camber_position, thickness, panels=100):
    """Generate a normalized closed-NACA four-digit cloud in SELIG order."""
    angles = [i * math.pi / panels for i in range(panels + 1)]
    xs = [0.5 * (1.0 - math.cos(angle)) for angle in angles]

    def half_thickness(x):
        return 5.0 * thickness * (
            0.2969 * math.sqrt(max(0.0, x)) - 0.1260 * x - 0.3516 * x * x
            + 0.2843 * x ** 3 - 0.1036 * x ** 4)

    def mean_line(x):
        if not camber:
            return 0.0
        if x < camber_position:
            return camber / camber_position ** 2 * (
                2.0 * camber_position * x - x * x)
        return camber / (1.0 - camber_position) ** 2 * (
            (1.0 - 2.0 * camber_position) + 2.0 * camber_position * x - x * x)

    upper = [(x, mean_line(x) + half_thickness(x)) for x in reversed(xs)]
    lower = [(x, mean_line(x) - half_thickness(x)) for x in xs[1:]]
    return upper + lower


def curvature_vector(curve, t=0.0):
    d1 = curve.derivative().evaluate(t)
    d2 = curve.derivative().derivative().evaluate(t)
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    speed2 = d1[0] ** 2 + d1[1] ** 2
    return (-d1[1] * cross / speed2 ** 2, d1[0] * cross / speed2 ** 2)


class TangentLengthTests(unittest.TestCase):
    def test_default_and_converted_forms_are_consistent(self):
        default = resolve_tangent_length(10.0, "percent", 200.0)
        self.assertEqual(default.unit, TANGENT_UNIT_PERCENT)
        self.assertAlmostEqual(default.length_mm, 20.0)
        self.assertAlmostEqual(default.length_percent, 10.0)
        self.assertAlmostEqual(default.length_normalized, 0.10)
        millimetres = resolve_tangent_length(15.0, "mm", 200.0)
        self.assertEqual(millimetres.unit, TANGENT_UNIT_MM)
        self.assertAlmostEqual(millimetres.length_mm, 15.0)
        self.assertAlmostEqual(millimetres.length_percent, 7.5)
        self.assertAlmostEqual(millimetres.length_normalized, 0.075)
        from_percent = resolve_tangent_length(7.5, "percent", 200.0)
        self.assertAlmostEqual(from_percent.length_mm, 15.0)
        self.assertEqual(normalize_tangent_length_unit("毫米 mm"), TANGENT_UNIT_MM)
        self.assertEqual(normalize_tangent_length_unit("弦长百分比 %"), TANGENT_UNIT_PERCENT)

    def test_invalid_lengths_and_units_are_rejected(self):
        for value in (0, -1, float("nan"), float("inf"), "abc", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_tangent_length(value, "percent", 100.0)
        with self.assertRaises(ValueError):
            resolve_tangent_length(10, "inch", 100.0)
        with self.assertRaises(ValueError):
            resolve_tangent_length(10, "percent", 0.0)


class LeadingEdgeCircleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = naca4(0.0, 0.0, 0.12, panels=100)
        cls.result = build_airfoil_curves(cls.points, 200.0, FIT_METHOD_POINT_CLOUD)

    def test_circle_center_radius_and_diameter_follow_upper_curvature(self):
        result = self.result
        leading = result.leading_edge
        k = curvature_vector(result.upper, 0.0)
        magnitude = math.hypot(*k)
        radius_normalized = 1.0 / magnitude
        expected_center = (
            result.le[0] + k[0] / magnitude ** 2,
            result.le[1] + k[1] / magnitude ** 2,
        )
        self.assertTrue(leading.osculating_circle_available)
        self.assertAlmostEqual(leading.osculating_circle_center[0], expected_center[0], places=12)
        self.assertAlmostEqual(leading.osculating_circle_center[1], expected_center[1], places=12)
        self.assertAlmostEqual(leading.osculating_radius_mm, radius_normalized * 200.0, places=10)
        self.assertAlmostEqual(leading.osculating_diameter_mm,
                               2.0 * leading.osculating_radius_mm, places=12)
        self.assertAlmostEqual(leading.osculating_diameter_percent,
                               leading.osculating_diameter_mm / 200.0 * 100.0, places=12)
        # The circle is tangent to the vertical leading-edge tangent: its
        # centre lies horizontally to the right of the nose.
        self.assertAlmostEqual(leading.osculating_circle_center[1], result.le[1], places=12)
        self.assertAlmostEqual(leading.osculating_radius_mm,
                               (leading.osculating_circle_center[0] - result.le[0]) * 200.0,
                               places=10)

    def test_naca0012_diameter_matches_analytic_leading_edge_radius(self):
        # NACA 0012 near the nose: y ~= c*sqrt(x), c = 5*t*0.2969.  The
        # curvature radius of x=y^2/c^2 at the origin is c^2/2 and the
        # diameter is c^2 (here as a fraction of chord).
        c = 5.0 * 0.12 * 0.2969
        analytic_diameter_percent = c * c * 100.0
        actual = self.result.leading_edge.osculating_diameter_percent
        self.assertAlmostEqual(actual, analytic_diameter_percent, delta=0.15)

    def test_diameter_scales_with_chord_but_not_its_percentage(self):
        smaller = build_airfoil_curves(self.points, 100.0, FIT_METHOD_POINT_CLOUD)
        self.assertAlmostEqual(smaller.leading_edge.osculating_diameter_mm * 2.0,
                               self.result.leading_edge.osculating_diameter_mm, places=10)
        self.assertAlmostEqual(smaller.leading_edge.osculating_diameter_percent,
                               self.result.leading_edge.osculating_diameter_percent, places=10)

    def test_through_points_circle_is_explicitly_derived_from_upper_surface(self):
        cambered = naca4(0.04, 0.4, 0.12, panels=60)
        result = build_airfoil_curves(cambered, 100.0, FIT_METHOD_THROUGH_POINTS)
        ku = curvature_vector(result.upper, 0.0)
        kl = curvature_vector(result.lower, 0.0)
        expected_upper_radius = 1.0 / math.hypot(*ku) * 100.0
        lower_radius = 1.0 / math.hypot(*kl) * 100.0
        self.assertAlmostEqual(result.leading_edge.osculating_radius_mm,
                               expected_upper_radius, places=9)
        self.assertGreater(abs(result.leading_edge.osculating_radius_mm - lower_radius), 0.1)
        report = result.report_dict()
        self.assertEqual(report["leading_edge"]["osculating_circle"]["source"],
                         "upper_surface_curvature_at_leading_edge")
        self.assertFalse(report["leading_edge"]["osculating_circle"]["shared_by_both_surfaces"])


class SectionMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = naca4(0.04, 0.4, 0.12, panels=100)
        cls.result = build_airfoil_curves(cls.points, 200.0, FIT_METHOD_POINT_CLOUD)

    def test_naca4412_metrics_match_the_analytic_shape(self):
        section = self.result.section
        self.assertAlmostEqual(section.max_thickness_percent, 12.0, delta=0.05)
        self.assertAlmostEqual(section.max_thickness_position_percent, 30.0, delta=0.5)
        self.assertAlmostEqual(section.max_camber_percent, 4.0, delta=0.1)
        self.assertAlmostEqual(section.max_camber_position_percent, 40.0, delta=1.2)
        self.assertGreater(section.max_camber_signed_mm, 0.0)
        self.assertAlmostEqual(section.max_camber_mm,
                               section.max_camber_percent / 100.0 * 200.0, places=10)
        self.assertAlmostEqual(section.max_thickness_mm,
                               section.max_thickness_percent / 100.0 * 200.0, places=10)
        self.assertAlmostEqual(section.max_camber_position_mm,
                               section.max_camber_position_percent / 100.0 * 200.0, places=10)
        self.assertAlmostEqual(section.max_thickness_position_mm,
                               section.max_thickness_position_percent / 100.0 * 200.0, places=10)

    def test_symmetric_airfoil_has_zero_camber_and_thickness_at_expected_station(self):
        symmetric = build_airfoil_curves(naca4(0.0, 0.0, 0.12, 80), 100.0,
                                         FIT_METHOD_POINT_CLOUD)
        self.assertLess(symmetric.section.max_camber_mm, 1e-8)
        self.assertLess(symmetric.section.max_camber_percent, 1e-8)
        self.assertEqual(symmetric.section.max_camber_signed_mm, 0.0)
        self.assertEqual(symmetric.section.max_camber_position_percent, 0.0)
        self.assertAlmostEqual(symmetric.section.max_thickness_percent, 12.0, delta=0.05)
        self.assertAlmostEqual(symmetric.section.max_thickness_position_percent, 30.0, delta=0.5)

    def test_thickness_marker_is_vertical_and_matches_the_reported_value(self):
        result = self.result
        section = result.section
        lower_point, upper_point = section.max_thickness_xy
        self.assertAlmostEqual(lower_point[0], upper_point[0], places=12)
        self.assertLess(lower_point[1], upper_point[1])
        t = math.sqrt((lower_point[0] - result.le[0]) / result.span)
        yu = result.upper.evaluate(min(t, result.upper_end_t))[1]
        yl = result.lower.evaluate(min(t, result.lower_end_t))[1]
        self.assertAlmostEqual(yu, upper_point[1], places=11)
        self.assertAlmostEqual(yl, lower_point[1], places=11)
        self.assertAlmostEqual((yu - yl) * result.chord_mm,
                               section.max_thickness_mm, places=9)
        self.assertAlmostEqual((lower_point[0] - result.le[0]) * 100.0,
                               section.max_thickness_position_percent, places=10)

    def test_camber_line_sampling_is_the_mean_of_the_two_surfaces(self):
        result = self.result
        samples = sample_camber_line(result, 101)
        self.assertEqual(len(samples), 101)
        self.assertAlmostEqual(samples[0][0], result.le[0], places=12)
        for x, y_mean in samples[::10]:
            t = math.sqrt((x - result.le[0]) / result.span)
            yu = result.upper.evaluate(min(t, result.upper_end_t))[1]
            yl = result.lower.evaluate(min(t, result.lower_end_t))[1]
            self.assertAlmostEqual(y_mean, 0.5 * (yu + yl), places=12)
        sampled_max = max(abs(y) for _, y in samples) * result.chord_mm
        self.assertAlmostEqual(sampled_max, result.section.max_camber_mm,
                               delta=0.002 * result.chord_mm)

    def test_section_values_scale_with_chord(self):
        scaled = build_airfoil_curves(self.points, 317.5, FIT_METHOD_POINT_CLOUD)
        a, b = self.result.section, scaled.section
        factor = 317.5 / 200.0
        for small, large in ((a.max_camber_mm, b.max_camber_mm),
                             (a.max_thickness_mm, b.max_thickness_mm),
                             (a.max_camber_position_mm, b.max_camber_position_mm),
                             (a.max_thickness_position_mm, b.max_thickness_position_mm)):
            self.assertAlmostEqual(large, small * factor, places=8)
        self.assertAlmostEqual(a.max_camber_percent, b.max_camber_percent, places=10)
        self.assertAlmostEqual(a.max_thickness_percent, b.max_thickness_percent, places=10)
        self.assertAlmostEqual(a.max_thickness_position_percent,
                               b.max_thickness_position_percent, places=10)

    def test_report_contains_section_block(self):
        report = self.result.report_dict()
        block = report["section_geometry"]
        self.assertAlmostEqual(block["max_camber"]["value_mm"],
                               self.result.section.max_camber_mm, places=12)
        self.assertAlmostEqual(block["max_thickness"]["position_percent_of_chord"],
                               self.result.section.max_thickness_position_percent, places=12)
        self.assertIn("osculating_circle", report["leading_edge"])


class TangentDirectionTests(unittest.TestCase):
    def test_direction_normalisation_and_invalid_values(self):
        self.assertEqual(normalize_tangent_direction("up"), TANGENT_DIRECTION_UP)
        self.assertEqual(normalize_tangent_direction("朝下"), TANGENT_DIRECTION_DOWN)
        self.assertEqual(normalize_tangent_direction("上下同时"), TANGENT_DIRECTION_BOTH)
        for invalid in ("left", "", None, 2):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_tangent_direction(invalid)

    def test_rays_are_the_two_orientations_of_the_same_vertical_tangent(self):
        self.assertEqual(tangent_ray_directions((0.0, 1.0), "up"),
                         ((TANGENT_DIRECTION_UP, (0.0, 1.0)),))
        self.assertEqual(tangent_ray_directions((0.0, 1.0), "down"),
                         ((TANGENT_DIRECTION_DOWN, (0.0, -1.0)),))
        both = dict(tangent_ray_directions((0.0, 1.0), "both"))
        self.assertEqual(set(both), {TANGENT_DIRECTION_UP, TANGENT_DIRECTION_DOWN})
        self.assertAlmostEqual(both[TANGENT_DIRECTION_UP][1], 1.0)
        self.assertAlmostEqual(both[TANGENT_DIRECTION_DOWN][1], -1.0)
        # "up" is literally the positive-y tangent ray even if the upper
        # surface parameter happens to start with a negative y derivative.
        flipped = dict(tangent_ray_directions((0.0, -1.0), "both"))
        self.assertEqual(flipped[TANGENT_DIRECTION_UP], (0.0, 1.0))
        self.assertEqual(flipped[TANGENT_DIRECTION_DOWN], (0.0, -1.0))
        with self.assertRaises(ValueError):
            tangent_ray_directions((1.0, 0.0), "up")
        with self.assertRaises(ValueError):
            tangent_ray_directions((0.0, 0.0), "both")

    def test_down_only_exports_one_downward_ray(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "down.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", output, chord_mm=200.0,
                include_le_tangent=True, tangent_direction="down",
                tangent_length_value=15.0, tangent_length_unit="mm",
                include_section_markers=False)
            doc = ezdxf.readfile(converted.dxf_path)
            self.assertEqual(len(doc.audit().errors), 0)
            lines = list(doc.modelspace().query("LINE[layer=='AIRFOIL_LE_TANGENT']"))
            self.assertEqual(len(lines), 1)
            line = lines[0]
            length = line.dxf.end.distance(line.dxf.start)
            self.assertAlmostEqual(length, 15.0, places=6)
            self.assertLess(line.dxf.end.y, line.dxf.start.y - 14.0)
            self.assertAlmostEqual(line.dxf.end.x, line.dxf.start.x, places=4)
            self.assertEqual(len(list(doc.modelspace().query(
                "SOLID[layer=='AIRFOIL_LE_TANGENT']"))), 1)
            texts = [entity.dxf.text for entity in doc.modelspace().query("TEXT")]
            self.assertTrue(any(text.startswith("T_LE=") and "[down]" in text for text in texts))
            report = json.loads(converted.report_path.read_text(encoding="utf-8"))
            tangent = report["display_options"]["le_tangent_lines"]
            self.assertEqual(tangent["direction"], "down")
            self.assertEqual(tangent["directions"], ["down"])
            self.assertEqual(tangent["ray_count"], 1)
            self.assertEqual(len(tangent["rays"]), 1)
            self.assertEqual(tangent["rays"][0]["direction"], "down")
            self.assertLess(tangent["rays"][0]["unit_vector"][1], -0.999)
            self.assertAlmostEqual(tangent["length_mm"], 15.0, places=12)
            self.assertEqual(tangent, report["display_options"]["le_upper_tangent_line"])

    def test_both_rays_use_full_length_and_preview_paints_both(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "both.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", output, chord_mm=200.0,
                include_le_tangent=True, tangent_direction="both",
                tangent_length_value=12.5, tangent_length_unit="percent",
                include_section_markers=False)
            doc = ezdxf.readfile(converted.dxf_path)
            self.assertEqual(len(doc.audit().errors), 0)
            lines = list(doc.modelspace().query("LINE[layer=='AIRFOIL_LE_TANGENT']"))
            self.assertEqual(len(lines), 2)
            expected_length = 25.0
            ends = []
            for line in lines:
                self.assertAlmostEqual(line.dxf.start.x, converted.fitting.le[0] * 200.0,
                                       places=6)
                self.assertAlmostEqual(line.dxf.start.y, converted.fitting.le[1] * 200.0,
                                       places=6)
                self.assertAlmostEqual(line.dxf.end.distance(line.dxf.start),
                                       expected_length, places=6)
                ends.append((line.dxf.end.x, line.dxf.end.y))
            self.assertEqual(len(list(doc.modelspace().query(
                "SOLID[layer=='AIRFOIL_LE_TANGENT']"))), 2)
            mid_y = converted.fitting.le[1] * 200.0
            self.assertTrue(any(y > mid_y + 24.0 for _, y in ends))
            self.assertTrue(any(y < mid_y - 24.0 for _, y in ends))
            # The upward and downward tip positions are symmetric about LE.
            self.assertAlmostEqual(ends[0][0], ends[1][0], places=5)
            self.assertAlmostEqual(ends[0][1] + ends[1][1], 2.0 * mid_y, places=5)
            texts = [entity.dxf.text for entity in doc.modelspace().query("TEXT")]
            self.assertTrue(any(text.startswith("T_LE=") and "up+down, each" in text
                                for text in texts))
            report = json.loads(converted.report_path.read_text(encoding="utf-8"))
            tangent = report["display_options"]["le_tangent_lines"]
            self.assertEqual(tangent["direction"], "both")
            self.assertEqual(tangent["direction_label"], "上下同时")
            self.assertEqual(tangent["directions"], ["up", "down"])
            self.assertEqual(tangent["ray_count"], 2)
            self.assertTrue(tangent["each_ray_uses_full_length"])
            self.assertEqual(len(tangent["rays"]), 2)
            for ray in tangent["rays"]:
                self.assertAlmostEqual(ray["length_mm"], expected_length, places=12)
                self.assertAlmostEqual(ray["length_percent_of_chord"], 12.5, places=12)
            self.assertAlmostEqual(tangent["rays"][0]["end_mm"][1]
                                   + tangent["rays"][1]["end_mm"][1],
                                   2.0 * mid_y, places=9)

            with Image.open(converted.jpg_path) as image:
                rgb = image.convert("RGB")
                px = rgb.load()
                teal_upper = 0
                teal_lower = 0
                for y in range(100, 300):
                    for x in range(0, 35):
                        r, g, b = px[x, y]
                        if abs(r - 0) <= 35 and abs(g - 150) <= 35 and abs(b - 170) <= 35:
                            teal_upper += 1
                for y in range(305, 470):
                    for x in range(0, 35):
                        r, g, b = px[x, y]
                        if abs(r - 0) <= 35 and abs(g - 150) <= 35 and abs(b - 170) <= 35:
                            teal_lower += 1
                self.assertGreater(teal_upper, 15)
                self.assertGreater(teal_lower, 15)

    def test_cli_both_direction_and_invalid_choice(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "cli_both.dxf"
            completed = subprocess.run(
                [sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat",
                 "-c", "200", "-o", str(output), "--no-jpg", "--le-tangent",
                 "--tangent-direction", "both", "--tangent-length", "12.5",
                 "--tangent-unit", "percent"],
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn(b"LE tangent length (up and down, each): 25.000000 mm",
                          completed.stdout)
            report = json.loads(output.with_suffix(".report.json").read_text(encoding="utf-8"))
            tangent = report["display_options"]["le_tangent_lines"]
            self.assertEqual(tangent["direction"], "both")
            self.assertEqual(tangent["ray_count"], 2)
            bad = subprocess.run(
                [sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat",
                 "--no-jpg", "--le-tangent", "--tangent-direction", "sideways"],
                capture_output=True,
            )
            self.assertEqual(bad.returncode, 2)


class AnnotatedDxfAndCliTests(unittest.TestCase):
    def test_annotated_dxf_has_dashed_circle_diameter_tangent_and_markers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "annotated.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", output, chord_mm=200.0,
                include_le_circle=True, include_le_tangent=True,
                tangent_length_value=12.5, tangent_length_unit="percent",
                include_section_markers=True)
            fitting = converted.fitting
            doc = ezdxf.readfile(converted.dxf_path)
            auditor = doc.audit()
            self.assertEqual(len(auditor.errors), 0)
            self.assertEqual(len(auditor.fixes), 0)
            msp = doc.modelspace()

            circle_layer = doc.layers.get("AIRFOIL_LE_CIRCLE")
            self.assertEqual(circle_layer.dxf.linetype, "AIRFOIL_DASHED")
            self.assertTrue(doc.linetypes.has_entry("AIRFOIL_DASHED"))
            tags = [(tag.code, tag.value) for tag in
                    doc.linetypes.get("AIRFOIL_DASHED").pattern_tags.tags]
            self.assertTrue(any(code == 49 and value < 0 for code, value in tags))
            circles = list(msp.query("CIRCLE"))
            self.assertEqual(len(circles), 1)
            circle = circles[0]
            self.assertEqual(circle.dxf.layer, "AIRFOIL_LE_CIRCLE")
            leading = fitting.leading_edge
            self.assertAlmostEqual(circle.dxf.center.x,
                                   leading.osculating_circle_center[0] * 200.0, places=6)
            self.assertAlmostEqual(circle.dxf.center.y,
                                   leading.osculating_circle_center[1] * 200.0, places=6)
            self.assertAlmostEqual(circle.dxf.radius,
                                   leading.osculating_radius_mm, places=6)
            diameter_lines = list(msp.query("LINE[layer=='AIRFOIL_LE_CIRCLE']"))
            self.assertEqual(len(diameter_lines), 1)
            diameter_line = diameter_lines[0]
            self.assertAlmostEqual(diameter_line.dxf.end.distance(diameter_line.dxf.start),
                                   leading.osculating_diameter_mm, places=6)
            midpoint = ((diameter_line.dxf.start.x + diameter_line.dxf.end.x) / 2.0,
                        (diameter_line.dxf.start.y + diameter_line.dxf.end.y) / 2.0)
            self.assertAlmostEqual(midpoint[0], circle.dxf.center.x, places=6)
            self.assertAlmostEqual(midpoint[1], circle.dxf.center.y, places=6)

            tangent_lines = list(msp.query("LINE[layer=='AIRFOIL_LE_TANGENT']"))
            self.assertEqual(len(tangent_lines), 1)
            tangent = tangent_lines[0]
            expected_length = 0.125 * 200.0
            self.assertAlmostEqual(tangent.dxf.end.distance(tangent.dxf.start),
                                   expected_length, places=6)
            self.assertAlmostEqual(tangent.dxf.start.x, fitting.le[0] * 200.0, places=6)
            self.assertAlmostEqual(tangent.dxf.start.y, fitting.le[1] * 200.0, places=6)
            actual_direction = (
                (tangent.dxf.end.x - tangent.dxf.start.x) / expected_length,
                (tangent.dxf.end.y - tangent.dxf.start.y) / expected_length,
            )
            for actual, expected in zip(actual_direction, leading.upper_tangent_direction):
                self.assertAlmostEqual(actual, expected, places=5)
            self.assertEqual(len(list(msp.query("SOLID[layer=='AIRFOIL_LE_TANGENT']"))), 1)

            camber_lines = list(msp.query("LWPOLYLINE[layer=='AIRFOIL_CAMBER_LINE']"))
            self.assertEqual(len(camber_lines), 1)
            self.assertGreater(len(camber_lines[0].get_points("xy")), 100)
            thickness_lines = list(msp.query("LINE[layer=='AIRFOIL_MAX_THICKNESS']"))
            self.assertEqual(len(thickness_lines), 1)
            thickness_line = thickness_lines[0]
            section = fitting.section
            self.assertAlmostEqual(thickness_line.dxf.start.x, thickness_line.dxf.end.x,
                                   places=6)
            self.assertAlmostEqual(abs(thickness_line.dxf.end.y - thickness_line.dxf.start.y),
                                   section.max_thickness_mm, places=6)
            self.assertAlmostEqual(thickness_line.dxf.start.x,
                                   section.max_thickness_xy[0][0] * 200.0, places=6)

            annotations = list(msp.query("TEXT[layer=='AIRFOIL_ANNOTATIONS']"))
            texts = [entity.dxf.text for entity in annotations]
            self.assertTrue(any(text.startswith("D_LE=") for text in texts))
            self.assertTrue(any(text.startswith("T_LE=") for text in texts))
            self.assertTrue(any(text.startswith("t_max=") for text in texts))
            self.assertTrue(any(text.startswith("camber=") for text in texts))

            report = json.loads(converted.report_path.read_text(encoding="utf-8"))
            display = report["display_options"]
            self.assertTrue(display["le_osculating_circle"]["enabled"])
            self.assertTrue(display["le_osculating_circle"]["dashed"])
            self.assertEqual(display["le_osculating_circle"]["linetype"], "AIRFOIL_DASHED")
            self.assertAlmostEqual(display["le_osculating_circle"]["diameter_mm"],
                                   leading.osculating_diameter_mm, places=12)
            self.assertTrue(display["le_upper_tangent_line"]["enabled"])
            self.assertAlmostEqual(display["le_upper_tangent_line"]["length_mm"], 25.0, places=12)
            self.assertAlmostEqual(display["le_upper_tangent_line"]["length_percent_of_chord"],
                                   12.5, places=12)
            self.assertTrue(display["section_markers"]["enabled"])

    def test_mm_tangent_length_and_disabled_overlays(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with_mm = Path(tmpdir) / "mm.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", with_mm, chord_mm=200.0,
                include_le_tangent=True, tangent_length_value=27.5,
                tangent_length_unit="mm", include_section_markers=False)
            doc = ezdxf.readfile(converted.dxf_path)
            tangent = list(doc.modelspace().query("LINE[layer=='AIRFOIL_LE_TANGENT']"))[0]
            self.assertAlmostEqual(tangent.dxf.end.distance(tangent.dxf.start), 27.5, places=6)
            self.assertFalse(doc.layers.has_entry("AIRFOIL_CAMBER_LINE"))
            self.assertFalse(doc.layers.has_entry("AIRFOIL_MAX_THICKNESS"))
            self.assertFalse(doc.layers.has_entry("AIRFOIL_LE_CIRCLE"))
            texts = [entity.dxf.text for entity in doc.modelspace().query("TEXT")]
            self.assertTrue(any(text.startswith("T_LE=") for text in texts))
            self.assertFalse(any(text.startswith("t_max=") for text in texts))
            self.assertFalse(any(text.startswith("D_LE=") for text in texts))
            report = json.loads(converted.report_path.read_text(encoding="utf-8"))["display_options"]
            self.assertAlmostEqual(report["le_upper_tangent_line"]["length_percent_of_chord"],
                                   13.75, places=12)
            self.assertFalse(report["le_osculating_circle"]["enabled"])
            self.assertFalse(report["section_markers"]["enabled"])

            unannotated = Path(tmpdir) / "plain.dxf"
            plain = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", unannotated, chord_mm=200.0,
                include_section_markers=False)
            plain_doc = ezdxf.readfile(plain.dxf_path)
            self.assertEqual(len(list(plain_doc.modelspace().query("CIRCLE"))), 0)
            self.assertFalse(plain_doc.layers.has_entry("AIRFOIL_ANNOTATIONS"))
            self.assertFalse(plain_doc.layers.has_entry("AIRFOIL_LE_TANGENT"))

    def test_preview_contains_overlay_colours_and_metric_footer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "preview.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/NACA4412.dat", output, chord_mm=123.45,
                include_le_circle=True, include_le_tangent=True,
                tangent_length_value=10.0, tangent_length_unit="percent")
            self.assertTrue(converted.jpg_path.is_file())
            with Image.open(converted.jpg_path) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.size, (1000, 600))
                rgb = image.convert("RGB")
                pixels = list(rgb.get_flattened_data())

            def near(colour, tolerance=28):
                return sum(1 for p in pixels if all(abs(p[i] - colour[i]) <= tolerance
                                                    for i in range(3)))
            # Orange dashed circle, teal tangent, pink max-thickness marker and
            # brown camber line must all be visibly painted.
            self.assertGreater(near((235, 145, 0)), 15)
            self.assertGreater(near((0, 150, 170)), 15)
            self.assertGreater(near((215, 65, 150)), 20)
            self.assertGreater(near((165, 100, 25)), 20)

    def test_cli_switches_populate_dxf_and_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "cli_flags.dxf"
            completed = subprocess.run(
                [sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat",
                 "-c", "200", "-o", str(output), "--no-jpg",
                 "--le-circle", "--le-tangent", "--tangent-length", "12.5",
                 "--tangent-unit", "percent"],
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.returncode, 0)
            report = json.loads(output.with_suffix(".report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["display_options"]["le_osculating_circle"]["enabled"])
            self.assertTrue(report["display_options"]["le_upper_tangent_line"]["enabled"])
            self.assertAlmostEqual(report["display_options"]["le_upper_tangent_line"]["length_mm"],
                                   25.0, places=12)
            self.assertIn(b"Max camber:", completed.stdout)
            self.assertIn(b"Max thickness:", completed.stdout)
            self.assertIn(b"LE osculating circle diameter:", completed.stdout)
            self.assertIn(b"LE upper tangent length: 25.000000 mm", completed.stdout)

            bad_output = Path(tmpdir) / "bad.dxf"
            bad = subprocess.run(
                [sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat",
                 "-o", str(bad_output), "--no-jpg", "--le-tangent",
                 "--tangent-length", "0"],
                capture_output=True,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertFalse(bad_output.exists())


if __name__ == "__main__":
    unittest.main()
