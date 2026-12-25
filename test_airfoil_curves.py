import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ezdxf

from airfoil_curves import (
    FIT_METHOD_POINT_CLOUD,
    FIT_METHOD_THROUGH_POINTS,
    build_airfoil_curves,
    normalize_fit_method,
    split_airfoil_segments,
)
from airfoil_to_dxf import (
    convert_airfoil_dat_detailed,
    default_output_name,
    parse_airfoil_dat,
    truncate_airfoil,
)


def curvature_vector(curve, t):
    d1 = curve.derivative().evaluate(t)
    d2 = curve.derivative().derivative().evaluate(t)
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    speed2 = d1[0] ** 2 + d1[1] ** 2
    return (-d1[1] * cross / speed2 ** 2, d1[0] * cross / speed2 ** 2)


class SegmentationTests(unittest.TestCase):
    def test_split_shares_leading_edge_and_keeps_surfaces_ordered(self):
        points = parse_airfoil_dat(Path("Airfoils/S8036.dat"))
        segments = split_airfoil_segments(points)
        self.assertEqual(segments.upper[0], segments.lower[0])
        self.assertEqual(segments.le, segments.upper[0])
        self.assertEqual(segments.te_upper, points[0])
        self.assertEqual(segments.te_lower, points[-1])
        for branch in (segments.upper, segments.lower):
            self.assertTrue(all(b[0] >= a[0] for a, b in zip(branch, branch[1:])))

    def test_reversed_winding_produces_the_same_two_surfaces(self):
        points = parse_airfoil_dat(Path("Airfoils/S8036.dat"))
        normal = split_airfoil_segments(points)
        reversed_segments = split_airfoil_segments(list(reversed(points)))
        self.assertEqual(normal.upper, reversed_segments.upper)
        self.assertEqual(normal.lower, reversed_segments.lower)

    def test_blunt_trailing_edge_has_two_distinct_endpoints(self):
        segments = split_airfoil_segments(parse_airfoil_dat(Path("Airfoils/NACA4412.dat")))
        self.assertNotEqual(segments.te_upper, segments.te_lower)
        self.assertAlmostEqual(segments.te_upper[0], segments.te_lower[0])

    def test_truncated_outline_closes_with_a_real_trailing_edge(self):
        points = parse_airfoil_dat(Path("Airfoils/S8036.dat"))
        outline = truncate_airfoil(points, 200, truncate_percent=2)
        segments = split_airfoil_segments(outline)
        self.assertGreater(abs(segments.te_upper[1] - segments.te_lower[1]) * 200, 0.1)
        self.assertAlmostEqual(segments.te_upper[0], 1.0)
        self.assertAlmostEqual(segments.te_lower[0], 1.0)

    def test_invalid_or_non_monotone_contour_is_rejected(self):
        with self.assertRaises(ValueError):
            split_airfoil_segments([(0, 0), (0, 1), (0, 2)])
        with self.assertRaises(ValueError):
            split_airfoil_segments([(1, 0), (0.4, 0.1), (0.6, 0.2), (0, 0), (1, 0)])


class PointCloudFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = parse_airfoil_dat(Path("Airfoils/S8036.dat"))
        cls.result = build_airfoil_curves(cls.points, 100.0, FIT_METHOD_POINT_CLOUD)
        cls.segments = split_airfoil_segments(cls.points)

    def test_leading_edge_tangent_is_vertical_and_curvatures_match(self):
        result = self.result
        start_u, start_l = result.upper.domain[0], result.lower.domain[0]
        du = result.upper.derivative().evaluate(start_u)
        dl = result.lower.derivative().evaluate(start_l)
        # x'(LE) = 0 while the upper/lower y' have opposite non-zero signs.
        self.assertLess(abs(du[0]), 1e-10)
        self.assertLess(abs(dl[0]), 1e-10)
        self.assertGreater(du[1], 0.0)
        self.assertLess(dl[1], 0.0)
        self.assertAlmostEqual(result.leading_edge.upper_tangent_angle_deg, 90.0, places=8)
        self.assertAlmostEqual(result.leading_edge.lower_tangent_angle_deg, 90.0, places=8)

        ku = curvature_vector(result.upper, start_u)
        kl = curvature_vector(result.lower, start_l)
        self.assertLess(math.hypot(ku[0] - kl[0], ku[1] - kl[1]), 1e-10)
        self.assertLess(result.leading_edge.g2_curvature_jump_per_mm, 1e-10)

    def test_g3_jump_is_minimised_by_shared_leading_coefficients(self):
        result = self.result
        # The first two Taylor terms in t=sqrt(x) fully determine the
        # derivative of curvature at the nose; both surfaces share a1 and a2.
        upper_d1 = result.upper.derivative().evaluate(0.0)
        lower_d1 = result.lower.derivative().evaluate(0.0)
        self.assertAlmostEqual(upper_d1[1], -lower_d1[1], places=12)
        upper_a2 = result.upper.derivative().derivative().evaluate(0.0)[1] / 2.0
        lower_a2 = result.lower.derivative().derivative().evaluate(0.0)[1] / 2.0
        self.assertAlmostEqual(upper_a2, lower_a2, places=11)
        self.assertLess(result.leading_edge.g3_curvature_derivative_jump_per_mm2, 1e-6)

    def test_point_cloud_fit_is_a_fit_not_an_interpolant(self):
        self.assertGreater(self.result.max_abs_deviation_mm, 0.001)
        self.assertLess(self.result.max_abs_deviation_mm, 0.2)
        self.assertLess(self.result.lower_max_abs_deviation_mm, 0.2)

    def test_reported_deviation_matches_dense_independent_sampling(self):
        result, segments = self.result, self.segments
        count = 256
        phi = (math.sqrt(5.0) - 1.0) / 2.0

        def independently_refined_distance(curve, limit, px, py):
            def squared(t):
                x, y = curve.evaluate(t)
                return (x - px) ** 2 + (y - py) ** 2

            values = [squared(limit * i / count) for i in range(count + 1)]
            best = min(range(count + 1), key=lambda i: values[i])
            lo = limit * max(0, best - 1) / count
            hi = limit * min(count, best + 1) / count
            c = hi - phi * (hi - lo)
            d = lo + phi * (hi - lo)
            fc, fd = squared(c), squared(d)
            for _ in range(70):
                if fc <= fd:
                    hi, d, fd = d, c, fc
                    c = hi - phi * (hi - lo)
                    fc = squared(c)
                else:
                    lo, c, fc = c, d, fd
                    d = lo + phi * (hi - lo)
                    fd = squared(d)
            return math.sqrt(min(fc, fd))

        maximum = 0.0
        for curve, branch, limit in (
            (result.upper, segments.upper, result.upper_end_t),
            (result.lower, segments.lower, result.lower_end_t),
        ):
            for px, py in branch:
                nearest = independently_refined_distance(curve, limit, px, py)
                maximum = max(maximum, nearest * result.chord_mm)
        self.assertAlmostEqual(result.max_abs_deviation_mm, maximum, delta=1e-7)
        self.assertAlmostEqual(result.max_abs_deviation_percent,
                               result.max_abs_deviation_mm / result.chord_mm * 100.0, places=12)
        self.assertAlmostEqual(result.max_abs_deviation_mm,
                               max(result.upper_max_abs_deviation_mm,
                                   result.lower_max_abs_deviation_mm), places=12)

    def test_deviation_scales_with_chord_but_percentage_does_not(self):
        scaled = build_airfoil_curves(self.points, 237.5, FIT_METHOD_POINT_CLOUD)
        self.assertAlmostEqual(scaled.max_abs_deviation_mm,
                               self.result.max_abs_deviation_mm * 2.375, places=9)
        self.assertAlmostEqual(scaled.max_abs_deviation_percent,
                               self.result.max_abs_deviation_percent, places=10)

    def test_other_real_airfoils_also_satisfy_constraints(self):
        for name in ("NACA4412.dat", "S8037.dat", "NACA4415.txt"):
            with self.subTest(name=name):
                fitted = build_airfoil_curves(
                    parse_airfoil_dat(Path("Airfoils") / name), 200.0, FIT_METHOD_POINT_CLOUD)
                self.assertAlmostEqual(fitted.leading_edge.upper_tangent_angle_deg, 90.0, places=6)
                self.assertAlmostEqual(fitted.leading_edge.lower_tangent_angle_deg, 90.0, places=6)
                self.assertLess(fitted.leading_edge.g2_curvature_jump_per_mm, 1e-9)
                self.assertLess(fitted.leading_edge.g3_curvature_derivative_jump_per_mm2, 1e-5)
                self.assertGreater(fitted.max_abs_deviation_mm, 0.0)
                self.assertLess(fitted.max_abs_deviation_percent, 0.2)

    def test_derivative_spline_matches_finite_difference(self):
        curve = self.result.upper
        t, h = 0.37, 1e-6
        p0, p1 = curve.evaluate(t - h), curve.evaluate(t + h)
        numeric = ((p1[0] - p0[0]) / (2 * h), (p1[1] - p0[1]) / (2 * h))
        analytic = curve.derivative().evaluate(t)
        self.assertAlmostEqual(analytic[0], numeric[0], places=7)
        self.assertAlmostEqual(analytic[1], numeric[1], places=7)


class ThroughPointsFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = parse_airfoil_dat(Path("Airfoils/S8036.dat"))
        cls.result = build_airfoil_curves(cls.points, 200.0, FIT_METHOD_THROUGH_POINTS)
        cls.segments = split_airfoil_segments(cls.points)

    def test_every_cloud_point_lies_on_its_spline(self):
        result, segments = self.result, self.segments
        span = max(max(p[0] for p in segments.upper),
                   max(p[0] for p in segments.lower)) - segments.le[0]
        for curve, branch in ((result.upper, segments.upper), (result.lower, segments.lower)):
            for x, y in branch:
                t = math.sqrt(max(0.0, (x - segments.le[0]) / span))
                cx, cy = curve.evaluate(t)
                self.assertAlmostEqual(cx, x, places=9)
                self.assertAlmostEqual(cy, y, places=9)
        self.assertLess(result.max_abs_deviation_mm, 1e-8)
        self.assertLess(result.max_abs_deviation_percent, 1e-10)

    def test_through_points_has_vertical_tangents_but_does_not_force_g2(self):
        result = self.result
        self.assertAlmostEqual(result.leading_edge.upper_tangent_angle_deg, 90.0, places=7)
        self.assertAlmostEqual(result.leading_edge.lower_tangent_angle_deg, 90.0, places=7)
        self.assertLess(abs(result.leading_edge.upper_tangent_x), 1e-10)
        self.assertLess(abs(result.leading_edge.lower_tangent_x), 1e-10)
        # Unlike the constrained cloud fit, this natural interpolant is not
        # expected to equalise upper and lower nose curvature.
        self.assertGreater(result.leading_edge.g2_curvature_jump_per_mm, 1e-4)

    def test_blunt_trailing_edge_interpolates_both_endpoints(self):
        result = build_airfoil_curves(
            parse_airfoil_dat(Path("Airfoils/NACA4412.dat")), 100.0, FIT_METHOD_THROUGH_POINTS)
        self.assertFalse(result.trailing_edge_is_degenerate)
        self.assertAlmostEqual(result.te_upper[0], 1.0, places=10)
        self.assertAlmostEqual(result.te_lower[0], 1.0, places=10)

    def test_method_normalisation_and_rejection(self):
        self.assertEqual(normalize_fit_method("cloud"), FIT_METHOD_POINT_CLOUD)
        self.assertEqual(normalize_fit_method("强制通过点"), FIT_METHOD_THROUGH_POINTS)
        with self.assertRaises(ValueError):
            normalize_fit_method("unknown")
        with self.assertRaises(ValueError):
            build_airfoil_curves(self.points, 100.0, "unknown")


class DxfAndReportIntegrationTests(unittest.TestCase):
    def test_exported_cad_has_split_layers_exact_splines_and_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "S8036_fit.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", output, chord_mm=200.0, fit_method="cloud")
            fitting = converted.fitting
            doc = ezdxf.readfile(converted.dxf_path)
            auditor = doc.audit()
            self.assertEqual(len(auditor.errors), 0)
            self.assertEqual(len(auditor.fixes), 0)
            msp = doc.modelspace()

            splines = list(msp.query("SPLINE"))
            self.assertEqual(len(splines), 2)
            upper = next(e for e in splines if e.dxf.layer == "AIRFOIL_UPPER")
            lower = next(e for e in splines if e.dxf.layer == "AIRFOIL_LOWER")
            for entity, curve in ((upper, fitting.upper), (lower, fitting.lower)):
                self.assertEqual(entity.dxf.degree, curve.degree)
                self.assertEqual(len(entity.control_points), len(curve.control_points))
                self.assertEqual(len(entity.knots), len(curve.knots))
                for (ax, ay, az), (bx, by) in zip(entity.control_points, curve.control_points):
                    self.assertAlmostEqual(ax, bx * 200.0, places=7)
                    self.assertAlmostEqual(ay, by * 200.0, places=7)
                    self.assertAlmostEqual(az, 0.0, places=12)
                for actual, expected in zip(entity.knots, curve.knots):
                    self.assertAlmostEqual(actual, expected, places=12)

            trailing_edges = list(msp.query("LINE[layer=='AIRFOIL_TRAILING_EDGE']"))
            self.assertEqual(len(trailing_edges), 1, "a point-cloud fit closes the fitted TE gap")
            te = trailing_edges[0]
            self.assertAlmostEqual(te.dxf.start.x, fitting.te_upper[0] * 200.0, places=7)
            self.assertAlmostEqual(te.dxf.start.y, fitting.te_upper[1] * 200.0, places=7)
            self.assertAlmostEqual(te.dxf.end.x, fitting.te_lower[0] * 200.0, places=7)
            self.assertAlmostEqual(te.dxf.end.y, fitting.te_lower[1] * 200.0, places=7)

            chord = list(msp.query("LINE[layer=='CHORD_LINE']"))[0]
            self.assertEqual((chord.dxf.start.x, chord.dxf.start.y), (0.0, 0.0))
            self.assertEqual((chord.dxf.end.x, chord.dxf.end.y), (200.0, 0.0))
            self.assertTrue(doc.layers.get("AIRFOIL_CURVE").is_frozen())
            self.assertNotEqual(doc.layers.get("AIRFOIL_UPPER").color, 0)
            self.assertEqual(doc.header["$INSUNITS"], 4)

            polygons = list(msp.query("POLYLINE"))
            self.assertEqual(len(polygons), 1)
            self.assertEqual(polygons[0].dxf.layer, "AIRFOIL_CURVE")
            points = [(p.dxf.location.x, p.dxf.location.y)
                      for p in msp.query("POINT[layer=='AIRFOIL_POINTS']")]
            self.assertEqual(len(points), 81)
            self.assertEqual(max(x for x, _ in points), 200.0)
            self.assertNotIn("AIRFOIL_ORIGINAL_POINTS", doc.layers)

            report = json.loads(converted.report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["schema"], "airfoil-curve-fit-report/v1")
            self.assertEqual(report["curve_method"], "point_cloud")
            self.assertAlmostEqual(report["deviation"]["max_abs_deviation_mm"],
                                   fitting.max_abs_deviation_mm, places=12)
            self.assertAlmostEqual(
                report["deviation"]["max_abs_deviation_percent_of_chord"],
                fitting.max_abs_deviation_percent, places=12)
            self.assertTrue(report["leading_edge"]["g2_continuous"])
            self.assertTrue(report["leading_edge"]["g3_minimized"])
            self.assertEqual(report["files"]["report"], str(converted.report_path))
            self.assertTrue(converted.report_path.is_file())

    def test_through_points_dxf_has_no_degenerate_trailing_edge_and_zero_deviation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "S8036_through.dxf"
            converted = convert_airfoil_dat_detailed(
                "Airfoils/S8036.dat", output, chord_mm=100.0, fit_method="through")
            self.assertEqual(converted.fitting.max_abs_deviation_mm, 0.0)
            self.assertTrue(converted.fitting.trailing_edge_is_degenerate)
            doc = ezdxf.readfile(converted.dxf_path)
            self.assertEqual(len(doc.audit().errors), 0)
            self.assertEqual(len(list(doc.modelspace().query("SPLINE"))), 2)
            # The two fitted TE endpoints coincide for this sharp-TE sample, so
            # a zero-length LINE is intentionally omitted.
            self.assertEqual(len(list(doc.modelspace().query(
                "LINE[layer=='AIRFOIL_TRAILING_EDGE']"))), 0)
            self.assertTrue(doc.layers.has_entry("AIRFOIL_TRAILING_EDGE"))
            report = json.loads(converted.report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["curve_method"], "through_points")
            self.assertTrue(report["cad_entities"]["trailing_edge_degenerate"])
            self.assertEqual(report["deviation"]["max_abs_deviation_mm"], 0.0)
            self.assertFalse(report["leading_edge"]["g3_minimized"])

    def test_truncated_export_keeps_original_points_and_vertical_tail_cap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for method in ("cloud", "through"):
                with self.subTest(method=method):
                    output = Path(tmpdir) / f"truncated_{method}.dxf"
                    converted = convert_airfoil_dat_detailed(
                        "Airfoils/S8036.dat", output, chord_mm=200.0,
                        truncate_percent=2, fit_method=method)
                    doc = ezdxf.readfile(converted.dxf_path)
                    self.assertEqual(len(doc.audit().errors), 0)
                    trailing_edges = list(doc.modelspace().query(
                        "LINE[layer=='AIRFOIL_TRAILING_EDGE']"))
                    self.assertEqual(len(trailing_edges), 1)
                    te = trailing_edges[0]
                    self.assertAlmostEqual(te.dxf.start.x, 200.0, places=6)
                    self.assertAlmostEqual(te.dxf.end.x, 200.0, places=6)
                    self.assertGreater(abs(te.dxf.start.y - te.dxf.end.y), 1.0)
                    original = list(doc.modelspace().query(
                        "POINT[layer=='AIRFOIL_ORIGINAL_POINTS']"))
                    self.assertEqual(len(original), 81)
                    self.assertGreater(max(p.dxf.location.x for p in original), 200.0)
                    self.assertIn("AIRFOIL_ORIGINAL_POINTS", doc.layers)

    def test_default_name_distinguishes_through_points_only(self):
        source = Path("Airfoils/S8036.dat")
        self.assertEqual(default_output_name(source, 200), "S8036_200mm.dxf")
        self.assertEqual(default_output_name(source, 200, fit_method="cloud"), "S8036_200mm.dxf")
        self.assertEqual(default_output_name(source, 200, fit_method="through"),
                         "S8036_200mm_through.dxf")
        self.assertEqual(default_output_name(source, 200, truncate_percent=2, fit_method="through"),
                         "S8036_200mm_cut2pct_through.dxf")

    def test_cli_method_option_and_report_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "cli_through.dxf"
            completed = subprocess.run(
                [sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat",
                 "--method", "through", "-o", str(output), "--no-jpg"],
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix(".report.json").is_file())
            self.assertIn(b"0.000000 mm", completed.stdout)
            report = json.loads(output.with_suffix(".report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["curve_method"], "through_points")
            bad = subprocess.run(
                [sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat", "--method", "nope"],
                capture_output=True,
            )
            self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
