import tempfile
import unittest
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from airfoil_to_dxf import convert_airfoil_dat, parse_airfoil_dat, truncate_airfoil


# Deliberately different upper/lower x samples exercise interpolation on both sides.
PROFILE = [(1, 0), (0.6, 0.08), (0.3, 0.1), (0, 0),
           (0.2, -0.04), (0.5, -0.05), (1, 0)]


def dxf_entities(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    entities = []
    for code, value in zip(lines[::2], lines[1::2]):
        if code == "0":
            entities.append({"type": value})
        else:
            entities[-1][code] = value
    return entities


class TruncationTests(unittest.TestCase):
    def test_percent_removes_tail_then_scales_both_axes(self):
        result = truncate_airfoil(PROFILE, 100, truncate_percent=20)
        self.assertEqual([p[0] for p in (result[0], result[-1])], [1, 1])
        self.assertAlmostEqual(result[0][1], 0.05)
        self.assertAlmostEqual(result[-1][1], -0.025)
        self.assertAlmostEqual(result[2][0], 0.375)
        self.assertAlmostEqual(result[2][1], 0.125)
        self.assertEqual(min(x for x, _ in result), 0)

    def test_height_matches_final_dimensions_after_uniform_rescaling(self):
        for chord, height in [(100, 7.5), (200, 15)]:
            result = truncate_airfoil(PROFILE, chord, truncate_height_mm=height)
            expected = truncate_airfoil(PROFILE, chord, truncate_percent=20)
            for actual_point, expected_point in zip(result, expected):
                for actual, value in zip(actual_point, expected_point):
                    self.assertAlmostEqual(actual, value)
            self.assertAlmostEqual((result[0][1] - result[-1][1]) * chord, height)

        # Here thickness(x)=0.3*(1-x), so final thickness 6/100 implies x=5/6.
        result = truncate_airfoil(PROFILE, 100, truncate_height_mm=6)
        self.assertAlmostEqual(result[1][0], 0.6 * 6 / 5)
        self.assertAlmostEqual(result[1][1], 0.08 * 6 / 5)
        self.assertAlmostEqual((result[0][1] - result[-1][1]) * 100, 6)

    def test_height_selects_aftmost_of_multiple_matches(self):
        upper = [(1, 0), (0.8, 0.04), (0.6, 0.01), (0.4, 0.05), (0, 0)]
        profile = upper + [(x, -y) for x, y in reversed(upper[:-1])]
        result = truncate_airfoil(profile, 100, truncate_height_mm=4)
        self.assertAlmostEqual(result[0][1], 0.02)
        self.assertAlmostEqual(result[1][0], 0.88)

    def test_exact_vertex_and_maximum_final_height_plateau(self):
        profile = [(1, 0), (0.5, 0.1), (0, 0), (0.5, -0.1), (1, 0)]
        result = truncate_airfoil(profile, 100, truncate_height_mm=40)
        self.assertEqual(result, [(1, 0.2), (0, 0), (1, -0.2)])
        self.assertEqual(result, truncate_airfoil(profile, 100, truncate_percent=50))
        with self.assertRaises(ValueError):
            truncate_airfoil(profile, 100, truncate_height_mm=41)

    def test_reversed_order_preserves_geometry(self):
        result = truncate_airfoil(list(reversed(PROFILE)), 100, truncate_height_mm=6)
        expected = list(reversed(truncate_airfoil(PROFILE, 100, truncate_height_mm=6)))
        self.assertEqual(result, expected)

    def test_no_truncation_and_zero_percent_preserve_coordinates(self):
        self.assertEqual(truncate_airfoil(PROFILE, 100), PROFILE)
        self.assertEqual(truncate_airfoil(PROFILE, 100, truncate_percent=0), PROFILE)

    def test_invalid_parameters(self):
        for kwargs in [dict(chord_mm=0), dict(chord_mm=-1), dict(chord_mm=float("nan")),
                       dict(chord_mm=float("inf")), dict(truncate_percent=-1),
                       dict(truncate_percent=100), dict(truncate_percent=float("nan")),
                       dict(truncate_height_mm=0), dict(truncate_height_mm=-1),
                       dict(truncate_height_mm=float("inf")), dict(truncate_height_mm=100),
                       dict(truncate_percent=2, truncate_height_mm=2)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                truncate_airfoil(PROFILE, **(dict(chord_mm=100) | kwargs))

    def test_blunt_trailing_edge_rejects_smaller_height(self):
        profile = [(1, 0.02), (0.5, 0.1), (0, 0), (0.5, -0.1), (1, -0.02)]
        with self.assertRaises(ValueError):
            truncate_airfoil(profile, 100, truncate_height_mm=2)
        self.assertEqual(truncate_airfoil(profile, 100, truncate_height_mm=4), profile)

    def test_invalid_geometry(self):
        for profile in [[(0, 0), (0, 1), (0, 2)],
                        [(1, 0), (float("nan"), 0), (0, 0)],
                        [(1, 0), (0.5, 0.1), (0.6, 0.1), (0, 0), (1, 0)]]:
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                truncate_airfoil(profile, 100, truncate_percent=20)

    def test_real_airfoils_have_exact_output_chord_and_final_height(self):
        for path in Path("Airfoils").glob("*.dat"):
            with self.subTest(path=path):
                original = parse_airfoil_dat(path)
                result = truncate_airfoil(original, 200, truncate_height_mm=2)
                self.assertAlmostEqual((result[0][1] - result[-1][1]) * 200, 2)
                self.assertEqual(max(x for x, _ in result) - min(x for x, _ in result), 1)


class AirfoilToDxfTests(unittest.TestCase):
    def test_truncated_dxf_geometry_closure_and_preview_consistency(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "sample.dat"
            source.write_text("Sample\n" + "\n".join(f"{x} {y}" for x, y in PROFILE))
            for options, suffix in [(dict(truncate_percent=20), "cut20pct"),
                                    (dict(truncate_height_mm=6), "height6mm")]:
                with self.subTest(options=options), patch("airfoil_to_dxf.render_airfoil_jpg") as render:
                    output = convert_airfoil_dat(source, chord_mm=100, **options)
                    self.assertEqual(output.name, f"sample_100mm_{suffix}.dxf")
                    entities = dxf_entities(output)
                    curve = next(e for e in entities if e["type"] == "POLYLINE")
                    self.assertEqual(curve["70"], "1")
                    vertices = [(float(e["10"]), float(e["20"])) for e in entities if e["type"] == "VERTEX"]
                    self.assertEqual(max(x for x, _ in vertices) - min(x for x, _ in vertices), 100)
                    self.assertAlmostEqual(vertices[0][1] - vertices[-1][1],
                                           options.get("truncate_height_mm", 7.5))
                    chord = next(e for e in entities if e["type"] == "LINE")
                    self.assertEqual(float(chord["11"]), 100)
                    point_entities = [(float(e["10"]), float(e["20"])) for e in entities
                                      if e["type"] == "POINT" and e["8"] == "AIRFOIL_POINTS"]
                    self.assertEqual(vertices, point_entities)
                    preview_points = render.call_args.args[0]
                    self.assertTrue(render.call_args.kwargs["closed"])
                    self.assertEqual(len(preview_points), len(vertices))
                    for (x, y), (px, py) in zip(vertices, preview_points):
                        self.assertAlmostEqual(x, px * 100, places=6)
                        self.assertAlmostEqual(y, py * 100, places=6)

    def test_original_dat_points_preserve_order_and_uniform_transform(self):
        # Extra samples in the removed tail, including a cambered, blunt endpoint.
        profile = [(1, 0.01), (0.9, 0.025), (0.6, 0.08), (0.3, 0.1),
                   (0, 0), (0.2, -0.04), (0.5, -0.05), (0.9, -0.01), (1, 0)]
        # At x=0.8 the original thickness is 0.043333... + 0.02.
        final_height = (0.025 + (0.08 - 0.025) / 3 + 0.02) / 0.8 * 200
        with tempfile.TemporaryDirectory() as tmpdir:
            for reversed_order in [False, True]:
                ordered = list(reversed(profile)) if reversed_order else profile
                # Shift and scale the input to check the SAME leading-edge origin
                # and scale are applied to retained and original points.
                source = Path(tmpdir) / "original.dat"
                source.write_text("Original\n" + "\n".join(f"{5 + 2*x} {2*y}" for x, y in ordered))
                for options in [dict(truncate_percent=20), dict(truncate_height_mm=final_height)]:
                    with self.subTest(reversed_order=reversed_order, options=options), \
                            patch("airfoil_to_dxf.render_airfoil_jpg") as render:
                        output = convert_airfoil_dat(source, chord_mm=200, **options)
                        entities = dxf_entities(output)
                        originals = [(float(e["10"]), float(e["20"])) for e in entities
                                     if e["type"] == "POINT" and e["8"] == "AIRFOIL_ORIGINAL_POINTS"]
                        self.assertEqual(len(originals), len(ordered))
                        for (actual_x, actual_y), (x, y) in zip(originals, ordered):
                            self.assertAlmostEqual(actual_x, x * 250, places=6)
                            self.assertAlmostEqual(actual_y, y * 250, places=6)
                        self.assertGreater(max(x for x, _ in originals), 200)
                        self.assertFalse(any(abs(x - 200) < 1e-6 for x, _ in originals))
                        preview = render.call_args.args[0]
                        self.assertEqual(max(x for x, _ in preview), 1)
                        self.assertEqual(min(x for x, _ in preview), 0)
                        self.assertAlmostEqual(abs(preview[0][1] - preview[-1][1]) * 200, final_height)
                        self.assertEqual(len([e for e in entities if e["type"] == "POLYLINE"]), 1)

    def test_no_truncation_does_not_duplicate_original_points(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for options in [{}, dict(truncate_percent=0)]:
                with self.subTest(options=options):
                    output = convert_airfoil_dat("Airfoils/S8036.dat", Path(tmpdir) / "full.dxf",
                                                 generate_jpg=False, **options)
                    self.assertNotIn("AIRFOIL_ORIGINAL_POINTS", output.read_text())

    def test_original_point_on_cut_is_preserved_without_invented_samples(self):
        profile = [(1, 0), (0.5, 0.1), (0, 0), (0.5, -0.1), (1, 0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "vertex.dat"
            source.write_text("Vertex\n" + "\n".join(f"{x} {y}" for x, y in profile))
            output = convert_airfoil_dat(source, chord_mm=100, truncate_percent=50, generate_jpg=False)
            original = [(float(e["10"]), float(e["20"])) for e in dxf_entities(output)
                        if e["type"] == "POINT" and e["8"] == "AIRFOIL_ORIGINAL_POINTS"]
            self.assertEqual(original, [(200, 0), (100, 20), (0, 0), (100, -20), (200, 0)])

    def test_invalid_height_does_not_write_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "bad.dxf"
            with self.assertRaises(ValueError):
                convert_airfoil_dat("Airfoils/S8036.dat", output, truncate_height_mm=1e6)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".jpg").exists())

    def test_exported_real_airfoils_meet_both_final_dimensions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for source in Path("Airfoils").glob("*.dat"):
                for chord, height in [(100, 2), (200, 2), (345.67, 1.234567)]:
                    with self.subTest(source=source, chord=chord, height=height):
                        output = convert_airfoil_dat(source, Path(tmpdir) / "final.dxf",
                                                     chord_mm=chord, truncate_height_mm=height,
                                                     generate_jpg=False)
                        vertices = [(float(e["10"]), float(e["20"])) for e in dxf_entities(output)
                                    if e["type"] == "VERTEX"]
                        self.assertAlmostEqual(max(x for x, _ in vertices) - min(x for x, _ in vertices), chord)
                        self.assertAlmostEqual(abs(vertices[0][1] - vertices[-1][1]), height, delta=1e-6)

    def test_cli_truncation_and_mutual_exclusion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for options in [["--truncate-percent", "2"], ["--truncate-height-mm", "2"]]:
                output = Path(tmpdir) / "cli.dxf"
                result = subprocess.run([sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat",
                                         "-o", str(output), "--no-jpg", *options], capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(output.exists())
            result = subprocess.run([sys.executable, "airfoil_to_dxf.py", "Airfoils/S8036.dat",
                                     "--truncate-percent", "2", "--truncate-height-mm", "2"], capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_convert_airfoil_dat_creates_dxf(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path("Airfoils/S8036.dat")
            output_path = Path(tmpdir) / "S8036.dxf"

            convert_airfoil_dat(input_path, output_path)

            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)
            content = output_path.read_text(encoding="utf-8")
            self.assertIn("POLYLINE", content)
            self.assertIn("SEQEND", content)
            self.assertIn("POINT", content)

    def test_convert_airfoil_dat_creates_jpg(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path("Airfoils/S8036.dat")
            output_path = Path(tmpdir) / "S8036.dxf"

            convert_airfoil_dat(input_path, output_path, generate_jpg=True)

            jpg_path = output_path.with_suffix(".jpg")
            self.assertTrue(jpg_path.exists())
            self.assertGreater(jpg_path.stat().st_size, 0)

            from PIL import Image
            with Image.open(jpg_path) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertEqual(im.size, (1000, 600))


if __name__ == "__main__":
    unittest.main()
