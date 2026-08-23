import tempfile
import unittest
from pathlib import Path

from airfoil_to_dxf import convert_airfoil_dat


class AirfoilToDxfTests(unittest.TestCase):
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
