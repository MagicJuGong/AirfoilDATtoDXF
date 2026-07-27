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


if __name__ == "__main__":
    unittest.main()
