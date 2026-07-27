import argparse
import re
from pathlib import Path
from typing import List, Tuple


def parse_airfoil_dat(path: Path) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    text = path.read_text(encoding="utf-8")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        if re.match(r"^[A-Za-z]", line):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        points.append((x, y))
    if len(points) < 2:
        raise ValueError(f"No usable points found in {path}")
    return points


def write_dxf(path: Path, points: List[Tuple[float, float]], chord_mm: float = 100.0) -> None:
    lines = []
    lines.append("0")
    lines.append("SECTION")
    lines.append("2")
    lines.append("ENTITIES")

    # --- airfoil curve polyline ---
    lines.append("0")
    lines.append("POLYLINE")
    lines.append("8")
    lines.append("AIRFOIL_CURVE")
    lines.append("66")
    lines.append("1")
    lines.append("70")
    lines.append("0")

    for x, y in points:
        lines.append("0")
        lines.append("VERTEX")
        lines.append("8")
        lines.append("AIRFOIL_CURVE")
        lines.append("10")
        lines.append(f"{x * chord_mm:.6f}")
        lines.append("20")
        lines.append(f"{y * chord_mm:.6f}")
        lines.append("30")
        lines.append("0.000000")

    lines.append("0")
    lines.append("SEQEND")
    lines.append("8")
    lines.append("AIRFOIL_CURVE")

    # --- chord line (0,0) → (chord_mm, 0) ---
    lines.append("0")
    lines.append("LINE")
    lines.append("8")
    lines.append("CHORD_LINE")
    lines.append("10")
    lines.append("0.000000")
    lines.append("20")
    lines.append("0.000000")
    lines.append("30")
    lines.append("0.000000")
    lines.append("11")
    lines.append(f"{chord_mm:.6f}")
    lines.append("21")
    lines.append("0.000000")
    lines.append("31")
    lines.append("0.000000")

    # --- airfoil points ---
    for x, y in points:
        lines.append("0")
        lines.append("POINT")
        lines.append("8")
        lines.append("AIRFOIL_POINTS")
        lines.append("10")
        lines.append(f"{x * chord_mm:.6f}")
        lines.append("20")
        lines.append(f"{y * chord_mm:.6f}")
        lines.append("30")
        lines.append("0.000000")

    lines.append("0")
    lines.append("ENDSEC")
    lines.append("0")
    lines.append("EOF")

    path.write_text("\n".join(lines), encoding="utf-8")


def convert_airfoil_dat(
    input_path: Path | str,
    output_path: Path | str | None = None,
    chord_mm: float = 100.0,
) -> Path:
    input_path = Path(input_path)

    if output_path is None:
        mm_str = f"{chord_mm:.0f}" if chord_mm == int(chord_mm) else f"{chord_mm}"
        output_path = Path(str(input_path.with_suffix("")) + f"_{mm_str}mm.dxf")
    else:
        output_path = Path(output_path)

    points = parse_airfoil_dat(input_path)
    write_dxf(output_path, points, chord_mm)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a normalized airfoil .dat file to a simple DXF polyline")
    parser.add_argument("input", type=Path, help="Path to the .dat airfoil file")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Optional output DXF path")
    parser.add_argument(
        "-c", "--chord",
        type=float,
        default=100.0,
        metavar="MM",
        help="Chord length in mm (default: 100); coordinates are scaled and output file named with _xxmm suffix",
    )
    args = parser.parse_args()

    output = convert_airfoil_dat(args.input, args.output, chord_mm=args.chord)
    print(f"Created: {output}")
