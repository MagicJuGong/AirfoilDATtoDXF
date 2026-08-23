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


def read_airfoil_name(path: Path) -> str:
    """Return the airfoil name from the first non-comment text line, or the file stem."""
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^[A-Za-z]", line):
            return line
        return path.stem  # first content line is numeric -> no name line
    return path.stem


def render_airfoil_jpg(
    points: List[Tuple[float, float]],
    path: Path,
    chord_mm: float = 100.0,
    title: str = "",
    width: int = 1000,
    height: int = 600,
) -> None:
    """Render a fixed-size JPEG preview of the airfoil.

    The canvas is normalized to `width` x `height` (default 1000x600):
      - leading edge (x=0)  -> pixel X = 0
      - trailing edge (x=1) -> pixel X = width
      - chord line (y=0)    -> pixel Y = height/2 (300)
    Y uses the same pixels-per-unit scale as X, so the shape is undistorted
    and different airfoils are directly comparable. The title text starts at
    the top-left (X=0, Y=height in a bottom-origin frame).
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Generating a JPEG preview requires Pillow; install it with: pip install pillow"
        ) from exc

    scale = width  # pixels per normalized unit; the chord spans the full width
    mid_y = height / 2  # chord line (y=0) sits at the vertical center

    def to_px(x: float, y: float) -> Tuple[int, int]:
        return int(round(x * scale)), int(round(mid_y - y * scale))

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    # chord line (0,0) -> (1,0), blue
    draw.line([to_px(0.0, 0.0), to_px(1.0, 0.0)], fill=(0, 120, 215), width=2)

    # airfoil outline, black
    draw.line([to_px(x, y) for x, y in points], fill=(0, 0, 0), width=2)

    # coordinate points, red
    radius = 3
    for x, y in points:
        px, py = to_px(x, y)
        draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=(220, 40, 40))

    label = title.strip() or path.stem
    try:
        font = ImageFont.load_default(size=26)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((0, 0), f"{label}  chord = {chord_mm:g} mm", fill=(0, 0, 0), font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", quality=95)


def convert_airfoil_dat(
    input_path: Path | str,
    output_path: Path | str | None = None,
    chord_mm: float = 100.0,
    generate_jpg: bool = True,
) -> Path:
    input_path = Path(input_path)

    if output_path is None:
        mm_str = f"{chord_mm:.0f}" if chord_mm == int(chord_mm) else f"{chord_mm}"
        output_path = Path(str(input_path.with_suffix("")) + f"_{mm_str}mm.dxf")
    else:
        output_path = Path(output_path)

    points = parse_airfoil_dat(input_path)
    write_dxf(output_path, points, chord_mm)

    if generate_jpg:
        jpg_path = output_path.with_suffix(".jpg")
        render_airfoil_jpg(points, jpg_path, chord_mm, title=read_airfoil_name(input_path))
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a normalized airfoil .dat file to a DXF polyline and a JPEG preview")
    parser.add_argument("input", type=Path, help="Path to the .dat airfoil file")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Optional output DXF path")
    parser.add_argument(
        "-c", "--chord",
        type=float,
        default=100.0,
        metavar="MM",
        help="Chord length in mm (default: 100); coordinates are scaled and output file named with _xxmm suffix",
    )
    parser.add_argument(
        "--no-jpg",
        action="store_true",
        help="Do not generate the JPEG preview image",
    )
    args = parser.parse_args()

    output = convert_airfoil_dat(
        args.input,
        args.output,
        chord_mm=args.chord,
        generate_jpg=not args.no_jpg,
    )
    print(f"Created: {output}")
    if not args.no_jpg:
        print(f"Created: {output.with_suffix('.jpg')}")
