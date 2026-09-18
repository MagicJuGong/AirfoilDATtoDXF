import argparse
import math
import re
from bisect import bisect_left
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


def validate_conversion(chord_mm: float, truncate_percent: float | None,
                        truncate_height_mm: float | None) -> None:
    if not math.isfinite(chord_mm) or chord_mm <= 0:
        raise ValueError("弦长必须是大于 0 的有限数字")
    if truncate_percent is not None and truncate_height_mm is not None:
        raise ValueError("百分比截断和固定高度截断不能同时使用")
    if truncate_percent is not None:
        if not math.isfinite(truncate_percent) or not 0 <= truncate_percent < 100:
            raise ValueError("截断百分比必须满足 0 ≤ 百分比 < 100")
    if truncate_height_mm is not None:
        if not math.isfinite(truncate_height_mm) or truncate_height_mm <= 0:
            raise ValueError("截断高度必须是大于 0 的有限数字（mm）")


def truncate_airfoil(
    points: List[Tuple[float, float]],
    chord_mm: float,
    truncate_percent: float | None = None,
    truncate_height_mm: float | None = None,
) -> List[Tuple[float, float]]:
    """Return only the cut, normalized outline (also used for the bitmap preview)."""
    outline, _ = _prepare_airfoil_geometry(
        points, chord_mm, truncate_percent, truncate_height_mm)
    return outline


def _prepare_airfoil_geometry(
    points: List[Tuple[float, float]],
    chord_mm: float,
    truncate_percent: float | None = None,
    truncate_height_mm: float | None = None,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Return the cut outline and the original DAT points in the SAME coordinate frame.

    Percent removes that fraction of the original chord. Height is the final
    trailing-edge thickness in millimetres AFTER uniform renormalization.
    If several sections match a height, use the one nearest the trailing edge.
    The outline starts/ends at the cut; its closing edge is implicit. Original
    points preserve DAT order and extend beyond x=1, for CAD reconstruction only.
    No auxiliary original points are needed when truncation is disabled.
    """
    validate_conversion(chord_mm, truncate_percent, truncate_height_mm)
    if len(points) < 3 or not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("翼型需要至少三个有限坐标点")
    if truncate_percent in (None, 0) and truncate_height_mm is None:
        return list(points), []

    xmin = min(x for x, _ in points)
    span = max(x for x, _ in points) - xmin
    if span <= 0:
        raise ValueError("翼型弦长必须大于 0")
    normalized = [((x - xmin) / span, y / span) for x, y in points]
    leading = min(range(len(normalized)), key=lambda i: normalized[i][0])
    surfaces = [list(reversed(normalized[:leading + 1])), normalized[leading:]]
    for i, surface in enumerate(surfaces):
        # Repeated identical samples do not change the contour.
        surface = [p for j, p in enumerate(surface) if j == 0 or p != surface[j - 1]]
        if len(surface) < 2 or any(b[0] <= a[0] for a, b in zip(surface, surface[1:])):
            raise ValueError("截断需要 SELIG 格式：尾缘 → 前缘 → 尾缘，单侧 x 坐标须单调")
        surfaces[i] = surface
    xs = [[x for x, _ in surface] for surface in surfaces]

    def ordinate(side: int, x: float) -> float:
        surface = surfaces[side]
        index = bisect_left(xs[side], x)
        if index < len(surface) and surface[index][0] == x:
            return surface[index][1]
        if index == 0:
            return surface[0][1]
        if index == len(surface):
            return surface[-1][1]
        x0, y0 = surface[index - 1]
        x1, y1 = surface[index]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    end = min(surface[-1][0] for surface in surfaces)
    if truncate_percent is not None:
        cut = 1.0 - truncate_percent / 100.0
        if cut > end:
            raise ValueError("截断位置超出上下表面共同覆盖的弦长范围")
    else:
        target = truncate_height_mm / chord_mm
        knots = sorted({0.0, end} | {x for side in xs for x in side if x < end})
        differences = [ordinate(0, x) - ordinate(1, x) for x in knots]
        if min(differences) < -1e-12 and max(differences) > 1e-12:
            raise ValueError("翼型上下表面相交，无法确定截断高度")
        thicknesses = [abs(d) for d in differences]
        # On each interval thickness is linear. Solve thickness(x) = target*x
        # so that thickness(x)/x * chord_mm is exactly the requested final height.
        # At x=0 both sides vanish, but a zero retained chord is not a valid cut.
        # thickness(x)/x is constant on the first interval and monotonic on each
        # subsequent interval, so positive knots also give its attainable range.
        final_ratios = [t / x for x, t in zip(knots[1:], thicknesses[1:])]
        if target < min(final_ratios) - 1e-12 or target > max(final_ratios) + 1e-12:
            raise ValueError(
                f"最终尾部高度无法达到指定值；当前翼型在弦长 {chord_mm:g} mm 下，"
                f"可达到的高度范围为 {min(final_ratios) * chord_mm:g} "
                f"至 {max(final_ratios) * chord_mm:g} mm"
            )
        cut = None
        for i in range(len(knots) - 1, 0, -1):
            x0, x1 = knots[i - 1], knots[i]
            a = thicknesses[i - 1] - target * x0
            b = thicknesses[i] - target * x1
            if math.isclose(final_ratios[i - 1], target, rel_tol=0, abs_tol=1e-12):
                cut = knots[i]
                break
            if x0 > 0 and min(a, b) <= 0 <= max(a, b) and a != b:
                cut = x0 - a * (x1 - x0) / (b - a)
                break
        if cut is None or cut <= 0:
            raise ValueError("找不到符合指定最终尾部高度的截断位置")

    retained = [(cut, ordinate(0, cut))]
    retained.extend(p for p in reversed(surfaces[0]) if p[0] < cut)
    retained.extend(p for p in surfaces[1][1:] if p[0] < cut)
    retained.append((cut, ordinate(1, cut)))
    return ([(x / cut, y / cut) for x, y in retained],
            [(x / cut, y / cut) for x, y in normalized])


def default_output_name(input_path: Path, chord_mm: float,
                        truncate_percent: float | None = None,
                        truncate_height_mm: float | None = None) -> str:
    suffix = ""
    if truncate_percent not in (None, 0):
        suffix = f"_cut{truncate_percent:g}pct"
    elif truncate_height_mm is not None:
        suffix = f"_height{truncate_height_mm:g}mm"
    return f"{input_path.stem}_{chord_mm:g}mm{suffix}.dxf"


def write_dxf(path: Path, points: List[Tuple[float, float]], chord_mm: float = 100.0,
              closed: bool = False,
              original_points: List[Tuple[float, float]] | None = None) -> None:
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
    lines.append("1" if closed else "0")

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

    # The separate original-point layer includes the removed tail and excludes
    # synthetic cut intersections, so CAD users can refit the full DAT contour.
    for layer, layer_points in (("AIRFOIL_POINTS", points),
                                ("AIRFOIL_ORIGINAL_POINTS", original_points or [])):
        for x, y in layer_points:
            lines.append("0")
            lines.append("POINT")
            lines.append("8")
            lines.append(layer)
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
    closed: bool = False,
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
    outline = points + [points[0]] if closed else points
    # Keep the trailing edge visible at the right canvas boundary.
    draw.line([(min(width - 1, px), py) for px, py in
               (to_px(x, y) for x, y in outline)], fill=(0, 0, 0), width=2)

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
    truncate_percent: float | None = None,
    truncate_height_mm: float | None = None,
) -> Path:
    input_path = Path(input_path)
    validate_conversion(chord_mm, truncate_percent, truncate_height_mm)

    if output_path is None:
        output_path = input_path.with_name(default_output_name(
            input_path, chord_mm, truncate_percent, truncate_height_mm))
    else:
        output_path = Path(output_path)

    points = parse_airfoil_dat(input_path)
    points, original_points = _prepare_airfoil_geometry(
        points, chord_mm, truncate_percent, truncate_height_mm)
    closed = truncate_percent not in (None, 0) or truncate_height_mm is not None
    write_dxf(output_path, points, chord_mm, closed=closed, original_points=original_points)

    if generate_jpg:
        jpg_path = output_path.with_suffix(".jpg")
        render_airfoil_jpg(points, jpg_path, chord_mm, title=read_airfoil_name(input_path), closed=closed)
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
    truncation = parser.add_mutually_exclusive_group()
    truncation.add_argument("--truncate-percent", type=float, metavar="PERCENT",
                            help="Remove this percentage of the original chord from the tail (0 <= value < 100)")
    truncation.add_argument("--truncate-height-mm", type=float, metavar="MM",
                            help="Final trailing-edge thickness in mm AFTER rescaling the retained chord")
    args = parser.parse_args()

    try:
        output = convert_airfoil_dat(
            args.input,
            args.output,
            chord_mm=args.chord,
            generate_jpg=not args.no_jpg,
            truncate_percent=args.truncate_percent,
            truncate_height_mm=args.truncate_height_mm,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Created: {output}")
    if not args.no_jpg:
        print(f"Created: {output.with_suffix('.jpg')}")
