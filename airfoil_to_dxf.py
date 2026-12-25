import argparse
import json
import math
import re
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import ezdxf

from airfoil_curves import (
    FIT_METHOD_LABELS,
    FIT_METHOD_POINT_CLOUD,
    FIT_METHOD_THROUGH_POINTS,
    FittingResult,
    build_airfoil_curves,
    normalize_fit_method,
    sample_curve,
)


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
                        truncate_height_mm: float | None = None,
                        fit_method: str = FIT_METHOD_POINT_CLOUD) -> str:
    suffix = ""
    if truncate_percent not in (None, 0):
        suffix = f"_cut{truncate_percent:g}pct"
    elif truncate_height_mm is not None:
        suffix = f"_height{truncate_height_mm:g}mm"
    # The default point-cloud fit keeps the historical base filename.  The
    # alternative mode gets its own suffix so both results can coexist.
    if normalize_fit_method(fit_method) == FIT_METHOD_THROUGH_POINTS:
        suffix += "_through"
    return f"{input_path.stem}_{chord_mm:g}mm{suffix}.dxf"


def _add_dxf_layer(doc, name: str, color: int, *, frozen: bool = False) -> None:
    layer = doc.layers.add(name, color=color)
    if frozen:
        layer.freeze()


def write_dxf(path: Path, points: List[Tuple[float, float]], chord_mm: float = 100.0,
              closed: bool = False,
              original_points: List[Tuple[float, float]] | None = None,
              fitted: FittingResult | None = None,
              include_legacy_curve: bool = True) -> None:
    """Write a millimetre DXF with separate upper, lower and trailing-edge geometry.

    The actual smoothed curves are B-spline entities on their own layers.  The
    original complete polyline is kept on a frozen ``AIRFOIL_CURVE`` layer for
    backward compatibility and comparison; it is not visible when CAD honours
    the layer table.
    """
    path = Path(path)
    if fitted is None:
        fitted = build_airfoil_curves(points, chord_mm, FIT_METHOD_POINT_CLOUD)
    doc = ezdxf.new("R2010", setup=False)
    doc.header["$INSUNITS"] = 4       # millimetres
    doc.header["$MEASUREMENT"] = 1    # metric
    _add_dxf_layer(doc, "AIRFOIL_UPPER", 1)
    _add_dxf_layer(doc, "AIRFOIL_LOWER", 5)
    _add_dxf_layer(doc, "AIRFOIL_TRAILING_EDGE", 3)
    _add_dxf_layer(doc, "CHORD_LINE", 4)
    _add_dxf_layer(doc, "AIRFOIL_POINTS", 6)
    if original_points:
        _add_dxf_layer(doc, "AIRFOIL_ORIGINAL_POINTS", 8)
    if include_legacy_curve:
        _add_dxf_layer(doc, "AIRFOIL_CURVE", 7, frozen=True)

    msp = doc.modelspace()
    scale = float(chord_mm)
    for layer, curve in (
        ("AIRFOIL_UPPER", fitted.upper),
        ("AIRFOIL_LOWER", fitted.lower),
    ):
        # Store the exact B-spline definition, not a flattened polyline
        # approximation, so CAD curvature analysis sees the fitted geometry.
        msp.add_open_spline(
            control_points=[(x * scale, y * scale, 0.0) for x, y in curve.control_points],
            knots=list(curve.knots),
            degree=curve.degree,
            dxfattribs={"layer": layer},
        )

    if not fitted.trailing_edge_is_degenerate:
        msp.add_line(
            (fitted.te_upper[0] * scale, fitted.te_upper[1] * scale, 0.0),
            (fitted.te_lower[0] * scale, fitted.te_lower[1] * scale, 0.0),
            dxfattribs={"layer": "AIRFOIL_TRAILING_EDGE"},
        )
    msp.add_line(
        (0.0, 0.0, 0.0), (scale, 0.0, 0.0),
        dxfattribs={"layer": "CHORD_LINE"},
    )

    if include_legacy_curve:
        msp.add_polyline2d(
            [(x * scale, y * scale) for x, y in points],
            close=closed,
            dxfattribs={"layer": "AIRFOIL_CURVE"},
        )
    for x, y in points:
        msp.add_point((x * scale, y * scale, 0.0), dxfattribs={"layer": "AIRFOIL_POINTS"})
    for x, y in original_points or []:
        msp.add_point((x * scale, y * scale, 0.0),
                      dxfattribs={"layer": "AIRFOIL_ORIGINAL_POINTS"})
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(path))
    # ezdxf right-aligns group codes with leading spaces (valid DXF).  Strip
    # those spaces so the simple pair-by-pair readers used by legacy tests and
    # downstream scripts continue to see code "0" at the start of a line.
    lines = path.read_text(encoding="utf-8").splitlines()
    for i in range(0, len(lines), 2):
        lines[i] = lines[i].strip()
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    fit_result: FittingResult | None = None,
) -> None:
    """Render a fixed-size JPEG preview of the airfoil.

    The canvas is normalized to `width` x `height` (default 1000x600):
      - leading edge (x=0)  -> pixel X = 0
      - trailing edge (x=1) -> pixel X = width
      - chord line (y=0)    -> pixel Y = height/2 (300)
    Y uses the same pixels-per-unit scale as X, so the shape is undistorted
    and different airfoils are directly comparable. The title text starts at
    the top-left (X=0, Y=height in a bottom-origin frame).  When a fitting
    result is supplied the three surface pieces are coloured separately and
    the maximum absolute deviation is printed in mm and % of chord.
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

    label = title.strip() or path.stem
    try:
        title_font = ImageFont.load_default(size=24 if fit_result else 26)
        subtitle_font = ImageFont.load_default(size=18)
        legend_font = ImageFont.load_default(size=17)
    except TypeError:
        title_font = subtitle_font = legend_font = ImageFont.load_default()

    upper_color = (210, 55, 65)
    lower_color = (35, 105, 220)
    trailing_edge_color = (20, 145, 90)
    chord_color = (95, 140, 205)
    point_color = (130, 60, 165)

    def clamped_pixels(sequence: List[Tuple[float, float]]) -> List[Tuple[int, int]]:
        # Keep the trailing edge visible at the right canvas boundary.
        return [(min(width - 1, max(0, px)), py)
                for px, py in (to_px(x, y) for x, y in sequence)]

    if fit_result is None:
        # Backward-compatible standalone rendering of a point sequence.
        draw.line([to_px(0.0, 0.0), to_px(1.0, 0.0)], fill=(0, 120, 215), width=2)
        outline = points + [points[0]] if closed else points
        draw.line(clamped_pixels(outline), fill=(0, 0, 0), width=2)
        for x, y in points:
            px, py = to_px(x, y)
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(220, 40, 40))
        draw.text((0, 0), f"{label}  chord = {chord_mm:g} mm",
                  fill=(0, 0, 0), font=title_font)
    else:
        draw.line([to_px(0.0, 0.0), to_px(1.0, 0.0)], fill=chord_color, width=2)
        draw.line(clamped_pixels(sample_curve(
            fit_result.upper, fit_result.upper.domain[0], fit_result.upper_end_t, 401)),
            fill=upper_color, width=3, joint="curve")
        draw.line(clamped_pixels(sample_curve(
            fit_result.lower, fit_result.lower.domain[0], fit_result.lower_end_t, 401)),
            fill=lower_color, width=3, joint="curve")
        if not fit_result.trailing_edge_is_degenerate:
            draw.line(clamped_pixels([fit_result.te_upper, fit_result.te_lower]),
                      fill=trailing_edge_color, width=3)
        for x, y in points:
            px, py = to_px(x, y)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=point_color)

        # Clean header band: title, method + deviation, then a colour legend.
        draw.rectangle([0, 0, width, 92], fill=(255, 255, 255))
        draw.text((12, 5), f"{label}  chord = {chord_mm:g} mm",
                  fill=(0, 0, 0), font=title_font)
        method_en = ("Point-cloud fit" if fit_result.method == FIT_METHOD_POINT_CLOUD
                     else "Through points")
        subtitle = (f"{method_en}  |  Max |dev| = {fit_result.max_abs_deviation_mm:.6f} mm"
                    f"  |  {fit_result.max_abs_deviation_percent:.6f}% chord")
        draw.text((12, 34), subtitle, fill=(35, 45, 60), font=subtitle_font)
        legend = (
            ("Upper", upper_color, "line"),
            ("Lower", lower_color, "line"),
            ("Trailing edge", trailing_edge_color, "line"),
            ("Chord", chord_color, "line"),
            ("Points", point_color, "point"),
        )
        cursor_x = 12
        legend_y = 65
        for text, colour, kind in legend:
            if kind == "point":
                draw.ellipse([cursor_x + 8, legend_y + 5, cursor_x + 16, legend_y + 13],
                             fill=colour)
            else:
                draw.line([(cursor_x, legend_y + 9), (cursor_x + 24, legend_y + 9)],
                          fill=colour, width=4)
            draw.text((cursor_x + 30, legend_y), text, fill=(45, 50, 58), font=legend_font)
            text_width = draw.textlength(text, font=legend_font)
            cursor_x += 30 + int(text_width) + 24

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "JPEG", quality=95)


@dataclass(frozen=True)
class ConversionResult:
    """Paths and curve-generation metrics produced by one conversion."""

    dxf_path: Path
    jpg_path: Path | None
    report_path: Path
    fitting: FittingResult


def convert_airfoil_dat_detailed(
    input_path: Path | str,
    output_path: Path | str | None = None,
    chord_mm: float = 100.0,
    generate_jpg: bool = True,
    truncate_percent: float | None = None,
    truncate_height_mm: float | None = None,
    fit_method: str = FIT_METHOD_POINT_CLOUD,
) -> ConversionResult:
    """Convert a DAT file and return the fitted curves, paths and deviation data."""
    input_path = Path(input_path)
    validate_conversion(chord_mm, truncate_percent, truncate_height_mm)
    fit_method = normalize_fit_method(fit_method)

    if output_path is None:
        output_path = input_path.with_name(default_output_name(
            input_path, chord_mm, truncate_percent, truncate_height_mm, fit_method))
    else:
        output_path = Path(output_path)
    report_path = output_path.with_suffix(".report.json")
    jpg_path = output_path.with_suffix(".jpg") if generate_jpg else None

    points = parse_airfoil_dat(input_path)
    points, original_points = _prepare_airfoil_geometry(
        points, chord_mm, truncate_percent, truncate_height_mm)
    closed = truncate_percent not in (None, 0) or truncate_height_mm is not None
    fitted = build_airfoil_curves(points, chord_mm, fit_method)
    write_dxf(output_path, points, chord_mm, closed=closed,
              original_points=original_points, fitted=fitted)

    report = fitted.report_dict()
    report["files"] = {
        "input": str(input_path),
        "dxf": str(output_path),
        "jpg": str(jpg_path) if jpg_path else None,
        "report": str(report_path),
    }
    report["truncation"] = {
        "truncate_percent": truncate_percent,
        "truncate_height_mm": truncate_height_mm,
        "total_dat_points": len(original_points) if original_points else len(points),
        "retained_outline_points_including_cut": len(points),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    if jpg_path is not None:
        render_airfoil_jpg(points, jpg_path, chord_mm,
                           title=read_airfoil_name(input_path), closed=closed,
                           fit_result=fitted)
    return ConversionResult(output_path, jpg_path, report_path, fitted)


def convert_airfoil_dat(
    input_path: Path | str,
    output_path: Path | str | None = None,
    chord_mm: float = 100.0,
    generate_jpg: bool = True,
    truncate_percent: float | None = None,
    truncate_height_mm: float | None = None,
    fit_method: str = FIT_METHOD_POINT_CLOUD,
) -> Path:
    return convert_airfoil_dat_detailed(
        input_path, output_path, chord_mm=chord_mm, generate_jpg=generate_jpg,
        truncate_percent=truncate_percent, truncate_height_mm=truncate_height_mm,
        fit_method=fit_method,
    ).dxf_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split an airfoil into upper/lower/trailing-edge curves and export a fitted "
                    "DXF with a JPEG preview and deviation report")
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
    parser.add_argument(
        "--method",
        choices=("cloud", "through"),
        default="cloud",
        help="Curve generation: cloud = constrained point-cloud fit (default); "
             "through = forced through every sample",
    )
    args = parser.parse_args()

    try:
        result = convert_airfoil_dat_detailed(
            args.input,
            args.output,
            chord_mm=args.chord,
            generate_jpg=not args.no_jpg,
            truncate_percent=args.truncate_percent,
            truncate_height_mm=args.truncate_height_mm,
            fit_method=args.method,
        )
    except Exception as exc:  # noqa: BLE001 - friendly CLI error for every conversion failure
        parser.error(str(exc))
    fitted = result.fitting
    print(f"Created: {result.dxf_path}")
    print(f"Curve method: {FIT_METHOD_LABELS[fitted.method]}")
    print(f"Max |deviation|: {fitted.max_abs_deviation_mm:.6f} mm "
          f"({fitted.max_abs_deviation_percent:.6f}% chord)")
    print(f"Report: {result.report_path}")
    if not args.no_jpg:
        print(f"Created: {result.jpg_path}")
