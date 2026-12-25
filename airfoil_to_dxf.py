import argparse
import json
import math
import re
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import ezdxf
from ezdxf.enums import TextEntityAlignment

from airfoil_curves import (
    FIT_METHOD_LABELS,
    FIT_METHOD_POINT_CLOUD,
    FIT_METHOD_THROUGH_POINTS,
    TANGENT_DIRECTION_BOTH,
    TANGENT_DIRECTION_DOWN,
    TANGENT_DIRECTION_LABELS,
    TANGENT_DIRECTION_UP,
    TANGENT_UNIT_LABELS,
    TANGENT_UNIT_MM,
    TANGENT_UNIT_PERCENT,
    FittingResult,
    build_airfoil_curves,
    normalize_fit_method,
    normalize_tangent_direction,
    resolve_tangent_length,
    sample_camber_line,
    sample_curve,
    tangent_ray_directions,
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

    The common leading-edge sample (minimum x) is translated to (0, 0); x and
    y then receive the SAME factor so the rightmost x becomes 1.  There is no
    rotation, so the original orientation and any vertical trailing-edge cut
    are preserved.  No trailing-edge midpoint or y symmetry is imposed.

    Percent removes that fraction of the original chord. Height is the final
    trailing-edge thickness in millimetres AFTER uniform renormalization.
    If several sections match a height, use the one nearest the trailing edge.
    After truncation, x and y are again scaled by one common factor so the
    leading edge stays at the origin and the cut is the vertical line x=1.
    The outline starts/ends at the cut; its closing edge is implicit. Original
    points preserve DAT order and use the same translation and scale, extending
    beyond x=1 for CAD reconstruction only.  No auxiliary original points are
    needed when truncation is disabled.
    """
    validate_conversion(chord_mm, truncate_percent, truncate_height_mm)
    if len(points) < 3 or not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("翼型需要至少三个有限坐标点")
    leading_index = min(range(len(points)), key=lambda i: points[i][0])
    x_le, y_le = points[leading_index]
    rightmost_x = max(x for x, _ in points)
    span = rightmost_x - x_le
    if span <= 0:
        raise ValueError("翼型弦长必须大于 0")
    # Translation + one common scale for both axes.  Do NOT rotate here: the
    # user's datum orientation (and a vertical trailing-edge cut) must survive.
    normalized = [((x - x_le) / span, (y - y_le) / span) for x, y in points]
    if truncate_percent in (None, 0) and truncate_height_mm is None:
        return normalized, []

    leading = leading_index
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


def _add_dxf_layer(doc, name: str, color: int, *, frozen: bool = False,
                   linetype: str = "Continuous") -> None:
    layer = doc.layers.add(name, color=color)
    layer.dxf.linetype = linetype
    if frozen:
        layer.freeze()


def write_dxf(path: Path, points: List[Tuple[float, float]], chord_mm: float = 100.0,
              closed: bool = False,
              original_points: List[Tuple[float, float]] | None = None,
              fitted: FittingResult | None = None,
              include_legacy_curve: bool = True,
              include_le_circle: bool = False,
              include_le_tangent: bool = False,
              tangent_length_value: float = 10.0,
              tangent_length_unit: str = TANGENT_UNIT_PERCENT,
              tangent_direction: str = TANGENT_DIRECTION_UP,
              include_section_markers: bool = True) -> None:
    """Write a millimetre DXF with separate upper, lower and trailing-edge geometry.

    The actual smoothed curves are B-spline entities on their own layers.  The
    original complete polyline is kept on a frozen ``AIRFOIL_CURVE`` layer for
    backward compatibility and comparison; it is not visible when CAD honours
    the layer table.  By default the mean camber line and maximum-thickness
    marker are stored on their own layers.  The leading-edge osculating circle
    and leading-edge tangent rays are opt-in overlays: the circle uses a real
    DXF dashed linetype and, like the tangent, is dimensioned in the annotation
    block in millimetres and percent of chord.  Tangent rays can point up,
    down, or both ways from the same leading-edge point.
    """
    path = Path(path)
    if fitted is None:
        fitted = build_airfoil_curves(points, chord_mm, FIT_METHOD_POINT_CLOUD)
    resolved_tangent = resolve_tangent_length(
        tangent_length_value, tangent_length_unit, chord_mm)
    tangent_direction = normalize_tangent_direction(tangent_direction)
    tangent_rays = (tangent_ray_directions(
        fitted.leading_edge.upper_tangent_direction, tangent_direction)
        if include_le_tangent else ())
    if include_le_circle and not fitted.leading_edge.osculating_circle_available:
        raise ValueError("前缘曲率退化，无法定义并绘制前缘切圆")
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
    if include_section_markers:
        _add_dxf_layer(doc, "AIRFOIL_CAMBER_LINE", 32)
        _add_dxf_layer(doc, "AIRFOIL_MAX_THICKNESS", 221)
    dashed_scale = float(chord_mm) / 100.0
    if include_le_circle:
        doc.linetypes.add(
            "AIRFOIL_DASHED",
            pattern=[2.4 * dashed_scale, 1.5 * dashed_scale, -0.9 * dashed_scale],
            description="Airfoil annotation dashed line __ __ __",
        )
        _add_dxf_layer(doc, "AIRFOIL_LE_CIRCLE", 30, linetype="AIRFOIL_DASHED")
    if include_le_tangent:
        _add_dxf_layer(doc, "AIRFOIL_LE_TANGENT", 140)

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

    section = fitted.section
    leading = fitted.leading_edge
    note_lines: list[str] = []
    if include_section_markers:
        camber_points = sample_camber_line(fitted, 201)
        msp.add_lwpolyline(
            [(x * scale, y * scale) for x, y in camber_points],
            dxfattribs={"layer": "AIRFOIL_CAMBER_LINE"},
        )
        lower_mm, upper_mm = section.max_thickness_xy
        msp.add_line(
            (lower_mm[0] * scale, lower_mm[1] * scale, 0.0),
            (upper_mm[0] * scale, upper_mm[1] * scale, 0.0),
            dxfattribs={"layer": "AIRFOIL_MAX_THICKNESS"},
        )
        note_lines.extend([
            f"t_max={section.max_thickness_mm:.6f} mm ({section.max_thickness_percent:.6f}% c) "
            f"at x={section.max_thickness_position_mm:.6f} mm "
            f"({section.max_thickness_position_percent:.6f}% c)",
            f"camber={section.max_camber_mm:.6f} mm ({section.max_camber_percent:.6f}% c) "
            f"at x={section.max_camber_position_mm:.6f} mm "
            f"({section.max_camber_position_percent:.6f}% c)",
        ])

    if include_le_circle:
        center = leading.osculating_circle_center
        radius_normalized = leading.osculating_radius_mm / scale
        msp.add_circle(
            (center[0] * scale, center[1] * scale, 0.0), radius_normalized * scale,
            dxfattribs={"layer": "AIRFOIL_LE_CIRCLE"},
        )
        # A diameter line through the centre, from the tangent point at the
        # leading edge to the diametrically opposite point of the circle.
        opposite = (2.0 * center[0] - fitted.le[0], 2.0 * center[1] - fitted.le[1])
        msp.add_line(
            (fitted.le[0] * scale, fitted.le[1] * scale, 0.0),
            (opposite[0] * scale, opposite[1] * scale, 0.0),
            dxfattribs={"layer": "AIRFOIL_LE_CIRCLE"},
        )
        note_lines.append(
            f"D_LE={leading.osculating_diameter_mm:.6f} mm "
            f"({leading.osculating_diameter_percent:.6f}% c)")

    if include_le_tangent:
        length = resolved_tangent.length_normalized
        for _, (ux, uy) in tangent_rays:
            end = (fitted.le[0] + ux * length, fitted.le[1] + uy * length)
            msp.add_line(
                (fitted.le[0] * scale, fitted.le[1] * scale, 0.0),
                (end[0] * scale, end[1] * scale, 0.0),
                dxfattribs={"layer": "AIRFOIL_LE_TANGENT"},
            )
            arrow = min(length * 0.16, 0.03)
            half_width = arrow * 0.32
            tip = (end[0] * scale, end[1] * scale, 0.0)
            back_x = end[0] - ux * arrow
            back_y = end[1] - uy * arrow
            left = ((back_x - uy * half_width) * scale,
                    (back_y + ux * half_width) * scale, 0.0)
            right = ((back_x + uy * half_width) * scale,
                     (back_y - ux * half_width) * scale, 0.0)
            msp.add_solid([tip, left, right, right],
                          dxfattribs={"layer": "AIRFOIL_LE_TANGENT"})
        direction_note = {
            TANGENT_DIRECTION_UP: "up",
            TANGENT_DIRECTION_DOWN: "down",
            TANGENT_DIRECTION_BOTH: "up+down, each",
        }[tangent_direction]
        note_lines.append(
            f"T_LE={resolved_tangent.length_mm:.6f} mm "
            f"({resolved_tangent.length_percent:.6f}% c) [{direction_note}]")

    if note_lines:
        _add_dxf_layer(doc, "AIRFOIL_ANNOTATIONS", 8)
        upper_samples = sample_curve(
            fitted.upper, fitted.upper.domain[0], fitted.upper_end_t, 201)
        top_y = max(y for _, y in upper_samples)
        text_height = 0.016 * scale
        for index, line in enumerate(note_lines):
            y = top_y + 0.105 - 0.03 * index
            msp.add_text(line, height=text_height,
                         dxfattribs={"layer": "AIRFOIL_ANNOTATIONS"}).set_placement(
                (0.012 * scale, y * scale), align=TextEntityAlignment.MIDDLE_LEFT)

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
    include_le_circle: bool = False,
    include_le_tangent: bool = False,
    tangent_length_value: float = 10.0,
    tangent_length_unit: str = TANGENT_UNIT_PERCENT,
    tangent_direction: str = TANGENT_DIRECTION_UP,
    include_section_markers: bool = True,
) -> None:
    """Render a fixed-size JPEG preview of the airfoil.

    The canvas is normalized to `width` x `height` (default 1000x600):
      - leading edge (x=0)  -> left plot boundary
      - trailing edge (x=1) -> right plot boundary
      - chord line (y=0)    -> pixel Y = height/2 (300)
    Y uses the same pixels-per-unit scale as X, so the shape is undistorted
    and different airfoils are directly comparable. A fitted preview leaves a
    six-pixel horizontal plot margin so the nose overlays remain visible. The
    title text starts at the top-left. When a fitting result is supplied the
    surface pieces are coloured separately; the header shows the deviation and
    the footer shows camber/thickness and enabled overlay dimensions in mm and
    percent of chord.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Generating a JPEG preview requires Pillow; install it with: pip install pillow"
        ) from exc

    # Leave a few pixels around the fitted contour so the dashed circle and
    # tangent arrow at a leading edge on the boundary are not half clipped.
    plot_margin = 6 if fit_result is not None else 0
    scale = width - 2 * plot_margin  # pixels per normalized chord unit
    mid_y = height / 2  # chord line (y=0) sits at the vertical center

    def to_px(x: float, y: float) -> Tuple[int, int]:
        return int(round(plot_margin + x * scale)), int(round(mid_y - y * scale))

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    label = title.strip() or path.stem
    try:
        title_font = ImageFont.load_default(size=24 if fit_result else 26)
        subtitle_font = ImageFont.load_default(size=18)
        legend_font = ImageFont.load_default(size=17)
        info_font = ImageFont.load_default(size=15)
    except TypeError:
        title_font = subtitle_font = legend_font = info_font = ImageFont.load_default()

    upper_color = (210, 55, 65)
    lower_color = (35, 105, 220)
    trailing_edge_color = (20, 145, 90)
    chord_color = (95, 140, 205)
    point_color = (130, 60, 165)
    camber_color = (165, 100, 25)
    thickness_color = (215, 65, 150)
    circle_color = (235, 145, 0)
    tangent_color = (0, 150, 170)

    def clamped_pixels(sequence: List[Tuple[float, float]]) -> List[Tuple[int, int]]:
        # Keep the trailing edge visible at the right canvas boundary.
        return [(min(width - 1, max(0, px)), py)
                for px, py in (to_px(x, y) for x, y in sequence)]

    def draw_dashed_pixels(points: List[Tuple[int, int]], colour: tuple[int, int, int],
                           line_width: int = 2, dash: float = 8.0, gap: float = 5.0) -> None:
        drawing = True
        remaining = dash
        for start, end in zip(points, points[1:]):
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dx, dy)
            if length <= 1e-9:
                continue
            position = 0.0
            while position < length - 1e-9:
                step = min(remaining, length - position)
                t0, t1 = position / length, (position + step) / length
                a = (round(start[0] + dx * t0), round(start[1] + dy * t0))
                b = (round(start[0] + dx * t1), round(start[1] + dy * t1))
                if drawing:
                    draw.line([a, b], fill=colour, width=line_width)
                position += step
                remaining -= step
                if remaining <= 1e-9:
                    drawing = not drawing
                    remaining = dash if drawing else gap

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
        resolved_tangent = resolve_tangent_length(
            tangent_length_value, tangent_length_unit, chord_mm)
        tangent_direction = normalize_tangent_direction(tangent_direction)
        if include_le_circle and not fit_result.leading_edge.osculating_circle_available:
            raise ValueError("前缘曲率退化，无法定义并绘制前缘切圆")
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
        section = fit_result.section
        if include_section_markers:
            draw.line(clamped_pixels(sample_camber_line(fit_result, 201)),
                      fill=camber_color, width=2, joint="curve")
            thickness_lower, thickness_upper = section.max_thickness_xy
            thickness_pixels = clamped_pixels([thickness_lower, thickness_upper])
            draw.line(thickness_pixels, fill=thickness_color, width=3)
            for px, py in thickness_pixels:
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=thickness_color)
        for x, y in points:
            px, py = to_px(x, y)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=point_color)

        leading = fit_result.leading_edge
        if include_le_circle:
            center = leading.osculating_circle_center
            radius_normalized = leading.osculating_radius_mm / chord_mm
            circle_pixels = clamped_pixels([
                (center[0] + radius_normalized * math.cos(2.0 * math.pi * i / 360),
                 center[1] + radius_normalized * math.sin(2.0 * math.pi * i / 360))
                for i in range(361)
            ])
            draw_dashed_pixels(circle_pixels, circle_color, line_width=2)
            # Solid thin diameter indicator from the leading-edge tangent point
            # to the opposite point of the osculating circle.
            opposite = (2.0 * center[0] - fit_result.le[0],
                        2.0 * center[1] - fit_result.le[1])
            draw.line(clamped_pixels([fit_result.le, opposite]), fill=circle_color, width=1)
        if include_le_tangent:
            length = resolved_tangent.length_normalized
            for _, (ux, uy) in tangent_ray_directions(
                    leading.upper_tangent_direction, tangent_direction):
                end = (fit_result.le[0] + ux * length, fit_result.le[1] + uy * length)
                start_px, end_px = clamped_pixels([fit_result.le, end])
                draw.line([start_px, end_px], fill=tangent_color, width=3)
                arrow = min(length * 0.16, 0.03)
                half_width = arrow * 0.32
                back_x = end[0] - ux * arrow
                back_y = end[1] - uy * arrow
                left_norm = (back_x - uy * half_width, back_y + ux * half_width)
                right_norm = (back_x + uy * half_width, back_y - ux * half_width)
                tip_px = to_px(*end)
                left_px = to_px(*left_norm)
                right_px = to_px(*right_norm)
                draw.polygon([tip_px, left_px, right_px], fill=tangent_color)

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
        legend = list(legend)
        if include_section_markers:
            legend.extend([
                ("Camber", camber_color, "line"),
                ("t_max", thickness_color, "line"),
            ])
        if include_le_circle:
            legend.append(("Circle", circle_color, "dashed"))
        if include_le_tangent:
            legend.append(("Tangent", tangent_color, "line"))
        cursor_x = 12
        legend_y = 65
        for text, colour, kind in legend:
            if kind == "point":
                draw.ellipse([cursor_x + 8, legend_y + 5, cursor_x + 16, legend_y + 13],
                             fill=colour)
            elif kind == "dashed":
                draw.line([(cursor_x, legend_y + 9), (cursor_x + 10, legend_y + 9)],
                          fill=colour, width=3)
                draw.line([(cursor_x + 15, legend_y + 9), (cursor_x + 24, legend_y + 9)],
                          fill=colour, width=3)
            else:
                draw.line([(cursor_x, legend_y + 9), (cursor_x + 24, legend_y + 9)],
                          fill=colour, width=4)
            draw.text((cursor_x + 30, legend_y), text, fill=(45, 50, 58), font=legend_font)
            text_width = draw.textlength(text, font=legend_font)
            cursor_x += 30 + int(text_width) + 24

        # Footer: computed camber/thickness values always; overlay dimensions
        # only when those overlays are enabled.
        footer_top = height - 82
        draw.rectangle([0, footer_top, width, height], fill=(255, 255, 255))
        draw.text(
            (12, footer_top + 5),
            f"t_max = {section.max_thickness_mm:.6f} mm "
            f"({section.max_thickness_percent:.6f}% c)  at x = "
            f"{section.max_thickness_position_mm:.6f} mm "
            f"({section.max_thickness_position_percent:.6f}% c)",
            fill=(45, 50, 58), font=info_font)
        draw.text(
            (12, footer_top + 26),
            f"camber = {section.max_camber_mm:.6f} mm "
            f"({section.max_camber_percent:.6f}% c)  at x = "
            f"{section.max_camber_position_mm:.6f} mm "
            f"({section.max_camber_position_percent:.6f}% c)",
            fill=(45, 50, 58), font=info_font)
        overlay_parts: list[str] = []
        if include_le_circle:
            overlay_parts.append(
                f"D_LE = {leading.osculating_diameter_mm:.6f} mm "
                f"({leading.osculating_diameter_percent:.6f}% c)")
        if include_le_tangent:
            direction_note = {
                TANGENT_DIRECTION_UP: "up",
                TANGENT_DIRECTION_DOWN: "down",
                TANGENT_DIRECTION_BOTH: "up+down, each",
            }[tangent_direction]
            overlay_parts.append(
                f"T_LE = {resolved_tangent.length_mm:.6f} mm "
                f"({resolved_tangent.length_percent:.6f}% c) [{direction_note}]")
        if overlay_parts:
            draw.text((12, footer_top + 47), "   |   ".join(overlay_parts),
                      fill=(45, 50, 58), font=info_font)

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
    include_le_circle: bool = False,
    include_le_tangent: bool = False,
    tangent_length_value: float = 10.0,
    tangent_length_unit: str = TANGENT_UNIT_PERCENT,
    tangent_direction: str = TANGENT_DIRECTION_UP,
    include_section_markers: bool = True,
) -> ConversionResult:
    """Convert a DAT file and return the fitted curves, paths and deviation data."""
    input_path = Path(input_path)
    validate_conversion(chord_mm, truncate_percent, truncate_height_mm)
    fit_method = normalize_fit_method(fit_method)
    resolved_tangent = resolve_tangent_length(
        tangent_length_value, tangent_length_unit, chord_mm)
    tangent_direction = normalize_tangent_direction(tangent_direction)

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
    tangent_rays = (tangent_ray_directions(
        fitted.leading_edge.upper_tangent_direction, tangent_direction)
        if include_le_tangent else ())
    write_dxf(output_path, points, chord_mm, closed=closed,
              original_points=original_points, fitted=fitted,
              include_le_circle=include_le_circle,
              include_le_tangent=include_le_tangent,
              tangent_length_value=tangent_length_value,
              tangent_length_unit=tangent_length_unit,
              tangent_direction=tangent_direction,
              include_section_markers=include_section_markers)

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
    report["coordinate_frame"] = {
        "leading_edge_origin_mm": [0.0, 0.0],
        "rightmost_x_mm": chord_mm,
        "rotation_applied": False,
        "rotation_deg": 0.0,
        "translation_applied": True,
        "uniform_scale_x_and_y": True,
        "method": "translate common leading-edge sample to (0,0), then scale x and y "
                  "by the same factor so rightmost x equals chord_mm; no rotation",
        "trailing_edge_x_aligned": True,
        "trailing_edge_midpoint_on_chord_required": False,
        "trailing_edge_y_policy": "arbitrary positive or negative y; only x is aligned",
        "truncated_trailing_edge": "vertical line x = chord_mm" if (
            truncate_percent not in (None, 0) or truncate_height_mm is not None
        ) else None,
    }
    tangent_report = {
        "enabled": bool(include_le_tangent),
        "layer": "AIRFOIL_LE_TANGENT",
        "input_value": resolved_tangent.value,
        "input_unit": resolved_tangent.unit,
        "input_unit_label": TANGENT_UNIT_LABELS[resolved_tangent.unit],
        "length_mm": resolved_tangent.length_mm,
        "length_percent_of_chord": resolved_tangent.length_percent,
        "length_normalized": resolved_tangent.length_normalized,
        "direction": tangent_direction,
        "direction_label": TANGENT_DIRECTION_LABELS[tangent_direction],
        "directions": [name for name, _ in tangent_rays],
        "ray_count": len(tangent_rays),
        "each_ray_uses_full_length": True,
        "upper_surface_direction_unit": list(fitted.leading_edge.upper_tangent_direction),
        # Kept under the v1.3 name for report consumers; now direction-aware.
        "direction_unit": list(fitted.leading_edge.upper_tangent_direction),
        "rays": [
            {
                "direction": name,
                "unit_vector": [ux, uy],
                "start_mm": [fitted.le[0] * chord_mm, fitted.le[1] * chord_mm],
                "end_mm": [
                    (fitted.le[0] + ux * resolved_tangent.length_normalized) * chord_mm,
                    (fitted.le[1] + uy * resolved_tangent.length_normalized) * chord_mm,
                ],
                "length_mm": resolved_tangent.length_mm,
                "length_percent_of_chord": resolved_tangent.length_percent,
            }
            for name, (ux, uy) in tangent_rays
        ],
    }
    report["display_options"] = {
        "le_osculating_circle": {
            "enabled": bool(include_le_circle),
            "dashed": True,
            "layer": "AIRFOIL_LE_CIRCLE",
            "linetype": "AIRFOIL_DASHED" if include_le_circle else None,
            "diameter_mm": fitted.leading_edge.osculating_diameter_mm,
            "diameter_percent_of_chord":
                fitted.leading_edge.osculating_diameter_percent,
        },
        "le_tangent_lines": tangent_report,
        # Backward-compatible v1.3 key. It now describes all requested rays.
        "le_upper_tangent_line": tangent_report,
        "section_markers": {
            "enabled": bool(include_section_markers),
            "camber_line_layer": "AIRFOIL_CAMBER_LINE",
            "max_thickness_layer": "AIRFOIL_MAX_THICKNESS",
            "annotations_layer": "AIRFOIL_ANNOTATIONS",
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    if jpg_path is not None:
        render_airfoil_jpg(points, jpg_path, chord_mm,
                           title=read_airfoil_name(input_path), closed=closed,
                           fit_result=fitted,
                           include_le_circle=include_le_circle,
                           include_le_tangent=include_le_tangent,
                           tangent_length_value=tangent_length_value,
                           tangent_length_unit=tangent_length_unit,
                           tangent_direction=tangent_direction,
                           include_section_markers=include_section_markers)
    return ConversionResult(output_path, jpg_path, report_path, fitted)


def convert_airfoil_dat(
    input_path: Path | str,
    output_path: Path | str | None = None,
    chord_mm: float = 100.0,
    generate_jpg: bool = True,
    truncate_percent: float | None = None,
    truncate_height_mm: float | None = None,
    fit_method: str = FIT_METHOD_POINT_CLOUD,
    include_le_circle: bool = False,
    include_le_tangent: bool = False,
    tangent_length_value: float = 10.0,
    tangent_length_unit: str = TANGENT_UNIT_PERCENT,
    tangent_direction: str = TANGENT_DIRECTION_UP,
    include_section_markers: bool = True,
) -> Path:
    return convert_airfoil_dat_detailed(
        input_path, output_path, chord_mm=chord_mm, generate_jpg=generate_jpg,
        truncate_percent=truncate_percent, truncate_height_mm=truncate_height_mm,
        fit_method=fit_method,
        include_le_circle=include_le_circle,
        include_le_tangent=include_le_tangent,
        tangent_length_value=tangent_length_value,
        tangent_length_unit=tangent_length_unit,
        tangent_direction=tangent_direction,
        include_section_markers=include_section_markers,
    ).dxf_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split an airfoil into upper/lower/trailing-edge curves and export a fitted "
                    "DXF with a JPEG preview, geometry metrics and optional leading-edge "
                    "circle/tangent overlays")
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
    parser.add_argument(
        "--le-circle",
        action="store_true",
        help="Draw the leading-edge osculating circle (dashed) and its diameter",
    )
    parser.add_argument(
        "--le-tangent",
        action="store_true",
        help="Draw leading-edge tangent direction line(s) with arrow(s)",
    )
    parser.add_argument(
        "--tangent-length",
        type=float,
        default=10.0,
        metavar="VALUE",
        help="Leading-edge tangent ray length, applied to each drawn direction "
             "(default: 10 with --tangent-unit percent)",
    )
    parser.add_argument(
        "--tangent-unit",
        choices=(TANGENT_UNIT_PERCENT, TANGENT_UNIT_MM),
        default=TANGENT_UNIT_PERCENT,
        help="Unit of --tangent-length: percent of chord (default) or mm",
    )
    parser.add_argument(
        "--tangent-direction",
        choices=(TANGENT_DIRECTION_UP, TANGENT_DIRECTION_DOWN, TANGENT_DIRECTION_BOTH),
        default=TANGENT_DIRECTION_UP,
        help="Leading-edge tangent ray direction: up (default), down, or both; "
             "with both, each ray uses the full --tangent-length",
    )
    parser.add_argument(
        "--no-section-markers",
        action="store_true",
        help="Do not draw the mean camber line or the maximum-thickness marker",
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
            include_le_circle=args.le_circle,
            include_le_tangent=args.le_tangent,
            tangent_length_value=args.tangent_length,
            tangent_length_unit=args.tangent_unit,
            tangent_direction=args.tangent_direction,
            include_section_markers=not args.no_section_markers,
        )
    except Exception as exc:  # noqa: BLE001 - friendly CLI error for every conversion failure
        parser.error(str(exc))
    fitted = result.fitting
    print(f"Created: {result.dxf_path}")
    print(f"Curve method: {FIT_METHOD_LABELS[fitted.method]}")
    print(f"Max |deviation|: {fitted.max_abs_deviation_mm:.6f} mm "
          f"({fitted.max_abs_deviation_percent:.6f}% chord)")
    section = fitted.section
    leading = fitted.leading_edge
    print(f"Max camber: {section.max_camber_mm:.6f} mm "
          f"({section.max_camber_percent:.6f}% chord) at x = "
          f"{section.max_camber_position_mm:.6f} mm "
          f"({section.max_camber_position_percent:.6f}% chord)")
    print(f"Max thickness: {section.max_thickness_mm:.6f} mm "
          f"({section.max_thickness_percent:.6f}% chord) at x = "
          f"{section.max_thickness_position_mm:.6f} mm "
          f"({section.max_thickness_position_percent:.6f}% chord)")
    if leading.osculating_diameter_mm is not None:
        print(f"LE osculating circle diameter: {leading.osculating_diameter_mm:.6f} mm "
              f"({leading.osculating_diameter_percent:.6f}% chord)")
    if args.le_tangent:
        resolved = resolve_tangent_length(args.tangent_length, args.tangent_unit, args.chord)
        if args.tangent_direction == TANGENT_DIRECTION_UP:
            label = "LE upper tangent length"
            suffix = " [direction=up]"
        elif args.tangent_direction == TANGENT_DIRECTION_DOWN:
            label = "LE lower tangent length"
            suffix = " [direction=down]"
        else:
            label = "LE tangent length (up and down, each)"
            suffix = " [directions=up,down]"
        print(f"{label}: {resolved.length_mm:.6f} mm "
              f"({resolved.length_percent:.6f}% chord){suffix}")
    print(f"Report: {result.report_path}")
    if not args.no_jpg:
        print(f"Created: {result.jpg_path}")
