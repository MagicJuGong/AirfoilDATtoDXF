"""Airfoil segmentation and constrained spline generation.

The module works in the normalized final coordinate frame used by the rest of
the program (one chord = 1, chord line = horizontal).  Distances are converted
to millimetres and chord percentages by :class:`FittingResult`.

Point-cloud fitting
-------------------
Each side is parameterised with ``x = x_LE + C*t**2`` and

    upper:  y = y_LE + a1*t + a2*t**2 + sum(d_upper[j] * B_j(t))
    lower:  y = y_LE - a1*t + a2*t**2 + sum(d_lower[j] * B_j(t))

where the B_j are degree-5 B-spline bases vanishing to third order at t=0.
Consequently the two sides have
  * a vertical tangent at the leading edge,
  * the same curvature vector (G2 continuity), and
  * the same derivative of the curvature vector with respect to arc length
    along the continuous contour (G3 continuity, i.e. zero G3 jump).

The shared coefficients a1 and a2 and the two independent groups of spline
coefficients are obtained from one penalised least-squares solve.  The zero
G3 jump is therefore a mathematical property of the fitted curves, not a
post-fit numerical adjustment.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Iterable, Sequence

Point = tuple[float, float]

FIT_METHOD_POINT_CLOUD = "point_cloud"
FIT_METHOD_THROUGH_POINTS = "through_points"
FIT_METHOD_LABELS = {
    FIT_METHOD_POINT_CLOUD: "点云拟合",
    FIT_METHOD_THROUGH_POINTS: "强制通过点",
}
TANGENT_UNIT_PERCENT = "percent"
TANGENT_UNIT_MM = "mm"
TANGENT_UNIT_LABELS = {
    TANGENT_UNIT_PERCENT: "弦长百分比 %",
    TANGENT_UNIT_MM: "毫米 mm",
}
TANGENT_DIRECTION_UP = "up"
TANGENT_DIRECTION_DOWN = "down"
TANGENT_DIRECTION_BOTH = "both"
TANGENT_DIRECTION_LABELS = {
    TANGENT_DIRECTION_UP: "朝上",
    TANGENT_DIRECTION_DOWN: "朝下",
    TANGENT_DIRECTION_BOTH: "上下同时",
}
_METHOD_ALIASES = {
    "point_cloud": FIT_METHOD_POINT_CLOUD,
    "cloud": FIT_METHOD_POINT_CLOUD,
    "fit": FIT_METHOD_POINT_CLOUD,
    "点云拟合": FIT_METHOD_POINT_CLOUD,
    "through_points": FIT_METHOD_THROUGH_POINTS,
    "through": FIT_METHOD_THROUGH_POINTS,
    "points": FIT_METHOD_THROUGH_POINTS,
    "强制通过点": FIT_METHOD_THROUGH_POINTS,
}
_TANGENT_UNIT_ALIASES = {
    "percent": TANGENT_UNIT_PERCENT,
    "%": TANGENT_UNIT_PERCENT,
    "pct": TANGENT_UNIT_PERCENT,
    "percentage": TANGENT_UNIT_PERCENT,
    "percent_of_chord": TANGENT_UNIT_PERCENT,
    "弦长百分比": TANGENT_UNIT_PERCENT,
    "弦长百分比%": TANGENT_UNIT_PERCENT,
    "弦长百分比 %": TANGENT_UNIT_PERCENT,
    "mm": TANGENT_UNIT_MM,
    "毫米": TANGENT_UNIT_MM,
    "毫米mm": TANGENT_UNIT_MM,
    "毫米 mm": TANGENT_UNIT_MM,
    "millimeter": TANGENT_UNIT_MM,
    "millimeters": TANGENT_UNIT_MM,
}
_TANGENT_DIRECTION_ALIASES = {
    "up": TANGENT_DIRECTION_UP,
    "upper": TANGENT_DIRECTION_UP,
    "朝上": TANGENT_DIRECTION_UP,
    "向上": TANGENT_DIRECTION_UP,
    "down": TANGENT_DIRECTION_DOWN,
    "lower": TANGENT_DIRECTION_DOWN,
    "朝下": TANGENT_DIRECTION_DOWN,
    "向下": TANGENT_DIRECTION_DOWN,
    "both": TANGENT_DIRECTION_BOTH,
    "up_down": TANGENT_DIRECTION_BOTH,
    "up+down": TANGENT_DIRECTION_BOTH,
    "上下": TANGENT_DIRECTION_BOTH,
    "上下同时": TANGENT_DIRECTION_BOTH,
    "上下同时画": TANGENT_DIRECTION_BOTH,
}

_FIT_DEGREE = 5
_FIT_MAX_SPANS = 10
_FIT_PENALTY = 1e-6
_FIT_RIDGE = 1e-9


def normalize_fit_method(method: str) -> str:
    if not isinstance(method, str):
        raise ValueError("建线方式必须是 point_cloud（点云拟合）或 through_points（强制通过点）")
    try:
        return _METHOD_ALIASES[method.strip().lower()]
    except KeyError as exc:
        raise ValueError("建线方式必须是 point_cloud（点云拟合）或 through_points（强制通过点）") from exc


def normalize_tangent_length_unit(unit: str) -> str:
    if not isinstance(unit, str):
        raise ValueError("切线长度单位必须是弦长百分比（percent）或毫米（mm）")
    try:
        return _TANGENT_UNIT_ALIASES[unit.strip().lower()]
    except KeyError as exc:
        raise ValueError("切线长度单位必须是弦长百分比（percent）或毫米（mm）") from exc


@dataclass(frozen=True)
class TangentLength:
    """A tangent-line length resolved to millimetres, percent and chord units."""

    value: float
    unit: str
    length_mm: float
    length_percent: float
    length_normalized: float


def resolve_tangent_length(value: float, unit: str = TANGENT_UNIT_PERCENT,
                           chord_mm: float = 100.0) -> TangentLength:
    """Validate a tangent-line length and convert it between mm and chord %."""
    if not math.isfinite(chord_mm) or chord_mm <= 0:
        raise ValueError("弦长必须是大于 0 的有限数字")
    unit = normalize_tangent_length_unit(unit)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("切线长度必须是数字") from exc
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("切线长度必须是大于 0 的有限数字")
    if unit == TANGENT_UNIT_PERCENT:
        percent = numeric
        normalized = percent / 100.0
        length_mm = normalized * chord_mm
    else:
        length_mm = numeric
        normalized = length_mm / chord_mm
        percent = normalized * 100.0
    return TangentLength(numeric, unit, length_mm, percent, normalized)


def normalize_tangent_direction(direction: str) -> str:
    if not isinstance(direction, str):
        raise ValueError("切线方向必须是 up（朝上）、down（朝下）或 both（上下同时）")
    try:
        return _TANGENT_DIRECTION_ALIASES[direction.strip().lower()]
    except KeyError as exc:
        raise ValueError("切线方向必须是 up（朝上）、down（朝下）或 both（上下同时）") from exc


def tangent_ray_directions(upper_tangent_direction: Point,
                           direction: str) -> tuple[tuple[str, Point], ...]:
    """Resolve the requested leading-edge tangent rays.

    ``up`` and ``down`` are the two opposite directions of the same tangent
    line, selected by the sign of their y component (the chord is horizontal).
    For a well-formed airfoil these coincide with the upper-surface and
    lower-surface tangent directions respectively.  ``both`` returns both
    rays, each with the full configured length.
    """
    direction = normalize_tangent_direction(direction)
    ux, uy = upper_tangent_direction
    speed = math.hypot(ux, uy)
    if speed <= 1e-15:
        raise ValueError("前缘切线方向退化")
    ux, uy = ux / speed, uy / speed
    if abs(uy) <= 1e-12:
        raise ValueError("前缘切线接近水平，无法区分朝上或朝下")
    up = (ux, uy) if uy > 0.0 else (-ux, -uy)
    down = (-up[0], -up[1])
    if direction == TANGENT_DIRECTION_UP:
        return ((TANGENT_DIRECTION_UP, up),)
    if direction == TANGENT_DIRECTION_DOWN:
        return ((TANGENT_DIRECTION_DOWN, down),)
    return ((TANGENT_DIRECTION_UP, up), (TANGENT_DIRECTION_DOWN, down))


@dataclass(frozen=True)
class AirfoilSegments:
    """The three contour pieces, with both surfaces directed LE -> TE."""

    upper: tuple[Point, ...]
    lower: tuple[Point, ...]
    le: Point
    te_upper: Point
    te_lower: Point


@dataclass(frozen=True)
class SplineCurve:
    """A clamped polynomial B-spline in normalized CAD coordinates."""

    degree: int
    knots: tuple[float, ...]
    control_points: tuple[Point, ...]

    def __post_init__(self) -> None:
        if self.degree < 1:
            raise ValueError("样条阶数必须至少为 1")
        if len(self.knots) != len(self.control_points) + self.degree + 1:
            raise ValueError("样条节点数与控制点数不匹配")
        if any(b < a for a, b in zip(self.knots, self.knots[1:])):
            raise ValueError("样条节点必须非递减")
        if any(not math.isfinite(v) for p in self.control_points for v in p):
            raise ValueError("样条控制点必须是有限数字")

    @property
    def domain(self) -> tuple[float, float]:
        return self.knots[self.degree], self.knots[len(self.control_points)]

    def evaluate(self, t: float) -> Point:
        start, end = self.domain
        if not math.isfinite(t):
            raise ValueError("样条参数必须是有限数字")
        # Clamped splines: evaluate their one-sided endpoint values at either end.
        t = min(max(t, start), end)
        if t <= start:
            return self.control_points[0]
        if t >= end:
            return self.control_points[-1]
        indices, basis = _bspline_nonzero_basis(t, self.knots, self.degree)
        xs = ys = 0.0
        for index, weight in zip(indices, basis):
            xs += weight * self.control_points[index][0]
            ys += weight * self.control_points[index][1]
        return (
            xs,
            ys,
        )

    def derivative(self) -> "SplineCurve":
        """Return the exact derivative spline (one degree lower)."""
        if self.degree <= 0:
            raise ValueError("常数样条没有导数样条")
        p = self.degree
        controls: list[Point] = []
        knots = self.knots[1:-1]
        for i in range(len(self.control_points) - 1):
            denominator = self.knots[i + p + 1] - self.knots[i + 1]
            if denominator <= 0:
                raise ValueError("样条节点重数过高，无法构造导数样条")
            factor = p / denominator
            a, b = self.control_points[i], self.control_points[i + 1]
            controls.append(((b[0] - a[0]) * factor, (b[1] - a[1]) * factor))
        expected = len(self.control_points) - 1
        if len(controls) != expected:
            raise ValueError("样条导数控制点数量不匹配")
        return SplineCurve(p - 1, knots, tuple(controls))


@dataclass(frozen=True)
class LeadingEdgeMetrics:
    le: Point
    upper_tangent_angle_deg: float
    lower_tangent_angle_deg: float
    upper_tangent_x: float
    lower_tangent_x: float
    upper_tangent_direction: Point
    upper_curvature_per_mm: float
    lower_curvature_per_mm: float
    g2_curvature_jump_per_mm: float
    g3_curvature_derivative_jump_per_mm2: float
    osculating_circle_available: bool
    osculating_circle_center: Point | None
    osculating_radius_mm: float | None
    osculating_diameter_mm: float | None
    osculating_diameter_percent: float | None


@dataclass(frozen=True)
class SectionMetrics:
    """Camber and thickness values of the generated contour, in mm and % chord."""

    max_camber_mm: float
    max_camber_percent: float
    max_camber_signed_mm: float
    max_camber_signed_percent: float
    max_camber_position_mm: float
    max_camber_position_percent: float
    camber_at_max_xy: Point
    max_thickness_mm: float
    max_thickness_percent: float
    max_thickness_position_mm: float
    max_thickness_position_percent: float
    max_thickness_xy: tuple[Point, Point]  # lower and upper points at x_tmax


@dataclass(frozen=True)
class FittingResult:
    method: str
    chord_mm: float
    upper: SplineCurve
    lower: SplineCurve
    le: Point
    span: float
    upper_end_t: float
    lower_end_t: float
    te_upper: Point
    te_lower: Point
    max_abs_deviation_mm: float
    max_abs_deviation_percent: float
    upper_max_abs_deviation_mm: float
    lower_max_abs_deviation_mm: float
    leading_edge: LeadingEdgeMetrics
    section: SectionMetrics
    details: dict

    @property
    def trailing_edge_is_degenerate(self) -> bool:
        return math.hypot(self.te_upper[0] - self.te_lower[0],
                          self.te_upper[1] - self.te_lower[1]) <= 1e-12

    def report_dict(self) -> dict:
        """Return a JSON-serialisable account of the curve-generation result."""
        s = self.chord_mm
        return {
            "schema": "airfoil-curve-fit-report/v1",
            "curve_method": self.method,
            "curve_method_label": FIT_METHOD_LABELS[self.method],
            "chord_mm": s,
            "deviation": {
                "definition": "点云各采样点到对应生成曲线的最短欧氏距离的最大值",
                "max_abs_deviation_mm": self.max_abs_deviation_mm,
                "max_abs_deviation_percent_of_chord": self.max_abs_deviation_percent,
                "upper_max_abs_deviation_mm": self.upper_max_abs_deviation_mm,
                "lower_max_abs_deviation_mm": self.lower_max_abs_deviation_mm,
            },
            "leading_edge": {
                "point_mm": [self.le[0] * s, self.le[1] * s],
                "chord_direction_deg": 0.0,
                "upper_tangent_angle_deg": self.leading_edge.upper_tangent_angle_deg,
                "lower_tangent_angle_deg": self.leading_edge.lower_tangent_angle_deg,
                "upper_tangent_direction_unit": list(self.leading_edge.upper_tangent_direction),
                "upper_curvature_per_mm": self.leading_edge.upper_curvature_per_mm,
                "lower_curvature_per_mm": self.leading_edge.lower_curvature_per_mm,
                "g2_curvature_jump_per_mm": self.leading_edge.g2_curvature_jump_per_mm,
                "g3_curvature_derivative_jump_per_mm2":
                    self.leading_edge.g3_curvature_derivative_jump_per_mm2,
                "g2_continuous": self.leading_edge.g2_curvature_jump_per_mm <= 1e-8,
                "g3_minimized": self.method == FIT_METHOD_POINT_CLOUD,
                "osculating_circle": {
                    "available": self.leading_edge.osculating_circle_available,
                    "source": "upper_surface_curvature_at_leading_edge",
                    "shared_by_both_surfaces": (
                        self.method == FIT_METHOD_POINT_CLOUD
                        and self.leading_edge.osculating_circle_available
                    ),
                    "center_mm": (
                        [self.leading_edge.osculating_circle_center[0] * s,
                         self.leading_edge.osculating_circle_center[1] * s]
                        if self.leading_edge.osculating_circle_center else None
                    ),
                    "radius_mm": self.leading_edge.osculating_radius_mm,
                    "diameter_mm": self.leading_edge.osculating_diameter_mm,
                    "diameter_percent_of_chord":
                        self.leading_edge.osculating_diameter_percent,
                },
            },
            "section_geometry": {
                "definitions": {
                    "camber": "同一弦向位置上下表面 y 坐标的平均值形成的弯度线；最大弯度取弯度线到水平弦线的最大绝对竖直距离",
                    "thickness": "同一弦向位置上下表面之间的竖直厚度差；最大厚度取其最大值",
                    "position": "从共同前缘沿弦线方向量取",
                },
                "max_camber": {
                    "value_mm": self.section.max_camber_mm,
                    "percent_of_chord": self.section.max_camber_percent,
                    "signed_value_mm": self.section.max_camber_signed_mm,
                    "signed_percent_of_chord": self.section.max_camber_signed_percent,
                    "position_mm": self.section.max_camber_position_mm,
                    "position_percent_of_chord": self.section.max_camber_position_percent,
                    "camber_line_point_mm": [
                        self.section.camber_at_max_xy[0] * s,
                        self.section.camber_at_max_xy[1] * s,
                    ],
                },
                "max_thickness": {
                    "value_mm": self.section.max_thickness_mm,
                    "percent_of_chord": self.section.max_thickness_percent,
                    "position_mm": self.section.max_thickness_position_mm,
                    "position_percent_of_chord":
                        self.section.max_thickness_position_percent,
                    "marker_lower_mm": [
                        self.section.max_thickness_xy[0][0] * s,
                        self.section.max_thickness_xy[0][1] * s,
                    ],
                    "marker_upper_mm": [
                        self.section.max_thickness_xy[1][0] * s,
                        self.section.max_thickness_xy[1][1] * s,
                    ],
                },
            },
            "cad_entities": {
                "upper_layer": "AIRFOIL_UPPER",
                "lower_layer": "AIRFOIL_LOWER",
                "trailing_edge_layer": "AIRFOIL_TRAILING_EDGE",
                "camber_line_layer": "AIRFOIL_CAMBER_LINE",
                "max_thickness_layer": "AIRFOIL_MAX_THICKNESS",
                "le_circle_layer": "AIRFOIL_LE_CIRCLE",
                "le_tangent_layer": "AIRFOIL_LE_TANGENT",
                "annotations_layer": "AIRFOIL_ANNOTATIONS",
                "upper_degree": self.upper.degree,
                "lower_degree": self.lower.degree,
                "upper_control_points": len(self.upper.control_points),
                "lower_control_points": len(self.lower.control_points),
                "trailing_edge_degenerate": self.trailing_edge_is_degenerate,
                "trailing_edge_start_mm": [self.te_upper[0] * s, self.te_upper[1] * s],
                "trailing_edge_end_mm": [self.te_lower[0] * s, self.te_lower[1] * s],
            },
            "details": self.details,
        }


def _interpolate_branch_y(branch: Sequence[Point], x: float) -> float:
    if x <= branch[0][0]:
        return branch[0][1]
    if x >= branch[-1][0]:
        return branch[-1][1]
    for i in range(1, len(branch)):
        x0, y0 = branch[i - 1]
        x1, y1 = branch[i]
        if x <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return branch[-1][1]


def _clean_branch(points: Iterable[Point]) -> list[Point]:
    cleaned: list[Point] = []
    for x, y in points:
        p = (float(x), float(y))
        if not cleaned or p != cleaned[-1]:
            cleaned.append(p)
    return cleaned


def split_airfoil_segments(points: Sequence[Point]) -> AirfoilSegments:
    """Split a SELIG contour (either winding) into upper, lower and TE pieces.

    The returned surfaces both start at the same leading-edge sample and run to
    their own trailing-edge endpoint.  The trailing-edge line is the segment
    between the two surface endpoints.
    """
    if len(points) < 3 or not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("翼型至少需要三个有限坐标点")
    le_index = min(range(len(points)), key=lambda i: points[i][0])
    # Before reversal both branches are directed TE -> LE; after reversal both
    # are directed LE -> TE, which also makes reversed SELIG files work.
    branch_a = _clean_branch(reversed(points[:le_index + 1]))
    branch_b = _clean_branch(points[le_index:])
    if len(branch_a) < 2 or len(branch_b) < 2:
        raise ValueError("无法分片：前缘两侧都需要至少两个采样点")
    for name, branch in (("A", branch_a), ("B", branch_b)):
        if any(b[0] < a[0] - 1e-12 for a, b in zip(branch, branch[1:])):
            raise ValueError(
                f"无法分片：翼型需按上表面尾缘→前缘→下表面尾缘（或反向）排列，分支 {name} 的 x 不单调"
            )
    le = branch_a[0]
    if math.hypot(le[0] - branch_b[0][0], le[1] - branch_b[0][1]) > 1e-9:
        raise ValueError("无法分片：上下表面没有共同前缘点")
    common_end = min(branch_a[-1][0], branch_b[-1][0])
    if common_end <= le[0] + 1e-12:
        raise ValueError("无法确定上下表面的共同 y 定义域")
    # Compare ordinates at common chord stations: this is independent of which
    # branch happens to contain more samples.
    score = 0.0
    for i in range(24):
        x = le[0] + (common_end - le[0]) * (i + 0.5) / 24.0
        score += _interpolate_branch_y(branch_a, x) - _interpolate_branch_y(branch_b, x)
    if score >= 0:
        upper, lower = branch_a, branch_b
    else:
        upper, lower = branch_b, branch_a
    return AirfoilSegments(
        upper=tuple(upper), lower=tuple(lower), le=le,
        te_upper=upper[-1], te_lower=lower[-1],
    )


# ---------------------------------------------------------------------------
# B-spline bases, fitting and interpolation


def _bspline_nonzero_basis(t: float, knots: Sequence[float],
                           degree: int) -> tuple[range, list[float]]:
    """Evaluate the at-most-(degree+1) nonzero B-spline bases at an interior ``t``."""
    n = len(knots) - degree - 1
    span = bisect_right(knots, t) - 1
    span = max(degree, min(span, n - 1))
    # The NURBS Book, Algorithm A2.2.  Working only with the nonzero bases
    # makes evaluation O(degree^2) even for very dense interpolating splines.
    values = [0.0] * (degree + 1)
    left = [0.0] * (degree + 1)
    right = [0.0] * (degree + 1)
    values[0] = 1.0
    for j in range(1, degree + 1):
        left[j] = t - knots[span + 1 - j]
        right[j] = knots[span + j] - t
        saved = 0.0
        for r in range(j):
            denominator = right[r + 1] + left[j - r]
            temp = values[r] / denominator if denominator != 0 else 0.0
            values[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        values[j] = saved
    return range(span - degree, span + 1), values


def _bspline_basis(t: float, knots: Sequence[float], degree: int) -> list[float]:
    """Evaluate all degree-``degree`` B-spline basis functions at ``t``."""
    n = len(knots) - degree - 1
    basis = [0.0] * n
    if n <= 0:
        raise ValueError("无效的 B 样条节点向量")
    start, end = knots[degree], knots[n]
    if t <= start:
        basis[0] = 1.0
        return basis
    if t >= end:
        basis[-1] = 1.0
        return basis
    indices, values = _bspline_nonzero_basis(t, knots, degree)
    for index, value in zip(indices, values):
        basis[index] = value
    return basis


def _solve_least_squares(rows: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve an overdetermined system with Householder QR (no normal equations)."""
    m = len(rows)
    n = len(rows[0]) if rows else 0
    if m < n or n == 0:
        raise ValueError("最小二乘方程组的行数不足")
    r = [list(map(float, row)) for row in rows]
    b = list(map(float, rhs))
    for k in range(n):
        norm = math.sqrt(sum(r[i][k] * r[i][k] for i in range(k, m)))
        if norm <= 1e-15:
            raise ValueError("拟合矩阵秩亏，请检查前缘采样或改用强制通过点")
        alpha = -norm if r[k][k] >= 0 else norm
        vk = r[k][k] - alpha
        if abs(vk) <= 1e-30:
            continue
        # Keep v separate while transforming column k: r[i][k] still holds
        # the original matrix entries needed by that transform.
        v = [0.0] * m
        v[k] = 1.0
        for i in range(k + 1, m):
            v[i] = r[i][k] / vk
        beta = 2.0 / (1.0 + sum(v[i] * v[i] for i in range(k + 1, m)))
        for j in range(k, n):
            dot = sum(v[i] * r[i][j] for i in range(k, m))
            scale = beta * dot
            for i in range(k + 1, m):
                r[i][j] -= v[i] * scale
            r[k][j] -= scale
        dot_b = sum(v[i] * b[i] for i in range(k, m))
        scale = beta * dot_b
        for i in range(k + 1, m):
            b[i] -= v[i] * scale
        b[k] -= scale
        r[k][k] = alpha
        for i in range(k + 1, m):
            r[i][k] = 0.0
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(r[i][i]) <= 1e-18:
            raise ValueError("拟合矩阵为奇异矩阵")
        x[i] = (b[i] - sum(r[i][j] * x[j] for j in range(i + 1, n))) / r[i][i]
    return x


def _greville_abscissae(knots: Sequence[float], degree: int) -> list[float]:
    return [sum(knots[i + 1:i + degree + 1]) / degree
            for i in range(len(knots) - degree - 1)]


def _collocation_coefficients(knots: Sequence[float], degree: int,
                              values: Sequence[float]) -> list[float]:
    """Interpolate exact spline samples at Greville abscissae (banded solve).

    For the clamped low-degree splines used here the B-spline collocation
    matrix at the Greville abscissae is nonsingular and banded.  Solving it
    gives the exact control-point coefficients for a known spline function
    such as x(t) = C t^2, without a dense O(n^3) inversion for very dense point
    clouds.
    """
    greville = _greville_abscissae(knots, degree)
    n = len(greville)
    rows: list[dict[int, float]] = []
    b = list(values)
    for g in greville:
        basis = _bspline_basis(g, knots, degree)
        rows.append({j: v for j, v in enumerate(basis) if abs(v) > 1e-18})
    for k in range(n):
        pivot = None
        best = 0.0
        # The lower bandwidth is at most degree+1; use a slightly larger
        # window, falling back to a full search when pivot selection needs it.
        window = min(n, k + degree + 3)
        for i in range(k, window):
            value = abs(rows[i].get(k, 0.0))
            if value > best:
                best, pivot = value, i
        if pivot is None or best <= 1e-14:
            for i in range(k + 1, n):
                value = abs(rows[i].get(k, 0.0))
                if value > best:
                    best, pivot = value, i
        if pivot is None or best <= 1e-14:
            raise ValueError("样条插值矩阵奇异")
        if pivot != k:
            rows[k], rows[pivot] = rows[pivot], rows[k]
            b[k], b[pivot] = b[pivot], b[k]
        diag = rows[k][k]
        for i in range(k + 1, min(n, k + degree + 3)):
            aik = rows[i].get(k, 0.0)
            if aik == 0.0:
                continue
            factor = aik / diag
            for j, value in rows[k].items():
                if j > k:
                    rows[i][j] = rows[i].get(j, 0.0) - factor * value
            b[i] -= factor * b[k]
            rows[i].pop(k, None)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        diag = rows[i].get(i, 0.0)
        if abs(diag) <= 1e-14:
            raise ValueError("样条插值矩阵奇异")
        x[i] = (b[i] - sum(value * x[j] for j, value in rows[i].items() if j > i)) / diag
    return x


def _natural_spline(times: Sequence[float], values: Sequence[float]) -> tuple[list[float], list[float]]:
    """Return the second derivatives and interval widths of a natural cubic spline."""
    n = len(times)
    if n < 2:
        raise ValueError("样条至少需要两个采样点")
    h = [times[i + 1] - times[i] for i in range(n - 1)]
    if any(step <= 0 for step in h):
        raise ValueError("样条参数必须严格递增")
    m = [0.0] * n
    if n == 2:
        return m, h
    count = n - 2
    lower = [0.0] * count
    diag = [0.0] * count
    upper = [0.0] * count
    rhs = [0.0] * count
    for r in range(count):
        i = r + 1
        diag[r] = 2.0 * (h[i - 1] + h[i])
        if r > 0:
            lower[r] = h[i - 1]
        if r + 1 < count:
            upper[r] = h[i]
        rhs[r] = 6.0 * ((values[i + 1] - values[i]) / h[i]
                        - (values[i] - values[i - 1]) / h[i - 1])
    # Thomas algorithm for the interior second derivatives.
    for r in range(1, count):
        factor = lower[r] / diag[r - 1]
        diag[r] -= factor * upper[r - 1]
        rhs[r] -= factor * rhs[r - 1]
    solution = [0.0] * count
    solution[-1] = rhs[-1] / diag[-1]
    for r in range(count - 2, -1, -1):
        solution[r] = (rhs[r] - upper[r] * solution[r + 1]) / diag[r]
    for r, value in enumerate(solution):
        m[r + 1] = value
    return m, h


def _evaluate_natural_cubic(times: Sequence[float], values: Sequence[float],
                            seconds: Sequence[float], widths: Sequence[float], t: float) -> float:
    n = len(times)
    if t <= times[0]:
        return values[0]
    if t >= times[-1]:
        return values[-1]
    i = min(max(bisect_right(times, t) - 1, 0), n - 2)
    h = widths[i]
    a = (times[i + 1] - t) / h
    b = (t - times[i]) / h
    return (a * values[i] + b * values[i + 1]
            + ((a ** 3 - a) * seconds[i] + (b ** 3 - b) * seconds[i + 1]) * h * h / 6.0)


def _fit_bspline_controls(knots: Sequence[float], degree: int, a1: float, a2: float,
                          extras: Sequence[float], le: Point, span: float, side: int) -> SplineCurve:
    """Lift the constrained model into exact 2-D B-spline control points."""
    n = len(knots) - degree - 1
    greville = _greville_abscissae(knots, degree)
    x_coeff = _collocation_coefficients(knots, degree, [span * g * g for g in greville])
    low = [side * a1 * g + a2 * g * g for g in greville]
    y_coeff = _collocation_coefficients(knots, degree, low)
    for j, value in enumerate(extras):
        y_coeff[j + 3] += value
    if len(x_coeff) != n or len(y_coeff) != n:
        raise ValueError("样条控制点系数数量不匹配")
    controls = tuple((le[0] + x_coeff[j], le[1] + y_coeff[j]) for j in range(n))
    return SplineCurve(degree, tuple(knots), controls)


def _fit_point_cloud(segments: AirfoilSegments) -> tuple[SplineCurve, SplineCurve, float, float, dict]:
    le = segments.le
    upper, lower = segments.upper, segments.lower
    rightmost = max(max(p[0] for p in upper), max(p[0] for p in lower))
    span = rightmost - le[0]
    if span <= 0:
        raise ValueError("翼型前缘到后缘的弦向距离必须大于 0")
    tmax = math.sqrt(max(0.0, (rightmost - le[0]) / span))
    if tmax <= 0:
        raise ValueError("翼型前缘到后缘的弦向距离必须大于 0")

    def parameter(p: Point) -> float:
        return math.sqrt(max(0.0, (p[0] - le[0]) / span))

    upper_ts = [parameter(p) for p in upper]
    lower_ts = [parameter(p) for p in lower]
    # Pool both surfaces so that sparse chord stations keep enough basis
    # functions, while denser regions (especially the nose) earn more knots.
    positive = sorted(t for t in upper_ts + lower_ts if t > 1e-12)
    if len(positive) < 1:
        raise ValueError("点云采样点过少，无法进行点云拟合")
    # Sparse contours need a low-dimensional smooth fit; dense DAT files can
    # support the fullest basis (ten spans).
    initial_spans = min(_FIT_MAX_SPANS, max(2, min(len(upper), len(lower)) - 2))
    last_error: Exception | None = None
    for wanted in range(initial_spans, 1, -1):
        interior: list[float] = []
        for k in range(1, wanted):
            index = min(len(positive) - 1, int(round(k * len(positive) / wanted)))
            q = min(max(positive[index], 1e-7 * tmax), (1.0 - 1e-7) * tmax)
            if not interior or q > interior[-1] + 1e-7 * tmax:
                interior.append(q)
        knots = [0.0] * (_FIT_DEGREE + 1) + interior + [tmax] * (_FIT_DEGREE + 1)
        n = len(knots) - _FIT_DEGREE - 1
        per_side = n - 3
        param_count = 2 + 2 * per_side
        rows: list[list[float]] = []
        rhs: list[float] = []
        for side, points, ts in ((1, upper, upper_ts), (-1, lower, lower_ts)):
            for p, t in zip(points, ts):
                if t <= 1e-14:
                    continue
                basis = _bspline_basis(t, knots, _FIT_DEGREE)
                row = [0.0] * param_count
                row[0] = side * t
                row[1] = t * t
                offset = 2 + (0 if side == 1 else per_side)
                for j in range(3, n):
                    row[offset + j - 3] = basis[j]
                rows.append(row)
                rhs.append(p[1] - le[1])
        # A P-spline roughness penalty keeps the fit stable for sparse or noisy
        # clouds without weakening the leading-edge constraints.
        for side_index in range(2):
            offset = 2 + side_index * per_side
            for j in range(per_side - 2):
                row = [0.0] * param_count
                row[offset + j], row[offset + j + 1], row[offset + j + 2] = 1.0, -2.0, 1.0
                rows.append([value * math.sqrt(_FIT_PENALTY) for value in row])
                rhs.append(0.0)
        # Tiny ridge rows make the small-sample case (fewer samples than free
        # coefficients) uniquely determined and keep the QR problem full rank.
        for j in range(param_count):
            row = [0.0] * param_count
            row[j] = math.sqrt(_FIT_RIDGE)
            rows.append(row)
            rhs.append(0.0)
        try:
            theta = _solve_least_squares(rows, rhs)
        except ValueError as exc:
            last_error = exc
            continue
        a1, a2 = theta[0], theta[1]
        if not (math.isfinite(a1) and math.isfinite(a2)) or a1 <= 1e-8:
            last_error = ValueError("前缘拟合切线退化或方向错误")
            continue
        up = _fit_bspline_controls(knots, _FIT_DEGREE, a1, a2,
                                   theta[2:2 + per_side], le, span, 1)
        low = _fit_bspline_controls(knots, _FIT_DEGREE, a1, a2,
                                    theta[2 + per_side:], le, span, -1)
        details = {
            "model": "shared-leading-coefficients quintic B-spline",
            "degree": _FIT_DEGREE,
            "spans": len(interior) + 1,
            "interior_knots": interior,
            "shared_tangent_coefficient_a1": a1,
            "shared_curvature_coefficient_a2": a2,
            "penalty": _FIT_PENALTY,
            "ridge": _FIT_RIDGE,
            "constraints": "G2 exact; G3 jump identically zero by shared a1/a2 construction; vertical tangent at LE",
        }
        return up, low, upper_ts[-1], lower_ts[-1], details
    raise ValueError(f"点云拟合失败：{last_error or '无法满足前缘约束'}")


def _fit_through_points(segments: AirfoilSegments) -> tuple[SplineCurve, SplineCurve, float, float, dict]:
    le = segments.le
    rightmost = max(max(p[0] for p in segments.upper), max(p[0] for p in segments.lower))
    span = rightmost - le[0]
    if span <= 0:
        raise ValueError("翼型前缘到后缘的弦向距离必须大于 0")

    curves: list[SplineCurve] = []
    end_times: list[float] = []
    point_counts: list[int] = []
    for name, branch in (("上", segments.upper), ("下", segments.lower)):
        if len(branch) < 2:
            raise ValueError(f"{name}表面至少需要两个采样点")
        times: list[float] = []
        ys: list[float] = []
        last_point: Point | None = None
        for p in branch:
            if last_point is not None and abs(p[0] - last_point[0]) <= 1e-12:
                if abs(p[1] - last_point[1]) <= 1e-12:
                    continue
                raise ValueError("强制通过点模式要求每个表面 x 严格递增（x 相同而 y 不同的点无法由函数图样条同时通过）")
            last_point = p
            times.append(math.sqrt(max(0.0, (p[0] - le[0]) / span)))
            ys.append(p[1])
        if len(times) < 2 or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("强制通过点模式要求每个表面从共同前缘到后缘 x 严格递增")
        seconds, widths = _natural_spline(times, ys)
        # With only two samples a natural cubic is a straight line.  An extra
        # midpoint knot gives distinct Greville abscissae while preserving the
        # exact quadratic x=t^2 parameterisation.
        interior = [times[-1] * 0.5] if len(times) == 2 else list(times[1:-1])
        knots = [times[0]] * 4 + interior + [times[-1]] * 4
        greville = _greville_abscissae(knots, 3)
        y_values = [_evaluate_natural_cubic(times, ys, seconds, widths, g) for g in greville]
        x_values = [span * g * g for g in greville]
        x_coeff = _collocation_coefficients(knots, 3, x_values)
        y_coeff = _collocation_coefficients(knots, 3, y_values)
        controls = tuple((le[0] + x_coeff[j], y_coeff[j]) for j in range(len(greville)))
        curve = SplineCurve(3, tuple(knots), controls)
        # Guard against an accidental floating point reparametrisation error.
        for t, expected in zip(times, ys):
            actual = curve.evaluate(t)
            if abs(actual[1] - expected) > 1e-8:
                raise ValueError("强制通过点样条构造失败：未能通过全部采样点")
        curves.append(curve)
        end_times.append(times[-1])
        point_counts.append(len(times))
    details = {
        "model": "natural cubic interpolating spline on t=sqrt(x)",
        "degree": 3,
        "upper_interpolated_samples": point_counts[0],
        "lower_interpolated_samples": point_counts[1],
        "passes_through_all_points": True,
        "constraints": "all samples are interpolated exactly; LE tangent vertical; G2/G3 not imposed in this mode",
    }
    return curves[0], curves[1], end_times[0], end_times[1], details


# ---------------------------------------------------------------------------
# Deviation and leading-edge diagnostics


def distance_to_curve(curve: SplineCurve, point: Point, t_limit: float | None = None) -> tuple[float, float]:
    """Return the shortest Euclidean distance and its curve parameter.

    A dense uniform scan brackets the global minimum for the smooth, monotone
    graphs used here; golden-section refinement then resolves that bracket.
    All returned values are in the normalized coordinate frame.
    """
    start, end = curve.domain
    t_limit = end if t_limit is None else min(max(t_limit, start), end)
    if t_limit <= start:
        p = curve.evaluate(start)
        return math.hypot(p[0] - point[0], p[1] - point[1]), start
    sample_count = 128
    best_t = start
    best_d2 = float("inf")
    for i in range(sample_count + 1):
        t = start + (t_limit - start) * i / sample_count
        p = curve.evaluate(t)
        d2 = (p[0] - point[0]) ** 2 + (p[1] - point[1]) ** 2
        if d2 < best_d2:
            best_d2, best_t = d2, t
    step = (t_limit - start) / sample_count
    lo = max(start, best_t - step)
    hi = min(t_limit, best_t + step)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    p = curve.evaluate(c)
    fc = (p[0] - point[0]) ** 2 + (p[1] - point[1]) ** 2
    p = curve.evaluate(d)
    fd = (p[0] - point[0]) ** 2 + (p[1] - point[1]) ** 2
    for _ in range(55):
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            p = curve.evaluate(c)
            fc = (p[0] - point[0]) ** 2 + (p[1] - point[1]) ** 2
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            p = curve.evaluate(d)
            fd = (p[0] - point[0]) ** 2 + (p[1] - point[1]) ** 2
    t = (lo + hi) * 0.5
    p = curve.evaluate(t)
    return math.hypot(p[0] - point[0], p[1] - point[1]), t


def _curvature_vector(curve: SplineCurve, t: float) -> tuple[Point, float]:
    d1 = curve.derivative().evaluate(t)
    d2 = curve.derivative().derivative().evaluate(t)
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    speed2 = d1[0] * d1[0] + d1[1] * d1[1]
    if speed2 <= 1e-24:
        raise ValueError("曲线在前缘的切线退化，无法计算曲率")
    factor = cross / (speed2 * speed2)
    return (-d1[1] * factor, d1[0] * factor), math.sqrt(speed2)


def _curvature_derivative(curve: SplineCurve, start_t: float, domain_end: float) -> Point:
    """One-sided dK/ds at the left end, in normalized coordinates."""
    k0, speed0 = _curvature_vector(curve, start_t)
    next_knots = [u for u in curve.knots if u > start_t + 1e-15]
    first_span = (min(next_knots) - start_t) if next_knots else (domain_end - start_t)
    # A small one-sided step is needed because G3 is a derivative of curvature.
    # Keep both evaluations inside the first knot span of interpolating splines.
    step = min(max(domain_end - start_t, 1e-12) * 1e-5, first_span * 0.2)
    def derivative_at(h: float) -> Point:
        kh, _ = _curvature_vector(curve, start_t + h)
        # Composite Simpson arc length is comfortably accurate at these steps.
        speed_half = math.hypot(*curve.derivative().evaluate(start_t + h * 0.5))
        speed_end = math.hypot(*curve.derivative().evaluate(start_t + h))
        arc = h * (speed0 + 4.0 * speed_half + speed_end) / 6.0
        if arc <= 1e-30:
            raise ValueError("前缘弧长退化")
        return ((kh[0] - k0[0]) / arc, (kh[1] - k0[1]) / arc)

    d_full = derivative_at(step)
    d_half = derivative_at(step * 0.5)
    # Richardson extrapolation removes the leading O(h) one-sided error.
    return (2.0 * d_half[0] - d_full[0], 2.0 * d_half[1] - d_full[1])


def leading_edge_metrics(upper: SplineCurve, lower: SplineCurve,
                         chord_mm: float, upper_end_t: float,
                         lower_end_t: float) -> LeadingEdgeMetrics:
    """Measure tangents, G2 jump and G3 jump at the shared leading edge."""
    start_u, end_u = upper.domain
    start_l, end_l = lower.domain
    if abs(start_u - start_l) > 1e-12:
        raise ValueError("上下表面的样条起始参数不一致")
    start = start_u
    du = upper.derivative().evaluate(start)
    dl = lower.derivative().evaluate(start)
    angle_u = math.degrees(math.atan2(abs(du[1]), abs(du[0])))
    angle_l = math.degrees(math.atan2(abs(dl[1]), abs(dl[0])))
    ku, _ = _curvature_vector(upper, start)
    kl, _ = _curvature_vector(lower, start)
    # Both parameterisations run away from the leading edge.  Reversing the
    # upper traversal gives the contour's common TE->LE->TE orientation: K is
    # orientation independent, while dK/ds changes sign under reversal.
    dku = _curvature_derivative(upper, start, end_u)
    dkl = _curvature_derivative(lower, start, end_l)
    dku_on_contour = (-dku[0], -dku[1])
    scale = chord_mm
    speed_u = math.hypot(*du)
    if speed_u <= 1e-15:
        raise ValueError("上表面在前缘的切线退化")
    tangent_direction = (du[0] / speed_u, du[1] / speed_u)
    le_point = upper.evaluate(start)
    curvature_magnitude = math.hypot(*ku)
    if curvature_magnitude > 1e-12:
        # The curvature vector points to the centre of the osculating circle:
        # K = (centre - point) / radius**2.
        radius_normalized = 1.0 / curvature_magnitude
        center = (
            le_point[0] + ku[0] / (curvature_magnitude ** 2),
            le_point[1] + ku[1] / (curvature_magnitude ** 2),
        )
        radius_mm = radius_normalized * scale
        diameter_mm = 2.0 * radius_mm
        diameter_percent = diameter_mm / scale * 100.0
        circle_available = True
    else:
        center = None
        radius_mm = diameter_mm = diameter_percent = None
        circle_available = False
    return LeadingEdgeMetrics(
        le=le_point,
        upper_tangent_angle_deg=angle_u,
        lower_tangent_angle_deg=angle_l,
        upper_tangent_x=du[0],
        lower_tangent_x=dl[0],
        upper_tangent_direction=tangent_direction,
        upper_curvature_per_mm=math.hypot(*ku) / scale,
        lower_curvature_per_mm=math.hypot(*kl) / scale,
        g2_curvature_jump_per_mm=math.hypot(ku[0] - kl[0], ku[1] - kl[1]) / scale,
        g3_curvature_derivative_jump_per_mm2=(
            math.hypot(dku_on_contour[0] - dkl[0], dku_on_contour[1] - dkl[1])
            / (scale * scale)
        ),
        osculating_circle_available=circle_available,
        osculating_circle_center=center,
        osculating_radius_mm=radius_mm,
        osculating_diameter_mm=diameter_mm,
        osculating_diameter_percent=diameter_percent,
    )


def _maximize_smooth(function, lower: float, upper: float,
                     grid: int = 1024) -> tuple[float, float]:
    """Maximise a smooth 1-D function on [lower, upper]."""
    if upper <= lower:
        return lower, function(lower)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    xs = [lower + (upper - lower) * i / grid for i in range(grid + 1)]
    values = [function(x) for x in xs]
    best_i = max(range(grid + 1), key=lambda i: values[i])
    best_x = xs[best_i]
    best_value = values[best_i]
    if 0 < best_i < grid:
        a, b = xs[best_i - 1], xs[best_i + 1]
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc, fd = function(c), function(d)
        for _ in range(80):
            if fc >= fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = function(c)
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = function(d)
        candidate_x = (a + b) * 0.5
        candidate_value = function(candidate_x)
        if candidate_value > best_value:
            best_x, best_value = candidate_x, candidate_value
    for edge in (lower, upper):
        edge_value = function(edge)
        if edge_value > best_value:
            best_x, best_value = edge, edge_value
    return best_x, best_value


def section_metrics(le: Point, span: float, upper: SplineCurve, lower: SplineCurve,
                    upper_end_t: float, lower_end_t: float,
                    te_upper: Point, te_lower: Point,
                    chord_mm: float) -> SectionMetrics:
    """Compute maximum camber and thickness of the fitted contour.

    Upper and lower ordinates are compared at the same chordwise x station.
    Because the chord is horizontal, the vertical separation is also the
    distance normal to the chord.  Positions are measured from the common
    leading edge in millimetres and as a percentage of the input chord length.
    """
    x_left = le[0]
    x_right = min(te_upper[0], te_lower[0])
    if span <= 0 or x_right <= x_left + 1e-12:
        raise ValueError("弯度/厚度计算需要正的弦向定义域")

    def ordinates(x: float) -> tuple[float, float]:
        t = math.sqrt(max(0.0, (x - x_left) / span))
        yu = upper.evaluate(min(t, upper_end_t))[1]
        yl = lower.evaluate(min(t, lower_end_t))[1]
        return yu, yl

    def camber(x: float) -> float:
        yu, yl = ordinates(x)
        return 0.5 * (yu + yl)

    def thickness(x: float) -> float:
        yu, yl = ordinates(x)
        return yu - yl

    positive_x, positive_value = _maximize_smooth(camber, x_left, x_right)
    negative_x, negative_value = _maximize_smooth(
        lambda x: -camber(x), x_left, x_right)
    if positive_value >= negative_value:
        camber_x, signed_camber = positive_x, positive_value
    else:
        camber_x, signed_camber = negative_x, -negative_value
    max_camber = abs(signed_camber)
    if max_camber <= 1e-10:
        # A symmetric contour has zero camber at every station; report the
        # leading-edge station rather than an arbitrary flat-region sample.
        camber_x, signed_camber, max_camber = x_left, 0.0, 0.0

    thickness_x, thickness_value = _maximize_smooth(thickness, x_left, x_right)
    thickness_x = min(max(thickness_x, x_left), x_right)
    thickness_value = abs(thickness_value)
    yu_t, yl_t = ordinates(thickness_x)
    thickness_lower = (thickness_x, min(yu_t, yl_t))
    thickness_upper = (thickness_x, max(yu_t, yl_t))

    def position_mm(x: float) -> float:
        return (x - x_left) * chord_mm

    def position_percent(x: float) -> float:
        return (x - x_left) * 100.0

    return SectionMetrics(
        max_camber_mm=max_camber * chord_mm,
        max_camber_percent=max_camber * 100.0,
        max_camber_signed_mm=signed_camber * chord_mm,
        max_camber_signed_percent=signed_camber * 100.0,
        max_camber_position_mm=position_mm(camber_x),
        max_camber_position_percent=position_percent(camber_x),
        camber_at_max_xy=(camber_x, signed_camber),
        max_thickness_mm=thickness_value * chord_mm,
        max_thickness_percent=thickness_value * 100.0,
        max_thickness_position_mm=position_mm(thickness_x),
        max_thickness_position_percent=position_percent(thickness_x),
        max_thickness_xy=(thickness_lower, thickness_upper),
    )


def _maximum_cloud_deviation(segments: AirfoilSegments, upper: SplineCurve, lower: SplineCurve,
                             upper_end_t: float, lower_end_t: float, chord_mm: float) -> tuple[float, float, float]:
    upper_dev = max(distance_to_curve(upper, p, upper_end_t)[0] for p in segments.upper)
    lower_dev = max(distance_to_curve(lower, p, lower_end_t)[0] for p in segments.lower)
    # Very small round-off from exact interpolation is reported as zero.
    if upper_dev < 1e-11:
        upper_dev = 0.0
    if lower_dev < 1e-11:
        lower_dev = 0.0
    upper_mm = upper_dev * chord_mm
    lower_mm = lower_dev * chord_mm
    return max(upper_mm, lower_mm), upper_mm, lower_mm


def build_airfoil_curves(points: Sequence[Point], chord_mm: float = 100.0,
                         method: str = FIT_METHOD_POINT_CLOUD) -> FittingResult:
    """Segment an airfoil point cloud and fit/interpolate both surfaces."""
    if not math.isfinite(chord_mm) or chord_mm <= 0:
        raise ValueError("弦长必须是大于 0 的有限数字")
    method = normalize_fit_method(method)
    segments = split_airfoil_segments(points)
    rightmost = max(max(p[0] for p in segments.upper),
                    max(p[0] for p in segments.lower))
    span = rightmost - segments.le[0]
    if span <= 0:
        raise ValueError("翼型前缘到后缘的弦向距离必须大于 0")
    if method == FIT_METHOD_POINT_CLOUD:
        upper, lower, tu, tl, details = _fit_point_cloud(segments)
    else:
        upper, lower, tu, tl, details = _fit_through_points(segments)
    leading = leading_edge_metrics(upper, lower, chord_mm, tu, tl)
    if method == FIT_METHOD_POINT_CLOUD:
        # The fitted tangent must actually be vertical (round-off is allowed).
        if max(abs(leading.upper_tangent_x), abs(leading.lower_tangent_x)) > 1e-8:
            raise ValueError("点云拟合未能满足前缘切线垂直于弦线的约束")
    max_mm, upper_mm, lower_mm = _maximum_cloud_deviation(
        segments, upper, lower, tu, tl, chord_mm)
    te_upper = upper.evaluate(tu)
    te_lower = lower.evaluate(tl)
    section = section_metrics(segments.le, span, upper, lower, tu, tl,
                              te_upper, te_lower, chord_mm)
    return FittingResult(
        method=method,
        chord_mm=chord_mm,
        upper=upper,
        lower=lower,
        le=segments.le,
        span=span,
        upper_end_t=tu,
        lower_end_t=tl,
        te_upper=te_upper,
        te_lower=te_lower,
        max_abs_deviation_mm=max_mm,
        max_abs_deviation_percent=max_mm / chord_mm * 100.0,
        upper_max_abs_deviation_mm=upper_mm,
        lower_max_abs_deviation_mm=lower_mm,
        leading_edge=leading,
        section=section,
        details=details,
    )


def sample_curve(curve: SplineCurve, start: float, end: float, count: int = 241) -> list[Point]:
    """Sample a spline (normalized coordinates) for preview drawing."""
    count = max(2, count)
    return [curve.evaluate(start + (end - start) * i / (count - 1)) for i in range(count)]


def sample_camber_line(result: FittingResult, count: int = 201) -> list[Point]:
    """Sample the mean camber line of the generated contour (normalized coords)."""
    count = max(2, count)
    x_left = result.le[0]
    x_right = min(result.te_upper[0], result.te_lower[0])
    if result.span <= 0 or x_right <= x_left:
        raise ValueError("无法采样中弧线：弦向定义域无效")
    points: list[Point] = []
    for i in range(count):
        x = x_left + (x_right - x_left) * i / (count - 1)
        t = math.sqrt(max(0.0, (x - x_left) / result.span))
        yu = result.upper.evaluate(min(t, result.upper_end_t))[1]
        yl = result.lower.evaluate(min(t, result.lower_end_t))[1]
        points.append((x, 0.5 * (yu + yl)))
    return points
