"""Exact 2D computational geometry primitives for parcel-building spatial analysis."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]
Polygon = List[Point]


def rect_polygon(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def translate_polygon(poly: Sequence[Point], dx: float, dy: float) -> Polygon:
    return [(x + dx, y + dy) for x, y in poly]


def polygon_area(poly: Sequence[Point]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def polygon_centroid(poly: Sequence[Point]) -> Point:
    n = len(poly)
    if n == 0:
        return (0.0, 0.0)
    signed_area = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        signed_area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    signed_area *= 0.5
    if abs(signed_area) < 1e-12:
        return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
    return (cx / (6.0 * signed_area), cy / (6.0 * signed_area))


def _is_inside(p: Point, a: Point, b: Point) -> bool:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12


def _line_intersection(p1: Point, p2: Point, a: Point, b: Point) -> Point:
    dc = (a[0] - b[0], a[1] - b[1])
    dp = (p1[0] - p2[0], p1[1] - p2[1])
    n1 = a[0] * b[1] - a[1] * b[0]
    n2 = p1[0] * p2[1] - p1[1] * p2[0]
    denom = dc[0] * dp[1] - dc[1] * dp[0]
    if abs(denom) < 1e-12:
        return p2
    return ((n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom)


def convex_polygon_intersection(subject: Sequence[Point], clip: Sequence[Point]) -> Polygon:
    output: List[Point] = list(subject)
    if not output or len(clip) < 3:
        return []
    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if _is_inside(e, a, b):
                if not _is_inside(s, a, b):
                    output.append(_line_intersection(s, e, a, b))
                output.append(e)
            elif _is_inside(s, a, b):
                output.append(_line_intersection(s, e, a, b))
            s = e
    return output


def intersection_area(poly_a: Sequence[Point], poly_b: Sequence[Point]) -> float:
    inter = convex_polygon_intersection(poly_a, poly_b)
    return polygon_area(inter)


def polygon_iou(poly_a: Sequence[Point], poly_b: Sequence[Point]) -> float:
    inter = intersection_area(poly_a, poly_b)
    if inter <= 0.0:
        return 0.0
    union = polygon_area(poly_a) + polygon_area(poly_b) - inter
    return inter / union if union > 0.0 else 0.0


def outside_area(building: Sequence[Point], parcel: Sequence[Point]) -> float:
    b_area = polygon_area(building)
    inside = intersection_area(building, parcel)
    return max(0.0, b_area - inside)


def euclidean_dist(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
