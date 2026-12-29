"""Spatial registration error estimator for cadastral-imagery alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from src.geometry import euclidean_dist, polygon_centroid
from src.synthetic_cadastre import ParcelRecord


@dataclass(frozen=True)
class RegistrationEstimate:
    dx_m: float
    dy_m: float
    shift_magnitude_m: float
    residual_rmse_m: float
    matched_pairs: int
    exceeds_korean_tolerance: bool


def estimate_cadastral_shift(
    parcels: Sequence[ParcelRecord],
    max_match_dist_m: float = 5.0,
    korean_tolerance_m: float = 0.60,
) -> RegistrationEstimate:
    dxs: List[float] = []
    dys: List[float] = []

    for rec in parcels:
        if not rec.registered_buildings or not rec.detected_buildings:
            continue
        for reg_b in rec.registered_buildings:
            c_reg = polygon_centroid(reg_b)
            best_det = None
            best_dist = max_match_dist_m
            for det_b in rec.detected_buildings:
                c_det = polygon_centroid(det_b)
                d = euclidean_dist(c_reg, c_det)
                if d < best_dist:
                    best_dist = d
                    best_det = det_b
            if best_det is not None:
                c_det = polygon_centroid(best_det)
                dxs.append(c_det[0] - c_reg[0])
                dys.append(c_det[1] - c_reg[1])

    if not dxs:
        return RegistrationEstimate(0.0, 0.0, 0.0, 0.0, 0, False)

    arr_dx = np.asarray(dxs, dtype=np.float64)
    arr_dy = np.asarray(dys, dtype=np.float64)
    med_dx = float(np.median(arr_dx))
    med_dy = float(np.median(arr_dy))

    res_dist = np.hypot(arr_dx - med_dx, arr_dy - med_dy)
    inliers = res_dist <= 1.5
    rmse = float(np.sqrt(np.mean(res_dist[inliers] ** 2))) if np.any(inliers) else float(np.sqrt(np.mean(res_dist ** 2)))
    mag = float(np.hypot(med_dx, med_dy))

    return RegistrationEstimate(
        dx_m=round(med_dx, 4),
        dy_m=round(med_dy, 4),
        shift_magnitude_m=round(mag, 4),
        residual_rmse_m=round(rmse, 4),
        matched_pairs=len(dxs),
        exceeds_korean_tolerance=mag > korean_tolerance_m,
    )
