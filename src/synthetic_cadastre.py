"""Synthetic Cheongju-inspired 6-layer cadastral benchmark generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from src.geometry import Polygon, polygon_area, rect_polygon, translate_polygon


LAND_CATEGORIES = {
    "대": "residential_site",
    "전": "dry_field",
    "답": "paddy_field",
    "임": "forest",
    "잡": "miscellaneous",
}

ZONING_MAP = {
    "대": "제2종일반주거지역",
    "전": "농림지역",
    "답": "농림지역",
    "임": "보전녹지지역",
    "잡": "계획관리지역",
}


@dataclass
class ParcelRecord:
    pnu: str
    parcel_id: str
    jimok: str
    zoning: str
    parcel_poly: Polygon
    area_sqm: float
    registered_buildings: List[Polygon] = field(default_factory=list)
    detected_buildings: List[Polygon] = field(default_factory=list)
    ndvi_t1: float = 0.0
    ndvi_t2: float = 0.0
    ndbi_t1: float = 0.0
    ndbi_t2: float = 0.0
    impervious_t1: float = 0.0
    impervious_t2: float = 0.0
    ndsm_max_m: float = 0.0
    gt_land_use_mismatch: bool = False
    gt_boundary_encroachment: bool = False
    gt_unregistered_building: bool = False
    gt_farmland_conversion: bool = False


@dataclass
class CadastralBenchmarkDataset:
    parcels: List[ParcelRecord]
    true_shift_dx_m: float
    true_shift_dy_m: float
    noise_sigma_m: float


def generate_benchmark_dataset(
    seed: int = 42,
    true_shift_dx_m: float = 1.45,
    true_shift_dy_m: float = -0.95,
    noise_sigma_m: float = 0.18,
) -> CadastralBenchmarkDataset:
    rng = np.random.default_rng(seed)
    parcels: List[ParcelRecord] = []

    rows, cols = 6, 10
    w, h = 30.0, 25.0

    historical_mismatch_ids = {22, 31, 44, 57}
    farmland_conv_ids = {4, 13, 18, 28, 39, 52}
    encroach_ids = {2, 11, 20, 25, 36, 48}
    unreg_ids = {7, 15, 24, 33, 41, 49, 55}

    idx = 0
    for r in range(rows):
        for c in range(cols):
            x0 = c * w
            y0 = r * h
            x1 = x0 + w
            y1 = y0 + h
            poly = rect_polygon(x0, y0, x1, y1)

            if r < 2:
                jimok = "대" if c % 3 != 2 else "잡"
            elif r < 4:
                jimok = "전" if c % 2 == 0 else "답"
            else:
                jimok = "답" if c % 3 == 0 else ("임" if c % 3 == 1 else "대")

            if idx in encroach_ids:
                jimok = "대"
            if idx in farmland_conv_ids:
                jimok = "전" if idx % 2 == 0 else "답"
            if idx in historical_mismatch_ids and jimok in ("대", "잡"):
                jimok = "전"

            pnu = f"43114101001{idx + 1001:04d}0000"
            rec = ParcelRecord(
                pnu=pnu,
                parcel_id=f"P{idx:02d}",
                jimok=jimok,
                zoning=ZONING_MAP[jimok],
                parcel_poly=poly,
                area_sqm=polygon_area(poly),
            )

            if jimok == "대":
                rec.ndvi_t1 = float(rng.normal(0.14, 0.04))
                rec.ndvi_t2 = rec.ndvi_t1 + float(rng.normal(0.0, 0.02))
                rec.ndbi_t1 = float(rng.normal(0.24, 0.04))
                rec.ndbi_t2 = rec.ndbi_t1 + float(rng.normal(0.0, 0.02))
                rec.impervious_t1 = float(np.clip(rng.normal(0.74, 0.06), 0.45, 0.95))
                rec.impervious_t2 = float(np.clip(rec.impervious_t1 + rng.normal(0.0, 0.02), 0.45, 0.95))
                rec.ndsm_max_m = float(rng.normal(8.5, 1.5))

                margin_e = 1.1 if c % 2 == 0 else 3.0
                b_reg = rect_polygon(x0 + 4.0, y0 + 4.0, x1 - margin_e, y1 - 4.0)
                rec.registered_buildings.append(b_reg)

                jx = float(rng.normal(0.0, noise_sigma_m))
                jy = float(rng.normal(0.0, noise_sigma_m))
                if idx in encroach_ids:
                    b_true = rect_polygon(x0 + 4.0, y0 + 4.0, x1 + 3.2, y1 - 3.5)
                    rec.gt_boundary_encroachment = True
                else:
                    b_true = b_reg
                rec.detected_buildings.append(
                    translate_polygon(b_true, true_shift_dx_m + jx, true_shift_dy_m + jy)
                )

            elif jimok in ("전", "답"):
                rec.ndvi_t1 = float(rng.normal(0.58, 0.06))
                rec.ndvi_t2 = rec.ndvi_t1 + float(rng.normal(0.0, 0.03))
                rec.ndbi_t1 = float(rng.normal(-0.18, 0.05))
                rec.ndbi_t2 = rec.ndbi_t1 + float(rng.normal(0.0, 0.02))
                rec.impervious_t1 = float(np.clip(rng.normal(0.07, 0.03), 0.01, 0.18))
                rec.impervious_t2 = float(np.clip(rec.impervious_t1 + rng.normal(0.0, 0.02), 0.01, 0.20))
                rec.ndsm_max_m = float(rng.normal(0.6, 0.25))

            elif jimok == "임":
                rec.ndvi_t1 = float(rng.normal(0.72, 0.05))
                rec.ndvi_t2 = rec.ndvi_t1 + float(rng.normal(0.0, 0.02))
                rec.ndbi_t1 = float(rng.normal(-0.26, 0.04))
                rec.ndbi_t2 = rec.ndbi_t1 + float(rng.normal(0.0, 0.02))
                rec.impervious_t1 = float(np.clip(rng.normal(0.03, 0.02), 0.0, 0.10))
                rec.impervious_t2 = float(np.clip(rec.impervious_t1 + rng.normal(0.0, 0.01), 0.0, 0.12))
                rec.ndsm_max_m = float(rng.normal(11.0, 2.5))

            else:
                rec.ndvi_t1 = float(rng.normal(0.24, 0.05))
                rec.ndvi_t2 = rec.ndvi_t1 + float(rng.normal(0.0, 0.02))
                rec.ndbi_t1 = float(rng.normal(0.10, 0.05))
                rec.ndbi_t2 = rec.ndbi_t1 + float(rng.normal(0.0, 0.02))
                rec.impervious_t1 = float(np.clip(rng.normal(0.45, 0.08), 0.25, 0.65))
                rec.impervious_t2 = float(np.clip(rec.impervious_t1 + rng.normal(0.0, 0.02), 0.25, 0.68))
                rec.ndsm_max_m = float(rng.normal(1.2, 0.4))

            if idx in historical_mismatch_ids:
                rec.gt_land_use_mismatch = True
                rec.ndvi_t1 = float(rng.normal(0.13, 0.03))
                rec.ndvi_t2 = float(rng.normal(0.12, 0.03))
                rec.ndbi_t1 = float(rng.normal(0.25, 0.04))
                rec.ndbi_t2 = float(rng.normal(0.26, 0.04))
                rec.impervious_t1 = float(np.clip(rng.normal(0.74, 0.05), 0.60, 0.90))
                rec.impervious_t2 = float(np.clip(rng.normal(0.76, 0.05), 0.62, 0.92))

            if idx in farmland_conv_ids:
                rec.gt_farmland_conversion = True
                rec.gt_land_use_mismatch = True
                rec.ndvi_t2 = float(rng.normal(0.14, 0.03))
                rec.ndbi_t2 = float(rng.normal(0.23, 0.04))
                rec.impervious_t2 = float(np.clip(rng.normal(0.68, 0.06), 0.54, 0.88))

            if idx in unreg_ids:
                rec.gt_unregistered_building = True
                jx = float(rng.normal(0.0, noise_sigma_m))
                jy = float(rng.normal(0.0, noise_sigma_m))
                unreg_poly = rect_polygon(x0 + 6.0, y0 + 6.0, x0 + 16.0, y0 + 14.0)
                rec.detected_buildings.append(
                    translate_polygon(unreg_poly, true_shift_dx_m + jx, true_shift_dy_m + jy)
                )
                rec.ndsm_max_m = max(rec.ndsm_max_m, float(rng.normal(4.8, 0.7)))

            parcels.append(rec)
            idx += 1

    return CadastralBenchmarkDataset(
        parcels=parcels,
        true_shift_dx_m=true_shift_dx_m,
        true_shift_dy_m=true_shift_dy_m,
        noise_sigma_m=noise_sigma_m,
    )
