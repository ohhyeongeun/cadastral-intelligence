"""Five-module Cadastral Intelligence discrepancy detector and field-survey triage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from src.geometry import outside_area, polygon_area, polygon_iou, translate_polygon
from src.registration import RegistrationEstimate
from src.synthetic_cadastre import ParcelRecord


@dataclass
class ParcelAuditResult:
    parcel_id: str
    pnu: str
    jimok: str
    zoning: str
    pred_land_use_mismatch: bool
    pred_encroachment_naive: bool
    pred_encroachment_reg_aware: bool
    encroachment_area_naive_sqm: float
    encroachment_area_reg_aware_sqm: float
    pred_unregistered_building: bool
    unregistered_area_sqm: float
    pred_farmland_conversion: bool
    ndvi_drop: float
    impervious_gain: float
    priority_score: float
    triage_tier: str


def audit_parcels(
    parcels: Sequence[ParcelRecord],
    reg: RegistrationEstimate,
    encroachment_area_threshold_sqm: float = 8.0,
    unregistered_iou_threshold: float = 0.25,
    unregistered_min_ndsm_m: float = 3.0,
) -> List[ParcelAuditResult]:
    results: List[ParcelAuditResult] = []

    for rec in parcels:
        pred_mismatch = (
            rec.jimok in ("전", "답", "임")
            and rec.impervious_t2 >= 0.45
            and rec.ndvi_t2 <= 0.25
        )

        naive_out_sqm = 0.0
        aware_out_sqm = 0.0
        for det_b in rec.detected_buildings:
            naive_out_sqm += outside_area(det_b, rec.parcel_poly)
            aligned_b = translate_polygon(det_b, -reg.dx_m, -reg.dy_m)
            aware_out_sqm += outside_area(aligned_b, rec.parcel_poly)

        pred_enc_naive = naive_out_sqm >= encroachment_area_threshold_sqm
        pred_enc_aware = aware_out_sqm >= encroachment_area_threshold_sqm

        unreg_area = 0.0
        for det_b in rec.detected_buildings:
            aligned_b = translate_polygon(det_b, -reg.dx_m, -reg.dy_m)
            max_iou = max(
                (polygon_iou(aligned_b, reg_b) for reg_b in rec.registered_buildings),
                default=0.0,
            )
            if max_iou < unregistered_iou_threshold and rec.ndsm_max_m >= unregistered_min_ndsm_m:
                unreg_area += polygon_area(aligned_b)
        pred_unreg = unreg_area >= 15.0

        ndvi_drop = rec.ndvi_t1 - rec.ndvi_t2
        imp_gain = rec.impervious_t2 - rec.impervious_t1
        pred_farm_conv = (
            rec.jimok in ("전", "답")
            and ndvi_drop >= 0.25
            and imp_gain >= 0.30
        )

        score = 0.0
        if pred_enc_aware:
            score += 35.0 + min(15.0, aware_out_sqm * 0.3)
        if pred_unreg:
            score += 30.0 + min(10.0, unreg_area * 0.1)
        if pred_farm_conv:
            score += 25.0 + min(10.0, ndvi_drop * 20.0)
        if pred_mismatch:
            score += 20.0 + min(10.0, rec.impervious_t2 * 10.0)

        uncertainty_factor = max(0.75, 1.0 - 0.15 * reg.residual_rmse_m)
        priority_score = round(min(100.0, score * uncertainty_factor), 2)

        if priority_score >= 55.0:
            tier = "CRITICAL_FIELD_SURVEY"
        elif priority_score >= 25.0:
            tier = "VERIFY_FIELD_SURVEY"
        elif priority_score > 0.0:
            tier = "MONITOR"
        else:
            tier = "COMPLIANT"

        results.append(
            ParcelAuditResult(
                parcel_id=rec.parcel_id,
                pnu=rec.pnu,
                jimok=rec.jimok,
                zoning=rec.zoning,
                pred_land_use_mismatch=pred_mismatch,
                pred_encroachment_naive=pred_enc_naive,
                pred_encroachment_reg_aware=pred_enc_aware,
                encroachment_area_naive_sqm=round(naive_out_sqm, 2),
                encroachment_area_reg_aware_sqm=round(aware_out_sqm, 2),
                pred_unregistered_building=pred_unreg,
                unregistered_area_sqm=round(unreg_area, 2),
                pred_farmland_conversion=pred_farm_conv,
                ndvi_drop=round(ndvi_drop, 4),
                impervious_gain=round(imp_gain, 4),
                priority_score=priority_score,
                triage_tier=tier,
            )
        )

    return results
