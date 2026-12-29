"""End-to-end reproducible evaluation pipeline and QGIS GeoJSON exporter."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Sequence

from src.detectors import ParcelAuditResult, audit_parcels
from src.registration import estimate_cadastral_shift
from src.synthetic_cadastre import ParcelRecord, generate_benchmark_dataset

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def binary_metrics(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def export_geojson(
    parcels: Sequence[ParcelRecord],
    audits: Sequence[ParcelAuditResult],
    out_path: Path,
) -> None:
    features = []
    origin_x, origin_y = 244_000.0, 449_000.0
    for rec, aud in zip(parcels, audits):
        ring = [[round(origin_x + x, 3), round(origin_y + y, 3)] for x, y in rec.parcel_poly]
        ring.append(ring[0])
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "parcel_id": aud.parcel_id,
                    "pnu": aud.pnu,
                    "jimok": aud.jimok,
                    "zoning": aud.zoning,
                    "triage_tier": aud.triage_tier,
                    "priority_score": aud.priority_score,
                    "land_use_mismatch": aud.pred_land_use_mismatch,
                    "encroachment_reg_aware": aud.pred_encroachment_reg_aware,
                    "encroachment_area_sqm": aud.encroachment_area_reg_aware_sqm,
                    "unregistered_building": aud.pred_unregistered_building,
                    "unregistered_area_sqm": aud.unregistered_area_sqm,
                    "farmland_conversion": aud.pred_farmland_conversion,
                    "ndvi_drop": aud.ndvi_drop,
                },
            }
        )
    fc = {
        "type": "FeatureCollection",
        "name": "cadastral_intelligence_survey_candidates",
        "features": features,
    }
    out_path.write_text(json.dumps(fc, indent=2, ensure_ascii=False), encoding="utf-8")


def run_evaluation(seed: int = 42) -> Dict[str, object]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = generate_benchmark_dataset(seed=seed)
    reg = estimate_cadastral_shift(ds.parcels)
    audits = audit_parcels(ds.parcels, reg)

    metrics = {
        "land_use_mismatch": binary_metrics(
            [p.gt_land_use_mismatch for p in ds.parcels],
            [a.pred_land_use_mismatch for a in audits],
        ),
        "boundary_encroachment_naive": binary_metrics(
            [p.gt_boundary_encroachment for p in ds.parcels],
            [a.pred_encroachment_naive for a in audits],
        ),
        "boundary_encroachment_reg_aware": binary_metrics(
            [p.gt_boundary_encroachment for p in ds.parcels],
            [a.pred_encroachment_reg_aware for a in audits],
        ),
        "unregistered_building": binary_metrics(
            [p.gt_unregistered_building for p in ds.parcels],
            [a.pred_unregistered_building for a in audits],
        ),
        "farmland_conversion": binary_metrics(
            [p.gt_farmland_conversion for p in ds.parcels],
            [a.pred_farmland_conversion for a in audits],
        ),
    }

    tier_counts: Dict[str, int] = {}
    for a in audits:
        tier_counts[a.triage_tier] = tier_counts.get(a.triage_tier, 0) + 1

    summary = {
        "dataset": {
            "num_parcels": len(ds.parcels),
            "true_shift_dx_m": ds.true_shift_dx_m,
            "true_shift_dy_m": ds.true_shift_dy_m,
            "noise_sigma_m": ds.noise_sigma_m,
        },
        "registration_estimate": {
            **asdict(reg),
            "abs_error_dx_m": round(abs(reg.dx_m - ds.true_shift_dx_m), 4),
            "abs_error_dy_m": round(abs(reg.dy_m - ds.true_shift_dy_m), 4),
        },
        "detector_metrics": metrics,
        "triage_distribution": tier_counts,
    }

    (RESULTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (RESULTS_DIR / "parcel_audit_report.csv").open("w", newline="", encoding="utf-8") as f:
        rows = [asdict(a) for a in audits]
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    export_geojson(ds.parcels, audits, RESULTS_DIR / "survey_candidates.geojson")
    return summary


if __name__ == "__main__":
    s = run_evaluation()
    print("=== Cadastral Intelligence Evaluation Summary ===")
    print("Registration Estimate:", s["registration_estimate"])
    for k, v in s["detector_metrics"].items():
        print(f"  {k:34s}: P={v['precision']:.3f}, R={v['recall']:.3f}, F1={v['f1']:.3f}")
