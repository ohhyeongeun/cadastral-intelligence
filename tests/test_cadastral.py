"""Pytest verification suite for Cadastral Intelligence."""

from __future__ import annotations

from src.evaluate import run_evaluation
from src.geometry import intersection_area, outside_area, polygon_area, rect_polygon, translate_polygon
from src.registration import estimate_cadastral_shift
from src.synthetic_cadastre import generate_benchmark_dataset


def test_geometry_primitives() -> None:
    parcel = rect_polygon(0.0, 0.0, 30.0, 25.0)
    b_in = rect_polygon(5.0, 5.0, 15.0, 15.0)
    b_out = rect_polygon(25.0, 5.0, 35.0, 15.0)
    assert abs(polygon_area(parcel) - 750.0) < 1e-9
    assert abs(intersection_area(b_in, parcel) - 100.0) < 1e-9
    assert abs(outside_area(b_in, parcel)) < 1e-9
    assert abs(outside_area(b_out, parcel) - 50.0) < 1e-9
    shifted = translate_polygon(b_in, 1.5, -0.8)
    restored = translate_polygon(shifted, -1.5, 0.8)
    assert abs(outside_area(restored, parcel)) < 1e-9


def test_registration_recovers_true_shift() -> None:
    ds = generate_benchmark_dataset(seed=42, true_shift_dx_m=1.45, true_shift_dy_m=-0.95)
    reg = estimate_cadastral_shift(ds.parcels)
    assert abs(reg.dx_m - 1.45) < 0.25
    assert abs(reg.dy_m - (-0.95)) < 0.25
    assert reg.exceeds_korean_tolerance is True


def test_registration_aware_eliminates_false_positives() -> None:
    summary = run_evaluation(seed=42)
    m = summary["detector_metrics"]
    naive_fp = m["boundary_encroachment_naive"]["fp"]
    aware_fp = m["boundary_encroachment_reg_aware"]["fp"]
    assert naive_fp > aware_fp
    assert m["boundary_encroachment_reg_aware"]["f1"] > m["boundary_encroachment_naive"]["f1"]
    assert m["land_use_mismatch"]["f1"] >= 0.90
    assert m["unregistered_building"]["f1"] >= 0.90
    assert m["farmland_conversion"]["f1"] >= 0.90
