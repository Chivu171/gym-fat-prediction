"""Kiểm thử mục 2: khoảng dự đoán 90 % cho % mỡ (split conformal và CQR)."""

import json

import numpy as np
import pytest

from src.intervals import conformal_quantile, wilson_ci
from src.predictor import MemberPredictor


def test_conformal_quantile():
    # n = 9, α = 0,1 -> hạng ⌈10 × 0,9⌉ = 9 -> giá trị lớn nhất
    assert conformal_quantile(np.arange(1, 10), 0.1) == 9
    # n = 19 -> hạng ⌈20 × 0,9⌉ = 18
    assert conformal_quantile(np.arange(1, 20)[::-1], 0.1) == 18
    # quá ít điểm calibration -> khoảng vô hạn
    assert conformal_quantile([1, 2, 3], 0.1) == np.inf


def test_wilson_ci():
    lo, hi = wilson_ci(90, 100)
    assert lo < 0.9 < hi
    assert 0.8 < lo and hi < 0.96


def test_interval_outputs(extended_dir):
    out, summary = extended_dir
    res = json.loads((out / "results" / "fat_intervals.json").read_text(encoding="utf-8"))
    assert res["app_method"] in {"split", "cqr"}
    for key in ("split_raw", "split_app", "cqr_raw", "cqr_app"):
        assert res["test"][key]["coverage"] >= 0.80
        lo, hi = res["test"][key]["coverage_ci95"]
        assert lo <= res["test"][key]["coverage"] <= hi
    assert (out / "results" / "fat_intervals_by_group.csv").exists()
    for name in ("fat_intervals_coverage", "fat_intervals_examples"):
        assert (out / "figures" / f"{name}.png").exists()
    assert summary["steps"]["intervals"]["app_method"] == res["app_method"]


def test_predictor_interval(extended_dir, member):
    out, _ = extended_dir
    predictor = MemberPredictor(out / "models")
    assert predictor.interval_method in {"split", "cqr"}
    pred = predictor.predict(member)
    assert pred.fat_lo <= pred.fat_percentage <= pred.fat_hi
    assert 1 < pred.fat_hi - pred.fat_lo < 25


def test_predictor_without_interval(trained_dir, member, tmp_path):
    """Thiếu fat_interval.joblib thì vẫn dự đoán bình thường, chỉ không có khoảng."""
    import shutil
    out, _ = trained_dir
    for name in ("fat_best.joblib", "exp_best.joblib"):
        shutil.copy(out / "models" / name, tmp_path / name)
    pred = MemberPredictor(tmp_path).predict(member)
    assert pred.fat_lo is None and pred.fat_hi is None
    assert pred.fat_percentage == pytest.approx(MemberPredictor(out / "models").predict(member).fat_percentage)
