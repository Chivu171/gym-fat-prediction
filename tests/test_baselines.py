"""Kiểm thử các mốc so sánh đơn giản: bảng tra 4 nhóm cho % mỡ và luật if-else cho mức kinh nghiệm."""

import json

import pytest

from src.baselines import GroupMeanRegressor, LevelRuleClassifier, fat_bands
from src.data_loader import DataLoader
from src.preprocessor import Preprocessor


def test_group_mean_is_a_four_row_table(df):
    X, y = Preprocessor().get_xy(df, "fat")
    model = GroupMeanRegressor().fit(X, y)
    assert set(model.table_.index) == {"Male|long", "Male|short", "Female|long", "Female|short"}
    men_long = (X["gender"] == "Male") & (X["session_duration_h"] > 1.5)
    assert model.predict(X[men_long].head(1))[0] == pytest.approx(y[men_long].mean())


def test_level_rule_is_exact_outside_overlap(df):
    """Luật chỉ có thể sai ở vùng chồng lấn: 3 buổi/tuần và buổi tập 1,0–1,5 giờ."""
    X, y = Preprocessor().get_xy(df, "exp")
    overlap = (X["workout_frequency"] == 3) & X["session_duration_h"].between(1.0, 1.5)
    pred = LevelRuleClassifier().fit(X, y).predict(X)
    assert (pred[~overlap] == y[~overlap]).all()
    assert set(y[overlap]) == {1, 2} and set(pred[overlap]) == {2}


def test_fat_bands(df):
    bands = fat_bands(*DataLoader.split(df))
    assert bands["bands"]["Male|long"]["max"] <= 15 and bands["bands"]["Female|short"]["min"] >= 25
    assert 2 < bands["best_possible_mae"] < 2.5 and 0.8 < bands["best_possible_r2"] < 0.85


def test_baseline_outputs(extended_dir):
    out, summary = extended_dir
    assert "baselines" in summary["steps"]
    res = json.loads((out / "results" / "baselines.json").read_text(encoding="utf-8"))
    fat, exp = res["rules"]["fat"], res["rules"]["exp"]
    assert fat["group_mean"]["test_r2"] > 0.75 > 0.05 > abs(fat["constant"]["cv_r2_mean"])
    assert exp["level_rule"]["test_accuracy"] > 0.85 > exp["constant"]["test_accuracy"]
    assert res["diagnostics"]["vif"]["weight_kg"] > 10
