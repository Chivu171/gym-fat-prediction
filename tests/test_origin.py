"""Kiểm thử OriginChecker: phân biệt được dòng sinh mới với bản sao có nhiễu của dòng gốc."""

import json

import numpy as np
import pandas as pd

from src import config
from src.baselines import GroupMeanRegressor
from src.origin import OriginChecker


def test_generated_rows_are_not_copies(df):
    checker = OriginChecker(df)
    ranges = checker.value_ranges()
    assert ranges["n_generated_equal_to_original"] == 0
    assert ranges["same_min_max_by_gender_and_level"]
    assert ranges["n_avg_bpm_above_max_bpm"] == {"original": 23, "generated": 0}
    assert abs(checker.residual_corr()) < 0.05


def test_detects_noisy_copies(df):
    """Thay phần sinh thêm bằng bản sao có nhiễu 0,1σ của dòng gốc: phải bị phát hiện."""
    original = df.iloc[:config.N_ORIGINAL]
    copies = pd.concat([original] * 4, ignore_index=True)
    cols = [c for c in config.NUMERIC_FEATURES if c != "bmi"]
    noise = np.random.default_rng(0).normal(0, 0.1, (len(copies), len(cols)))
    copies[cols] = copies[cols] + noise * original[cols].std().to_numpy()
    res = OriginChecker(pd.concat([original, copies], ignore_index=True)).run(GroupMeanRegressor())
    assert res["conclusion"].startswith("dòng sinh thêm là bản sao")
    assert res["residual_corr_with_nearest_original"] > 0.5


def test_origin_outputs(extended_dir):
    out, summary = extended_dir
    res = json.loads((out / "results" / "origin_check.json").read_text(encoding="utf-8"))
    # luôn dùng toàn bộ file CSV, kể cả khi src.extend chạy với --sample
    assert (res["n_original"], res["n_generated"]) == (973, 8757)
    assert "không phải bản sao" in res["conclusion"] and summary["steps"]["origin"]["conclusion"] == res["conclusion"]
    distance = res["median_distance_from_generated"]
    assert distance["if_noisy_copies"]["0.15"] < 0.5 * distance["to_nearest_original"]
    assert res["scores"]["cv_original_only"]["model"]["r2_mean"] > 0.7
