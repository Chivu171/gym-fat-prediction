"""Kiểm thử mục 3: phân khúc hội viên (KMeans + tên tiếng Việt)."""

import json

import pandas as pd
import pytest

from src.predictor import MemberPredictor
from src.segmentation import BASE_NAMES, SEGMENT_FEATURES, MemberSegmenter


def test_name_rule():
    """Tên sinh tất định từ z-score: theo mức hoạt động, thêm đặc điểm phụ, không trùng."""
    z = pd.DataFrame(0.0, index=range(4), columns=SEGMENT_FEATURES)
    z.loc[0, ["workout_frequency", "session_duration_h"]] = -1.0
    z.loc[1, ["workout_frequency", "session_duration_h"]] = 1.0
    z.loc[2, "age"] = 0.9
    z.loc[3, "bmi"] = 1.2
    names = MemberSegmenter.name_segments(z)
    assert names[0] == BASE_NAMES[0]
    assert names[1] == BASE_NAMES[2]
    assert names[2] == f"{BASE_NAMES[1]} (lớn tuổi)"
    assert names[3] == f"{BASE_NAMES[1]} (BMI cao)"
    # hai cụm giống hệt nhau vẫn có tên khác nhau
    twins = MemberSegmenter.name_segments(pd.DataFrame(0.0, index=range(2), columns=SEGMENT_FEATURES))
    assert len(set(twins)) == 2 and all(twins)


def test_segment_outputs(extended_dir):
    out, summary = extended_dir
    res = json.loads((out / "results" / "segments_summary.json").read_text(encoding="utf-8"))
    assert 3 <= res["k"] <= 6
    names = res["names"]
    assert len(names) == res["k"] and len(set(names)) == len(names) and all(names)
    profile = pd.read_csv(out / "results" / "segments_profile.csv")
    assert len(profile) == res["k"]
    assert profile["share"].sum() == pytest.approx(1.0)
    k_table = pd.read_csv(out / "results" / "segments_k_selection.csv")
    chosen = k_table[k_table["chosen"]]
    assert len(chosen) == 1 and int(chosen["k"].iloc[0]) == res["k"]
    # k được chọn có silhouette lớn nhất trong miền cho phép
    allowed = k_table[k_table["allowed"]]
    assert chosen["silhouette"].iloc[0] == allowed["silhouette"].max()
    for name in ("segments_k_selection", "segments_pca", "segments_profile"):
        assert (out / "figures" / f"{name}.png").exists()


def test_predict_segment(extended_dir, member):
    out, _ = extended_dir
    predictor = MemberPredictor(out / "models")
    seg = predictor.predict_segment(member)
    assert seg["name"] in set(predictor.segment_profiles["name"])
    assert 0 < seg["profile"]["share"] <= 1
