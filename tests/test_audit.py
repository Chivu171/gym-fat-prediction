"""Kiểm thử kiểm toán rò rỉ: CV theo nhóm láng giềng và đối chứng dương."""

import json

import numpy as np
from sklearn.pipeline import Pipeline

from src.audit import LeakageAuditor
from src.forest import IntegerForestRegressor
from src.preprocessor import Preprocessor


def test_groups_within_cells(df):
    sample = df.sample(1000, random_state=0).reset_index(drop=True)
    groups = LeakageAuditor().build_groups(sample, 100)
    assert 90 <= len(np.unique(groups)) <= 110
    # mỗi nhóm nằm gọn trong một ô Gender × Workout_Type
    cells = sample.groupby(groups)[["gender", "workout_type"]].nunique()
    assert (cells == 1).all().all()


def test_key_group_stats(df):
    stats = LeakageAuditor.key_group_stats(df)
    assert stats["n_groups"] <= len(df)
    assert sum(int(k) * v for k, v in stats["size_counts"].items()) == len(df)


def test_positive_control_detects_leakage(df):
    """Trên bản sao ×10 nhân tạo, GroupKFold phải cho MAE cao hơn KFold rõ rệt."""
    pipe = Pipeline([("prep", Preprocessor().build_transformer()),
                     ("model", IntegerForestRegressor(n_estimators=30, random_state=42, n_jobs=1))])
    out = LeakageAuditor().positive_control(df, pipe, n_originals=60, noise_levels=(0.05,))
    assert out[0]["n_rows"] == 600
    assert out[0]["mae_grouped_true"] > out[0]["mae_random"] + 0.2
    assert out[0]["gap_kmeans"] > 0.2
    assert out[0]["ari_kmeans_vs_true"] > 0.5


def test_verdict_rule():
    import pandas as pd
    table = pd.DataFrame([
        {"scheme": "random", "n_groups": 100, "mae_mean": 2.30, "mae_std": 0.05},
        {"scheme": "grouped", "n_groups": 10, "mae_mean": 2.32, "mae_std": 0.05},
    ])
    v = LeakageAuditor.verdict(table, "mae")
    assert v["label"] == "không đáng kể" and not v["significant"]
    table.loc[1, "mae_mean"] = 2.60
    assert LeakageAuditor.verdict(table, "mae")["label"] == "giảm đáng kể"


def test_audit_outputs(extended_dir):
    out, summary = extended_dir
    assert "audit" in summary["steps"]
    res = json.loads((out / "results" / "audit_summary.json").read_text(encoding="utf-8"))
    for key in ("verdicts", "knn1_canary", "sibling_residual_correlation", "positive_control",
                "groups_by_exact_keys", "nearest_neighbour", "conclusion"):
        assert key in res
    assert set(res["verdicts"]) == {"fat", "exp"}
    assert all(c["gap_kmeans"] > 0 for c in res["positive_control"])
    assert (out / "results" / "audit_group_cv.csv").exists()
    for name in ("audit_group_cv", "audit_positive_control"):
        assert (out / "figures" / f"{name}.png").exists()
