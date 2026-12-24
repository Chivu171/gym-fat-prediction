"""Máy nào chạy (Windows, macOS, Linux) cũng phải ra đúng các số này, tới 6 chữ số thập phân.

Nếu test này hỏng thì gần như chắc chắn là phiên bản thư viện khác `requirements.txt`; các số trong báo cáo khi đó cũng
có thể lệch. Cài lại bằng `pip install -r requirements.txt` rồi chạy lại.
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.evaluator import Evaluator
from src.model_trainer import ModelTrainer
from src.preprocessor import Preprocessor
from src.results import dump_csv, dump_json, load_json

# MAE (fat) và macro-F1 (exp) của từng mô hình với tham số mặc định: học trên 1500 dòng, đo trên 500 dòng khác
EXPECTED = {
    "fat_linear": 3.251423, "fat_ridge": 3.251663, "fat_knn": 2.65488, "fat_rf": 2.331932, "fat_xgb": 2.547614,
    "fat_mlp": 2.692393,
    "exp_logreg": 0.917966, "exp_knn": 0.852056, "exp_rf": 0.927402, "exp_xgb": 0.917966, "exp_mlp": 0.909478,
}


def scores(df) -> dict:
    data = df.sample(2000, random_state=7)
    train, test = data.iloc[:1500], data.iloc[1500:]
    out = {}
    for task, metric in (("fat", "mae"), ("exp", "f1_macro")):
        trainer, prep = ModelTrainer(task, fast=True), Preprocessor()
        X, y = prep.get_xy(train, task)
        X_test, y_test = prep.get_xy(test, task)
        for name, (estimator, _, _) in trainer.model_zoo().items():
            pipe = trainer.build_pipeline(clone(estimator)).fit(X, y)
            out[f"{task}_{name}"] = round(Evaluator().evaluate(pipe, X_test, y_test, trainer.kind)[metric], 6)
    return out


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_same_scores_on_every_machine(df):
    assert scores(df) == EXPECTED


def test_result_files_are_identical_on_every_machine(tmp_path):
    """Nhiễu làm tròn cỡ 1e-12 và kiểu xuống dòng của Windows không được làm đổi file kết quả."""
    clean = {"a": 0.1, "b": [1 / 3, -0.0], "c": True, "d": np.int64(3), "e": "mỡ"}
    noisy = {"a": 0.1 + 1e-12, "b": [1 / 3 - 1e-12, -1e-15], "c": True, "d": 3, "e": "mỡ"}
    dump_json(clean, tmp_path / "1.json")
    dump_json(noisy, tmp_path / "2.json")
    dump_csv(pd.DataFrame({"x": [0.1, 2.0], "n": [1, 2]}), tmp_path / "1.csv")
    dump_csv(pd.DataFrame({"x": [0.1 + 1e-12, 2.0 - 1e-12], "n": [1, 2]}), tmp_path / "2.csv")
    for kind in ("json", "csv"):
        first, second = ((tmp_path / f"{i}.{kind}").read_bytes() for i in (1, 2))
        assert first == second and b"\r" not in first
    assert load_json(tmp_path / "1.json")["b"] == [0.333333, 0.0] and load_json(tmp_path / "không có.json") == {}
    assert "mỡ" in json.loads((tmp_path / "1.json").read_text(encoding="utf-8"))["e"]
