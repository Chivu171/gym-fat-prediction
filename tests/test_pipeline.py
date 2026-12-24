"""Kiểm thử đầu-cuối: huấn luyện nhanh trên 1500 dòng và kiểm tra các file đầu ra."""

import json

import pandas as pd

from src.train import run


def test_outputs_exist(trained_dir):
    out, _ = trained_dir
    for task in ("fat", "exp"):
        assert (out / "models" / f"{task}_best.joblib").exists()
        assert (out / "results" / f"{task}_cv_results.csv").exists()
        assert (out / "results" / f"{task}_test_metrics.json").exists()
        assert (out / "figures" / f"{task}_model_comparison.png").exists()
        assert (out / "figures" / f"{task}_permutation_importance.png").exists()
        assert (out / "figures" / f"{task}_shap_summary.png").exists()
    for name in ("fat_pred_vs_actual", "fat_residuals", "exp_confusion_matrix"):
        assert (out / "figures" / f"{name}.png").exists()
    for name in ("best_params.json", "findings.json", "run_summary.json"):
        assert (out / "results" / name).exists()


def test_all_models_compared(trained_dir):
    out, _ = trained_dir
    fat = pd.read_csv(out / "results" / "fat_cv_results.csv")
    exp = pd.read_csv(out / "results" / "exp_cv_results.csv")
    assert set(fat["model"]) == {"LinearRegression", "Ridge", "KNN", "RandomForest", "XGBoost", "MLP"}
    assert set(exp["model"]) == {"LogisticRegression", "KNN", "RandomForest", "XGBoost", "MLP"}
    # Mô hình đứng đầu bảng là mô hình được chọn (MAE nhỏ nhất / macro-F1 lớn nhất)
    assert fat["cv_mae_mean"].iloc[0] == fat["cv_mae_mean"].min()
    assert exp["cv_f1_macro_mean"].iloc[0] == exp["cv_f1_macro_mean"].max()


def test_metrics_are_plausible(trained_dir):
    _, summary = trained_dir
    fat = summary["tasks"]["fat"]["test_metrics"]
    exp = summary["tasks"]["exp"]["test_metrics"]
    assert fat["r2"] > 0.6 and fat["mae"] < 3.5
    assert exp["accuracy"] > 0.8 and exp["f1_macro"] > 0.8


def test_findings(trained_dir):
    out, _ = trained_dir
    f = json.loads((out / "results" / "findings.json").read_text(encoding="utf-8"))
    assert f["calories"]["r2_linear_duration_x_avg_bpm"] > 0.9
    # Workout_Type gần như không dự đoán được: hơn baseline lớp đa số không quá 5 điểm %
    assert f["workout_type"]["rf_accuracy"] - f["workout_type"]["majority_accuracy"] < 0.05
    ab = f["ablation_random_forest"]["fat"]
    assert abs(ab["main_features"]["r2"] - ab["plus_calories"]["r2"]) < 0.02


def test_single_task_keeps_other_results(tmp_path):
    """Chạy lại riêng `--task fat` không được xóa phần mức kinh nghiệm trong hai file tổng hợp."""
    (tmp_path / "results").mkdir()
    old = {"tasks": {"exp": {"best_model": "XGBoost"}}, "findings": {"calories": {}}}
    (tmp_path / "results" / "run_summary.json").write_text(json.dumps(old), encoding="utf-8")
    (tmp_path / "results" / "best_params.json").write_text('{"exp": {"KNN": {"n_neighbors": 31}}}', encoding="utf-8")
    run(("fat",), fast=True, sample=600, out_dir=tmp_path, shap_enabled=False, log=lambda *_: None)
    summary = json.loads((tmp_path / "results" / "run_summary.json").read_text(encoding="utf-8"))
    params = json.loads((tmp_path / "results" / "best_params.json").read_text(encoding="utf-8"))
    assert summary["tasks"]["exp"] == {"best_model": "XGBoost"} and "findings" in summary
    assert summary["tasks"]["fat"]["test_metrics"]["mae"] > 0
    assert params["exp"] == {"KNN": {"n_neighbors": 31}} and "RandomForest" in params["fat"]
