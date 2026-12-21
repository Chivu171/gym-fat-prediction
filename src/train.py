"""Script huấn luyện: python -m src.train [--fast] [--task fat|exp|all] [--sample N] [--out-dir DIR]

Các bước: đọc + kiểm tra dữ liệu -> chia 80/20 -> tinh chỉnh mọi mô hình bằng 5-fold CV ->
đánh giá mô hình tốt nhất trên tập test -> lưu mô hình, bảng kết quả, hình vẽ và các phát hiện.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, cross_validate  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from . import config  # noqa: E402
from .data_loader import DataLoader  # noqa: E402
from .evaluator import Evaluator  # noqa: E402
from .model_trainer import MODEL_LABELS, ModelTrainer  # noqa: E402
from .preprocessor import Preprocessor  # noqa: E402
from .visualizer import Visualizer  # noqa: E402


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def _dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def train_task(task: str, train_df, test_df, fast: bool, dirs: dict, viz: Visualizer,
               shap_enabled: bool = True, log=print) -> dict:
    """Huấn luyện, đánh giá và vẽ hình cho một bài toán; trả về tóm tắt kết quả."""
    kind = config.TASKS[task]["kind"]
    prep = Preprocessor()
    X_train, y_train = prep.get_xy(train_df, task)
    X_test, y_test = prep.get_xy(test_df, task)

    trainer = ModelTrainer(task, prep, fast=fast)
    results = trainer.tune(X_train, y_train, log=log)
    evaluator = Evaluator()

    # Điểm test của từng mô hình (chỉ để tham khảo; mô hình được CHỌN theo CV)
    for i, key in enumerate(results["key"]):
        m = evaluator.evaluate(trainer.best_pipeline(key), X_test, y_test, kind)
        for metric in trainer.scoring:
            results.loc[i, f"test_{metric}"] = m[metric]
    results.to_csv(dirs["results"] / f"{task}_cv_results.csv", index=False)
    log(f"[{task}] CV table:\n{evaluator.cv_table(results, kind).to_string(index=False)}")

    best = trainer.best_name_
    pipe = trainer.best_pipeline()
    test_metrics = evaluator.evaluate(pipe, X_test, y_test, kind)
    test_metrics["model"] = MODEL_LABELS[best]
    test_metrics["selected_by"] = f"cv_{trainer.selection_metric}"
    test_metrics["n_train"], test_metrics["n_test"] = len(X_train), len(X_test)
    _dump_json(test_metrics, dirs["results"] / f"{task}_test_metrics.json")
    log(f"[{task}] best={MODEL_LABELS[best]} test="
        + ", ".join(f"{k}={test_metrics[k]:.4f}" for k in trainer.scoring))

    bundle = {
        "pipeline": pipe,
        "task": task,
        "model_name": MODEL_LABELS[best],
        "features": prep.feature_names,
        "test_metrics": {k: test_metrics[k] for k in trainer.scoring},
        "best_params": results.loc[0, "best_params"],
    }
    ModelTrainer.save(bundle, dirs["models"] / f"{task}_best.joblib")

    # Hình kết quả
    fig = viz.model_comparison(results, kind)
    viz.save(fig, f"{task}_model_comparison")
    plt.close(fig)
    y_pred = pipe.predict(X_test)
    if kind == "regression":
        fig = viz.pred_vs_actual(y_test, y_pred, f"{MODEL_LABELS[best]}: dự đoán vs thực tế (tập test)")
        viz.save(fig, f"{task}_pred_vs_actual")
        plt.close(fig)
        fig = viz.residuals(y_test, y_pred, f"{MODEL_LABELS[best]}: phân tích phần dư (tập test)")
        viz.save(fig, f"{task}_residuals")
        plt.close(fig)
    else:
        fig = viz.confusion_matrix(test_metrics["confusion_matrix"], test_metrics["labels"],
                                   f"{MODEL_LABELS[best]}: ma trận nhầm lẫn (tập test)")
        viz.save(fig, f"{task}_confusion_matrix")
        plt.close(fig)

    imp = evaluator.permutation_importance(pipe, X_test, y_test, kind, n_repeats=3 if fast else 10)
    imp.to_csv(dirs["results"] / f"{task}_permutation_importance.csv", index=False)
    xlabel = "Mức tăng MAE khi hoán vị" if kind == "regression" else "Mức giảm macro-F1 khi hoán vị"
    fig = viz.importance_bar(imp, f"Permutation importance — {MODEL_LABELS[best]} (tập test)", xlabel)
    viz.save(fig, f"{task}_permutation_importance")
    plt.close(fig)

    shap_model = None
    tree = trainer.best_tree_name()
    if shap_enabled and tree is not None:
        shap_model = MODEL_LABELS[tree]
        values, X_t, names = evaluator.shap_values(trainer.best_pipeline(tree), X_test,
                                                   max_rows=200 if fast else 500)
        class_names = [f"Mức {c}" for c in config.EXP_LEVELS] if kind == "classification" else None
        fig = viz.shap_summary(values, X_t, names, f"SHAP — {shap_model} (mẫu tập test)", class_names)
        viz.save(fig, f"{task}_shap_summary")
        plt.close(fig)
        mean_abs = np.abs(values).mean(axis=0)
        if mean_abs.ndim == 2:
            mean_abs = mean_abs.mean(axis=1)
        pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs}).sort_values(
            "mean_abs_shap", ascending=False).to_csv(dirs["results"] / f"{task}_shap_importance.csv",
                                                     index=False)

    return {
        "best_model": MODEL_LABELS[best],
        "best_params": {MODEL_LABELS[k]: p for k, p in zip(results["key"], results["best_params"])},
        "test_metrics": {k: test_metrics[k] for k in trainer.scoring},
        "shap_model": shap_model,
        "top_features": imp["feature"].head(5).tolist(),
    }


def compute_findings(train_df: pd.DataFrame, fast: bool, log=print) -> dict:
    """Các phát hiện phụ: calo gần tất định, Workout_Type không có tín hiệu, ablation tập đặc trưng."""
    rs = config.RANDOM_STATE
    n_trees = 50 if fast else 200
    kf = KFold(config.CV_FOLDS, shuffle=True, random_state=rs)
    skf = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=rs)
    df = Preprocessor.add_bmi(train_df)
    findings = {}

    # 1) Calories_Burned ~ thời lượng × nhịp tim TB
    prod = (df["session_duration_h"] * df["avg_bpm"]).to_frame("duration_x_avg_bpm")
    r2_lin = cross_val_score(LinearRegression(), prod, df["calories_burned"], cv=kf, scoring="r2").mean()
    cal_prep = Preprocessor(["session_duration_h", "avg_bpm", "age"], ["gender"])
    cal_pipe = Pipeline([("prep", cal_prep.build_transformer()),
                         ("model", RandomForestRegressor(n_estimators=n_trees, random_state=rs, n_jobs=-1))])
    r2_rf = cross_val_score(cal_pipe, df, df["calories_burned"], cv=kf, scoring="r2").mean()
    findings["calories"] = {
        "r2_linear_duration_x_avg_bpm": float(r2_lin),
        "r2_rf_duration_avg_bpm_age_gender": float(r2_rf),
    }
    log(f"[findings] calories R2 linear={r2_lin:.3f}, rf={r2_rf:.3f}")

    # 2) Workout_Type: không dự đoán được
    wt_prep = Preprocessor(config.NUMERIC_FEATURES + ["calories_burned", "fat_percentage", "experience_level"],
                           ["gender"])
    wt_pipe = Pipeline([("prep", wt_prep.build_transformer()),
                        ("model", RandomForestClassifier(n_estimators=n_trees, random_state=rs, n_jobs=-1))])
    acc_rf = cross_val_score(wt_pipe, df, df["workout_type"], cv=skf, scoring="accuracy").mean()
    acc_dummy = cross_val_score(DummyClassifier(strategy="most_frequent"), df, df["workout_type"],
                                cv=skf, scoring="accuracy").mean()
    group_means = df.groupby("workout_type")[["fat_percentage", "calories_burned", "avg_bpm"]].mean()
    findings["workout_type"] = {
        "rf_accuracy": float(acc_rf),
        "majority_accuracy": float(acc_dummy),
        "group_means": group_means.round(2).to_dict(orient="index"),
    }
    log(f"[findings] workout_type acc rf={acc_rf:.3f} vs majority={acc_dummy:.3f}")

    # 3) Ablation tập đặc trưng (RandomForest cố định, 5-fold CV trên tập train)
    def rf_cv(task, extra_num, numeric=None):
        prep = Preprocessor((numeric or config.NUMERIC_FEATURES) + extra_num,
                            config.CATEGORICAL_FEATURES if numeric is None else ["gender"])
        target = config.TASKS[task]["target"]
        if task == "fat":
            model = RandomForestRegressor(n_estimators=n_trees, random_state=rs, n_jobs=-1)
            scoring, cv = {"mae": "neg_mean_absolute_error", "r2": "r2"}, kf
        else:
            model = RandomForestClassifier(n_estimators=n_trees, random_state=rs, n_jobs=-1)
            scoring, cv = {"accuracy": "accuracy", "f1_macro": "f1_macro"}, skf
        pipe = Pipeline([("prep", prep.build_transformer()), ("model", model)])
        out = cross_validate(pipe, df, df[target], cv=cv, scoring=scoring)
        return {k: float(abs(out[f"test_{k}"].mean())) for k in scoring}

    ablation = {
        "fat": {
            "main_features": rf_cv("fat", []),
            "plus_calories": rf_cv("fat", ["calories_burned"]),
            "plus_experience_level": rf_cv("fat", ["experience_level"]),
            "plus_calories_and_experience": rf_cv("fat", ["calories_burned", "experience_level"]),
            "body_only": rf_cv("fat", [], numeric=["age", "weight_kg", "height_m", "bmi"]),
        },
        "exp": {
            "main_features": rf_cv("exp", []),
            "plus_calories": rf_cv("exp", ["calories_burned"]),
            "plus_fat_percentage": rf_cv("exp", ["fat_percentage"]),
        },
    }
    findings["ablation_random_forest"] = ablation

    # Mô hình tuyến tính thì có hưởng lợi khi thêm Experience_Level (baseline R² 0.64 trong đề bài có cột này)
    lin = {}
    for name, extra in [("main_features", []), ("plus_experience_level", ["experience_level"])]:
        prep = Preprocessor(config.NUMERIC_FEATURES + extra)
        pipe = Pipeline([("prep", prep.build_transformer()), ("model", LinearRegression())])
        out = cross_validate(pipe, df, df[config.TARGET_FAT], cv=kf,
                             scoring={"mae": "neg_mean_absolute_error", "r2": "r2"})
        lin[name] = {k: float(abs(out[f"test_{k}"].mean())) for k in ("mae", "r2")}
    findings["ablation_linear_fat"] = lin
    log(f"[findings] ablation fat: " + ", ".join(f"{k} R2={v['r2']:.3f}" for k, v in ablation["fat"].items()))

    # 4) Experience_Level gần như được sinh theo luật từ tần suất và thời lượng tập
    ct = pd.crosstab(df["experience_level"], df["workout_frequency"])
    rules = df.groupby("experience_level").agg(
        freq_min=("workout_frequency", "min"), freq_max=("workout_frequency", "max"),
        duration_min=("session_duration_h", "min"), duration_max=("session_duration_h", "max"),
        fat_min=("fat_percentage", "min"), fat_max=("fat_percentage", "max"))
    findings["experience_rules"] = {
        "crosstab_level_x_frequency": {str(k): {str(c): int(v) for c, v in row.items()}
                                       for k, row in ct.to_dict(orient="index").items()},
        "ranges_by_level": {str(k): v for k, v in rules.round(2).to_dict(orient="index").items()},
    }
    return findings


def run(tasks=("fat", "exp"), fast: bool = False, sample: int | None = None,
        out_dir: str | Path | None = None, shap_enabled: bool = True, log=print) -> dict:
    """Chạy toàn bộ quy trình; `out_dir` cho phép ghi kết quả ra thư mục khác (dùng trong kiểm thử)."""
    t0 = time.perf_counter()
    if fast:  # MLP với ít vòng lặp ở chế độ nhanh chắc chắn chưa hội tụ; không cần in cảnh báo
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if out_dir is None:
        dirs = {"models": config.MODELS_DIR, "results": config.RESULTS_DIR, "figures": config.FIGURES_DIR}
    else:
        out_dir = Path(out_dir)
        dirs = {"models": out_dir / "models", "results": out_dir / "results", "figures": out_dir / "figures"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    loader = DataLoader()
    df = loader.load()
    log(f"[data] {loader.summary(df)}")
    if sample:
        df = df.sample(sample, random_state=config.RANDOM_STATE).reset_index(drop=True)
    train_df, test_df = loader.split(df)
    log(f"[data] train={len(train_df)} test={len(test_df)}")

    viz = Visualizer(dirs["figures"])
    summary = {"fast": fast, "sample": sample, "tasks": {}}
    for task in tasks:
        summary["tasks"][task] = train_task(task, train_df, test_df, fast, dirs, viz, shap_enabled, log)

    _dump_json({t: s["best_params"] for t, s in summary["tasks"].items()}, dirs["results"] / "best_params.json")
    if set(tasks) == {"fat", "exp"}:
        findings = compute_findings(train_df, fast, log)
        _dump_json(findings, dirs["results"] / "findings.json")
        summary["findings"] = findings
    summary["runtime_s"] = round(time.perf_counter() - t0, 1)
    _dump_json(summary, dirs["results"] / "run_summary.json")
    log(f"[done] runtime {summary['runtime_s']}s")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train fat%% regressor and experience classifier.")
    parser.add_argument("--task", choices=["fat", "exp", "all"], default="all")
    parser.add_argument("--fast", action="store_true", help="small search (n_iter=3, fewer trees)")
    parser.add_argument("--sample", type=int, default=None, help="use a random subset of N rows")
    parser.add_argument("--out-dir", default=None, help="write models/results/figures here instead")
    parser.add_argument("--no-shap", action="store_true")
    args = parser.parse_args(argv)
    tasks = ("fat", "exp") if args.task == "all" else (args.task,)
    run(tasks, fast=args.fast, sample=args.sample, out_dir=args.out_dir, shap_enabled=not args.no_shap)


if __name__ == "__main__":
    main()
