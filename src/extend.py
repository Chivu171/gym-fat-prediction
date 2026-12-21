"""Script mở rộng: python -m src.extend [--fast] [--sample N] [--out-dir DIR] [--only audit intervals segments]

Cần các mô hình đã chọn do `python -m src.train` tạo ra (models/fat_best.joblib, models/exp_best.joblib).
Các bước:
- audit: kiểm toán rò rỉ do dữ liệu tăng cường (KFold vs GroupKFold theo nhóm láng giềng, đối chứng dương).
- intervals: khoảng dự đoán 90 % cho % mỡ (split conformal và CQR), lưu models/fat_interval.joblib cho app.
- segments: phân khúc hội viên bằng KMeans (chọn k theo silhouette), PCA 2D, bảng hồ sơ; lưu models/segments.joblib.
Kết quả ghi vào reports/results, hình vào reports/figures; thời gian chạy từng bước vào extend_summary.json.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .audit import LeakageAuditor  # noqa: E402
from .data_loader import DataLoader  # noqa: E402
from .intervals import METHOD_LABELS, FatIntervalModel  # noqa: E402
from .model_trainer import ModelTrainer  # noqa: E402
from .preprocessor import Preprocessor  # noqa: E402
from .segmentation import SEGMENT_FEATURES, MemberSegmenter  # noqa: E402
from .train import _dump_json  # noqa: E402
from .visualizer import Visualizer  # noqa: E402

STEPS = ("audit", "intervals", "segments")


def _load_bundles(models_dir: Path) -> dict:
    paths = {t: models_dir / f"{t}_best.joblib" for t in config.TASKS}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {models_dir}: {', '.join(missing)}. "
                                "Run `python -m src.train` first.")
    return {t: ModelTrainer.load(p) for t, p in paths.items()}


def step_audit(ctx: dict, log=print) -> dict:
    """Mục 1: so sánh CV ngẫu nhiên với CV theo nhóm 'anh em' trên tập train (tập test không dùng)."""
    df, train_df, bundles, fast = ctx["df"], ctx["train_df"], ctx["bundles"], ctx["fast"]
    auditor = LeakageAuditor()
    base = round(len(df) / 10)  # số dòng "gốc" nếu dữ liệu là bản ×10
    granularities = [base, 30] if fast else [base, 300, 100, 30]
    granularities = [g for g in dict.fromkeys(granularities) if g <= len(train_df) // 2]
    groupings = {g: auditor.build_groups(train_df, g) for g in granularities}
    log(f"[audit] groups: " + ", ".join(f"{g}->{len(set(v))}" for g, v in groupings.items()))

    prep = Preprocessor()
    tables, verdicts = [], {}
    for task, metric in (("fat", "mae"), ("exp", "f1_macro")):
        kind = config.TASKS[task]["kind"]
        X, y = prep.get_xy(train_df, task)
        pipe = bundles[task]["pipeline"]
        t = auditor.compare(pipe, X, y, kind, groupings)
        t.insert(0, "model", bundles[task]["model_name"])
        t.insert(0, "task", task)
        tables.append(t)
        verdicts[task] = auditor.verdict(t, metric)
        log(f"[audit] {task}: {metric} random={verdicts[task]['random']:.4f} "
            f"grouped={verdicts[task]['grouped']:.4f} -> {verdicts[task]['label']}")
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(ctx["dirs"]["results"] / "audit_group_cv.csv", index=False)

    X, y = prep.get_xy(train_df, "fat")
    canary = auditor.knn_canary(X, y, groupings[base])
    resid = auditor.sibling_residual_corr(bundles["fat"]["pipeline"], X, y)
    control = auditor.positive_control(train_df, bundles["fat"]["pipeline"], n_originals=base)
    log(f"[audit] canary KNN-1 MAE {canary['mae_random']:.3f} -> {canary['mae_grouped']:.3f}; "
        f"residual r={resid['r_nearest_neighbour']:.3f}; control gaps "
        + ", ".join(f"{c['noise_level']}: +{c['gap_kmeans']:.3f}" for c in control))

    any_drop = any(v["significant"] and v["label"] == "giảm đáng kể" for v in verdicts.values())
    summary = {
        "n_rows_full": len(df),
        "n_rows_train": len(train_df),
        "groups_by_exact_keys": auditor.key_group_stats(df),
        "nearest_neighbour": auditor.nn_stats(df),
        "granularities": granularities,
        "verdict_rule": "|Δ| < std giữa các fold của CV ngẫu nhiên -> 'không đáng kể' (định trước khi chạy)",
        "verdicts": verdicts,
        "knn1_canary": canary,
        "sibling_residual_correlation": resid,
        "positive_control": control,
        "conclusion": ("phát hiện điểm số giảm khi CV theo nhóm" if any_drop else
                       "không phát hiện rò rỉ: điểm không giảm khi CV theo nhóm, trong khi đối chứng dương "
                       "cho thấy quy trình phát hiện được rò rỉ khi có"),
    }
    _dump_json(summary, ctx["dirs"]["results"] / "audit_summary.json")

    viz = ctx["viz"]
    fig = viz.audit_group_cv(table)
    viz.save(fig, "audit_group_cv")
    plt.close(fig)
    real_fat = table[table["task"] == "fat"]
    fig = viz.audit_positive_control(control, float(real_fat["mae_mean"].iloc[0]),
                                     float(real_fat["mae_mean"].iloc[1]))
    viz.save(fig, "audit_positive_control")
    plt.close(fig)
    return {"conclusion": summary["conclusion"]}


def step_intervals(ctx: dict, log=print) -> dict:
    """Mục 2: fit + calibration trên tập train, đánh giá độ phủ một lần trên tập test."""
    train_df, test_df, bundles = ctx["train_df"], ctx["test_df"], ctx["bundles"]
    prep = Preprocessor()
    X_train, y_train = prep.get_xy(train_df, "fat")
    X_test, y_test = prep.get_xy(test_df, "fat")
    main = bundles["fat"]["pipeline"]
    model = FatIntervalModel(fast=ctx["fast"]).fit(X_train, y_train, main)
    log(f"[intervals] q_split={model.q_split_:.3f} q_cqr={model.q_cqr_:.3f} "
        f"hetero_ratio={model.hetero_ratio_:.2f} -> app uses {model.app_method_}")
    ModelTrainer.save({"model": model, "alpha": model.alpha, "app_method": model.app_method_},
                      ctx["dirs"]["models"] / "fat_interval.joblib")

    point = main.predict(X_test)
    groups = {"experience_level": test_df["experience_level"], "gender": test_df["gender"]}
    overall, by_group = model.evaluate(X_test, y_test, point, groups)
    by_group.to_csv(ctx["dirs"]["results"] / "fat_intervals_by_group.csv", index=False)
    for key, v in overall.items():
        log(f"[intervals] {key}: coverage={v['coverage']:.3f} width={v['mean_width']:.2f}")
    summary = {
        "alpha": model.alpha,
        "target_coverage": 1 - model.alpha,
        "n_train_proper": model.n_fit_, "n_calibration": model.n_cal_, "n_test": len(X_test),
        "q_split": model.q_split_, "q_cqr": model.q_cqr_,
        "quantile_crossings_test": model.n_crossings(X_test),
        "selection_rule": (f"CQR nếu tỉ lệ std phần dư (calibration) giữa nhóm thời lượng > 1,5 giờ và phần còn "
                           f"lại ≥ {model.hetero_threshold}, ngược lại split conformal; chỉ dùng dữ liệu train"),
        "residual_std_calibration": model.residual_std_,
        "hetero_ratio": model.hetero_ratio_,
        "app_method": model.app_method_,
        "methods": METHOD_LABELS,
        "test": overall,
        "variants": {"raw": "khoảng có bảo đảm lý thuyết (split: quanh RF fit trên train-proper)",
                     "app": "khoảng hiển thị trong app: quanh dự đoán của mô hình chính, nới để chứa điểm dự đoán"},
    }
    _dump_json(summary, ctx["dirs"]["results"] / "fat_intervals.json")

    viz = ctx["viz"]
    fig = viz.interval_coverage(by_group[by_group["group"] == "experience_level"], overall, model.alpha)
    viz.save(fig, "fat_intervals_coverage")
    plt.close(fig)
    lo, hi = model.predict_interval(X_test, point)
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(X_test), min(60, len(X_test)), replace=False)
    fig = viz.interval_examples(np.asarray(y_test)[idx], point[idx], lo[idx], hi[idx],
                                METHOD_LABELS[model.app_method_])
    viz.save(fig, "fat_intervals_examples")
    plt.close(fig)
    app = overall[f"{model.app_method_}_app"]
    return {"app_method": model.app_method_, "test_coverage": app["coverage"], "mean_width": app["mean_width"]}


def step_segments(ctx: dict, log=print) -> dict:
    """Mục 3: phân cụm không giám sát trên toàn bộ dữ liệu (không dùng biến mục tiêu nên không có rò rỉ)."""
    df = ctx["df"]
    seg = MemberSegmenter(n_init=3 if ctx["fast"] else 10)
    k_table = seg.select_k(df)
    k_table.to_csv(ctx["dirs"]["results"] / "segments_k_selection.csv", index=False)
    seg.fit(df)
    stability = seg.stability(df)
    profile = seg.profile(df)
    profile.to_csv(ctx["dirs"]["results"] / "segments_profile.csv", index=False)
    chosen = k_table[k_table["chosen"]].iloc[0]
    log(f"[segments] k={seg.k_} silhouette={chosen['silhouette']:.3f} ARI={stability['ari_mean']:.3f} "
        f"names={seg.names_}")
    ModelTrainer.save({"segmenter": seg, "profile": profile}, ctx["dirs"]["models"] / "segments.joblib")
    _dump_json({
        "features": SEGMENT_FEATURES,
        "k_rule": f"argmax silhouette trong k ∈ {seg.k_allowed}",
        "k": seg.k_,
        "silhouette": float(chosen["silhouette"]),
        "silhouette_k2": float(k_table.loc[k_table["k"] == 2, "silhouette"].iloc[0]),
        "stability": stability,
        "names": seg.names_,
        "centers_z": seg.centers_z_.round(3).to_dict(orient="index"),
    }, ctx["dirs"]["results"] / "segments_summary.json")

    viz = ctx["viz"]
    fig = viz.segments_k_selection(k_table)
    viz.save(fig, "segments_k_selection")
    plt.close(fig)
    coords, centers, var = seg.pca_2d(df)
    fig = viz.segments_pca(coords, seg.labels_, centers, seg.names_, var)
    viz.save(fig, "segments_pca")
    plt.close(fig)
    fig = viz.segments_profile(seg.centers_z_, seg.names_)
    viz.save(fig, "segments_profile")
    plt.close(fig)
    return {"k": seg.k_, "silhouette": float(chosen["silhouette"]), "names": seg.names_}


STEP_FUNCS = {"audit": step_audit, "intervals": step_intervals, "segments": step_segments}


def run(fast: bool = False, sample: int | None = None, out_dir: str | Path | None = None,
        only: list[str] | tuple[str, ...] | None = None, log=print) -> dict:
    """Chạy các bước mở rộng; `out_dir` trỏ tới cùng thư mục đã dùng cho `src.train --out-dir`."""
    t0 = time.perf_counter()
    if out_dir is None:
        dirs = {"models": config.MODELS_DIR, "results": config.RESULTS_DIR, "figures": config.FIGURES_DIR}
    else:
        out_dir = Path(out_dir)
        dirs = {"models": out_dir / "models", "results": out_dir / "results", "figures": out_dir / "figures"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    bundles = _load_bundles(dirs["models"])

    df = DataLoader().load()
    if sample:
        df = df.sample(sample, random_state=config.RANDOM_STATE).reset_index(drop=True)
    train_df, test_df = DataLoader.split(df)
    ctx = {"df": df, "train_df": train_df, "test_df": test_df, "bundles": bundles, "fast": fast,
           "dirs": dirs, "viz": Visualizer(dirs["figures"])}

    summary_path = dirs["results"] / "extend_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update({"fast": fast, "sample": sample})
    summary.setdefault("steps", {})
    for step in only or STEPS:
        ts = time.perf_counter()
        result = STEP_FUNCS[step](ctx, log)
        summary["steps"][step] = {**result, "runtime_s": round(time.perf_counter() - ts, 1)}
        log(f"[{step}] done in {summary['steps'][step]['runtime_s']}s")
    summary["runtime_s"] = round(time.perf_counter() - t0, 1)
    _dump_json(summary, summary_path)
    log(f"[done] runtime {summary['runtime_s']}s")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extensions: leakage audit, intervals, segments, what-if.")
    parser.add_argument("--fast", action="store_true", help="fewer granularities (for tests)")
    parser.add_argument("--sample", type=int, default=None, help="use a random subset of N rows "
                                                                 "(must match the src.train run)")
    parser.add_argument("--out-dir", default=None, help="read models / write results under this folder")
    parser.add_argument("--only", choices=STEPS, nargs="+", default=None)
    args = parser.parse_args(argv)
    run(fast=args.fast, sample=args.sample, out_dir=args.out_dir, only=args.only)


if __name__ == "__main__":
    main()
