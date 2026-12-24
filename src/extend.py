"""Script mở rộng: python -m src.extend [--fast] [--sample N] [--out-dir DIR] [--only BƯỚC ...]

Cần các mô hình đã chọn do `python -m src.train` tạo ra (models/fat_best.joblib, models/exp_best.joblib).
Các bước:
- baselines: so mô hình đã chọn với luật đơn giản (bảng tra 4 nhóm, luật if-else) và mô hình mặc định.
- origin: đối chiếu 8757 dòng sinh thêm với 973 dòng gốc ở đầu file CSV.
- audit: kiểm toán rò rỉ bằng CV theo nhóm láng giềng (KFold vs GroupKFold, đối chứng dương).
- intervals: khoảng dự đoán 90 % cho % mỡ (split conformal và CQR) và kiểm tra tổ hợp đầu vào có trong dữ liệu không,
  lưu models/fat_interval.joblib cho app.
- segments: phân khúc hội viên bằng KMeans (chọn k theo silhouette), PCA 2D, bảng hồ sơ; lưu models/segments.joblib.
Kết quả ghi vào reports/results, hình vào reports/figures; thời gian chạy từng bước chỉ in ra màn hình.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .audit import LeakageAuditor  # noqa: E402
from .baselines import default_models, diagnostics, evaluate_rules, fat_bands  # noqa: E402
from .data_loader import DataLoader  # noqa: E402
from .intervals import METHOD_LABELS, FatIntervalModel  # noqa: E402
from .model_trainer import ModelTrainer  # noqa: E402
from .origin import OriginChecker  # noqa: E402
from .preprocessor import Preprocessor  # noqa: E402
from .results import dump_csv, dump_json, load_json, utf8_console  # noqa: E402
from .segmentation import SEGMENT_FEATURES, MemberSegmenter  # noqa: E402
from .support import SUPPORT_FEATURES, SupportChecker  # noqa: E402
from .visualizer import Visualizer  # noqa: E402

STEPS = ("baselines", "origin", "audit", "intervals", "segments")


def _load_bundles(models_dir: Path) -> dict:
    paths = {t: models_dir / f"{t}_best.joblib" for t in config.TASKS}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {models_dir}: {', '.join(missing)}. "
                                "Run `python -m src.train` first.")
    return {t: ModelTrainer.load(p) for t, p in paths.items()}


def step_baselines(ctx: dict, log=print) -> dict:
    """So mô hình đã chọn với luật đơn giản, trên cùng phép chia và cùng 5 fold."""
    train_df, test_df = ctx["train_df"], ctx["test_df"]
    rules = {task: evaluate_rules(task, train_df, test_df) for task in config.TASKS}
    summary = {
        "rules": rules,
        "fat_bands": fat_bands(train_df, test_df),
        "default_models_cv_all_rows": default_models(ctx["df"], ctx["fast"]),
        "diagnostics": diagnostics(ctx["df"]),
    }
    dump_json(summary, ctx["dirs"]["results"] / "baselines.json")
    lookup, rule = rules["fat"]["group_mean"], rules["exp"]["level_rule"]
    fat, exp = ctx["bundles"]["fat"], ctx["bundles"]["exp"]
    log(f"[baselines] fat test MAE: lookup={lookup['test_mae']:.3f} "
        f"{fat['model_name']}={fat['test_metrics']['mae']:.3f}")
    log(f"[baselines] exp test macro-F1: rule={rule['test_f1_macro']:.3f} "
        f"{exp['model_name']}={exp['test_metrics']['f1_macro']:.3f}")
    return {"fat_lookup_test_mae": lookup["test_mae"], "exp_rule_test_f1_macro": rule["test_f1_macro"]}


def step_origin(ctx: dict, log=print) -> dict:
    """Đối chiếu dòng sinh thêm với 973 dòng gốc. Luôn dùng toàn bộ file, kể cả khi chạy với --sample."""
    res = OriginChecker(ctx["full_df"]).run(ctx["bundles"]["fat"]["pipeline"])
    dump_json(res, ctx["dirs"]["results"] / "origin_check.json")
    d, cv = res["median_distance_from_generated"], res["scores"]["cv_original_only"]["model"]
    log(f"[origin] median distance to nearest original={d['to_nearest_original']:.3f}, "
        f"to random generated rows={min(d['to_nearest_random_generated']):.3f}; "
        f"CV on original rows only: MAE={cv['mae_mean']:.3f} -> {res['conclusion']}")
    return {"conclusion": res["conclusion"], "cv_original_only_mae": cv["mae_mean"]}


def step_audit(ctx: dict, log=print) -> dict:
    """So sánh CV ngẫu nhiên với CV theo nhóm láng giềng trên tập train (tập test không dùng)."""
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
    dump_csv(table, ctx["dirs"]["results"] / "audit_group_cv.csv")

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
    dump_json(summary, ctx["dirs"]["results"] / "audit_summary.json")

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


def _unsupported_example(model: FatIntervalModel, support: SupportChecker, main) -> dict:
    """Vì sao cần `SupportChecker`: nam 70 kg, uống 2,5 lít, tập 1,8 giờ (không có ai như vậy trong dữ liệu)."""
    member = {"age": 30, "gender": "Male", "weight_kg": 70.0, "height_m": 1.70, "max_bpm": 180, "avg_bpm": 145,
              "resting_bpm": 62, "session_duration_h": 1.8, "water_intake_l": 2.5, "workout_frequency": 3,
              "workout_type": "Cardio"}
    row = Preprocessor().transform_inputs(pd.DataFrame([member]))
    point = main.predict(row)
    lo, hi = model.predict_interval(row, point)
    return {"member": member, "point": float(point[0]), "interval_if_shown": [float(lo[0]), float(hi[0])],
            "outside": support.outside(row)[0]}


def step_intervals(ctx: dict, log=print) -> dict:
    """Fit + calibration trên tập train, đánh giá độ phủ một lần trên tập test."""
    train_df, test_df, bundles = ctx["train_df"], ctx["test_df"], ctx["bundles"]
    prep = Preprocessor()
    X_train, y_train = prep.get_xy(train_df, "fat")
    X_test, y_test = prep.get_xy(test_df, "fat")
    main = bundles["fat"]["pipeline"]
    model = FatIntervalModel(fast=ctx["fast"]).fit(X_train, y_train, main)
    log(f"[intervals] q_split={model.q_split_:.3f} q_cqr={model.q_cqr_:.3f} "
        f"hetero_ratio={model.hetero_ratio_:.2f} -> app uses {model.app_method_}")
    support = SupportChecker().fit(X_train)
    n_flagged = sum(bool(o) for o in support.outside(X_test))
    log(f"[intervals] input combinations not seen in training: {n_flagged}/{len(X_test)} test rows")
    ModelTrainer.save({"model": model, "alpha": model.alpha, "app_method": model.app_method_, "support": support},
                      ctx["dirs"]["models"] / "fat_interval.joblib")

    point = main.predict(X_test)
    groups = {"experience_level": test_df["experience_level"], "gender": test_df["gender"]}
    overall, by_group = model.evaluate(X_test, y_test, point, groups)
    dump_csv(by_group, ctx["dirs"]["results"] / "fat_intervals_by_group.csv")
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
        "support_check": {
            "rule": "cân nặng, chiều cao, lượng nước, tần suất phải nằm trong miền của nhóm giới tính × buổi tập "
                    "trên/không quá 1,5 giờ (tập train); nếu không, app cảnh báo và không hiện khoảng",
            "features": SUPPORT_FEATURES,
            "ranges": support.ranges_,
            "n_test_flagged": n_flagged,
            "example_not_in_data": _unsupported_example(model, support, main),
        },
        "test": overall,
        "variants": {"raw": "khoảng có bảo đảm lý thuyết (split: quanh RF fit trên train-proper)",
                     "app": "khoảng hiển thị trong app: quanh dự đoán của mô hình chính, nới để chứa điểm dự đoán"},
    }
    dump_json(summary, ctx["dirs"]["results"] / "fat_intervals.json")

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
    """Phân cụm không giám sát trên toàn bộ dữ liệu (không dùng biến mục tiêu nên không có rò rỉ)."""
    df = ctx["df"]
    seg = MemberSegmenter(n_init=3 if ctx["fast"] else 10)
    k_table = seg.select_k(df)
    dump_csv(k_table, ctx["dirs"]["results"] / "segments_k_selection.csv")
    seg.fit(df)
    stability = seg.stability(df)
    profile = seg.profile(df)
    dump_csv(profile, ctx["dirs"]["results"] / "segments_profile.csv")
    chosen = k_table[k_table["chosen"]].iloc[0]
    log(f"[segments] k={seg.k_} silhouette={chosen['silhouette']:.3f} ARI={stability['ari_mean']:.3f} "
        f"names={seg.names_}")
    ModelTrainer.save({"segmenter": seg, "profile": profile}, ctx["dirs"]["models"] / "segments.joblib")
    coords, centers, var = seg.pca_2d(df)
    dump_json({
        "features": SEGMENT_FEATURES,
        "k_rule": f"argmax silhouette trong k ∈ {seg.k_allowed}",
        "k": seg.k_,
        "silhouette": float(chosen["silhouette"]),
        "silhouette_k2": float(k_table.loc[k_table["k"] == 2, "silhouette"].iloc[0]),
        "stability": stability,
        "names": seg.names_,
        "centers_z": seg.centers_z_.round(3).to_dict(orient="index"),
        "pca_variance_ratio": list(var),
    }, ctx["dirs"]["results"] / "segments_summary.json")

    viz = ctx["viz"]
    fig = viz.segments_k_selection(k_table)
    viz.save(fig, "segments_k_selection")
    plt.close(fig)
    fig = viz.segments_pca(coords, seg.labels_, centers, seg.names_, var)
    viz.save(fig, "segments_pca")
    plt.close(fig)
    fig = viz.segments_profile(seg.centers_z_, seg.names_)
    viz.save(fig, "segments_profile")
    plt.close(fig)
    return {"k": seg.k_, "silhouette": float(chosen["silhouette"]), "names": seg.names_}


STEP_FUNCS = {"baselines": step_baselines, "origin": step_origin, "audit": step_audit,
              "intervals": step_intervals, "segments": step_segments}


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

    full_df = df = DataLoader().load()
    if sample:
        df = df.sample(sample, random_state=config.RANDOM_STATE).reset_index(drop=True)
    train_df, test_df = DataLoader.split(df)
    ctx = {"full_df": full_df, "df": df, "train_df": train_df, "test_df": test_df, "bundles": bundles, "fast": fast,
           "dirs": dirs, "viz": Visualizer(dirs["figures"])}

    summary_path = dirs["results"] / "extend_summary.json"
    summary = load_json(summary_path)
    summary.update({"fast": fast, "sample": sample})
    summary.setdefault("steps", {})
    for step in only or STEPS:
        ts = time.perf_counter()
        result = STEP_FUNCS[step](ctx, log)
        summary["steps"][step] = result
        log(f"[{step}] done in {time.perf_counter() - ts:.1f}s")
    dump_json(summary, summary_path)
    log(f"[done] runtime {time.perf_counter() - t0:.1f}s")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extensions: baselines, origin check, leakage audit, intervals, segments.")
    parser.add_argument("--fast", action="store_true", help="fewer granularities (for tests)")
    parser.add_argument("--sample", type=int, default=None, help="use a random subset of N rows "
                                                                 "(must match the src.train run)")
    parser.add_argument("--out-dir", default=None, help="read models / write results under this folder")
    parser.add_argument("--only", choices=STEPS, nargs="+", default=None)
    args = parser.parse_args(argv)
    utf8_console()
    run(fast=args.fast, sample=args.sample, out_dir=args.out_dir, only=args.only)


if __name__ == "__main__":
    main()
