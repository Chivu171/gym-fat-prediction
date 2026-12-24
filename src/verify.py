"""Đối chiếu từng con số trong report.md và README.md với kết quả vừa chạy: python -m src.verify

Với mỗi mục của báo cáo, chương trình dựng lại các dòng bảng và các cụm số từ `reports/results` (do `src.train` và
`src.extend` ghi ra), viết đúng kiểu của báo cáo (dấu phẩy thập phân, cùng số chữ số), rồi tìm trong đúng mục đó.
Số nào lệch thì in cả giá trị trong báo cáo lẫn giá trị vừa tính. Mã thoát: 0 nếu mọi số khớp, 1 nếu có số lệch.
"""

import argparse
import math
import re
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import config
from .data_loader import DataLoader
from .predictor import MemberPredictor
from .results import load_json, utf8_console

REPORT = config.ROOT_DIR / "report.md"
README = config.ROOT_DIR / "README.md"
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
GROUPS = ["Male|long", "Female|long", "Male|short", "Female|short"]


# ---------------------------------------------------------------------- viết số theo kiểu của báo cáo
def vn(x: float, n: int = 3) -> str:
    """2.3028 -> '2,303'; số âm dùng dấu trừ '−'; -0.0001 -> '0,000'."""
    text = f"{x:.{n}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace(".", ",").replace("-", "−")


def signed(x: float, n: int = 3) -> str:
    return vn(x, n) if x < 0 else "+" + vn(x, n)


def pm(row, key: str) -> str:
    """'trung bình ± độ lệch chuẩn' của một chỉ số CV."""
    return f"{vn(row[key + '_mean'])} ± {vn(row[key + '_std'])}"


def pct(x: float, n: int = 0) -> str:
    return f"{vn(100 * x, n)} %"


def params(d: dict) -> str:
    """Siêu tham số theo cách viết trong báo cáo: `max_depth=8, n_estimators=100`."""
    return "`" + ", ".join(f"{k.replace('estimator__', '')}={v}" for k, v in sorted(d.items())) + "`"


# ---------------------------------------------------------------------- nạp kết quả
def load_results(folder: Path) -> SimpleNamespace:
    folder = Path(folder)
    table = lambda name: pd.read_csv(folder / f"{name}.csv")  # noqa: E731
    df = DataLoader().load()
    train, _ = DataLoader.split(df)
    return SimpleNamespace(
        df=df, train=train,
        fat=table("fat_cv_results").set_index("model", drop=False),
        exp=table("exp_cv_results").set_index("model", drop=False),
        fat_test=load_json(folder / "fat_test_metrics.json"), exp_test=load_json(folder / "exp_test_metrics.json"),
        fat_perm=table("fat_permutation_importance").set_index("feature")["importance_mean"],
        exp_perm=table("exp_permutation_importance").set_index("feature")["importance_mean"],
        fat_shap=table("fat_shap_importance").set_index("feature")["mean_abs_shap"],
        best=load_json(folder / "best_params.json"), findings=load_json(folder / "findings.json"),
        base=load_json(folder / "baselines.json"), origin=load_json(folder / "origin_check.json"),
        audit=load_json(folder / "audit_summary.json"), audit_cv=table("audit_group_cv"),
        intervals=load_json(folder / "fat_intervals.json"), by_group=table("fat_intervals_by_group"),
        segments=load_json(folder / "segments_summary.json"), profile=table("segments_profile"),
        k_table=table("segments_k_selection").set_index("k"),
    )


# ---------------------------------------------------------------------- mỗi mục trả về (các dòng bảng, các cụm số)
def data_section(r):
    """2.1 và 2.2: đếm lại trực tiếp từ file dữ liệu."""
    df, o = r.df, r.origin
    levels, genders = df["experience_level"].value_counts(), df["gender"].value_counts()
    decimals = {"age": (0, 0), "weight_kg": (0, 1), "height_m": (2, 2), "max_bpm": (0, 0), "avg_bpm": (0, 0),
                "resting_bpm": (0, 0), "session_duration_h": (1, 1), "calories_burned": (0, 0),
                "water_intake_l": (1, 1), "workout_frequency": (0, 0), "bmi": (1, 1)}
    names = {v: k for k, v in config.COLUMN_RENAME.items()}
    ranges = [f"{vn(df[c].min(), a)}–{vn(df[c].max(), b)}" for c, (a, b) in decimals.items()]
    rows = [[names[c], text] for c, text in zip(decimals, ranges)]
    bad_bpm = o["n_avg_bpm_above_max_bpm"]
    phrases = [f"{len(df)} dòng × {len(config.RAW_COLUMNS)} cột", f"Có {sum(bad_bpm.values())} dòng",
               f"{levels[1]} / {levels[2]} / {levels[3]}", f"{genders['Male']} nam và {genders['Female']} nữ",
               f"{o['n_original']} dòng đầu chính là bộ gốc", f"{o['n_generated']} dòng còn lại là dòng sinh thêm",
               f"của {len(o['columns_compared'])} cột"]
    return rows, phrases


def eda_section(r):
    """2.3"""
    df, f = r.df, r.findings
    corr = df.select_dtypes("number").corr()[config.TARGET_FAT]
    rows = [[label, vn(corr[c], 2)] for label, c in (
        ("Mức kinh nghiệm", "experience_level"), ("Calo tiêu hao", "calories_burned"), ("Lượng nước", "water_intake_l"),
        ("Thời lượng buổi tập", "session_duration_h"), ("Tần suất", "workout_frequency"), ("Cân nặng", "weight_kg"))]
    rows += [[w, vn(m["fat_percentage"], 2), vn(m["calories_burned"], 1), vn(m["avg_bpm"], 1)]
             for w, m in f["workout_type"]["group_means"].items()]
    for level, x in f["experience_rules"]["ranges_by_level"].items():
        fat = "–".join(vn(x[k], 1).removesuffix(",0") for k in ("fat_min", "fat_max"))
        rows.append([level, f"{x['freq_min']:.0f}–{x['freq_max']:.0f}",
                     f"{vn(x['duration_min'], 2)}–{vn(x['duration_max'], 2)}", fat])
    by_gender = r.base["diagnostics"]["corr_weight_fat"]
    phrases = [f"nam {vn(by_gender['Male'], 2)}; nữ {signed(by_gender['Female'], 2)}",
               f"R² (5-fold CV) = {vn(f['calories']['r2_linear_duration_x_avg_bpm'])}",
               f"tuổi và giới tính đạt R² = {vn(f['calories']['r2_rf_duration_avg_bpm_age_gender'])}",
               f"chỉ đạt accuracy {vn(f['workout_type']['rf_accuracy'])}, "
               f"so với {vn(f['workout_type']['majority_accuracy'])}"]
    return rows, phrases


def ablation_section(r):
    """3.2"""
    a, lin = r.findings["ablation_random_forest"], r.findings["ablation_linear_fat"]
    names = {"main_features": "Đặc trưng chính", "plus_calories": "+ Calories",
             "plus_experience_level": "+ Experience_Level",
             "plus_calories_and_experience": "+ Calories + Experience_Level", "plus_fat_percentage": "+ Fat_Percentage",
             "body_only": "Chỉ đặc trưng cơ thể (tuổi, giới tính, cân nặng, chiều cao, BMI)"}
    rows = [["% mỡ", names[k], vn(x["mae"]), vn(x["r2"])] for k, x in a["fat"].items()]
    rows += [["Mức KN", names[k], vn(x["accuracy"]), vn(x["f1_macro"])] for k, x in a["exp"].items()]
    default = r.base["default_models_cv_all_rows"]["linear_with_experience_level"]
    return rows, [f"R² tăng từ {vn(lin['main_features']['r2'])} lên {vn(lin['plus_experience_level']['r2'])}",
                  f"mốc R² {vn(default['r2'])}"]


def split_section(r):
    """3.5"""
    return [], [f"train {r.fat_test['n_train']} dòng, test {r.fat_test['n_test']} dòng"]


FAT, EXP = ("mae", "rmse", "r2"), ("accuracy", "f1_macro")


def score_row(label, row, metrics) -> list[str]:
    return [label] + [pm(row, f"cv_{m}") for m in metrics] + [vn(row[f"test_{m}"]) for m in metrics]


def fat_section(r):
    """4.1"""
    lookup, best = r.base["rules"]["fat"]["group_mean"], r.fat_test["model"]
    rows = [score_row(m, row, FAT) for m, row in r.fat.iterrows()]
    rows.append(score_row("Để so sánh: bảng tra 4 nhóm (mục 4.3)", lookup, FAT))
    p, s = r.fat_perm, r.fat_shap
    rows += [[label, vn(p[c]), vn(s[c])] for label, c in (
        ("Thời lượng buổi tập", "session_duration_h"), ("Cân nặng", "weight_kg"), ("Lượng nước", "water_intake_l"),
        ("Nhịp tim TB", "avg_bpm"))]
    rows.append(["Giới tính", vn(p["gender"]), f"{vn(s['gender_Female'])} (Female) + {vn(s['gender_Male'])} (Male)"])
    v = r.base["diagnostics"]["vif"]
    gap = r.fat["cv_mae_mean"]
    r2 = r.fat[["cv_r2_mean", "test_r2"]].T.describe().loc[["min", "max"]]
    curved, linear = r2[["RandomForest", "XGBoost", "MLP", "KNN"]], r2[["LinearRegression", "Ridge"]]
    return rows, [f"R² {vn(curved.min().min(), 2)}–{vn(curved.max().max(), 2)} so với "
                  f"{vn(linear.min().min(), 2)}–{vn(linear.max().max(), 2)}",
                  f"Siêu tham số tốt nhất của {best}: {params(r.best['fat'][best])}",
                  f"chỉ hơn bảng tra 4 nhóm {vn(lookup['test_mae'] - r.fat_test['mae'], 2)} điểm MAE",
                  f"chênh lệch MAE CV {vn(gap['XGBoost'] - gap['RandomForest'])}",
                  f"alpha tối ưu = {vn(r.best['fat']['Ridge']['alpha'], 2)}",
                  f"VIF lần lượt là {v['weight_kg']:.0f}, {v['bmi']:.0f} và {v['height_m']:.0f}"]


def exp_section(r):
    """4.2"""
    rule, best = r.base["rules"]["exp"]["level_rule"], r.exp_test["model"]
    rows = [score_row(m, row, EXP) for m, row in r.exp.iterrows()]
    rows.append(score_row("Để so sánh: luật if-else (mục 4.3)", rule, EXP))
    rows += [[f"Mức {i}", *map(str, line)] for i, line in enumerate(r.exp_test["confusion_matrix"], 1)]
    p = r.exp_perm
    others = p.drop(["session_duration_h", "workout_frequency"]).max()
    cv, test = r.exp["cv_f1_macro_mean"], r.exp["test_f1_macro"]
    return rows, [f"Siêu tham số tốt nhất của {best}: {params(r.best['exp'][best])}",
                  f"(mức giảm macro-F1 {vn(p['session_duration_h'])}) và tần suất ({vn(p['workout_frequency'])})",
                  f"Các đặc trưng khác < {vn(math.ceil(others * 1000) / 1000)}",
                  f"accuracy {vn(rule['test_accuracy'])} trên tập test",
                  f"({vn(cv['RandomForest'])} so với {vn(cv['XGBoost'])})",
                  f"({vn(test['RandomForest'])} so với {vn(test['XGBoost'])})"]


def rules_section(r):
    """4.3"""
    b, rules = r.base, r.base["rules"]
    labels = {"Male|long": "Nam, buổi tập trên 1,5 giờ", "Female|long": "Nữ, buổi tập trên 1,5 giờ",
              "Male|short": "Nam, buổi tập không quá 1,5 giờ", "Female|short": "Nữ, buổi tập không quá 1,5 giờ"}
    rows = []
    for g in GROUPS:
        x = b["fat_bands"]["bands"][g]
        rows.append([labels[g], f"{x['size']:.0f}", f"{x['min']:.0f}–{x['max']:.0f}", vn(x["mean"], 1)])

    def fat_row(label, x):
        return [label, pm(x, "cv_mae"), vn(x["cv_r2_mean"]), vn(x["test_mae"]), vn(x["test_r2"])]

    fat, exp = r.fat.loc[r.fat_test["model"]], r.exp.loc[r.exp_test["model"]]
    rows += [fat_row("Luôn đoán trung bình chung", rules["fat"]["constant"]),
             fat_row("Bảng tra 4 nhóm", rules["fat"]["group_mean"]),
             fat_row('LinearRegression, thêm một cột "trên 1,5 giờ"', rules["fat"]["linear_plus_long_flag"]),
             fat_row(f"{fat['model']} (được chọn)", fat),
             score_row("Luôn đoán lớp đông nhất", rules["exp"]["constant"], EXP),
             score_row("Luật if-else", rules["exp"]["level_rule"], EXP),
             score_row(f"{exp['model']} (được chọn)", exp, EXP)]
    d = b["default_models_cv_all_rows"]
    lin, rf, clf = d["linear_with_experience_level"], d["random_forest_fat"], d["random_forest_level"]
    rows += [["LinearRegression, có thêm `Experience_Level`", f"R² {vn(lin['r2'])}, MAE {vn(lin['mae'])}"],
             ["RandomForest cho % mỡ", f"R² {vn(rf['r2'])}, MAE {vn(rf['mae'])}"],
             ["RandomForest cho mức kinh nghiệm", f"accuracy {vn(clf['accuracy'])}, macro-F1 {vn(clf['f1_macro'])}"]]
    o = r.origin["scores"]["cv_original_only"]
    return rows, [f"chỉ hơn bảng tra {vn(rules['fat']['group_mean']['test_mae'] - fat['test_mae'], 2)} điểm MAE",
                  f"({vn(o['group_mean']['mae_mean'])} so với {vn(o['model']['mae_mean'])}, mục 4.4)",
                  f"MAE ≈ {vn(b['fat_bands']['best_possible_mae'], 2)} và "
                  f"R² ≈ {vn(b['fat_bands']['best_possible_r2'], 2)}",
                  f"tăng từ {vn(r.fat.loc['LinearRegression', 'test_r2'])} lên "
                  f"{vn(rules['fat']['linear_plus_long_flag']['test_r2'])}"]


def leakage_section(r):
    """4.4"""
    o, a, s = r.origin, r.audit, r.origin["scores"]
    d = o["median_distance_from_generated"]
    near = d["to_nearest_random_generated"]
    rows = [["Dòng gốc gần nhất", vn(d["to_nearest_original"])],
            ["Dòng gần nhất trong 973 dòng sinh thêm bất kỳ (chọn 5 lần)", f"{vn(min(near))}–{vn(max(near))}"]]
    rows += [[f"Đối chứng: bản sao nhiễu {level.replace('.', ',')}σ", vn(x, 2)]
             for level, x in d["if_noisy_copies"].items()]
    cv, lookup = r.fat.loc[r.fat_test["model"]], r.base["rules"]["fat"]["group_mean"]
    only = s["cv_original_only"]
    rows += [["CV trên tập train (cả hai phần, 7784 dòng)", pm(cv, "cv_mae"), vn(cv["cv_r2_mean"]),
              pm(lookup, "cv_mae"), vn(lookup["cv_r2_mean"])],
             ["CV chỉ trên 973 dòng gốc", pm(only["model"], "mae"), vn(only["model"]["r2_mean"]),
              pm(only["group_mean"], "mae"), vn(only["group_mean"]["r2_mean"])]]
    for label, key in (("Train trên dòng sinh thêm, test trên dòng gốc", "train_generated_test_original"),
                       ("Train trên dòng gốc, test trên dòng sinh thêm", "train_original_test_generated")):
        m, g = s[key]["model"], s[key]["group_mean"]
        rows.append([label, vn(m["mae"]), vn(m["r2"]), vn(g["mae"]), vn(g["r2"])])
    for task, metric, label, name in (("fat", "mae", "% mỡ", "MAE"), ("exp", "f1_macro", "Mức KN", "macro-F1")):
        t, v = r.audit_cv[r.audit_cv["task"] == task], a["verdicts"][task]
        rows.append([f"{label} ({t['model'].iloc[0]})", name, *(pm(x, metric) for _, x in t.iterrows()),
                     f"Δ = {signed(v['delta'])} < {vn(v['random_fold_std'])} → {v['label']}"])
    fat = a["verdicts"]["fat"]
    rows.append(["Dữ liệu thật", "—", vn(fat["random"]), "—", vn(fat["grouped"]), signed(fat["delta"])])
    rows += [[f"Bản sao ×10, nhiễu {vn(c['noise_level'], 2)}σ", vn(c["ari_kmeans_vs_true"]), vn(c["mae_random"]),
              vn(c["mae_grouped_true"]), vn(c["mae_grouped_kmeans"]), signed(c["gap_kmeans"])]
             for c in a["positive_control"]]
    k, n, c = a["groups_by_exact_keys"], a["nearest_neighbour"], a["knn1_canary"]
    res = a["sibling_residual_correlation"]
    far = d["if_noisy_copies"]["0.5"]
    recovered = min(c["ari_kmeans_vs_true"] for c in a["positive_control"])
    return rows, [f"(ARI ≥ {vn(math.floor(recovered * 100) / 100, 2)})",
                  f"kém xa RandomForest ({vn(fat['random'], 2)})",
                  f"(trung vị {vn(far, 2)} so với {vn(d['to_nearest_original'], 2)})",
                  f"không tương quan (r = {vn(o['residual_corr_with_nearest_original'], 2)})",
                  f"{k['n_groups']} nhóm, trong đó {k['n_singletons']} nhóm chỉ có 1 dòng, "
                  f"nhóm lớn nhất có {k['max_size']} dòng",
                  f"d10/d9 = {vn(n['d10_over_d9'])}",
                  f"MAE {vn(c['mae_random'])} (ngẫu nhiên) → {vn(c['mae_grouped'])} (theo nhóm), "
                  f"tăng {pct(c['relative_increase'], 1)}",
                  f"r = {vn(res['r_nearest_neighbour'])} (cặp ngẫu nhiên: {vn(res['r_random_partner'])})"]


def interval_section(r):
    """4.5"""
    i, t = r.intervals, r.intervals["test"]

    def row(label, x):
        lo, hi = x["coverage_ci95"]
        return [label, vn(x["coverage"]), f"{vn(lo)}–{vn(hi)}", vn(x["mean_width"], 2), vn(x["median_width"], 2)]

    rows = [row("Split conformal (quanh RF train-proper, có bảo đảm)", t["split_raw"]),
            row("Split conformal (quanh RF chính, như app sẽ hiển thị)", t["split_app"]),
            row("CQR (app dùng)", t["cqr_app"])]
    names = {"1": "Mức 1", "2": "Mức 2", "3": "Mức 3", "Female": "Nữ", "Male": "Nam"}
    g = r.by_group.astype({"value": str}).set_index(["method", "value"])
    for value, name in names.items():
        x, y = g.loc[("split", value)], g.loc[("cqr", value)]
        rows.append([f"{name} (n = {x['n']})", vn(x["coverage"]), vn(x["mean_width"], 2), vn(y["coverage"]),
                     vn(y["mean_width"], 2)])
    std, sup = i["residual_std_calibration"], i["support_check"]
    lo, hi = sup["example_not_in_data"]["interval_if_shown"]
    kg = sup["ranges"]["Male|long"]["weight_kg"]
    low, high = g.loc[("split", "2"), "coverage"], g.loc[("split", "1"), "coverage"]
    top = g.loc[("cqr", "3")]
    ci = t["cqr_app"]["coverage_ci95"]
    return rows, [f"mức 1–2 bị phủ thiếu ({vn(min(low, high), 2)}–{vn(max(low, high), 2)})",
                  f"khoảng ở mức 3 hẹp còn {vn(top['mean_width'], 1)} điểm",
                  f"mức 3 bị phủ thiếu ({vn(top['coverage'])})",
                  f"của CQR là {vn(t['cqr_app']['coverage'])}, CI 95 % ({vn(ci[0])}–{vn(ci[1])})",
                  f"là {vn(std['duration_gt_1_5h'], 2)} ở nhóm buổi tập > 1,5 giờ",
                  f"so với {vn(std['duration_le_1_5h'], 2)} ở phần còn lại",
                  f"train-proper {i['n_train_proper']} dòng và calibration {i['n_calibration']} dòng",
                  f"Tỉ lệ đo được là {vn(i['hetero_ratio'], 2)}, nên app dùng {i['app_method'].upper()}",
                  f"giảm từ {vn(t['split_app']['mean_width'], 2)} xuống {vn(t['cqr_app']['mean_width'], 2)}",
                  f"không bị cắt chéo trên tập test ({i['quantile_crossings_test']} dòng)",
                  f"nặng {vn(kg[0], 1)}–{vn(kg[1], 1)} kg", f"còn {vn(lo, 1)}–{vn(hi, 1)} %",
                  f"{sup['n_test_flagged']}/{i['n_test']} dòng"]


def segment_section(r):
    """4.6"""
    k, s, st = r.k_table, r.segments, r.segments["stability"]
    rows = [["Silhouette (7 biến)", *map(vn, k["silhouette"])],
            ["Silhouette (chỉ 3 biến hành vi)", *map(vn, k["silhouette_behaviour_only"])]]
    for _, p in r.profile.iterrows():
        levels = " / ".join(pct(p[f"level_{i}_share"]) for i in config.EXP_LEVELS)
        rows.append([p["name"], pct(p["share"], 1), vn(p["workout_frequency"], 2), vn(p["session_duration_h"], 2),
                     vn(p["bmi"], 1), vn(p["water_intake_l"], 2), vn(p["fat_percentage_mean"], 1), levels,
                     pct(p["female_share"])])
    active, heavy, light = (r.profile.iloc[i] for i in (0, 1, 2))
    fat = "fat_percentage_mean"
    return rows, [f"là {vn(st['ari_mean'])} (thấp nhất {vn(st['ari_min'])})", f"silhouette ≈ {vn(s['silhouette'], 2)}",
                  f"giải thích {pct(s['pca_variance_ratio'][0])} + {pct(s['pca_variance_ratio'][1])} phương sai",
                  f"mức kinh nghiệm 3 ({pct(active['level_3_share'])}) và có % mỡ thấp nhất ({vn(active[fat], 1)} %)",
                  f"chủ yếu là nam ({pct(1 - heavy['female_share'])})",
                  f"({vn(heavy[fat], 1)} so với {vn(light[fat], 1)})"]


def app_examples(models_dir: Path) -> dict:
    """Ba lần dự đoán nêu ở mục 5.3, chạy bằng đúng các mô hình trong `models/`."""
    default = {"age": 30, "gender": "Male", "weight_kg": 70.0, "height_m": 1.70, "max_bpm": 180, "avg_bpm": 145,
               "resting_bpm": 62, "session_duration_h": 1.25, "water_intake_l": 2.5, "workout_frequency": 3,
               "workout_type": "Cardio"}
    active = {**default, "weight_kg": 85.0, "height_m": 1.75, "water_intake_l": 3.5, "workout_frequency": 4}
    predictor = MemberPredictor(models_dir)
    return {"default": predictor.predict(default), "short": predictor.predict({**active, "session_duration_h": 1.0}),
            "long": predictor.predict({**active, "session_duration_h": 1.8})}


def app_section(p: dict):
    """5.3"""
    d, short, long = p["default"], p["short"], p["long"]

    def interval(x):
        return f"{vn(x.fat_lo, 1)}–{vn(x.fat_hi, 1)} %"

    return [], [f"% mỡ ≈ {vn(d.fat_percentage, 1)} %, khoảng dự đoán 90 %: {interval(d)}",
                f"mức {d.experience_level} (xác suất {pct(d.probabilities[d.experience_level])}), BMI {vn(d.bmi, 1)}",
                f"giảm từ {vn(short.fat_percentage, 1)} % (khoảng {interval(short)}) "
                f"xuống {vn(long.fat_percentage, 1)} % (khoảng {interval(long)})",
                f"mức kinh nghiệm tăng từ {short.experience_level} lên {long.experience_level}"]


def conclusion_section(r):
    """8.1"""
    f, e, o = r.fat_test, r.exp_test, r.origin["scores"]["cv_original_only"]["model"]
    audit, t = r.audit["verdicts"]["fat"], r.intervals["test"]
    rules, level3 = r.base["rules"], r.by_group.query("method == 'cqr' and value == '3'")["mean_width"].iloc[0]
    return [], [f"dữ liệu cho phép (MAE ≈ {vn(r.base['fat_bands']['best_possible_mae'], 2)})",
                f"thích nghi: {vn(level3, 1)} điểm ở mức 3",
                f"{f['model']} đạt MAE {vn(f['mae'], 2)} điểm %, R² {vn(f['r2'])}",
                f"{e['model']} đạt accuracy {vn(e['accuracy'])}, macro-F1 {vn(e['f1_macro'])}",
                f"đạt MAE {vn(rules['fat']['group_mean']['test_mae'], 2)}",
                f"đạt accuracy {vn(rules['exp']['level_rule']['test_accuracy'])}",
                f"MAE vẫn là {vn(o['mae_mean'], 2)} ± {vn(o['mae_std'], 2)}",
                f"(MAE {vn(audit['random'])} → {vn(audit['grouped'])})",
                f"chênh lệch {signed(r.audit['positive_control'][0]['gap_kmeans'], 2)}",
                f"(độ phủ test {vn(t['split_raw']['coverage'])}, rộng {vn(t['split_raw']['mean_width'], 2)})",
                f"CQR ({vn(t['cqr_app']['coverage'])}, rộng TB {vn(t['cqr_app']['mean_width'], 2)}",
                f"ổn định ARI {vn(r.segments['stability']['ari_mean'])}",
                f"trùng {pct(r.profile['level_3_share'].max())} với mức 3",
                f"Silhouette {vn(r.segments['silhouette'])}"]


SECTIONS = [("2", "Dữ liệu", data_section), ("2.3", "Phân tích khám phá", eda_section),
            ("3.2", "Ablation đặc trưng", ablation_section), ("3.5", "Phép chia dữ liệu", split_section),
            ("4.1", "Hồi quy % mỡ", fat_section), ("4.2", "Mức kinh nghiệm", exp_section),
            ("4.3", "So với luật đơn giản", rules_section), ("4.4", "Dòng sinh thêm", leakage_section),
            ("4.5", "Khoảng dự đoán", interval_section), ("4.6", "Phân khúc", segment_section),
            ("8.1", "Kết luận", conclusion_section)]


# ---------------------------------------------------------------------- so khớp
def clean(text: str) -> str:
    """Bỏ ký hiệu in đậm/nghiêng và dấu ✅, gộp khoảng trắng."""
    return " ".join(text.replace("*", "").replace("✅", "").split())


def split_sections(markdown: str) -> dict[str, str]:
    """{'4.1': nội dung mục 4.1, ...}; mục cấp một ('2') gồm cả các mục con."""
    heads = [(m.start(), m.group(1)) for m in re.finditer(r"^#{2,3} (\d+(?:\.\d+)?)\.? ", markdown, re.M)]
    out = {}
    for i, (start, number) in enumerate(heads):
        later = [s for s, n in heads[i + 1:] if "." in number or "." not in n]
        out[number] = markdown[start:later[0] if later else len(markdown)]
    return out


def compare(text: str, rows: list[list[str]], phrases: list[str]) -> tuple[int, list[str]]:
    """Trả về (số con số đã kiểm tra, danh sách chỗ lệch)."""
    table = [[clean(c) for c in line.strip().strip("|").split("|")] for line in text.splitlines()
             if line.lstrip().startswith("|")]
    plain, errors, count = clean(text), [], 0
    for row in rows:
        count += sum(len(NUMBER.findall(cell)) for cell in row[1:])
        # cột đầu là nhãn; vài bảng có thêm cột mô tả ở giữa nên chỉ cần các ô xuất hiện đủ và đúng thứ tự
        candidates = [t for t in table if t[0] == row[0]]
        if any(_in_order(row, t) for t in candidates):
            continue
        closest = max(candidates, key=lambda t: len(set(t) & set(row)), default=None)
        errors.append(f"bảng, dòng '{row[0]}': kết quả là {row[1:]}, báo cáo ghi {closest and closest[1:]}")
    for phrase in phrases:
        count += len(NUMBER.findall(phrase))
        if phrase not in plain:
            errors.append(f"không thấy cụm '{phrase}'")
    return count, errors


def _in_order(row: list[str], cells: list[str]) -> bool:
    rest = iter(cells)
    return all(cell in rest for cell in row)


def readme_check(r):
    """README dùng dấu chấm thập phân, nên các ô và cụm số được đổi dấu phẩy thành dấu chấm trước khi so."""
    dot = lambda text: re.sub(r"(?<=\d),(?=\d)", ".", text)  # noqa: E731
    rows = [score_row(m, x, FAT) for m, x in r.fat.iterrows()] + [score_row(m, x, EXP) for m, x in r.exp.iterrows()]
    rows += [score_row("Để so sánh: bảng tra 4 nhóm", r.base["rules"]["fat"]["group_mean"], FAT),
             score_row("Để so sánh: luật if-else", r.base["rules"]["exp"]["level_rule"], EXP)]
    for task, metric, label in (("fat", "mae", "% mỡ, MAE"), ("exp", "f1_macro", "Mức KN, macro-F1")):
        t = r.audit_cv[r.audit_cv["task"] == task]
        rows.append([f"{label} ({t['model'].iloc[0]})", *(pm(x, metric) for _, x in t.iloc[[0, 1, 4]].iterrows())])
    g = r.by_group.astype({"value": str}).set_index(["method", "value"])
    for label, method, key in (("Split conformal", "split", "split_raw"), ("CQR (app)", "cqr", "cqr_app")):
        x, levels = r.intervals["test"][key], [g.loc[(method, v)] for v in ("1", "2", "3")]
        lo, hi = x["coverage_ci95"]
        rows.append([label, f"{vn(x['coverage'])} ({vn(lo)}–{vn(hi)})", vn(x["mean_width"], 2),
                     " / ".join(vn(v["coverage"]) for v in levels), vn(levels[2]["mean_width"], 2)])
    for _, p in r.profile.iterrows():
        rows.append([p["name"], pct(p["share"]), f"{vn(p['workout_frequency'], 2)} × {vn(p['session_duration_h'], 2)}",
                     vn(p["bmi"], 1), vn(p["water_intake_l"], 2), vn(p["fat_percentage_mean"], 1),
                     pct(p["level_3_share"]), pct(p["female_share"])])

    f, w, o = r.fat_test, r.findings["workout_type"], r.origin["scores"]["cv_original_only"]["model"]
    lookup, rule = r.base["rules"]["fat"]["group_mean"], r.base["rules"]["exp"]["level_rule"]
    calories, ablation = r.findings["calories"], r.findings["ablation_random_forest"]["fat"]
    corr, d = r.base["diagnostics"]["corr_weight_fat"], r.origin["median_distance_from_generated"]
    near, control, seg = d["to_nearest_random_generated"], r.audit["positive_control"][0], r.segments
    phrases = [f"R² = {vn(f['r2'])}, MAE = {vn(f['mae'], 2)} điểm %",
               f"R² = {vn(lookup['test_r2'])}, MAE = {vn(lookup['test_mae'], 2)}",
               f"cũng đạt {vn(rule['test_accuracy'])}",
               f"R² = {vn(calories['r2_linear_duration_x_avg_bpm'])}; thêm tuổi và giới tính thì "
               f"R² = {vn(calories['r2_rf_duration_avg_bpm_age_gender'])}",
               f"({vn(ablation['main_features']['r2'])} so với {vn(ablation['plus_calories']['r2'])})",
               f"accuracy {vn(w['rf_accuracy'])}, so với {vn(w['majority_accuracy'])}",
               f"(r = {vn(corr['Male'], 2)} ở nam, {signed(corr['Female'], 2)} ở nữ)",
               f"chỉ khoảng {vn(r.base['fat_bands']['best_possible_mae'], 2)}",
               f"R² test tăng từ {vn(r.fat.loc['LinearRegression', 'test_r2'])} lên "
               f"{vn(r.base['rules']['fat']['linear_plus_long_flag']['test_r2'])}",
               f"(trung vị {vn(d['to_nearest_original'])})", f"({vn(min(near))}–{vn(max(near))})",
               f"chỉ cách {vn(d['if_noisy_copies']['0.15'], 2)}",
               f"MAE {pm(o, 'mae')}, R² {vn(o['r2_mean'])}",
               f"cho MAE {vn(control['mae_random'])} (KFold) → {vn(control['mae_grouped_kmeans'])} (GroupKFold), "
               f"tức {signed(control['gap_kmeans'])}",
               f"khác phần còn lại {vn(r.intervals['hetero_ratio'], 2)} lần",
               f"{r.intervals['support_check']['n_test_flagged']}/{r.intervals['n_test']} dòng bị cảnh báo nhầm",
               f"(silhouette {vn(seg['silhouette'])}; k = 2 cho {vn(seg['silhouette_k2'])}",
               f"ARI {vn(seg['stability']['ari_mean'])}", f"trùng {pct(r.profile['level_3_share'].max())} với mức"]
    return [[dot(c) for c in row] for row in rows], [dot(p) for p in phrases]


def library_versions() -> list[str]:
    """Các thư viện có phiên bản khác requirements.txt."""
    wrong = []
    for line in (config.ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines():
        name, _, pinned = line.split("#")[0].strip().partition("==")
        if pinned:
            try:
                installed = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed = "chưa cài"
            if installed != pinned:
                wrong.append(f"{name}: requirements.txt ghi {pinned}, máy này: {installed}")
    return wrong


def run(out_dir: str | Path | None = None, log=print) -> int:
    """So báo cáo với kết quả trong `out_dir` (mặc định: reports/results và models). Trả về số chỗ lệch."""
    results = Path(out_dir) / "results" if out_dir else config.RESULTS_DIR
    models = Path(out_dir) / "models" if out_dir else config.MODELS_DIR
    r = load_results(results)
    sections = split_sections(REPORT.read_text(encoding="utf-8"))
    checks = [(f"report.md mục {n:<4} {title}", sections[n], *build(r)) for n, title, build in SECTIONS]
    if all((models / f"{name}.joblib").exists() for name in ("fat_best", "exp_best", "fat_interval")):
        checks.append((f"report.md mục {'5.3':<4} Ví dụ trong ứng dụng", sections["5.3"],
                       *app_section(app_examples(models))))
    else:
        log("Bỏ qua mục 5.3 vì chưa có mô hình: chạy `python -m src.train` rồi `python -m src.extend` trước.")
    checks.append(("README.md", README.read_text(encoding="utf-8"), *readme_check(r)))

    total = wrong = 0
    for title, text, rows, phrases in checks:
        count, errors = compare(text, rows, phrases)
        total, wrong = total + count, wrong + len(errors)
        log(f"{title:<48} {count:>4} số  {'KHỚP' if not errors else f'LỆCH {len(errors)} chỗ'}")
        for e in errors:
            log(f"    - {e}")
    for line in library_versions():
        log(f"Cảnh báo phiên bản thư viện, {line}")
    log(f"KẾT LUẬN: {total} con số đã đối chiếu, " + ("tất cả đều khớp." if not wrong else f"{wrong} chỗ lệch."))
    return wrong


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare every number in report.md / README.md with the results.")
    parser.add_argument("--out-dir", default=None, help="read results/ and models/ under this folder")
    args = parser.parse_args(argv)
    utf8_console()
    sys.exit(1 if run(args.out_dir) else 0)


if __name__ == "__main__":
    main()
