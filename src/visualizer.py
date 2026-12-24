"""Visualizer: vẽ biểu đồ EDA và biểu đồ kết quả mô hình (dùng chung cho notebook và script train)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config

LABELS_VI = {
    "age": "Tuổi",
    "gender": "Giới tính",
    "weight_kg": "Cân nặng (kg)",
    "height_m": "Chiều cao (m)",
    "max_bpm": "Nhịp tim tối đa (bpm)",
    "avg_bpm": "Nhịp tim TB (bpm)",
    "resting_bpm": "Nhịp tim nghỉ (bpm)",
    "session_duration_h": "Thời lượng buổi tập (giờ)",
    "calories_burned": "Calo tiêu hao",
    "workout_type": "Loại hình tập",
    "fat_percentage": "% mỡ cơ thể",
    "water_intake_l": "Lượng nước (lít)",
    "workout_frequency": "Tần suất (buổi/tuần)",
    "experience_level": "Mức kinh nghiệm",
    "bmi": "BMI",
}


class Visualizer:
    """Tạo và lưu các hình (PNG) vào thư mục `figures_dir`."""

    def __init__(self, figures_dir: str | Path = config.FIGURES_DIR, dpi: int = 120):
        self.figures_dir = Path(figures_dir)
        self.dpi = dpi
        # DejaVu Sans đi kèm matplotlib; để mặc định thì mỗi hệ điều hành chọn một phông, hình trông khác nhau
        sns.set_theme(style="whitegrid", palette="deep", font="DejaVu Sans")

    def save(self, fig, name: str) -> Path:
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        path = self.figures_dir / f"{name}.png"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        return path

    @staticmethod
    def label(col: str) -> str:
        return LABELS_VI.get(col, col)

    # ------------------------------------------------------------------ EDA
    def distributions(self, df: pd.DataFrame):
        cols = [c for c in df.select_dtypes("number").columns]
        n = len(cols)
        ncols = 4
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2 * nrows))
        for ax, col in zip(axes.flat, cols):
            sns.histplot(df[col], bins=30, kde=True, ax=ax, color="#4C72B0")
            ax.set_title(self.label(col))
            ax.set_xlabel("")
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.suptitle("Phân phối các biến số", fontsize=14, y=1.0)
        fig.tight_layout()
        return fig

    def categorical_counts(self, df: pd.DataFrame):
        cols = ["gender", "workout_type", "experience_level", "workout_frequency"]
        fig, axes = plt.subplots(1, len(cols), figsize=(16, 3.6))
        for ax, col in zip(axes, cols):
            counts = df[col].value_counts().sort_index()
            sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, color="#55A868")
            ax.set_title(self.label(col))
            ax.set_ylabel("Số hội viên")
            for i, v in enumerate(counts.values):
                ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        return fig

    def correlation_heatmap(self, df: pd.DataFrame):
        num = df.select_dtypes("number")
        corr = num.corr()
        fig, ax = plt.subplots(figsize=(11, 9))
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                    square=True, cbar_kws={"shrink": 0.7}, ax=ax, annot_kws={"size": 8},
                    xticklabels=[self.label(c) for c in corr.columns],
                    yticklabels=[self.label(c) for c in corr.index])
        ax.set_title("Ma trận tương quan Pearson")
        fig.tight_layout()
        return fig

    def box_by_group(self, df: pd.DataFrame, group: str, value: str = config.TARGET_FAT):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        order = sorted(df[group].unique())
        sns.boxplot(data=df, x=group, y=value, order=order, ax=ax, hue=group, legend=False,
                    palette="Set2")
        means = df.groupby(group)[value].mean()
        for i, g in enumerate(order):
            ax.text(i, means[g], f"TB {means[g]:.1f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold")
        ax.set_xlabel(self.label(group))
        ax.set_ylabel(self.label(value))
        ax.set_title(f"{self.label(value)} theo {self.label(group).lower()}")
        fig.tight_layout()
        return fig

    def crosstab_heatmap(self, df: pd.DataFrame, row: str = "experience_level",
                         col: str = "workout_frequency"):
        ct = pd.crosstab(df[row], df[col])
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel(self.label(col))
        ax.set_ylabel(self.label(row))
        ax.set_title(f"{self.label(row)} × {self.label(col)} (số hội viên)")
        fig.tight_layout()
        return fig

    def calories_scatter(self, df: pd.DataFrame, r2: float | None = None):
        x = df["session_duration_h"] * df["avg_bpm"]
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(x=x, y=df["calories_burned"], hue=df["gender"], s=8, alpha=0.4,
                        ax=ax, edgecolor=None)
        ax.set_xlabel("Thời lượng (giờ) × Nhịp tim TB (bpm)")
        ax.set_ylabel(self.label("calories_burned"))
        title = "Calo gần như tất định theo thời lượng × nhịp tim"
        if r2 is not None:
            title += f"\n(R² hồi quy tuyến tính = {r2:.3f})"
        ax.set_title(title)
        fig.tight_layout()
        return fig

    def pairplot_key(self, df: pd.DataFrame, n: int = 1500):
        cols = ["fat_percentage", "workout_frequency", "session_duration_h", "water_intake_l", "bmi"]
        sample = df.sample(min(n, len(df)), random_state=config.RANDOM_STATE)
        g = sns.pairplot(sample[cols + ["experience_level"]], hue="experience_level",
                         palette="viridis", plot_kws={"s": 8, "alpha": 0.5}, corner=True)
        g.figure.suptitle("Quan hệ giữa các biến chính (màu = mức kinh nghiệm)", y=1.01)
        return g.figure

    # ------------------------------------------------------------------ Kết quả mô hình
    def model_comparison(self, results: pd.DataFrame, kind: str):
        if kind == "regression":
            metrics = [("mae", "MAE (thấp hơn tốt hơn)"), ("rmse", "RMSE (thấp hơn tốt hơn)"),
                       ("r2", "R² (cao hơn tốt hơn)")]
        else:
            metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1")]
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
        for ax, (m, title) in zip(np.atleast_1d(axes), metrics):
            data = results.sort_values(f"cv_{m}_mean", ascending=(m in ("mae", "rmse")))
            ax.barh(data["model"], data[f"cv_{m}_mean"], xerr=data[f"cv_{m}_std"],
                    color="#4C72B0", capsize=3)
            ax.invert_yaxis()
            xmax = data[f"cv_{m}_mean"].max() * 1.15
            for i, v in enumerate(data[f"cv_{m}_mean"]):
                ax.text(xmax * 0.02, i, f"{v:.3f}", va="center", fontsize=9, color="white",
                        fontweight="bold")
            ax.set_title(title)
            ax.set_xlim(0, xmax)
        fig.suptitle("So sánh mô hình (5-fold CV trên tập train, mean ± std)", y=1.02)
        fig.tight_layout()
        return fig

    def pred_vs_actual(self, y_true, y_pred, title: str = ""):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_true, y_pred, s=8, alpha=0.4)
        lo, hi = float(min(np.min(y_true), np.min(y_pred))), float(max(np.max(y_true), np.max(y_pred)))
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="y = x")
        ax.set_xlabel("% mỡ thực tế")
        ax.set_ylabel("% mỡ dự đoán")
        ax.set_title(title or "Dự đoán vs thực tế (tập test)")
        ax.legend()
        fig.tight_layout()
        return fig

    def residuals(self, y_true, y_pred, title: str = ""):
        res = np.asarray(y_true) - np.asarray(y_pred)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].scatter(y_pred, res, s=8, alpha=0.4)
        axes[0].axhline(0, color="r", ls="--", lw=1)
        axes[0].set_xlabel("% mỡ dự đoán")
        axes[0].set_ylabel("Phần dư (thực tế − dự đoán)")
        axes[0].set_title("Phần dư theo giá trị dự đoán")
        sns.histplot(res, bins=40, kde=True, ax=axes[1])
        axes[1].set_xlabel("Phần dư")
        axes[1].set_title("Phân phối phần dư")
        fig.suptitle(title or "Phân tích phần dư (tập test)", y=1.02)
        fig.tight_layout()
        return fig

    def confusion_matrix(self, cm, labels, title: str = ""):
        cm = np.asarray(cm)
        pct = cm / cm.sum(axis=1, keepdims=True)
        annot = np.array([[f"{c}\n({p:.0%})" for c, p in zip(r1, r2)] for r1, r2 in zip(cm, pct)])
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Mức dự đoán")
        ax.set_ylabel("Mức thực tế")
        ax.set_title(title or "Ma trận nhầm lẫn (tập test)")
        fig.tight_layout()
        return fig

    def importance_bar(self, imp: pd.DataFrame, title: str, xlabel: str):
        imp = imp.sort_values("importance_mean")
        fig, ax = plt.subplots(figsize=(7, 0.4 * len(imp) + 1.2))
        ax.barh([self.label(f) for f in imp["feature"]], imp["importance_mean"],
                xerr=imp["importance_std"], color="#C44E52", capsize=3)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        fig.tight_layout()
        return fig

    def shap_summary(self, values, X_t: pd.DataFrame, names: list[str], title: str,
                     class_names: list[str] | None = None):
        """Hồi quy: beeswarm. Phân loại nhiều lớp: cột chồng mean |SHAP| theo từng lớp."""
        import shap

        if values.ndim == 2:
            shap.summary_plot(values, X_t, feature_names=[self.label(n) for n in names], show=False,
                              rng=config.RANDOM_STATE)
        else:
            per_class = [values[:, :, k] for k in range(values.shape[2])]
            shap.summary_plot(per_class, X_t, feature_names=[self.label(n) for n in names],
                              plot_type="bar", class_names=class_names, show=False)
        fig = plt.gcf()
        fig.suptitle(title, y=1.02)
        return fig

    # ------------------------------------------------------------------ Mở rộng: kiểm toán rò rỉ
    def audit_group_cv(self, table: pd.DataFrame):
        """KFold ngẫu nhiên vs CV theo nhóm ở nhiều độ mịn nhóm, cho cả hai bài toán (mean ± std)."""
        panels = [("fat", "mae", "% mỡ — MAE (thấp hơn tốt hơn)"),
                  ("exp", "f1_macro", "Mức kinh nghiệm — macro-F1 (cao hơn tốt hơn)")]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, (task, m, title) in zip(axes, panels):
            t = table[table["task"] == task].reset_index(drop=True)
            labels = ["Ngẫu nhiên" if s == "random" else f"Nhóm ({n})"
                      for s, n in zip(t["scheme"], t["n_groups"])]
            colors = ["#4C72B0" if s == "random" else "#DD8452" for s in t["scheme"]]
            ax.bar(labels, t[f"{m}_mean"], yerr=t[f"{m}_std"], color=colors, capsize=4)
            lo = (t[f"{m}_mean"] - 3 * t[f"{m}_std"]).min()
            hi = (t[f"{m}_mean"] + 3 * t[f"{m}_std"]).max()
            ax.set_ylim(lo, hi)
            for i, v in enumerate(t[f"{m}_mean"]):
                ax.text(i, lo + 0.04 * (hi - lo), f"{v:.3f}", ha="center", fontsize=9, color="white",
                        fontweight="bold")
            ax.set_title(f"{title}\n{t['model'].iloc[0]}")
            ax.tick_params(axis="x", rotation=20)
        fig.suptitle("CV ngẫu nhiên vs CV theo nhóm láng giềng (tập train, 5 fold)", y=1.02)
        fig.tight_layout()
        return fig

    def audit_positive_control(self, control: list[dict], real_random: float, real_grouped: float):
        """MAE KFold vs GroupKFold: dữ liệu thật so với đối chứng dương (bản sao ×10 nhân tạo)."""
        names = ["Dữ liệu thật"] + [f"Bản sao ×10\nnhiễu {c['noise_level']:g}σ" for c in control]
        rand = [real_random] + [c["mae_random"] for c in control]
        grp = [real_grouped] + [c["mae_grouped_kmeans"] for c in control]
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(x - 0.2, rand, 0.4, label="KFold ngẫu nhiên", color="#4C72B0")
        ax.bar(x + 0.2, grp, 0.4, label="GroupKFold (nhóm KMeans)", color="#DD8452")
        for i, (a, b) in enumerate(zip(rand, grp)):
            ax.text(i - 0.2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=9)
            ax.text(i + 0.2, b, f"{b:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, names)
        ax.set_ylabel("MAE % mỡ (5-fold CV)")
        ax.set_title("Đối chứng dương: quy trình phát hiện được rò rỉ khi rò rỉ thực sự có")
        ax.legend(loc="lower right")
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------ Mở rộng: khoảng dự đoán
    def interval_coverage(self, by_level: pd.DataFrame, overall: dict, alpha: float):
        """Độ phủ và độ rộng theo mức kinh nghiệm cho hai phương pháp, kèm đường mục tiêu 1 − α."""
        names = {"split": "Split conformal", "cqr": "CQR"}
        colors = {"split": "#4C72B0", "cqr": "#DD8452"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        levels = sorted(by_level["value"].unique())
        x = np.arange(len(levels) + 1)
        for j, method in enumerate(("split", "cqr")):
            t = by_level[by_level["method"] == method].set_index("value").loc[levels]
            cov = list(t["coverage"]) + [overall[f"{method}_app"]["coverage"]]
            wid = list(t["mean_width"]) + [overall[f"{method}_app"]["mean_width"]]
            off = -0.2 if j == 0 else 0.2
            axes[0].bar(x + off, cov, 0.4, color=colors[method], label=names[method])
            axes[1].bar(x + off, wid, 0.4, color=colors[method], label=names[method])
            for i, (c, w) in enumerate(zip(cov, wid)):
                axes[0].text(i + off, c, f"{c:.2f}", ha="center", va="bottom", fontsize=8)
                axes[1].text(i + off, w, f"{w:.1f}", ha="center", va="bottom", fontsize=8)
        ticks = [f"Mức {v}" for v in levels] + ["Tổng thể"]
        axes[0].axhline(1 - alpha, color="red", ls="--", lw=1, label=f"Mục tiêu {1 - alpha:.0%}")
        axes[0].set_ylim(0.6, 1.05)
        axes[0].set_ylabel("Độ phủ thực nghiệm (tập test)")
        axes[0].set_title("Độ phủ theo mức kinh nghiệm")
        axes[1].set_ylabel("Độ rộng trung bình (điểm %)")
        axes[1].set_title("Độ rộng khoảng theo mức kinh nghiệm")
        for ax in axes:
            ax.set_xticks(x, ticks)
            ax.legend(loc="lower right", fontsize=8)
        fig.suptitle(f"Khoảng dự đoán {1 - alpha:.0%} cho % mỡ: split conformal vs CQR", y=1.02)
        fig.tight_layout()
        return fig

    def interval_examples(self, y_true, point, lo, hi, method_label: str):
        """Một mẫu hội viên tập test, xếp theo dự đoán: khoảng, dự đoán điểm và giá trị thật."""
        order = np.argsort(point)
        y_true, point, lo, hi = (np.asarray(a)[order] for a in (y_true, point, lo, hi))
        covered = (y_true >= lo) & (y_true <= hi)
        x = np.arange(len(point))
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.vlines(x, lo, hi, color="#4C72B0", alpha=0.5, lw=4, label="Khoảng dự đoán 90 %")
        ax.scatter(x, point, color="#4C72B0", s=12, zorder=3, label="Dự đoán điểm")
        ax.scatter(x[covered], y_true[covered], color="#55A868", marker="x", s=25, zorder=4,
                   label="Thực tế (nằm trong khoảng)")
        ax.scatter(x[~covered], y_true[~covered], color="#C44E52", marker="x", s=40, zorder=4,
                   label="Thực tế (ngoài khoảng)")
        ax.set_xlabel("Hội viên tập test (xếp theo % mỡ dự đoán)")
        ax.set_ylabel("% mỡ cơ thể")
        ax.set_title(f"Ví dụ khoảng dự đoán — {method_label}")
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------ Mở rộng: phân khúc hội viên
    def segments_k_selection(self, table: pd.DataFrame):
        """Silhouette và inertia (elbow) theo k; đánh dấu miền k cho phép và k được chọn."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        allowed = table[table["allowed"]]
        axes[0].axvspan(allowed["k"].min() - 0.5, allowed["k"].max() + 0.5, color="#55A868", alpha=0.12,
                        label="Miền k cho phép")
        axes[0].plot(table["k"], table["silhouette"], "o-", color="#4C72B0", label="Hành vi + cơ thể (7 biến)")
        axes[0].plot(table["k"], table["silhouette_behaviour_only"], "s--", color="#8C8C8C",
                     label="Chỉ hành vi (3 biến) — để so sánh")
        chosen = table[table["chosen"]].iloc[0]
        axes[0].scatter([chosen["k"]], [chosen["silhouette"]], s=150, facecolors="none", edgecolors="red",
                        lw=2, zorder=5, label=f"k được chọn = {int(chosen['k'])}")
        axes[0].set_xlabel("k")
        axes[0].set_ylabel("Silhouette")
        axes[0].set_title("Silhouette theo k")
        axes[0].legend(fontsize=8)
        axes[1].plot(table["k"], table["inertia"], "o-", color="#C44E52")
        axes[1].axvline(chosen["k"], color="red", ls="--", lw=1)
        axes[1].set_xlabel("k")
        axes[1].set_ylabel("Inertia (tổng bình phương trong cụm)")
        axes[1].set_title("Phương pháp elbow")
        fig.suptitle("Chọn số phân khúc k cho KMeans", y=1.02)
        fig.tight_layout()
        return fig

    def segments_pca(self, coords: np.ndarray, labels: np.ndarray, centers: np.ndarray, names: list[str],
                     explained: np.ndarray, n: int = 3000):
        """Hội viên chiếu lên 2 thành phần chính, tô màu theo phân khúc, kèm tâm cụm."""
        rng = np.random.default_rng(config.RANDOM_STATE)
        idx = rng.choice(len(coords), min(n, len(coords)), replace=False)
        palette = sns.color_palette("deep", len(names))
        fig, ax = plt.subplots(figsize=(8, 6))
        for s, name in enumerate(names):
            m = labels[idx] == s
            ax.scatter(coords[idx][m, 0], coords[idx][m, 1], s=6, alpha=0.35, color=palette[s],
                       label=f"{name} ({(labels == s).mean():.0%})")
            ax.scatter(*centers[s], s=220, marker="X", color=palette[s], edgecolors="black", lw=1.2, zorder=5)
        ax.set_xlabel(f"PC1 ({explained[0]:.0%} phương sai)")
        ax.set_ylabel(f"PC2 ({explained[1]:.0%} phương sai)")
        ax.set_title("Phân khúc hội viên trên mặt phẳng PCA 2D (X = tâm cụm)")
        ax.legend(fontsize=8, markerscale=3, loc="best")
        fig.tight_layout()
        return fig

    def segments_profile(self, centers_z: pd.DataFrame, names: list[str]):
        """Heatmap z-score của tâm từng phân khúc."""
        data = centers_z.copy()
        data.index = names
        data.columns = [self.label(c) for c in data.columns]
        fig, ax = plt.subplots(figsize=(10, 0.7 * len(names) + 1.8))
        sns.heatmap(data, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1.5, vmax=1.5, ax=ax,
                    cbar_kws={"label": "z-score so với toàn bộ hội viên"})
        ax.set_title("Hồ sơ phân khúc: tâm cụm (z-score)")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        return fig
