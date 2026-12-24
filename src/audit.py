"""LeakageAuditor: 8757 dòng sinh thêm có làm điểm số cao giả không?

Nếu các dòng sinh thêm là bản sao có nhiễu của 973 dòng gốc, KFold ngẫu nhiên đặt các bản sao của cùng một dòng gốc
vào cả train và validation, làm điểm CV bị thổi phồng. Cách kiểm tra ở đây không cần biết dòng nào là dòng gốc: dựng
các nhóm láng giềng bằng KMeans trong từng ô Gender × Workout_Type rồi so sánh KFold với GroupKFold theo các nhóm đó.
Một đối chứng dương (bản sao ×10 nhân tạo có nhiễu) chứng minh quy trình phát hiện được rò rỉ khi rò rỉ thực sự có.
Phần đối chiếu trực tiếp với 973 dòng gốc nằm ở `origin.py`.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import (GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .model_trainer import CLASSIFICATION_SCORING, REGRESSION_SCORING
from .preprocessor import Preprocessor

KEY_COLUMNS = ["age", "gender", "workout_type", "max_bpm", "resting_bpm"]


class LeakageAuditor:
    """Dựng nhóm dòng gần trùng và so sánh CV ngẫu nhiên với CV theo nhóm."""

    def __init__(self, n_splits: int = config.CV_FOLDS, random_state: int = config.RANDOM_STATE,
                 n_jobs: int = -1):
        self.n_splits = n_splits
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.numeric = list(config.NUMERIC_FEATURES)

    # ------------------------------------------------------------------ dựng nhóm
    def _scaled(self, df: pd.DataFrame) -> np.ndarray:
        X = Preprocessor.add_bmi(df)[self.numeric]
        return StandardScaler().fit_transform(X)

    def build_groups(self, df: pd.DataFrame, n_groups: int) -> np.ndarray:
        """KMeans trong từng ô Gender × Workout_Type; tổng số cụm ≈ `n_groups`, chia theo kích thước ô.

        Chỉ dùng 10 input số đã chuẩn hóa (không dùng biến mục tiêu): rò rỉ là chuyện input gần trùng.
        """
        Z = self._scaled(df)
        cells = df.groupby(["gender", "workout_type"]).indices
        n = len(df)
        groups = np.empty(n, dtype=int)
        offset = 0
        for _, idx in sorted(cells.items()):
            k = int(np.clip(round(n_groups * len(idx) / n), 1, len(idx)))
            if k == 1:
                labels = np.zeros(len(idx), dtype=int)
            else:
                labels = KMeans(k, n_init=3, random_state=self.random_state).fit_predict(Z[idx])
            groups[idx] = labels + offset
            offset += k
        return groups

    @staticmethod
    def key_group_stats(df: pd.DataFrame, keys: list[str] = KEY_COLUMNS) -> dict:
        """Nhóm theo khóa trùng khớp tuyệt đối: đếm số nhóm và kích thước."""
        sizes = df.groupby(keys).size()
        return {
            "keys": keys,
            "n_groups": int(len(sizes)),
            "n_singletons": int((sizes == 1).sum()),
            "max_size": int(sizes.max()),
            "size_counts": {str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
        }

    def nn_stats(self, df: pd.DataFrame, max_k: int = 15, n_ref: int | None = None) -> dict:
        """Khoảng cách tới láng giềng thứ k (k = 1..max_k) trong không gian input chuẩn hóa.

        Nếu dữ liệu là bản sao ×10, đường cong phải có bước nhảy sau k = 9 (hết anh em). `density_ratio`
        so 1-NN trên toàn bộ dữ liệu với 1-NN trên mẫu con cỡ n/10; tỉ lệ này chỉ mô tả mật độ, không chứng minh
        được dữ liệu có bản sao hay không.
        """
        Z = self._scaled(df)
        k = min(max_k, len(df) - 1)
        dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
        med = np.median(dist[:, 1:], axis=0)
        rng = np.random.default_rng(self.random_state)
        n_ref = n_ref or max(len(df) // 10, 20)
        sub = Z[rng.choice(len(Z), n_ref, replace=False)]
        d_sub, _ = NearestNeighbors(n_neighbors=2).fit(sub).kneighbors(sub)
        out = {"median_knn_distance": [float(v) for v in med],
               "nn1_full": float(med[0]), "nn1_subsample": float(np.median(d_sub[:, 1])),
               "n_subsample": int(n_ref)}
        out["density_ratio"] = out["nn1_subsample"] / out["nn1_full"]
        if k >= 10:
            out["d10_over_d9"] = float(med[9] / med[8])
        return out

    # ------------------------------------------------------------------ so sánh CV
    def _splitters(self, kind: str):
        rs = self.random_state
        if kind == "regression":
            return KFold(self.n_splits, shuffle=True, random_state=rs), GroupKFold(self.n_splits)
        return (StratifiedKFold(self.n_splits, shuffle=True, random_state=rs),
                StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=rs))

    def cv_scores(self, pipeline, X, y, kind: str, groups=None) -> dict:
        """CV với mô hình đã chọn (clone, giữ siêu tham số đã tinh chỉnh); groups=None nghĩa là CV ngẫu nhiên."""
        scoring = REGRESSION_SCORING if kind == "regression" else CLASSIFICATION_SCORING
        random_cv, group_cv = self._splitters(kind)
        cv = random_cv if groups is None else group_cv
        out = cross_validate(clone(pipeline), X, y, groups=groups, cv=cv, scoring=scoring,
                             n_jobs=self.n_jobs)
        res = {}
        for m in scoring:
            vals = out[f"test_{m}"] * (-1 if m in ("mae", "rmse") else 1)
            res[f"{m}_mean"], res[f"{m}_std"] = float(vals.mean()), float(vals.std())
        return res

    def compare(self, pipeline, X, y, kind: str, groupings: dict[int, np.ndarray]) -> pd.DataFrame:
        """Một dòng cho CV ngẫu nhiên + một dòng cho mỗi độ mịn nhóm."""
        rows = [{"scheme": "random", "n_groups": len(X), **self.cv_scores(pipeline, X, y, kind)}]
        for n_groups, groups in groupings.items():
            rows.append({"scheme": "grouped", "n_groups": int(len(np.unique(groups))),
                         "n_groups_target": int(n_groups),
                         **self.cv_scores(pipeline, X, y, kind, groups)})
        return pd.DataFrame(rows)

    @staticmethod
    def verdict(table: pd.DataFrame, metric: str) -> dict:
        """Quy tắc định trước: |Δ| < độ lệch chuẩn giữa các fold của CV ngẫu nhiên -> 'không đáng kể'."""
        rand = table[table["scheme"] == "random"].iloc[0]
        finest = table[table["scheme"] == "grouped"].iloc[0]
        delta = float(finest[f"{metric}_mean"] - rand[f"{metric}_mean"])
        std = float(rand[f"{metric}_std"])
        worse = delta > 0 if metric in ("mae", "rmse") else delta < 0
        significant = abs(delta) >= std
        return {
            "metric": metric,
            "random": float(rand[f"{metric}_mean"]),
            "grouped": float(finest[f"{metric}_mean"]),
            "n_groups": int(finest["n_groups"]),
            "delta": delta,
            "random_fold_std": std,
            "significant": bool(significant),
            "label": ("giảm đáng kể" if worse else "tăng đáng kể") if significant else "không đáng kể",
        }

    # ------------------------------------------------------------------ các lăng kính phụ
    def knn_canary(self, X, y, groups) -> dict:
        """KNN k=1 là mô hình 'học thuộc' giỏi nhất: nếu có bản sao gần trùng, nó gần hoàn hảo trên KFold."""
        pipe = Pipeline([("prep", Preprocessor().build_transformer()),
                         ("model", KNeighborsRegressor(n_neighbors=1))])
        rand = self.cv_scores(pipe, X, y, "regression")
        grp = self.cv_scores(pipe, X, y, "regression", groups)
        return {"mae_random": rand["mae_mean"], "mae_grouped": grp["mae_mean"],
                "relative_increase": grp["mae_mean"] / rand["mae_mean"] - 1}

    def sibling_residual_corr(self, pipeline, X, y) -> dict:
        """Tương quan giữa phần dư out-of-fold của một dòng và của láng giềng gần nhất (về input).

        Nếu anh em chia sẻ "nhiễu" của dòng gốc, tương quan này phải dương rõ; so với một cặp ngẫu nhiên.
        """
        random_cv, _ = self._splitters("regression")
        oof = cross_val_predict(clone(pipeline), X, y, cv=random_cv, n_jobs=self.n_jobs)
        res = np.asarray(y) - oof
        Z = StandardScaler().fit_transform(X[self.numeric])
        _, idx = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
        rng = np.random.default_rng(self.random_state)
        partner = rng.permutation(len(res))
        return {"r_nearest_neighbour": float(np.corrcoef(res, res[idx[:, 1]])[0, 1]),
                "r_random_partner": float(np.corrcoef(res, res[partner])[0, 1])}

    def positive_control(self, df: pd.DataFrame, pipeline, n_originals: int,
                         noise_levels=(0.05, 0.15)) -> list[dict]:
        """Đối chứng dương: lấy `n_originals` dòng thật, nhân ×10, cộng nhiễu Gauss (σ = mức × std cột)
        vào mọi cột số và cả % mỡ; rồi đo KFold vs GroupKFold (nhóm thật và nhóm KMeans)."""
        rng = np.random.default_rng(self.random_state)
        base = df.sample(min(n_originals, len(df)), random_state=self.random_state).reset_index(drop=True)
        cols = [c for c in config.NUMERIC_FEATURES if c != "bmi"] + [config.TARGET_FAT]
        stds = base[cols].std()
        out = []
        for level in noise_levels:
            synth = base.loc[base.index.repeat(10)].reset_index(drop=True)
            true_groups = np.repeat(np.arange(len(base)), 10)
            synth[cols] = synth[cols] + rng.normal(0, 1, (len(synth), len(cols))) * (level * stds.values)
            X, y = Preprocessor().get_xy(synth, "fat")
            km_groups = self.build_groups(synth, len(base))
            rand = self.cv_scores(pipeline, X, y, "regression")
            true = self.cv_scores(pipeline, X, y, "regression", true_groups)
            km = self.cv_scores(pipeline, X, y, "regression", km_groups)
            out.append({
                "noise_level": level,
                "n_rows": len(synth),
                "ari_kmeans_vs_true": float(adjusted_rand_score(true_groups, km_groups)),
                "mae_random": rand["mae_mean"],
                "mae_grouped_true": true["mae_mean"],
                "mae_grouped_kmeans": km["mae_mean"],
                "gap_kmeans": km["mae_mean"] - rand["mae_mean"],
            })
        return out
