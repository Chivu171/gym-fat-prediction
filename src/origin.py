"""OriginChecker: đối chiếu 8757 dòng sinh thêm với 973 dòng gốc (nằm ở đầu file CSV).

Hai câu hỏi:
1. Dòng sinh thêm có phải bản sao có nhiễu của dòng gốc không? Nếu phải, bản sao nằm ở cả train lẫn test sẽ làm điểm
   số cao giả.
2. Bỏ hẳn dòng sinh thêm thì điểm số có đổi không?
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import config
from .audit import LeakageAuditor
from .baselines import GroupMeanRegressor
from .evaluator import Evaluator
from .preprocessor import Preprocessor


class OriginChecker:
    """So sánh phần gốc với phần sinh thêm. `df` phải là toàn bộ dữ liệu, giữ nguyên thứ tự dòng trong CSV."""

    def __init__(self, df: pd.DataFrame, n_original: int = config.N_ORIGINAL,
                 random_state: int = config.RANDOM_STATE):
        self.df = Preprocessor.add_bmi(df)
        self.n = n_original
        self.parts = {"original": slice(0, n_original), "generated": slice(n_original, None)}
        self.random_state = random_state
        self.numeric = list(config.NUMERIC_FEATURES)
        self.scaler = StandardScaler().fit(self.df[self.numeric])
        self.Z = self.scaler.transform(self.df[self.numeric])
        self.X, self.y = Preprocessor().get_xy(df, "fat")

    @staticmethod
    def _nearest(ref: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist, idx = NearestNeighbors(n_neighbors=1).fit(ref).kneighbors(query)
        return dist[:, 0], idx[:, 0]

    def value_ranges(self) -> dict:
        """Miền giá trị trong từng nhóm giới tính × mức, dòng trùng, và số dòng có nhịp tim TB > nhịp tim tối đa."""
        cols = [c for c in self.numeric if c != "bmi"] + [config.TARGET_FAT]
        limits = {p: self.df[s].groupby(["gender", "experience_level"])[cols].agg(["min", "max"])
                  for p, s in self.parts.items()}
        rows = pd.MultiIndex.from_frame(self.df)
        bad_bpm = self.df["avg_bpm"] > self.df["max_bpm"]
        return {
            "n_generated_equal_to_original": int(rows[self.n:].isin(rows[:self.n]).sum()),
            "same_min_max_by_gender_and_level": bool((limits["original"] == limits["generated"]).all().all()),
            "columns_compared": cols,
            "n_avg_bpm_above_max_bpm": {p: int(bad_bpm[s].sum()) for p, s in self.parts.items()},
        }

    def median_distances(self, n_repeats: int = 5, noise_levels=(0.05, 0.15, 0.3, 0.5)) -> dict:
        """Trung vị khoảng cách từ dòng sinh thêm tới dòng gốc gần nhất, so với tới 973 dòng sinh thêm bất kỳ.

        Bản sao phải nằm gần dòng gốc hơn hẳn. `if_noisy_copies` là đối chứng dương: khoảng cách đo được khi ta tự
        nhân bản dòng gốc rồi cộng nhiễu Gauss (σ = mức × độ lệch chuẩn của cột).
        """
        rng = np.random.default_rng(self.random_state)
        original, generated = self.Z[self.parts["original"]], self.Z[self.parts["generated"]]
        to_random = []
        for _ in range(n_repeats):
            order = rng.permutation(len(generated))
            dist, _ = self._nearest(generated[order[:self.n]], generated[order[self.n:]])
            to_random.append(float(np.median(dist)))
        cols = [c for c in self.numeric if c != "bmi"]
        copies = {}
        for level in noise_levels:
            fake = pd.concat([self.df[self.parts["original"]]] * 9, ignore_index=True)
            fake[cols] = fake[cols] + rng.normal(0, 1, (len(fake), len(cols))) * level * self.df[cols].std().to_numpy()
            fake_z = self.scaler.transform(Preprocessor.add_bmi(fake)[self.numeric])
            copies[f"{level:g}"] = float(np.median(self._nearest(original, fake_z)[0]))
        return {"to_nearest_original": float(np.median(self._nearest(original, generated)[0])),
                "to_nearest_random_generated": to_random, "if_noisy_copies": copies}

    def residual_corr(self) -> float:
        """Tương quan phần dư % mỡ (so với trung bình nhóm) giữa dòng sinh thêm và dòng gốc gần nhất.

        Nếu % mỡ của dòng gốc bị chép lại vào dòng sinh thêm thì tương quan này phải dương rõ.
        """
        resid = self.y.to_numpy() - GroupMeanRegressor().fit(self.X, self.y).predict(self.X)
        _, idx = self._nearest(self.Z[self.parts["original"]], self.Z[self.parts["generated"]])
        return float(np.corrcoef(resid[self.parts["generated"]], resid[idx])[0, 1])

    def scores(self, pipeline) -> dict:
        """Điểm % mỡ của mô hình đã chọn và của bảng tra 4 nhóm khi tách riêng hai phần dữ liệu."""
        X, y, parts = self.X, self.y, self.parts
        out = {"cv_original_only": {}, "train_generated_test_original": {}, "train_original_test_generated": {}}
        for name, model in (("model", pipeline), ("group_mean", GroupMeanRegressor())):
            out["cv_original_only"][name] = LeakageAuditor(random_state=self.random_state).cv_scores(
                model, X[parts["original"]], y[parts["original"]], "regression")
            for a, b in (("generated", "original"), ("original", "generated")):
                fitted = clone(model).fit(X[parts[a]], y[parts[a]])
                out[f"train_{a}_test_{b}"][name] = Evaluator().evaluate(fitted, X[parts[b]], y[parts[b]], "regression")
        return out

    def run(self, pipeline) -> dict:
        distances = self.median_distances()
        is_copy = distances["to_nearest_original"] < 0.8 * min(distances["to_nearest_random_generated"])
        return {
            "n_original": self.n, "n_generated": len(self.df) - self.n,
            **self.value_ranges(),
            "median_distance_from_generated": distances,
            "residual_corr_with_nearest_original": self.residual_corr(),
            "scores": self.scores(pipeline),
            "conclusion": ("dòng sinh thêm là bản sao có nhiễu của dòng gốc" if is_copy else
                           "dòng sinh thêm không phải bản sao có nhiễu nhỏ của dòng gốc"),
        }
