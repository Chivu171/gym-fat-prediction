"""MemberSegmenter: phân khúc hội viên bằng KMeans trên đặc trưng hành vi + cơ thể đã chuẩn hóa.

- Không dùng biến mục tiêu (% mỡ, mức kinh nghiệm), giới tính hay loại hình tập để phân cụm; các cột này chỉ dùng
  để MÔ TẢ hồ sơ từng phân khúc.
- k được chọn theo quy tắc đặt trước: argmax silhouette trong k = 3..6 (k = 2 bị loại vì vô dụng với phòng gym).
- Tên tiếng Việt sinh tất định từ z-score của tâm cụm (xem `name_segments`), nên dùng được với mọi k và kiểm thử
  được.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .preprocessor import Preprocessor

SEGMENT_FEATURES = ["age", "bmi", "workout_frequency", "session_duration_h", "avg_bpm", "resting_bpm",
                    "water_intake_l"]
BEHAVIOUR_ONLY = ["workout_frequency", "session_duration_h", "water_intake_l"]
ACTIVITY = ["workout_frequency", "session_duration_h"]
# (đặc trưng, tên khi z cao, tên khi z thấp) — dùng để thêm "đặc điểm phụ" vào tên phân khúc
QUALIFIERS = {
    "age": ("lớn tuổi", "trẻ tuổi"),
    "bmi": ("BMI cao", "BMI thấp"),
    "water_intake_l": ("uống nhiều nước", "uống ít nước"),
    "avg_bpm": ("nhịp tim khi tập cao", "nhịp tim khi tập thấp"),
    "resting_bpm": ("nhịp tim nghỉ cao", "nhịp tim nghỉ thấp"),
}
BASE_NAMES = ("Người mới, ít tập", "Tập đều, mức vừa", "Tập chăm, buổi dài")


class MemberSegmenter:
    """Chọn k, phân cụm, đặt tên và lập bảng hồ sơ phân khúc."""

    def __init__(self, k_range=range(2, 9), k_allowed=range(3, 7), n_init: int = 10,
                 silhouette_sample: int = 4000, random_state: int = config.RANDOM_STATE):
        self.k_range = list(k_range)
        self.k_allowed = list(k_allowed)
        self.n_init = n_init
        self.silhouette_sample = silhouette_sample
        self.random_state = random_state

    @staticmethod
    def features(df: pd.DataFrame, cols: list[str] = SEGMENT_FEATURES) -> pd.DataFrame:
        return Preprocessor.add_bmi(df)[cols]

    def _pipeline(self, k: int, seed: int | None = None) -> Pipeline:
        seed = self.random_state if seed is None else seed
        return Pipeline([("scale", StandardScaler()),
                         ("kmeans", KMeans(k, n_init=self.n_init, random_state=seed))])

    def _silhouette(self, Z: np.ndarray, labels: np.ndarray) -> float:
        n = min(self.silhouette_sample, len(Z))
        return float(silhouette_score(Z, labels, sample_size=n, random_state=self.random_state))

    # ------------------------------------------------------------------ chọn k
    def select_k(self, df: pd.DataFrame) -> pd.DataFrame:
        """Silhouette + inertia (elbow) cho mọi k; thêm silhouette của tập 'chỉ hành vi' để so sánh."""
        Z = StandardScaler().fit_transform(self.features(df))
        Zb = StandardScaler().fit_transform(self.features(df, BEHAVIOUR_ONLY))
        rows = []
        for k in self.k_range:
            km = KMeans(k, n_init=self.n_init, random_state=self.random_state).fit(Z)
            kb = KMeans(k, n_init=self.n_init, random_state=self.random_state).fit(Zb)
            rows.append({"k": k, "silhouette": self._silhouette(Z, km.labels_), "inertia": float(km.inertia_),
                         "allowed": k in self.k_allowed,
                         "silhouette_behaviour_only": self._silhouette(Zb, kb.labels_)})
        table = pd.DataFrame(rows)
        allowed = table[table["allowed"]]
        self.k_ = int(allowed.loc[allowed["silhouette"].idxmax(), "k"])
        table["chosen"] = table["k"] == self.k_
        return table

    # ------------------------------------------------------------------ fit + đặt tên
    def fit(self, df: pd.DataFrame, k: int | None = None) -> "MemberSegmenter":
        self.k_ = k or getattr(self, "k_", None) or self.k_allowed[0]
        X = self.features(df)
        self.pipeline_ = self._pipeline(self.k_).fit(X)
        self.labels_ = self.pipeline_.predict(X)
        centers = self.pipeline_.named_steps["kmeans"].cluster_centers_  # đã ở thang z-score
        self.centers_z_ = pd.DataFrame(centers, columns=SEGMENT_FEATURES)
        self.names_ = self.name_segments(self.centers_z_)
        return self

    @staticmethod
    def name_segments(centers_z: pd.DataFrame, threshold: float = 0.5) -> list[str]:
        """Tên = tên gốc theo mức hoạt động + đặc điểm phụ mạnh nhất (|z| ≥ `threshold`).

        Mức hoạt động = TB(z tần suất, z thời lượng): ≤ −threshold -> "Người mới, ít tập",
        ≥ threshold -> "Tập chăm, buổi dài", còn lại "Tập đều, mức vừa". Dùng ngưỡng tuyệt đối (không xếp hạng)
        để không gọi một cụm là "người mới" chỉ vì nó kém hoạt động hơn cụm khác một chút.
        """
        activity = centers_z[ACTIVITY].mean(axis=1)
        base = {i: BASE_NAMES[0] if a <= -threshold else BASE_NAMES[2] if a >= threshold else BASE_NAMES[1]
                for i, a in activity.items()}
        # đặc điểm phụ của từng cụm, xếp theo |z| giảm dần
        quals = {}
        for i, row in centers_z.iterrows():
            z = row[list(QUALIFIERS)]
            ranked = z.abs().sort_values(ascending=False)
            quals[i] = [QUALIFIERS[c][0 if z[c] > 0 else 1] for c in ranked.index if abs(z[c]) >= threshold]
        used = {i: 1 if quals[i] else 0 for i in centers_z.index}

        def make(i):
            q = quals[i][:used[i]]
            return base[i] + (f" ({', '.join(q)})" if q else "")

        names = {i: make(i) for i in centers_z.index}
        # tên trùng: thêm đặc điểm phụ tiếp theo, cuối cùng mới thêm số thứ tự nhóm
        for _ in range(len(QUALIFIERS)):
            dup = [i for i in names if list(names.values()).count(names[i]) > 1]
            if not dup:
                break
            for i in dup:
                if used[i] < len(quals[i]):
                    used[i] += 1
                names = {j: make(j) for j in centers_z.index}
        seen = {}
        for i in centers_z.index:
            if list(names.values()).count(names[i]) > 1:
                seen[names[i]] = seen.get(names[i], 0) + 1
                names[i] = f"{names[i]} (nhóm {seen[names[i]]})"
        return [names[i] for i in centers_z.index]

    def stability(self, df: pd.DataFrame, seeds=(0, 1, 2, 3, 4)) -> dict:
        """ARI trung bình giữa các cặp lời giải KMeans với seed khác nhau (ở k đã chọn)."""
        X = self.features(df)
        labels = [self._pipeline(self.k_, seed).fit_predict(X) for seed in seeds]
        aris = [adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]
        return {"seeds": list(seeds), "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris))}

    # ------------------------------------------------------------------ mô tả + dự đoán
    def profile(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bảng hồ sơ: cỡ, tỉ lệ, trung bình đặc trưng, % mỡ TB, phân bố mức 1/2/3, % nữ, loại hình phổ biến."""
        d = Preprocessor.add_bmi(df).assign(segment=self.labels_)
        rows = []
        for s, g in d.groupby("segment"):
            row = {"segment": int(s), "name": self.names_[s], "n": len(g), "share": len(g) / len(d)}
            row.update({f: float(g[f].mean()) for f in SEGMENT_FEATURES})
            row["fat_percentage_mean"] = float(g[config.TARGET_FAT].mean())
            for lvl in config.EXP_LEVELS:
                row[f"level_{lvl}_share"] = float((g[config.TARGET_EXP] == lvl).mean())
            row["female_share"] = float((g["gender"] == "Female").mean())
            row["top_workout_type"] = g["workout_type"].mode().iloc[0]
            rows.append(row)
        return pd.DataFrame(rows)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline_.predict(self.features(df))

    def pca_2d(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Chiếu dữ liệu và tâm cụm (thang chuẩn hóa) xuống 2 thành phần chính."""
        Z = self.pipeline_.named_steps["scale"].transform(self.features(df))
        pca = PCA(2, random_state=self.random_state).fit(Z)
        return pca.transform(Z), pca.transform(self.centers_z_.values), pca.explained_variance_ratio_
