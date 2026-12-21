"""FatIntervalModel: khoảng dự đoán 90 % cho % mỡ bằng conformal prediction.

Hai phương pháp, cùng α = 0,10 và cùng cách chia: tập train được chia tiếp 75/25 thành train-proper (fit mô hình)
và calibration (tính lượng tử conformal); tập test chỉ dùng để đánh giá.
- `split`: split conformal quanh RandomForest đã chọn, điểm số = |y − ŷ| (Lei et al., 2018). Độ rộng cố định.
- `cqr`: conformalized quantile regression với hai GradientBoostingRegressor(loss="quantile") ở mức 5 % và 95 %,
  điểm số = max(L − y, y − H) (Romano et al., 2019). Độ rộng thay đổi theo từng hội viên.
Phương pháp dùng trong app được chọn bằng một quy tắc CHỈ dùng dữ liệu train (không nhìn tập test).
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import config
from .preprocessor import Preprocessor

METHODS = ("split", "cqr")
METHOD_LABELS = {"split": "Split conformal (RandomForest)", "cqr": "CQR (GradientBoosting quantile)"}


def conformal_quantile(scores, alpha: float) -> float:
    """Lượng tử hữu hạn mẫu: giá trị nhỏ thứ ⌈(n+1)(1−α)⌉ của điểm số calibration."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.inf if k > n else scores[k - 1])


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson 95 % cho một tỉ lệ (dùng cho độ phủ thực nghiệm)."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(center - half), float(center + half)


class FatIntervalModel:
    """Khoảng dự đoán (1 − α) cho % mỡ: split conformal và CQR, kèm quy tắc chọn phương pháp cho app."""

    def __init__(self, alpha: float = 0.10, calib_size: float = 0.25, fast: bool = False,
                 hetero_threshold: float = 1.25, random_state: int = config.RANDOM_STATE):
        self.alpha = alpha
        self.calib_size = calib_size
        self.fast = fast
        self.hetero_threshold = hetero_threshold
        self.random_state = random_state

    def _quantile_pipeline(self, q: float) -> Pipeline:
        # Siêu tham số cố định, không tinh chỉnh (nêu trong phần hạn chế)
        gbr = GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=100 if self.fast else 300,
                                        max_depth=3, learning_rate=0.05, random_state=self.random_state)
        return Pipeline([("prep", Preprocessor().build_transformer()), ("model", gbr)])

    def fit(self, X: pd.DataFrame, y: pd.Series, point_pipeline) -> "FatIntervalModel":
        """Fit trên train-proper, tính lượng tử conformal trên calibration (cả hai đều thuộc tập train)."""
        X_fit, X_cal, y_fit, y_cal = train_test_split(X, y, test_size=self.calib_size,
                                                      random_state=self.random_state)
        self.n_fit_, self.n_cal_ = len(X_fit), len(X_cal)
        # (A) split conformal quanh mô hình điểm đã chọn (clone, giữ siêu tham số đã tinh chỉnh)
        self.point_ = clone(point_pipeline).fit(X_fit, y_fit)
        resid = np.asarray(y_cal) - self.point_.predict(X_cal)
        self.q_split_ = conformal_quantile(np.abs(resid), self.alpha)
        # (B) CQR
        self.lower_ = self._quantile_pipeline(self.alpha / 2).fit(X_fit, y_fit)
        self.upper_ = self._quantile_pipeline(1 - self.alpha / 2).fit(X_fit, y_fit)
        lo, hi = self.lower_.predict(X_cal), self.upper_.predict(X_cal)
        self.q_cqr_ = conformal_quantile(np.maximum(lo - y_cal, y_cal - hi), self.alpha)
        # Quy tắc chọn cho app (chỉ dùng calibration): phần dư có thay đổi theo nhóm thời lượng > 1,5 giờ không?
        long = np.asarray(X_cal["session_duration_h"] > 1.5)
        stds = [float(np.std(resid[long])), float(np.std(resid[~long]))]
        self.hetero_ratio_ = max(stds) / min(stds) if min(stds) > 0 else float("inf")
        self.residual_std_ = {"duration_gt_1_5h": stds[0], "duration_le_1_5h": stds[1]}
        self.app_method_ = "cqr" if self.hetero_ratio_ >= self.hetero_threshold else "split"
        return self

    def raw_interval(self, X: pd.DataFrame, method: str) -> tuple[np.ndarray, np.ndarray]:
        """Khoảng có bảo đảm lý thuyết (không chỉnh sửa) của một phương pháp."""
        if method == "split":
            center = self.point_.predict(X)
            return center - self.q_split_, center + self.q_split_
        lo = self.lower_.predict(X) - self.q_cqr_
        hi = self.upper_.predict(X) + self.q_cqr_
        return np.minimum(lo, hi), np.maximum(lo, hi)  # sắp lại nếu hai lượng tử bị "cắt chéo"

    def predict_interval(self, X: pd.DataFrame, point, method: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Khoảng hiển thị trong app, quanh dự đoán điểm `point` của mô hình chính.

        Split: point ± q. CQR: khoảng CQR được nới (nếu cần) để luôn chứa `point` —
        nới rộng một khoảng hợp lệ chỉ làm độ phủ tăng, nên bảo đảm vẫn giữ.
        """
        method = method or self.app_method_
        point = np.asarray(point, dtype=float)
        if method == "split":
            return point - self.q_split_, point + self.q_split_
        lo, hi = self.raw_interval(X, "cqr")
        return np.minimum(lo, point), np.maximum(hi, point)

    def n_crossings(self, X: pd.DataFrame) -> int:
        """Số dòng mà lượng tử dưới > lượng tử trên trước khi conformal hóa."""
        return int((self.lower_.predict(X) > self.upper_.predict(X)).sum())

    def evaluate(self, X: pd.DataFrame, y: pd.Series, point, groups: dict[str, pd.Series]) -> tuple[dict, pd.DataFrame]:
        """Độ phủ (kèm CI Wilson) và độ rộng trên tập đánh giá, tổng thể và theo từng nhóm."""
        y = np.asarray(y, dtype=float)
        point = np.asarray(point, dtype=float)
        overall, rows = {}, []
        for method in METHODS:
            for variant, (lo, hi) in (("raw", self.raw_interval(X, method)),
                                      ("app", self.predict_interval(X, point, method))):
                covered = (y >= lo) & (y <= hi)
                width = hi - lo
                ci = wilson_ci(int(covered.sum()), len(y))
                overall[f"{method}_{variant}"] = {
                    "coverage": float(covered.mean()), "coverage_ci95": list(ci),
                    "mean_width": float(width.mean()), "median_width": float(np.median(width)),
                }
                if variant != "app":
                    continue
                for gname, gvals in groups.items():
                    gvals = np.asarray(gvals)
                    for g in sorted(np.unique(gvals)):
                        m = gvals == g
                        rows.append({"method": method, "group": gname, "value": g, "n": int(m.sum()),
                                     "coverage": float(covered[m].mean()),
                                     "mean_width": float(width[m].mean())})
        lo_c, hi_c = self.raw_interval(X, "cqr")
        overall["cqr_app"]["share_widened_to_contain_point"] = float(((point < lo_c) | (point > hi_c)).mean())
        return overall, pd.DataFrame(rows)
