"""SupportChecker: tổ hợp thông tin của hội viên có từng xuất hiện trong dữ liệu huấn luyện không.

Kẹp từng ô vào miền [min, max] chung là chưa đủ. Nam nặng 70 kg có nhiều, buổi tập 1,8 giờ cũng có nhiều, nhưng
không có nam nào nặng 70 kg mà tập 1,8 giờ. Gặp tổ hợp như vậy, mô hình phải ngoại suy: hai mô hình lượng tử và
mô hình điểm cho kết quả lệch nhau, khoảng dự đoán co lại gần bằng 0 và trông chính xác một cách sai lầm.
Dữ liệu tách thành bốn nhóm rõ rệt theo giới tính và buổi tập dài/ngắn, nên miền giá trị được kiểm tra trong từng nhóm.
"""

import pandas as pd

from . import config

SUPPORT_FEATURES = ("weight_kg", "height_m", "water_intake_l", "workout_frequency")
_EPS = 1e-9


def member_group(X: pd.DataFrame) -> pd.Series:
    """Nhóm giới tính × buổi tập của từng dòng: 'Male|long' là nam tập trên 1,5 giờ, 'Female|short' là nữ tập ≤ 1,5 giờ."""
    long = X["session_duration_h"] > config.LONG_SESSION_H
    return X["gender"].astype(str) + "|" + long.map({True: "long", False: "short"})


class SupportChecker:
    """Miền [min, max] của cân nặng, chiều cao, lượng nước và tần suất trong từng nhóm giới tính × buổi tập."""

    def fit(self, X: pd.DataFrame) -> "SupportChecker":
        self.ranges_ = {group: {c: (float(d[c].min()), float(d[c].max())) for c in SUPPORT_FEATURES}
                        for group, d in X.groupby(member_group(X))}
        return self

    def outside(self, X: pd.DataFrame) -> list[dict[str, tuple[float, float]]]:
        """Với mỗi dòng: {đặc trưng nằm ngoài miền của nhóm: (min, max) của nhóm}; dict rỗng nghĩa là tổ hợp đã có."""
        values = X[list(SUPPORT_FEATURES)].to_dict(orient="records")
        return [{c: (lo, hi) for c, (lo, hi) in self.ranges_.get(group, {}).items()
                 if not lo - _EPS <= row[c] <= hi + _EPS}
                for group, row in zip(member_group(X), values)]
