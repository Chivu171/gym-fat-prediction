"""MemberPredictor: nạp các mô hình đã lưu và dự đoán cho một hội viên (dùng trong app Streamlit)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config
from .model_trainer import ModelTrainer
from .preprocessor import Preprocessor

LEVEL_DESCRIPTIONS = {
    1: "Mới bắt đầu — tập 2–3 buổi/tuần, buổi tập ngắn (0,5–1,5 giờ).",
    2: "Trung cấp — tập 3–4 buổi/tuần, buổi tập 1–1,5 giờ.",
    3: "Nâng cao — tập 4–5 buổi/tuần, buổi tập dài (trên 1,5 giờ).",
}


@dataclass
class Prediction:
    fat_percentage: float
    fat_mae: float
    fat_out_of_range: bool
    experience_level: int
    probabilities: dict[int, float]
    bmi: float
    # Khoảng dự đoán 90 %; None nếu chưa chạy `python -m src.extend`, hoặc nếu tổ hợp đầu vào không có trong dữ liệu
    fat_lo: float | None = None
    fat_hi: float | None = None
    clamped: list[str] = field(default_factory=list)  # các cột nằm ngoài miền chung và đã bị kẹp về biên
    # Các cột nằm ngoài miền của nhóm giới tính × buổi tập, kèm (min, max) của nhóm; rỗng nếu tổ hợp có trong dữ liệu
    unsupported: dict[str, tuple[float, float]] = field(default_factory=dict)


class MemberPredictor:
    """Dự đoán % mỡ và mức kinh nghiệm từ thông tin hội viên tự khai."""

    def __init__(self, models_dir: str | Path | None = None):
        # Mặc định là models/; có thể đổi bằng biến môi trường GYM_MODELS_DIR (dùng trong kiểm thử)
        self.models_dir = Path(models_dir or os.environ.get("GYM_MODELS_DIR") or config.MODELS_DIR)
        self.fat_path = self.models_dir / "fat_best.joblib"
        self.exp_path = self.models_dir / "exp_best.joblib"
        missing = [p.name for p in (self.fat_path, self.exp_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing model files in {self.models_dir}: {', '.join(missing)}. "
                "Run `python -m src.train` first.")
        self.fat_bundle = ModelTrainer.load(self.fat_path)
        self.exp_bundle = ModelTrainer.load(self.exp_path)
        # Mô hình phụ do `python -m src.extend` tạo ra; không bắt buộc
        interval_path = self.models_dir / "fat_interval.joblib"
        self.interval_bundle = ModelTrainer.load(interval_path) if interval_path.exists() else None
        segments_path = self.models_dir / "segments.joblib"
        self.segments_bundle = ModelTrainer.load(segments_path) if segments_path.exists() else None

    @staticmethod
    def clamp(member: dict) -> tuple[dict, list[str]]:
        """Kẹp mỗi giá trị số vào miền dữ liệu huấn luyện; trả về (giá trị đã kẹp, danh sách cột bị kẹp)."""
        out, clamped = dict(member), []
        for col, (lo, hi) in config.INPUT_RANGES.items():
            v = float(out[col])
            if v < lo or v > hi:
                clamped.append(col)
            out[col] = min(max(v, lo), hi)
        return out, clamped

    def predict(self, member: dict) -> Prediction:
        """`member` là dict chứa các khóa trong config.MEMBER_INPUTS (BMI được tính tự động)."""
        missing = set(config.MEMBER_INPUTS) - set(member)
        if missing:
            raise ValueError(f"Missing inputs: {sorted(missing)}")
        # OneHotEncoder bỏ qua giá trị lạ (ví dụ "Nam" thay vì "Male") nên phải chặn ở đây, nếu không kết quả sai mà không báo
        for col, allowed in (("gender", config.GENDERS), ("workout_type", config.WORKOUT_TYPES)):
            if member[col] not in allowed:
                raise ValueError(f"Unknown {col}: {member[col]!r} (expected one of {allowed})")
        member, clamped = self.clamp(member)
        row = Preprocessor().transform_inputs(pd.DataFrame([member]))
        fat = float(self.fat_bundle["pipeline"].predict(row)[0])
        exp_pipe = self.exp_bundle["pipeline"]
        level = int(exp_pipe.predict(row)[0])
        proba = exp_pipe.predict_proba(row)[0]
        fat_lo = fat_hi = None
        unsupported = {}
        if self.interval_bundle is not None:
            support = self.interval_bundle.get("support")  # không có trong file do phiên bản cũ của src.extend tạo ra
            unsupported = support.outside(row)[0] if support is not None else {}
            if not unsupported:  # tổ hợp lạ: khoảng dự đoán không có ý nghĩa nên không trả về
                lo_arr, hi_arr = self.interval_bundle["model"].predict_interval(row, [fat])
                fat_lo, fat_hi = float(lo_arr[0]), float(hi_arr[0])
        lo, hi = config.FAT_RANGE
        return Prediction(
            fat_percentage=fat,
            fat_mae=float(self.fat_bundle["test_metrics"]["mae"]),
            fat_out_of_range=not (lo <= fat <= hi),
            experience_level=level,
            probabilities={int(c): float(p) for c, p in zip(exp_pipe.classes_, proba)},
            bmi=float(row["bmi"].iloc[0]),
            fat_lo=fat_lo,
            fat_hi=fat_hi,
            clamped=clamped,
            unsupported=unsupported,
        )

    def predict_segment(self, member: dict) -> dict | None:
        """Phân khúc của hội viên: {'segment', 'name', 'profile'}; None nếu chưa chạy `python -m src.extend`."""
        if self.segments_bundle is None:
            return None
        member, _ = self.clamp(member)
        seg = int(self.segments_bundle["segmenter"].predict(pd.DataFrame([member]))[0])
        profile = self.segments_bundle["profile"]
        row = profile[profile["segment"] == seg].iloc[0].to_dict()
        return {"segment": seg, "name": row["name"], "profile": row}

    @property
    def segment_profiles(self) -> pd.DataFrame | None:
        return None if self.segments_bundle is None else self.segments_bundle["profile"]

    @property
    def interval_method(self) -> str | None:
        """Tên phương pháp khoảng dự đoán đang dùng ('split' hoặc 'cqr'), hoặc None."""
        return None if self.interval_bundle is None else self.interval_bundle["app_method"]

    @property
    def model_names(self) -> dict[str, str]:
        return {"fat": self.fat_bundle["model_name"], "exp": self.exp_bundle["model_name"]}
