"""MemberPredictor: nạp các mô hình đã lưu và dự đoán cho một hội viên (dùng trong app Streamlit)."""

import os
from dataclasses import dataclass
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
        member, _ = self.clamp(member)
        row = Preprocessor().transform_inputs(pd.DataFrame([member]))
        fat = float(self.fat_bundle["pipeline"].predict(row)[0])
        exp_pipe = self.exp_bundle["pipeline"]
        level = int(exp_pipe.predict(row)[0])
        proba = exp_pipe.predict_proba(row)[0]
        lo, hi = config.FAT_RANGE
        return Prediction(
            fat_percentage=fat,
            fat_mae=float(self.fat_bundle["test_metrics"]["mae"]),
            fat_out_of_range=not (lo <= fat <= hi),
            experience_level=level,
            probabilities={int(c): float(p) for c, p in zip(exp_pipe.classes_, proba)},
            bmi=float(row["bmi"].iloc[0]),
        )

    @property
    def model_names(self) -> dict[str, str]:
        return {"fat": self.fat_bundle["model_name"], "exp": self.exp_bundle["model_name"]}
