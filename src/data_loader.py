"""DataLoader: đọc file CSV, kiểm tra lược đồ dữ liệu và chia train/test."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


class DataLoader:
    """Đọc và kiểm tra bộ dữ liệu hội viên phòng gym."""

    def __init__(self, path: str | Path = config.DATA_PATH):
        self.path = Path(path)

    def load(self, rename: bool = True) -> pd.DataFrame:
        """Đọc CSV, kiểm tra lược đồ; nếu `rename` thì đổi tên cột sang snake_case."""
        if not self.path.exists():
            raise FileNotFoundError(f"Data file not found: {self.path}")
        df = pd.read_csv(self.path)
        self.validate(df)
        if rename:
            df = df.rename(columns=config.COLUMN_RENAME)
        return df

    @staticmethod
    def validate(df: pd.DataFrame) -> None:
        """Kiểm tra đủ cột, không thiếu giá trị, giá trị phân loại và mục tiêu hợp lệ."""
        missing_cols = set(config.RAW_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {sorted(missing_cols)}")
        n_null = int(df[config.RAW_COLUMNS].isna().sum().sum())
        if n_null:
            raise ValueError(f"Data contains {n_null} missing values")
        bad_gender = set(df["Gender"]) - set(config.GENDERS)
        if bad_gender:
            raise ValueError(f"Unknown Gender values: {sorted(bad_gender)}")
        bad_type = set(df["Workout_Type"]) - set(config.WORKOUT_TYPES)
        if bad_type:
            raise ValueError(f"Unknown Workout_Type values: {sorted(bad_type)}")
        bad_level = set(df["Experience_Level"]) - set(config.EXP_LEVELS)
        if bad_level:
            raise ValueError(f"Experience_Level outside 1-3: {sorted(bad_level)}")

    @staticmethod
    def split(df: pd.DataFrame, test_size: float = config.TEST_SIZE,
              random_state: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Chia 80/20, phân tầng theo Experience_Level; dùng chung cho cả hai bài toán."""
        strat_col = config.TARGET_EXP if config.TARGET_EXP in df.columns else "Experience_Level"
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df[strat_col]
        )
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    @staticmethod
    def summary(df: pd.DataFrame) -> dict:
        """Tóm tắt nhanh: kích thước, số giá trị thiếu, số dòng trùng."""
        return {
            "n_rows": int(df.shape[0]),
            "n_cols": int(df.shape[1]),
            "n_missing": int(df.isna().sum().sum()),
            "n_duplicates": int(df.duplicated().sum()),
        }
