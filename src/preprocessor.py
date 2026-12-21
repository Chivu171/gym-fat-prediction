"""Preprocessor: tính BMI, chọn đặc trưng theo bài toán và dựng ColumnTransformer."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


class Preprocessor:
    """Chuẩn bị ma trận đặc trưng X và nhãn y cho từng bài toán."""

    def __init__(self, numeric_features: list[str] | None = None,
                 categorical_features: list[str] | None = None):
        self.numeric_features = list(numeric_features or config.NUMERIC_FEATURES)
        self.categorical_features = list(categorical_features or config.CATEGORICAL_FEATURES)

    @property
    def feature_names(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    @staticmethod
    def add_bmi(df: pd.DataFrame) -> pd.DataFrame:
        """Tính lại BMI = cân nặng / chiều cao^2 (làm tròn 2 chữ số) để app không cần hỏi BMI."""
        df = df.copy()
        df["bmi"] = (df["weight_kg"] / df["height_m"] ** 2).round(2)
        return df

    def transform_inputs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Thêm BMI và chỉ giữ các cột đặc trưng (theo đúng thứ tự)."""
        df = self.add_bmi(df)
        missing = set(self.feature_names) - set(df.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        return df[self.feature_names]

    def get_xy(self, df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, pd.Series]:
        """Trả về (X, y) cho bài toán `fat` hoặc `exp`. Biến mục tiêu kia không bao giờ nằm trong X."""
        target = config.TASKS[task]["target"]
        X = self.transform_inputs(df)
        assert target not in X.columns
        return X, df[target].astype(float if task == "fat" else int)

    def build_transformer(self) -> ColumnTransformer:
        """StandardScaler cho cột số, OneHotEncoder cho cột phân loại; được fit trong từng fold CV."""
        return ColumnTransformer([
            ("num", StandardScaler(), self.numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical_features),
        ])
