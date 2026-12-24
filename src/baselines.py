"""Mốc so sánh đơn giản: mô hình học máy có hơn vài luật viết tay không?

- % mỡ: `GroupMeanRegressor`, bảng tra 4 dòng (trung bình % mỡ của từng nhóm giới tính × buổi tập trên/≤ 1,5 giờ).
- % mỡ: LinearRegression với đúng bộ đặc trưng chính, thêm một cột "buổi tập trên 1,5 giờ".
- Mức kinh nghiệm: `LevelRuleClassifier`, luật if-else theo thời lượng và tần suất.
- Đoán hằng số: trung bình của tập train, hoặc lớp đông nhất.
- Mô hình mặc định chưa tinh chỉnh, 5-fold CV trên toàn bộ dữ liệu: mốc tham chiếu ban đầu.
Các luật được đánh giá bằng đúng phép chia và đúng 5 fold đã dùng cho các mô hình chính.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from . import config
from .evaluator import Evaluator
from .forest import IntegerForestClassifier, IntegerForestRegressor
from .model_trainer import CLASSIFICATION_SCORING, REGRESSION_SCORING, ModelTrainer
from .preprocessor import Preprocessor
from .support import member_group

LONG_FLAG = "long_session"


class GroupMeanRegressor(RegressorMixin, BaseEstimator):
    """Bảng tra: dự đoán % mỡ bằng trung bình của nhóm giới tính × buổi tập trên/không quá 1,5 giờ."""

    def fit(self, X: pd.DataFrame, y) -> "GroupMeanRegressor":
        self.table_ = pd.Series(np.asarray(y, dtype=float), index=member_group(X).to_numpy()).groupby(level=0).mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return member_group(X).map(self.table_).to_numpy(dtype=float)


class LevelRuleClassifier(ClassifierMixin, BaseEstimator):
    """Luật if-else đọc ra từ EDA (report.md mục 2.3), không học gì từ dữ liệu.

    Trên 1,5 giờ -> mức 3. Còn lại: 2 buổi/tuần -> mức 1; từ 4 buổi -> mức 2; 3 buổi -> mức 1 nếu buổi tập dưới 1 giờ,
    ngược lại mức 2 (vùng chồng lấn, mức 2 đông hơn).
    """

    def fit(self, X: pd.DataFrame, y) -> "LevelRuleClassifier":
        self.classes_ = np.asarray(config.EXP_LEVELS)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        hours, sessions = X["session_duration_h"].to_numpy(), X["workout_frequency"].to_numpy()
        return np.select([hours > config.LONG_SESSION_H, sessions == 2, sessions >= 4, hours < 1.0], [3, 1, 2, 1],
                         default=2)


def add_long_flag(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(**{LONG_FLAG: (X["session_duration_h"] > config.LONG_SESSION_H).astype(float)})


def linear_with_long_flag() -> Pipeline:
    prep = Preprocessor(config.NUMERIC_FEATURES + [LONG_FLAG])
    return Pipeline([("flag", FunctionTransformer(add_long_flag)), ("prep", prep.build_transformer()),
                     ("model", LinearRegression())])


def simple_rules(task: str) -> dict:
    if task == "fat":
        return {"constant": DummyRegressor(), "group_mean": GroupMeanRegressor(),
                "linear_plus_long_flag": linear_with_long_flag()}
    return {"constant": DummyClassifier(strategy="most_frequent"), "level_rule": LevelRuleClassifier()}


def evaluate_rules(task: str, train_df: pd.DataFrame, test_df: pd.DataFrame, n_jobs: int = -1) -> dict:
    """CV 5 fold trên tập train (cùng các fold với mô hình chính) và điểm trên tập test cho từng luật."""
    prep, trainer = Preprocessor(), ModelTrainer(task)
    X_train, y_train = prep.get_xy(train_df, task)
    X_test, y_test = prep.get_xy(test_df, task)
    out = {}
    for name, rule in simple_rules(task).items():
        cv = cross_validate(rule, X_train, y_train, cv=trainer.cv_splitter(), scoring=trainer.scoring, n_jobs=n_jobs)
        test = Evaluator().evaluate(rule.fit(X_train, y_train), X_test, y_test, trainer.kind)
        row = {}
        for m in trainer.scoring:
            row[f"cv_{m}_mean"] = float(abs(cv[f"test_{m}"].mean()))
            row[f"cv_{m}_std"] = float(cv[f"test_{m}"].std())
            row[f"test_{m}"] = test[m]
        out[name] = row
    return out


def fat_bands(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Bốn dải % mỡ theo nhóm, và sai số nhỏ nhất có thể nếu % mỡ phân bố đều trong mỗi dải.

    Với phân bố đều trên dải rộng w, đoán đúng giữa dải cho MAE = w/4 và phương sai còn lại = w²/12.
    """
    fat = config.TARGET_FAT
    bands = train_df.groupby(member_group(train_df))[fat].agg(["size", "min", "max", "mean"])
    width = member_group(test_df).map((bands["max"] - bands["min"]).round())
    return {
        "bands": {g: {k: float(v) for k, v in row.items()} for g, row in bands.to_dict(orient="index").items()},
        "best_possible_mae": float((width / 4).mean()),
        "best_possible_r2": float(1 - (width ** 2 / 12).mean() / test_df[fat].var(ddof=0)),
    }


def default_models(df: pd.DataFrame, fast: bool = False, n_jobs: int = -1) -> dict:
    """Mô hình mặc định, chưa tinh chỉnh, 5-fold CV trên toàn bộ dữ liệu (chỉ để tham chiếu, không dùng để chọn)."""
    rs, trees = config.RANDOM_STATE, 30 if fast else 100
    data = Preprocessor.add_bmi(df)
    settings = {
        "linear_with_experience_level": ("fat", ["experience_level"], LinearRegression()),
        "random_forest_fat": ("fat", [], IntegerForestRegressor(trees, random_state=rs)),
        "random_forest_level": ("exp", [], IntegerForestClassifier(trees, random_state=rs)),
    }
    out = {}
    for name, (task, extra, model) in settings.items():
        prep = Preprocessor(config.NUMERIC_FEATURES + extra)
        pipe = Pipeline([("prep", prep.build_transformer()), ("model", model)])
        scoring = REGRESSION_SCORING if task == "fat" else CLASSIFICATION_SCORING
        cv = cross_validate(pipe, data, data[config.TASKS[task]["target"]], cv=ModelTrainer(task).cv_splitter(),
                            scoring=scoring, n_jobs=n_jobs)
        out[name] = {m: float(abs(cv[f"test_{m}"].mean())) for m in scoring}
    return out


def diagnostics(df: pd.DataFrame) -> dict:
    """VIF của các đặc trưng số, và tương quan cân nặng – % mỡ khi tính chung so với tính riêng từng giới."""
    data = Preprocessor.add_bmi(df)
    corr = np.corrcoef(data[config.NUMERIC_FEATURES].to_numpy(dtype=float), rowvar=False)
    by_gender = {g: float(d["weight_kg"].corr(d[config.TARGET_FAT])) for g, d in data.groupby("gender")}
    return {
        "vif": dict(zip(config.NUMERIC_FEATURES, np.diag(np.linalg.inv(corr)).tolist())),
        "corr_weight_fat": {"all": float(data["weight_kg"].corr(data[config.TARGET_FAT])), **by_gender},
    }
