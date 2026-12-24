"""ModelTrainer: định nghĩa các mô hình, tinh chỉnh siêu tham số bằng 5-fold CV, chọn mô hình tốt nhất, lưu/đọc."""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

from . import config
from .forest import IntegerForestClassifier, IntegerForestRegressor
from .preprocessor import Preprocessor

REGRESSION_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
CLASSIFICATION_SCORING = {"accuracy": "accuracy", "f1_macro": "f1_macro"}

MODEL_LABELS = {
    "linear": "LinearRegression",
    "ridge": "Ridge",
    "logreg": "LogisticRegression",
    "knn": "KNN",
    "rf": "RandomForest",
    "xgb": "XGBoost",
    "mlp": "MLP",
}
TREE_MODELS = ("rf", "xgb")


class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Bọc một classifier để nhận nhãn bất kỳ (vd. 1-3) khi mô hình bên trong cần nhãn 0..k-1 (XGBoost)."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.estimator_ = clone(self.estimator).fit(X, self.encoder_.transform(y))
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(np.asarray(self.estimator_.predict(X)).astype(int))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class ModelTrainer:
    """Huấn luyện và so sánh các mô hình cho một bài toán (`fat` = hồi quy, `exp` = phân loại)."""

    def __init__(self, task: str, preprocessor: Preprocessor | None = None, fast: bool = False,
                 n_jobs: int = -1, random_state: int = config.RANDOM_STATE):
        if task not in config.TASKS:
            raise ValueError(f"Unknown task: {task}")
        self.task = task
        self.kind = config.TASKS[task]["kind"]
        self.preprocessor = preprocessor or Preprocessor()
        self.fast = fast
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.n_iter = config.N_ITER_FAST if fast else config.N_ITER
        self.searches_: dict = {}
        self.results_: pd.DataFrame | None = None
        self.best_name_: str | None = None

    # ------------------------------------------------------------------ cấu hình
    @property
    def scoring(self) -> dict:
        return REGRESSION_SCORING if self.kind == "regression" else CLASSIFICATION_SCORING

    @property
    def selection_metric(self) -> str:
        """Tiêu chí chọn mô hình: MAE (hồi quy) hoặc macro-F1 (phân loại)."""
        return "mae" if self.kind == "regression" else "f1_macro"

    def cv_splitter(self):
        if self.kind == "regression":
            return KFold(config.CV_FOLDS, shuffle=True, random_state=self.random_state)
        return StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=self.random_state)

    def model_zoo(self) -> dict:
        """Trả về {tên: (estimator, không gian siêu tham số, 'grid' | 'random')}."""
        rs, fast = self.random_state, self.fast
        n_trees = [50] if fast else [100, 200, 300]
        xgb_trees = [100] if fast else [200, 400, 600]
        knn_k = [5, 15] if fast else [3, 5, 7, 11, 15, 21, 31]
        mlp_iter = 200 if fast else 500
        rf_space = {
            "n_estimators": n_trees,
            "max_depth": [None, 8, 12, 16, 20],
            "min_samples_leaf": [1, 2, 4, 8],
            "max_features": [1.0, "sqrt", 0.5],
        }
        # Không tinh chỉnh subsample và colsample_bytree: XGBoost lấy mẫu bằng bộ sinh số của thư viện C++, mỗi hệ
        # điều hành rút ra một mẫu khác nhau dù cùng random_state, nên kết quả không lặp lại được trên máy khác.
        xgb_space = {
            "n_estimators": xgb_trees,
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1],
            "min_child_weight": [1, 3, 5],
        }
        mlp_space = {
            "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
            "alpha": [1e-4, 1e-3, 1e-2],
            "learning_rate_init": [1e-3, 3e-3],
        }
        knn_space = {"n_neighbors": knn_k, "weights": ["uniform", "distance"]}

        if self.kind == "regression":
            return {
                "linear": (LinearRegression(), {}, "grid"),
                "ridge": (Ridge(random_state=rs), {"alpha": [0.01, 0.1, 1, 10, 100, 1000]}, "grid"),
                "knn": (KNeighborsRegressor(), knn_space, "grid"),
                "rf": (IntegerForestRegressor(random_state=rs, n_jobs=1), rf_space, "random"),
                "xgb": (XGBRegressor(random_state=rs, n_jobs=1, tree_method="hist"), xgb_space, "random"),
                "mlp": (MLPRegressor(max_iter=mlp_iter, early_stopping=True, random_state=rs),
                        mlp_space, "random"),
            }
        prefix = lambda space: {f"estimator__{k}": v for k, v in space.items()}  # noqa: E731
        return {
            "logreg": (LogisticRegression(max_iter=2000), {"alpha": [100, 10, 1, 0.1, 0.01]}, "grid"),
            "knn": (KNeighborsClassifier(), knn_space, "grid"),
            "rf": (IntegerForestClassifier(random_state=rs, n_jobs=1), rf_space, "random"),
            "xgb": (LabelEncodedClassifier(XGBClassifier(random_state=rs, n_jobs=1, tree_method="hist")),
                    prefix(xgb_space), "random"),
            "mlp": (MLPClassifier(max_iter=mlp_iter, early_stopping=True, random_state=rs),
                    mlp_space, "random"),
        }

    def build_pipeline(self, estimator) -> Pipeline:
        """Pipeline = tiền xử lý (fit trong từng fold) + mô hình; nhận trực tiếp input thô của hội viên."""
        return Pipeline([("prep", self.preprocessor.build_transformer()), ("model", estimator)])

    # ------------------------------------------------------------------ huấn luyện
    def tune(self, X: pd.DataFrame, y: pd.Series, models: list[str] | None = None,
             log=print) -> pd.DataFrame:
        """Tinh chỉnh từng mô hình bằng CV trên tập train; trả về bảng kết quả CV (mean ± std)."""
        zoo = self.model_zoo()
        rows = []
        for name in models or list(zoo):
            estimator, space, mode = zoo[name]
            pipe = self.build_pipeline(estimator)
            grid = {f"model__{k}": v for k, v in space.items()}
            common = dict(scoring=self.scoring, refit=self.selection_metric, cv=self.cv_splitter(),
                          n_jobs=self.n_jobs, error_score="raise")
            if mode == "grid":
                search = GridSearchCV(pipe, grid or [{}], **common)
            else:
                search = RandomizedSearchCV(pipe, grid, n_iter=self.n_iter,
                                            random_state=self.random_state, **common)
            t0 = time.perf_counter()
            search.fit(X, y)
            elapsed = time.perf_counter() - t0
            self.searches_[name] = search
            row = {"model": MODEL_LABELS[name], "key": name}
            i = search.best_index_
            for metric in self.scoring:
                mean = search.cv_results_[f"mean_test_{metric}"][i]
                std = search.cv_results_[f"std_test_{metric}"][i]
                sign = -1 if metric in ("mae", "rmse") else 1
                row[f"cv_{metric}_mean"] = sign * mean
                row[f"cv_{metric}_std"] = std
            row["n_configs"] = len(search.cv_results_["params"])
            row["best_params"] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            rows.append(row)
            log(f"[{self.task}] {MODEL_LABELS[name]:<18} cv_{self.selection_metric}="
                f"{row[f'cv_{self.selection_metric}_mean']:.4f} ({elapsed:.1f}s)")

        self.results_ = pd.DataFrame(rows)
        ascending = self.selection_metric == "mae"
        self.results_ = self.results_.sort_values(f"cv_{self.selection_metric}_mean",
                                                  ascending=ascending).reset_index(drop=True)
        self.best_name_ = self.results_.loc[0, "key"]
        return self.results_

    def best_pipeline(self, name: str | None = None) -> Pipeline:
        """Pipeline đã refit trên toàn bộ tập train với cấu hình tốt nhất."""
        return self.searches_[name or self.best_name_].best_estimator_

    def best_tree_name(self) -> str | None:
        """Mô hình cây tốt nhất (dùng cho SHAP TreeExplainer)."""
        if self.results_ is None:
            return None
        trees = self.results_[self.results_["key"].isin(TREE_MODELS)]
        return None if trees.empty else trees.iloc[0]["key"]

    # ------------------------------------------------------------------ lưu / đọc
    @staticmethod
    def save(bundle: dict, path: str | Path) -> Path:
        """Lưu dict {pipeline, model_name, metrics, ...} thành một file joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, path, compress=3)
        return path

    @staticmethod
    def load(path: str | Path) -> dict:
        return joblib.load(path)
