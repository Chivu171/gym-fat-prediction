"""Evaluator: tính chỉ số đánh giá trên tập test, độ quan trọng đặc trưng (permutation) và giá trị SHAP."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, r2_score, root_mean_squared_error)
from sklearn.pipeline import Pipeline

from . import config
from .forest import IntegerForestRegressor
from .model_trainer import LabelEncodedClassifier


class Evaluator:
    """Các hàm đánh giá dùng chung cho hai bài toán."""

    @staticmethod
    def regression_metrics(y_true, y_pred) -> dict:
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    @staticmethod
    def classification_metrics(y_true, y_pred, labels=config.EXP_LEVELS) -> dict:
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            "labels": list(labels),
            "report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        }

    def evaluate(self, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, kind: str) -> dict:
        """Dự đoán trên X và tính chỉ số phù hợp với loại bài toán."""
        y_pred = pipeline.predict(X)
        if kind == "regression":
            return self.regression_metrics(y, y_pred)
        return self.classification_metrics(y, y_pred)

    @staticmethod
    def permutation_importance(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, kind: str,
                               n_repeats: int = 10, random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
        """Hoán vị từng cột input thô và đo mức giảm hiệu năng (MAE cho hồi quy, macro-F1 cho phân loại)."""
        scoring = "neg_mean_absolute_error" if kind == "regression" else "f1_macro"
        result = permutation_importance(pipeline, X, y, scoring=scoring, n_repeats=n_repeats,
                                        random_state=random_state, n_jobs=-1)
        return (pd.DataFrame({"feature": X.columns,
                              "importance_mean": result.importances_mean,
                              "importance_std": result.importances_std})
                .sort_values("importance_mean", ascending=False).reset_index(drop=True))

    @staticmethod
    def shap_values(pipeline: Pipeline, X: pd.DataFrame, max_rows: int = 500,
                    random_state: int = config.RANDOM_STATE):
        """Tính SHAP (TreeExplainer) cho pipeline có mô hình cây.

        Trả về (values, X_transformed, feature_names). Với phân loại, values có dạng
        (n_mẫu, n_đặc_trưng, n_lớp).
        """
        import shap

        sample = X.sample(min(max_rows, len(X)), random_state=random_state)
        prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
        if isinstance(model, LabelEncodedClassifier):  # bỏ lớp bọc để lấy XGBClassifier bên trong
            model = model.estimator_
        X_t = prep.transform(sample)
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        X_t = pd.DataFrame(X_t, columns=names)
        explainer = shap.TreeExplainer(model)
        values = np.asarray(explainer.shap_values(X_t))
        if isinstance(model, IntegerForestRegressor):  # cây học trên % mỡ × 10, đổi SHAP về đơn vị % mỡ
            values = values / model.scale
        return values, X_t, names

    @staticmethod
    def cv_table(results: pd.DataFrame, kind: str) -> pd.DataFrame:
        """Bảng kết quả CV dạng 'mean ± std' để in ra hoặc đưa vào README."""
        metrics = ["mae", "rmse", "r2"] if kind == "regression" else ["accuracy", "f1_macro"]
        out = pd.DataFrame({"model": results["model"]})
        for m in metrics:
            out[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(results[f"cv_{m}_mean"], results[f"cv_{m}_std"])]
        return out
