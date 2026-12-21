import numpy as np

from src import config
from src.preprocessor import Preprocessor


def test_bmi_matches_dataset(df):
    recomputed = Preprocessor.add_bmi(df)["bmi"]
    assert np.allclose(recomputed, df["bmi"], atol=0.011)


def test_targets_and_calories_not_in_features(df):
    prep = Preprocessor()
    X_fat, y_fat = prep.get_xy(df, "fat")
    X_exp, y_exp = prep.get_xy(df, "exp")
    for X in (X_fat, X_exp):
        assert config.TARGET_FAT not in X.columns
        assert config.TARGET_EXP not in X.columns
        assert "calories_burned" not in X.columns
    assert list(X_fat.columns) == list(X_exp.columns)
    assert set(y_exp.unique()) == {1, 2, 3}
    assert y_fat.between(10, 35).all()


def test_transformer_output_shape(df):
    prep = Preprocessor()
    X, _ = prep.get_xy(df, "fat")
    Xt = prep.build_transformer().fit_transform(X)
    # 10 cột số + 2 giới tính + 4 loại hình tập
    assert Xt.shape == (len(df), 16)
    assert np.allclose(Xt[:, :10].mean(axis=0), 0, atol=1e-6)


def test_bmi_computed_when_missing():
    import pandas as pd

    row = pd.DataFrame([{"age": 30, "gender": "Female", "weight_kg": 64.0, "height_m": 1.60,
                         "max_bpm": 180, "avg_bpm": 140, "resting_bpm": 60, "session_duration_h": 1.0,
                         "water_intake_l": 2.0, "workout_frequency": 3, "workout_type": "Yoga"}])
    X = Preprocessor().transform_inputs(row)
    assert X["bmi"].iloc[0] == 25.0
