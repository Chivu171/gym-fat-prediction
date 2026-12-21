import pandas as pd
import pytest

from src import config
from src.data_loader import DataLoader


def test_load_shape_and_columns(df):
    assert df.shape == (9730, 15)
    assert list(df.columns) == list(config.COLUMN_RENAME.values())
    assert df.isna().sum().sum() == 0


def test_validate_rejects_missing_column():
    raw = pd.read_csv(config.DATA_PATH).drop(columns=["BMI"])
    with pytest.raises(ValueError, match="Missing columns"):
        DataLoader.validate(raw)


def test_validate_rejects_bad_category():
    raw = pd.read_csv(config.DATA_PATH).head(10).copy()
    raw.loc[0, "Gender"] = "Other"
    with pytest.raises(ValueError, match="Gender"):
        DataLoader.validate(raw)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        DataLoader("does/not/exist.csv").load()


def test_split_is_stratified_and_disjoint(df):
    train, test = DataLoader.split(df)
    assert len(train) == 7784 and len(test) == 1946
    full = df[config.TARGET_EXP].value_counts(normalize=True)
    part = test[config.TARGET_EXP].value_counts(normalize=True)
    assert (full - part).abs().max() < 0.01
    # Không có dòng nào nằm ở cả hai tập
    merged = train.merge(test, how="inner", on=list(df.columns))
    assert merged.empty
