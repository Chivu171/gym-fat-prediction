"""Kiểm thử SupportChecker: nhận ra tổ hợp đầu vào chưa từng có trong dữ liệu huấn luyện."""

import pandas as pd
import pytest

from src.data_loader import DataLoader
from src.model_trainer import ModelTrainer
from src.predictor import MemberPredictor
from src.preprocessor import Preprocessor
from src.support import SupportChecker, member_group

UNUSUAL = {"session_duration_h": 1.8}  # nam 70 kg, uống 2,5 lít, tập 1,8 giờ: không ai như vậy trong dữ liệu


@pytest.fixture(scope="module")
def checker_and_test(df):
    train, test = DataLoader.split(df)
    prep = Preprocessor()
    return SupportChecker().fit(prep.get_xy(train, "fat")[0]), prep.get_xy(test, "fat")[0]


def test_member_group(member):
    rows = pd.DataFrame([member, {**member, "session_duration_h": 1.5}, {**member, "session_duration_h": 1.51}])
    assert member_group(rows).tolist() == ["Male|short", "Male|short", "Male|long"]


def test_real_members_are_not_flagged(checker_and_test):
    checker, X_test = checker_and_test
    assert not any(checker.outside(X_test))


def test_unusual_member_is_flagged(checker_and_test, member):
    checker, _ = checker_and_test
    usual, unusual = checker.outside(pd.DataFrame([member, {**member, **UNUSUAL}]))
    assert usual == {}
    assert set(unusual) == {"weight_kg", "water_intake_l", "workout_frequency"}
    lo, hi = unusual["weight_kg"]
    assert 80 <= lo < hi <= 90


def test_no_interval_for_unusual_member(extended_dir, member):
    predictor = MemberPredictor(extended_dir[0] / "models")
    usual = predictor.predict(member)
    assert usual.unsupported == {} and usual.fat_lo is not None
    unusual = predictor.predict({**member, **UNUSUAL})
    assert "weight_kg" in unusual.unsupported
    assert unusual.fat_lo is None and unusual.fat_hi is None
    assert unusual.fat_percentage > 0  # vẫn có dự đoán điểm để tham khảo


def test_interval_file_without_support_still_works(extended_dir, member, tmp_path):
    """File fat_interval.joblib do phiên bản cũ tạo ra không có SupportChecker: app vẫn chạy, chỉ không cảnh báo."""
    for path in (extended_dir[0] / "models").glob("*.joblib"):
        bundle = ModelTrainer.load(path)
        bundle.pop("support", None)
        ModelTrainer.save(bundle, tmp_path / path.name)
    pred = MemberPredictor(tmp_path).predict({**member, **UNUSUAL})
    assert pred.unsupported == {} and pred.fat_lo is not None
