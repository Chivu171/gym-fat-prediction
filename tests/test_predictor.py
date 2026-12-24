import pytest

from src.predictor import MemberPredictor


def test_predict_member(trained_dir, member):
    out, _ = trained_dir
    pred = MemberPredictor(out / "models").predict(member)
    assert 5 <= pred.fat_percentage <= 40
    assert pred.experience_level in {1, 2, 3}
    assert set(pred.probabilities) == {1, 2, 3}
    assert abs(sum(pred.probabilities.values()) - 1) < 1e-6
    assert pred.bmi == pytest.approx(70 / 1.7 ** 2, abs=0.01)
    assert pred.fat_mae > 0


def test_rule_like_levels(trained_dir, member):
    """Tần suất 5 buổi + buổi tập 1,8 giờ -> mức 3; tần suất 2 + 0,6 giờ -> mức 1 (đúng luật trong dữ liệu)."""
    out, _ = trained_dir
    predictor = MemberPredictor(out / "models")
    advanced = predictor.predict({**member, "workout_frequency": 5, "session_duration_h": 1.8})
    beginner = predictor.predict({**member, "workout_frequency": 2, "session_duration_h": 0.6})
    assert advanced.experience_level == 3
    assert beginner.experience_level == 1


def test_clamp():
    clamped, cols = MemberPredictor.clamp({"age": 80, "weight_kg": 70, "height_m": 1.7, "max_bpm": 180,
                                           "avg_bpm": 145, "resting_bpm": 40, "session_duration_h": 1,
                                           "water_intake_l": 2, "workout_frequency": 3})
    assert clamped["age"] == 59 and clamped["resting_bpm"] == 50
    assert set(cols) == {"age", "resting_bpm"}


def test_invalid_input(trained_dir, member):
    """Thiếu input, hoặc giá trị phân loại không có trong dữ liệu, thì phải báo lỗi chứ không dự đoán."""
    out, _ = trained_dir
    predictor = MemberPredictor(out / "models")
    with pytest.raises(ValueError, match="Unknown gender"):
        predictor.predict({**member, "gender": "Nam"})
    with pytest.raises(ValueError, match="Unknown workout_type"):
        predictor.predict({**member, "workout_type": "Boxing"})
    member.pop("age")
    with pytest.raises(ValueError, match="Missing inputs"):
        predictor.predict(member)


def test_missing_models(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.train"):
        MemberPredictor(tmp_path)
