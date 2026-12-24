"""Kiểm thử app Streamlit bằng AppTest (không cần mở trình duyệt)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_predicts(trained_dir, monkeypatch):
    out, _ = trained_dir
    monkeypatch.setenv("GYM_MODELS_DIR", str(out / "models"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "% mỡ cơ thể" in labels and "Mức kinh nghiệm" in labels
    assert at.metric[0].value.endswith("%")

    # Đổi input rồi bấm "Dự đoán": mức kinh nghiệm phải đổi theo luật tần suất/thời lượng
    at.slider[0].set_value(5)
    at.slider[1].set_value(1.9)
    at.button[0].click().run()
    assert not at.exception
    level = next(m.value for m in at.metric if m.label == "Mức kinh nghiệm")
    assert level == "Mức 3"


def test_app_without_models(tmp_path, monkeypatch):
    monkeypatch.setenv("GYM_MODELS_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "python -m src.train" in [c.value for c in at.code][0]


def test_app_shows_interval(extended_dir, monkeypatch):
    out, _ = extended_dir
    monkeypatch.setenv("GYM_MODELS_DIR", str(out / "models"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.error) == 0
    assert any("Khoảng dự đoán 90 %" in c.value for c in at.caption)


def test_app_shows_segment(extended_dir, monkeypatch):
    out, _ = extended_dir
    monkeypatch.setenv("GYM_MODELS_DIR", str(out / "models"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "Phân khúc hội viên" in [h.value for h in at.subheader]
    assert any("thuộc phân khúc" in m.value for m in at.markdown)
    assert len(at.dataframe) == 1


def _run_app(extended_dir, monkeypatch, sliders=(), numbers=()):
    """Mở app với mô hình kiểm thử, đổi vài ô nhập rồi bấm "Dự đoán"."""
    monkeypatch.setenv("GYM_MODELS_DIR", str(extended_dir[0] / "models"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    for i, value in sliders:
        at.slider[i].set_value(value)
    for i, value in numbers:
        at.number_input[i].set_value(value)
    at.button[0].click().run()
    assert not at.exception
    return at


def test_app_reports_clamped_value(extended_dir, monkeypatch):
    """Nhập 200 kg: app phải nói rõ là tính với 129,9 kg, không lặng lẽ dùng số cũ."""
    at = _run_app(extended_dir, monkeypatch, numbers=[(1, 200.0)])
    assert any("cân nặng 200.0 kg được tính như 129.9 kg" in w.value for w in at.warning)
    bmi = next(m.value for m in at.metric if m.label.startswith("BMI"))
    assert float(bmi) == pytest.approx(129.9 / 1.7 ** 2, abs=0.1)


def test_app_warns_on_unusual_combination(extended_dir, monkeypatch):
    """Nam 70 kg tập 1,8 giờ: có cảnh báo và không có khoảng dự đoán 90 %."""
    at = _run_app(extended_dir, monkeypatch, sliders=[(1, 1.8)])
    assert any("Tổ hợp này không có trong dữ liệu" in w.value for w in at.warning)
    assert not any("Khoảng dự đoán 90 %" in c.value for c in at.caption)
    # đổi sang một hội viên có thật trong dữ liệu thì hết cảnh báo và có lại khoảng
    at = _run_app(extended_dir, monkeypatch, sliders=[(0, 4), (1, 1.8)], numbers=[(1, 85.0), (2, 1.75), (3, 3.5)])
    assert not any("Tổ hợp này" in w.value for w in at.warning)
    assert any("Khoảng dự đoán 90 %" in c.value for c in at.caption)


def test_app_rejects_impossible_heart_rate(extended_dir, monkeypatch):
    at = _run_app(extended_dir, monkeypatch, sliders=[(2, 169), (3, 160)])
    assert any("không thể cao hơn nhịp tim tối đa" in e.value for e in at.error)
    assert len(at.metric) == 0
