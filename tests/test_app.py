"""Kiểm thử app Streamlit bằng AppTest (không cần mở trình duyệt)."""

from pathlib import Path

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
