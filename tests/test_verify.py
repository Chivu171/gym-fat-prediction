"""Số trong report.md và README.md phải đúng bằng số trong reports/results, và lệnh đối chiếu phải bắt được số sai."""

import os
import subprocess
import sys

import pytest

from src import config, verify

FULL_RUN = (config.RESULTS_DIR / "fat_cv_results.csv").exists()


def test_number_format():
    assert verify.vn(2.30275) == "2,303" and verify.vn(-0.0081) == "−0,008" and verify.vn(-0.0001) == "0,000"
    assert verify.signed(0.0051) == "+0,005" and verify.pct(0.0380, 1) == "3,8 %"


@pytest.mark.skipif(not FULL_RUN, reason="chưa chạy python -m src.train")
def test_report_matches_results():
    lines = []
    assert verify.run(log=lines.append) == 0, "\n".join(lines)


@pytest.mark.skipif(not FULL_RUN, reason="chưa chạy python -m src.train")
def test_wrong_number_is_caught():
    results = verify.load_results(config.RESULTS_DIR)
    text = verify.split_sections(verify.REPORT.read_text(encoding="utf-8"))["4.1"]
    rows, phrases = verify.fat_section(results)
    assert verify.compare(text, rows, phrases)[1] == []
    cell = verify.pm(results.fat.loc["RandomForest"], "cv_mae")
    assert len(verify.compare(text.replace(cell, "2,999 ± 0,028"), rows, phrases)[1]) == 1


def test_prints_vietnamese_on_windows_code_page():
    """Ghi log ra file trên Windows thì Python dùng cp1252; không đổi sang UTF-8 thì chương trình dừng giữa chừng."""
    code = "from src.results import utf8_console; utf8_console(); print('không đáng kể')"
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT_DIR, capture_output=True,
                         env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert out.returncode == 0 and "không đáng kể" in out.stdout.decode("utf-8")
