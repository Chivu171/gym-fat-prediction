"""Fixture dùng chung: dữ liệu và một lần huấn luyện nhanh (--fast, 1500 dòng) vào thư mục tạm."""

import pytest

from src.data_loader import DataLoader
from src.train import run


@pytest.fixture(scope="session")
def df():
    return DataLoader().load()


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    summary = run(fast=True, sample=1500, out_dir=out, log=lambda *_: None)
    return out, summary


@pytest.fixture
def member():
    return {
        "age": 30, "gender": "Male", "weight_kg": 70.0, "height_m": 1.70,
        "max_bpm": 180, "avg_bpm": 145, "resting_bpm": 62, "session_duration_h": 1.25,
        "water_intake_l": 2.5, "workout_frequency": 3, "workout_type": "Cardio",
    }


@pytest.fixture(scope="session")
def extended_dir(trained_dir):
    """Chạy `src.extend` (chế độ nhanh) trên cùng thư mục với `trained_dir` (cùng mẫu 1500 dòng)."""
    from src.extend import run as run_extend

    out, _ = trained_dir
    summary = run_extend(fast=True, sample=1500, out_dir=out, log=lambda *_: None)
    return out, summary
