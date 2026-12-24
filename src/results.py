"""Ghi và đọc các file trong reports/results sao cho chạy lại trên máy nào cũng ra đúng từng byte.

- Số thực làm tròn 6 chữ số thập phân. Phép tính số thực giữa các máy chỉ lệch nhau cỡ 1e-12, nên sau khi làm tròn là
  giống hệt nhau.
- File luôn xuống dòng kiểu "\\n" và mã hóa UTF-8, kể cả trên Windows.
- Thời gian chạy chỉ in ra màn hình, không ghi vào file: đó là thứ duy nhất phụ thuộc vào máy.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DECIMALS = 6


def _plain(obj):
    """Đổi kiểu numpy và tuple về kiểu JSON, làm tròn số thực (cộng 0.0 để -0.0 thành 0.0)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), DECIMALS) + 0.0
    return obj


def dump_json(obj, path: Path) -> None:
    text = json.dumps(_plain(obj), indent=2, ensure_ascii=False)
    Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")


def load_json(path: Path) -> dict:
    """Đọc file JSON; trả về dict rỗng nếu chưa có file."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def dump_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    floats = out.select_dtypes("float").columns
    out[floats] = out[floats].round(DECIMALS) + 0.0
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def utf8_console() -> None:
    """Để in được tiếng Việt khi chạy trên Windows mà ghi log ra file hoặc chạy trong IDE (mặc định là cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
