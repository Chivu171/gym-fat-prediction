"""Cấu hình chung của dự án: đường dẫn, seed, tên cột, tập đặc trưng và không gian siêu tham số."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "gym_members_exercise_tracking_9730.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER = 20        # số cấu hình thử cho RandomizedSearchCV ở chế độ đầy đủ
N_ITER_FAST = 3    # chế độ --fast (kiểm thử nhanh)

# 973 dòng đầu của CSV trùng khớp từng ô với bộ Kaggle gốc; các dòng sau là dòng sinh thêm (report.md mục 2.2)
N_ORIGINAL = 973
# Ngưỡng (giờ) tách "buổi tập dài": mọi hội viên mức 3 tập trên ngưỡng này, mức 1 và 2 thì không
LONG_SESSION_H = 1.5

# Tên cột gốc trong CSV -> tên snake_case dùng trong code
COLUMN_RENAME = {
    "Age": "age",
    "Gender": "gender",
    "Weight (kg)": "weight_kg",
    "Height (m)": "height_m",
    "Max_BPM": "max_bpm",
    "Avg_BPM": "avg_bpm",
    "Resting_BPM": "resting_bpm",
    "Session_Duration (hours)": "session_duration_h",
    "Calories_Burned": "calories_burned",
    "Workout_Type": "workout_type",
    "Fat_Percentage": "fat_percentage",
    "Water_Intake (liters)": "water_intake_l",
    "Workout_Frequency (days/week)": "workout_frequency",
    "Experience_Level": "experience_level",
    "BMI": "bmi",
}
RAW_COLUMNS = list(COLUMN_RENAME)

TARGET_FAT = "fat_percentage"
TARGET_EXP = "experience_level"

CATEGORICAL_FEATURES = ["gender", "workout_type"]
# Đặc trưng hội viên tự khai được; không gồm calories (gần như tất định) và không gồm biến mục tiêu còn lại
NUMERIC_FEATURES = [
    "age", "weight_kg", "height_m", "bmi",
    "max_bpm", "avg_bpm", "resting_bpm",
    "session_duration_h", "water_intake_l", "workout_frequency",
]
MEMBER_INPUTS = [c for c in NUMERIC_FEATURES if c != "bmi"] + CATEGORICAL_FEATURES

GENDERS = ["Male", "Female"]
WORKOUT_TYPES = ["Cardio", "HIIT", "Strength", "Yoga"]

# Miền giá trị của dữ liệu huấn luyện: giá trị nhập ngoài miền được kẹp về biên và app báo cho người dùng
INPUT_RANGES = {
    "age": (18, 59),
    "weight_kg": (40.0, 129.9),
    "height_m": (1.50, 2.00),
    "max_bpm": (160, 199),
    "avg_bpm": (120, 169),
    "resting_bpm": (50, 74),
    "session_duration_h": (0.5, 2.0),
    "water_intake_l": (1.5, 3.7),
    "workout_frequency": (2, 5),
}
FAT_RANGE = (10.0, 35.0)
EXP_LEVELS = [1, 2, 3]

TASKS = {
    "fat": {"target": TARGET_FAT, "kind": "regression"},
    "exp": {"target": TARGET_EXP, "kind": "classification"},
}
