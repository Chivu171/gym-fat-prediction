# Ước tính % mỡ cơ thể và xếp mức tập cho hội viên phòng gym

![Python](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Đồ án môn **Nhập môn Khoa học dữ liệu (IT4142)**. Dự án xây dựng trọn vẹn một quy trình khoa học dữ liệu: dữ liệu → EDA → tiền xử lý → so sánh mô hình có tinh chỉnh siêu tham số → giải thích mô hình → ứng dụng demo.

Từ những thông tin hội viên có thể khai báo ở quầy lễ tân (tuổi, giới tính, cân nặng, chiều cao, nhịp tim, thời lượng và tần suất tập, lượng nước uống, loại hình tập), hệ thống:

- **Bài toán chính (hồi quy):** ước tính **% mỡ cơ thể** (`Fat_Percentage`).
- **Bài toán phụ (phân loại):** xếp **mức kinh nghiệm tập luyện** 1–3 (`Experience_Level`).

> ⚠️ Dữ liệu là dữ liệu **tổng hợp**. Mô hình chỉ phục vụ mục đích học tập, **không** dùng để tư vấn y tế.

---

## Dữ liệu

| | |
|---|---|
| File | `data/gym_members_exercise_tracking_9730.csv` |
| Kích thước | 9730 dòng × 15 cột, không có giá trị thiếu, không có dòng trùng |
| Nguồn (nhiều khả năng) | Bản tăng cường ×10 của [Gym Members Exercise Dataset](https://www.kaggle.com/datasets/valakhorasani/gym-members-exercise-dataset) (Kaggle, valakhorasani, 973 dòng) |

Các cột: `Age, Gender, Weight (kg), Height (m), Max_BPM, Avg_BPM, Resting_BPM, Session_Duration (hours), Calories_Burned, Workout_Type, Fat_Percentage, Water_Intake (liters), Workout_Frequency (days/week), Experience_Level, BMI`.

## Phát hiện chính

1. **Mô hình cây vượt trội.** RandomForest đạt **R² = 0.816, MAE = 2.31 điểm %** trên tập test. Hồi quy tuyến tính chỉ đạt R² ≈ 0.60.
2. **Mức kinh nghiệm gần như được sinh theo luật.** Tần suất 2 buổi/tuần luôn là mức 1, còn 5 buổi/tuần luôn là mức 3. Mức 3 luôn có buổi tập > 1,5 giờ. Vì vậy độ chính xác ~0.91 phản ánh luật sinh dữ liệu, không phản ánh khả năng thực tế.
3. **Calo tiêu hao gần như tất định.** Chỉ riêng tích `thời lượng × nhịp tim TB` đã cho R² = 0.939; thêm tuổi và giới tính thì R² = 0.987. Hội viên cũng không biết trước lượng calo, nên calo bị **loại khỏi đầu vào**. Ablation cho thấy bỏ calo không làm giảm R² (0.809 so với 0.808).
4. **Loại hình tập không mang tín hiệu.** Dự đoán `Workout_Type` chỉ đạt accuracy 0.268, so với 0.260 của baseline lớp đa số. Trung bình % mỡ, calo và nhịp tim gần như bằng nhau giữa 4 loại. Vì vậy nhóm **không** chọn bài toán này.
5. **Dấu hiệu dữ liệu tổng hợp.**
   - 9730 = 10 × 973.
   - % mỡ **giảm** khi cân nặng tăng.
   - Nhiều biến có phân phối đều.
   - Chỉ riêng các đặc trưng cơ thể (tuổi, giới tính, cân nặng, chiều cao, BMI) chỉ đạt R² 0.486.
   - Các bản "anh em" có nhiễu của cùng một dòng gốc có thể nằm ở cả train lẫn test, nên điểm số **có thể bị thổi phồng**.

## Kết quả

Giao thức đánh giá:
- Chia 80/20, phân tầng theo `Experience_Level` (seed 42).
- Tinh chỉnh từng mô hình bằng **5-fold CV trên 80 % train**: RandomizedSearchCV 20 cấu hình, hoặc GridSearch cho Ridge, KNN và LogReg.
- Chọn mô hình theo CV.
- Đánh giá **một lần** trên 20 % test.

### Hồi quy % mỡ — chọn theo MAE CV

| Mô hình | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| **RandomForest** ✅ | **2.303 ± 0.028** | 2.711 ± 0.032 | 0.813 ± 0.012 | **2.314** | **2.711** | **0.816** |
| XGBoost | 2.309 ± 0.039 | 2.724 ± 0.046 | 0.811 ± 0.013 | 2.326 | 2.732 | 0.813 |
| MLP | 2.379 ± 0.045 | 2.830 ± 0.050 | 0.796 ± 0.015 | 2.352 | 2.798 | 0.804 |
| KNN | 2.492 ± 0.032 | 2.992 ± 0.052 | 0.773 ± 0.014 | 2.486 | 2.967 | 0.780 |
| LinearRegression | 3.317 ± 0.036 | 4.000 ± 0.033 | 0.594 ± 0.021 | 3.313 | 3.979 | 0.604 |
| Ridge | 3.317 ± 0.036 | 4.000 ± 0.033 | 0.594 ± 0.021 | 3.313 | 3.979 | 0.604 |

### Phân loại mức kinh nghiệm — chọn theo macro-F1 CV

| Mô hình | CV Accuracy | CV Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---|---|---|---|
| **XGBoost** ✅ | 0.914 ± 0.007 | **0.928 ± 0.006** | **0.906** | **0.921** |
| RandomForest | 0.912 ± 0.008 | 0.926 ± 0.007 | 0.912 | 0.925 |
| MLP | 0.899 ± 0.015 | 0.914 ± 0.013 | 0.882 | 0.901 |
| LogisticRegression | 0.886 ± 0.013 | 0.904 ± 0.011 | 0.883 | 0.901 |
| KNN | 0.883 ± 0.008 | 0.899 ± 0.007 | 0.885 | 0.901 |

Cột test của các mô hình không được chọn chỉ để tham khảo. Việc chọn mô hình chỉ dựa vào CV. Toàn bộ số liệu nằm trong `reports/results/`.

### Hình minh họa

| | |
|---|---|
| ![So sánh mô hình hồi quy](reports/figures/fat_model_comparison.png) | ![Dự đoán vs thực tế](reports/figures/fat_pred_vs_actual.png) |
| ![Ma trận nhầm lẫn](reports/figures/exp_confusion_matrix.png) | ![Mức kinh nghiệm × tần suất](reports/figures/eda_experience_vs_frequency.png) |
| ![SHAP % mỡ](reports/figures/fat_shap_summary.png) | ![Calo gần như tất định](reports/figures/eda_calories_vs_duration_bpm.png) |
| ![Ma trận tương quan](reports/figures/eda_correlation_heatmap.png) | ![% mỡ theo loại hình tập](reports/figures/eda_fat_by_workout_type.png) |

Đủ 18 hình nằm trong [`reports/figures/`](reports/figures/).

## Cài đặt và chạy nhanh

Yêu cầu: **Python 3.12**. Hướng dẫn chi tiết từng bước và cách xử lý lỗi có trong [`readme.txt`](readme.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                  # huấn luyện đầy đủ (~2 phút), ghi models/ và reports/
streamlit run app.py                 # mở http://localhost:8501
```

Các lệnh khác:

```bash
python -m src.train --fast --out-dir /tmp/thu_nhanh   # chạy thử nhanh (~25 giây), không ghi đè kết quả chính
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb   # chạy lại EDA
pytest -q                            # 20 kiểm thử
```

## Cấu trúc dự án

```
.
├── app.py                      # Demo Streamlit
├── data/                       # Bộ dữ liệu CSV
├── notebooks/01_eda.ipynb      # EDA + trực quan hóa (đã chạy, có output)
├── src/
│   ├── config.py               # Đường dẫn, seed, tên cột, tập đặc trưng, miền giá trị
│   ├── data_loader.py          # DataLoader
│   ├── preprocessor.py         # Preprocessor
│   ├── model_trainer.py        # ModelTrainer (+ LabelEncodedClassifier cho XGBoost)
│   ├── evaluator.py            # Evaluator
│   ├── visualizer.py           # Visualizer
│   ├── predictor.py            # MemberPredictor (dùng trong app)
│   └── train.py                # python -m src.train [--fast] [--task fat|exp|all]
├── models/                     # *.joblib sinh ra khi huấn luyện (không đưa lên git)
├── reports/
│   ├── figures/                # 9 hình EDA + 9 hình kết quả
│   └── results/                # Bảng CV, chỉ số test, best params, findings, importance
├── tests/                      # pytest
├── report.md                   # Báo cáo (tiếng Việt)
├── readme.txt                  # Hướng dẫn cài đặt/chạy từng bước
└── requirements.txt
```

### Vai trò các lớp

| Lớp | Vai trò |
|---|---|
| `DataLoader` | Đọc CSV, kiểm tra lược đồ (đủ cột, không thiếu, giá trị phân loại hợp lệ), đổi tên cột sang snake_case, chia train/test phân tầng |
| `Preprocessor` | Tính BMI từ cân nặng/chiều cao, chọn đặc trưng (loại calo và biến mục tiêu còn lại), dựng `ColumnTransformer` (StandardScaler + OneHotEncoder) |
| `ModelTrainer` | Định nghĩa các mô hình và không gian siêu tham số, tinh chỉnh bằng 5-fold CV, chọn mô hình tốt nhất, lưu/đọc pipeline |
| `Evaluator` | Tính MAE/RMSE/R², accuracy/macro-F1/ma trận nhầm lẫn, permutation importance, SHAP |
| `Visualizer` | Vẽ các hình EDA và hình kết quả (dùng chung cho notebook và script) |
| `MemberPredictor` | Nạp mô hình đã lưu, kẹp input vào miền dữ liệu, dự đoán cho một hội viên |

## Hạn chế

- Dữ liệu tổng hợp, nhiều khả năng đã được tăng cường ×10. Điểm số có thể lạc quan hơn thực tế, và mô hình không áp dụng được cho người thật.
- `Experience_Level` gần như là hàm của tần suất và thời lượng tập.
- Không nhóm được các dòng về 973 bản gốc, nên không thể làm GroupKFold.
- Hướng phát triển: phân loại thứ bậc (ordinal), thu thập dữ liệu thật, đánh giá theo nhóm.

## Giấy phép

Mã nguồn phát hành theo [giấy phép MIT](LICENSE). Bộ dữ liệu thuộc về tác giả gốc trên Kaggle. Hãy kiểm tra giấy phép của bộ dữ liệu trước khi tái phân phối.
