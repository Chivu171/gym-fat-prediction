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
   - Nghi vấn các bản "anh em" của cùng một dòng gốc nằm ở cả train lẫn test làm **thổi phồng điểm số** đã được kiểm toán bằng GroupKFold: **không phát hiện** (xem [Kiểm toán rò rỉ](#kiểm-toán-rò-rỉ-do-dữ-liệu-tăng-cường)).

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

### Kiểm toán rò rỉ do dữ liệu tăng cường

Lệnh `python -m src.extend --only audit` (≈ 31 giây) kiểm tra xem điểm CV có bị thổi phồng do các dòng "anh em" gần trùng hay không. Chi tiết ở mục 4.4 của [`report.md`](report.md).

- Khóa trùng khớp gợi ý (Age, Gender, Workout_Type, Max_BPM, Resting_BPM) cho 9575 nhóm, trong đó 9424 nhóm chỉ có 1 dòng, nên **không dùng được**. Khoảng cách láng giềng không có bước nhảy sau k = 9 (d10/d9 = 1,015).
- Nhóm "anh em" được dựng bằng **KMeans trong từng ô Giới tính × Loại hình tập** (≈ n/10 = 973 nhóm, chỉ trên input số), rồi so sánh CV ngẫu nhiên với GroupKFold trên tập train, dùng đúng mô hình đã chọn.
- Quy tắc đặt trước: thay đổi "không đáng kể" nếu |Δ| < độ lệch chuẩn giữa các fold.

| Bài toán | CV ngẫu nhiên | GroupKFold (972 nhóm) | 30 nhóm | Kết luận |
|---|---|---|---|---|
| % mỡ, MAE (RandomForest) | 2.303 ± 0.028 | 2.308 ± 0.040 | 2.307 ± 0.133 | không đáng kể |
| Mức KN, macro-F1 (XGBoost) | 0.928 ± 0.006 | 0.927 ± 0.005 | 0.925 ± 0.006 | không đáng kể |

**Đối chứng dương:** trên 973 dòng thật nhân ×10 kèm nhiễu 0,05σ, cùng quy trình cho MAE 1.842 (KFold) → 2.458 (GroupKFold), tức **+0.616**. Vậy quy trình đủ lực phát hiện rò rỉ khi có. KNN k = 1 (mô hình "học thuộc") chỉ tăng MAE 3,8 % khi chia theo nhóm; tương quan phần dư giữa hai láng giềng là −0.008.

**Kết luận:** nghi vấn rò rỉ **không được xác nhận**. Không có file gốc nên chỉ nói được "không phát hiện", không phải "chắc chắn không có".

| | |
|---|---|
| ![CV ngẫu nhiên vs theo nhóm](reports/figures/audit_group_cv.png) | ![Đối chứng dương](reports/figures/audit_positive_control.png) |

### Khoảng dự đoán 90 % cho % mỡ

Lệnh `python -m src.extend --only intervals` (≈ 6 giây). Thay vì một "± MAE" chung, mỗi dự đoán có một **khoảng dự đoán 90 %** bằng conformal prediction. Chi tiết ở mục 4.5 của [`report.md`](report.md).

- Tập train chia 75/25 thành train-proper (fit) và calibration (tính lượng tử conformal); tập test chỉ dùng để đánh giá.
- **Split conformal** quanh RandomForest: khoảng ŷ ± q̂, rộng cố định.
- **CQR** (conformalized quantile regression) với hai GradientBoosting lượng tử 5 % / 95 %: rộng thay đổi theo hội viên.
- App dùng **CQR**, chọn bằng quy tắc chỉ dùng dữ liệu train: phần dư ở nhóm buổi tập > 1,5 giờ có độ lệch chuẩn khác phần còn lại 2,10 lần (ngưỡng 1,25).

| Phương pháp | Độ phủ test (CI 95 %) | Độ rộng TB | Độ phủ mức 1 / 2 / 3 | Độ rộng mức 3 |
|---|---|---|---|---|
| Split conformal | 0.901 (0.887–0.914) | 8.70 | 0.877 / 0.870 / 1.000 | 8.70 |
| **CQR** (app) | 0.885 (0.870–0.898) | **8.02** | 0.891 / 0.898 / 0.845 | **4.31** |

Split conformal đạt đúng 90 % tổng thể nhưng phủ thiếu ở mức 1–2 và phủ thừa ở mức 3. CQR thích nghi (khoảng ở mức 3 hẹp bằng một nửa) nhưng độ phủ tổng thể hơi dưới 90 % và phủ thiếu ở mức 3. Nhóm không đổi phương pháp sau khi xem tập test.

| | |
|---|---|
| ![Độ phủ và độ rộng](reports/figures/fat_intervals_coverage.png) | ![Ví dụ khoảng dự đoán](reports/figures/fat_intervals_examples.png) |

### Phân khúc hội viên

Lệnh `python -m src.extend --only segments` (≈ 4 giây). KMeans trên 7 biến hành vi + cơ thể đã chuẩn hóa (tuổi, BMI, tần suất, thời lượng, nhịp tim TB, nhịp tim nghỉ, lượng nước), không dùng biến mục tiêu. Chi tiết ở mục 4.6 của [`report.md`](report.md).

- **Chọn k** theo quy tắc đặt trước: argmax silhouette trong k = 3..6 → **k = 3** (silhouette 0.164; k = 2 cho 0.181 nhưng quá thô). Ổn định qua 5 seed: ARI 0.994.
- **Trung thực:** silhouette ≈ 0.16 là cấu trúc cụm yếu; các phân khúc là cách chia hữu ích để mô tả, không phải "kiểu hội viên" tách biệt rõ.
- **Tên tiếng Việt** sinh tất định từ z-score tâm cụm (mức hoạt động + đặc điểm phụ nổi bật).

| Phân khúc | Tỉ lệ | Buổi/tuần × giờ | BMI | Nước | % mỡ TB | % mức 3 | % nữ |
|---|---|---|---|---|---|---|---|
| Tập chăm, buổi dài (uống nhiều nước) | 24 % | 4.41 × 1.69 | 24.5 | 3.13 | 16.8 | 81 % | 40 % |
| Tập đều, mức vừa (BMI cao) | 24 % | 2.92 × 1.10 | 33.0 | 2.94 | 25.6 | 0 % | 11 % |
| Tập đều, mức vừa (uống ít nước) | 52 % | 3.02 × 1.13 | 21.6 | 2.25 | 28.5 | 0 % | 68 % |

Phân khúc "tập chăm" trùng 81 % với mức kinh nghiệm 3 dù mức kinh nghiệm không được dùng để phân cụm. Với k = 3 không có cụm nào đủ ít hoạt động để gọi là "người mới". App hiển thị phân khúc của hội viên đang nhập và bảng hồ sơ trong mục **"Phân khúc hội viên"**.

| | |
|---|---|
| ![PCA 2D](reports/figures/segments_pca.png) | ![Hồ sơ phân khúc](reports/figures/segments_profile.png) |

### Hình minh họa

| | |
|---|---|
| ![So sánh mô hình hồi quy](reports/figures/fat_model_comparison.png) | ![Dự đoán vs thực tế](reports/figures/fat_pred_vs_actual.png) |
| ![Ma trận nhầm lẫn](reports/figures/exp_confusion_matrix.png) | ![Mức kinh nghiệm × tần suất](reports/figures/eda_experience_vs_frequency.png) |
| ![SHAP % mỡ](reports/figures/fat_shap_summary.png) | ![Calo gần như tất định](reports/figures/eda_calories_vs_duration_bpm.png) |
| ![Ma trận tương quan](reports/figures/eda_correlation_heatmap.png) | ![% mỡ theo loại hình tập](reports/figures/eda_fat_by_workout_type.png) |

Đủ 25 hình nằm trong [`reports/figures/`](reports/figures/).

## Cài đặt và chạy nhanh

Yêu cầu: **Python 3.12**. Hướng dẫn chi tiết từng bước và cách xử lý lỗi có trong [`readme.txt`](readme.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                  # huấn luyện đầy đủ (~2 phút), ghi models/ và reports/
python -m src.extend                 # các phân tích mở rộng (cần models/ ở bước trên)
streamlit run app.py                 # mở http://localhost:8501
```

Các lệnh khác:

```bash
python -m src.train --fast --out-dir /tmp/thu_nhanh   # chạy thử nhanh (~25 giây), không ghi đè kết quả chính
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb   # chạy lại EDA
pytest -q                            # 35 kiểm thử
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
│   ├── audit.py                # LeakageAuditor (kiểm toán rò rỉ)
│   ├── intervals.py            # FatIntervalModel (khoảng dự đoán conformal)
│   ├── segmentation.py         # MemberSegmenter (phân khúc KMeans)
│   ├── extend.py               # python -m src.extend [--fast] [--only audit intervals segments]
│   └── train.py                # python -m src.train [--fast] [--task fat|exp|all]
├── models/                     # *.joblib sinh ra khi huấn luyện (không đưa lên git)
├── reports/
│   ├── figures/                # 9 hình EDA + 9 hình kết quả + 7 hình mở rộng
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
| `LeakageAuditor` | Dựng nhóm "anh em" bằng KMeans, so sánh CV ngẫu nhiên với GroupKFold, đối chứng dương ×10 |
| `FatIntervalModel` | Khoảng dự đoán 90 % cho % mỡ: split conformal và CQR, đánh giá độ phủ |
| `MemberSegmenter` | Chọn k theo silhouette, KMeans, đặt tên phân khúc tiếng Việt, bảng hồ sơ, PCA 2D |
| `MemberPredictor` | Nạp mô hình đã lưu, kẹp input vào miền dữ liệu, dự đoán cho một hội viên |

## Hạn chế

- Dữ liệu tổng hợp, nhiều khả năng đã được tăng cường ×10. Mô hình không áp dụng được cho người thật.
- `Experience_Level` gần như là hàm của tần suất và thời lượng tập.
- Không có file gốc 973 dòng nên nhóm "anh em" chỉ dựng gần đúng bằng KMeans. Kiểm toán GroupKFold không phát hiện rò rỉ, nhưng không chứng minh được là không có.
- Hướng phát triển: phân loại thứ bậc (ordinal), thu thập dữ liệu thật, ghép dòng với file gốc để kiểm toán với nhóm thật.

## Giấy phép

Mã nguồn phát hành theo [giấy phép MIT](LICENSE). Bộ dữ liệu thuộc về tác giả gốc trên Kaggle. Hãy kiểm tra giấy phép của bộ dữ liệu trước khi tái phân phối.
