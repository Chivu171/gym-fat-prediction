# BÁO CÁO ĐỒ ÁN MÔN HỌC
## Nhập môn Khoa học dữ liệu (IT4142)
# Ước tính % mỡ cơ thể và xếp mức tập cho hội viên phòng gym

**Nhóm thực hiện:**
- [Họ tên – MSSV]
- [Họ tên – MSSV]
- [Họ tên – MSSV]

**Giảng viên hướng dẫn:** [Họ tên giảng viên]

*(Bản nháp. Mọi số liệu trong báo cáo được sao chép từ các file trong `reports/results/`, sinh ra bởi lệnh `python -m src.train`.)*

---

## 1. Giới thiệu bài toán

### 1.1. Bối cảnh

Phòng gym thường muốn nắm nhanh thể trạng và trình độ của hội viên mới để xếp lớp, gợi ý lịch tập hoặc chọn huấn luyện viên phù hợp. Tuy nhiên, đo % mỡ cơ thể chính xác cần thiết bị chuyên dụng (DEXA, cân trở kháng sinh học), còn đánh giá kinh nghiệm thì cần huấn luyện viên quan sát trực tiếp. Đề tài này tìm cách **ước tính hai đại lượng đó chỉ từ những thông tin hội viên có thể tự khai hoặc đo nhanh**: tuổi, giới tính, cân nặng, chiều cao, nhịp tim, thói quen tập luyện và lượng nước uống.

### 1.2. Phát biểu bài toán

- **Bài toán chính — hồi quy.**
  - Đầu vào: thông tin hội viên.
  - Đầu ra: `Fat_Percentage`, tức % mỡ cơ thể (số thực, 10–35 %).
- **Bài toán phụ — phân loại.**
  - Đầu vào: cùng bộ thông tin trên.
  - Đầu ra: `Experience_Level` ∈ {1 = mới bắt đầu, 2 = trung cấp, 3 = nâng cao}.

Hai mô hình dùng **chung một bộ đầu vào** để ứng dụng demo chỉ cần một biểu mẫu. Mô hình này không dùng biến mục tiêu của mô hình kia làm đầu vào (xem 3.2).

### 1.3. Mục tiêu

1. Thực hiện trọn vẹn quy trình khoa học dữ liệu: thu thập → kiểm tra → EDA → tiền xử lý → mô hình hóa → đánh giá → giải thích → ứng dụng.
2. So sánh 6 mô hình hồi quy và 5 mô hình phân loại, có tinh chỉnh siêu tham số bằng 5-fold cross-validation.
3. Giải thích mô hình bằng permutation importance và SHAP.
4. Xây dựng ứng dụng web demo bằng Streamlit.
5. Đánh giá **trung thực** chất lượng và giới hạn của dữ liệu.

---

## 2. Dữ liệu

### 2.1. Nguồn và mô tả

Bộ dữ liệu `gym_members_exercise_tracking_9730.csv` gồm **9730 dòng × 15 cột**:

| Cột | Kiểu | Mô tả | Miền giá trị |
|---|---|---|---|
| Age | số nguyên | Tuổi | 18–59 |
| Gender | phân loại | Giới tính | Male / Female |
| Weight (kg) | số thực | Cân nặng | 40–129,9 |
| Height (m) | số thực | Chiều cao | 1,50–2,00 |
| Max_BPM | số nguyên | Nhịp tim tối đa khi tập | 160–199 |
| Avg_BPM | số nguyên | Nhịp tim trung bình khi tập | 120–169 |
| Resting_BPM | số nguyên | Nhịp tim lúc nghỉ | 50–74 |
| Session_Duration (hours) | số thực | Thời lượng mỗi buổi | 0,5–2,0 |
| Calories_Burned | số thực | Calo tiêu hao mỗi buổi | 303–1783 |
| Workout_Type | phân loại | Loại hình tập | Cardio / HIIT / Strength / Yoga |
| **Fat_Percentage** | số thực | **% mỡ cơ thể (mục tiêu chính)** | 10–35 |
| Water_Intake (liters) | số thực | Lượng nước uống/ngày | 1,5–3,7 |
| Workout_Frequency (days/week) | số nguyên | Số buổi tập/tuần | 2–5 |
| **Experience_Level** | số nguyên | **Mức kinh nghiệm (mục tiêu phụ)** | 1–3 |
| BMI | số thực | Chỉ số khối cơ thể | 11,4–50,5 |

Đặc điểm chính của bộ dữ liệu:
- Không có giá trị thiếu và không có dòng trùng lặp hoàn toàn.
- Phân bố mức kinh nghiệm 1/2/3 là 3669 / 4127 / 1934, tức **mất cân bằng**.
- Giới tính gồm 5103 nam và 4627 nữ.
- Bốn loại hình tập có số lượng gần bằng nhau.

### 2.2. Nguồn gốc — dữ liệu tăng cường

Bộ dữ liệu nhiều khả năng là **bản tăng cường (augmented) ×10** của *Gym Members Exercise Dataset* trên Kaggle (tác giả valakhorasani, 973 dòng × 15 cột, cùng tên cột). Có ba bằng chứng:

1. 9730 = 10 × 973, khớp chính xác.
2. Không có dòng trùng hoàn toàn, nhưng các điểm nằm gần nhau bất thường. Trong không gian đã chuẩn hóa, trung vị khoảng cách tới láng giềng gần nhất là **1,20** trên toàn bộ dữ liệu, so với **1,62** trên một mẫu ngẫu nhiên 973 dòng (tỉ lệ 1,35×). Nếu chỉ do mật độ tăng 10 lần trong ~13 chiều, tỉ lệ kỳ vọng chỉ khoảng 1,19×.
3. Nhiều dấu hiệu dữ liệu tổng hợp khác (mục 2.3).

**Hệ quả:** các bản "anh em" có nhiễu của cùng một hội viên gốc có thể rơi vào cả tập train lẫn tập test, khiến điểm đánh giá **có thể lạc quan hơn thực tế**. Vì không có file gốc để nhóm các dòng lại, nhóm dựng các nhóm "anh em" gần đúng bằng KMeans và kiểm toán nghi vấn này bằng GroupKFold ở **mục 4.4**. Kết quả: **không phát hiện điểm số giảm** khi CV theo nhóm, dù một đối chứng dương cho thấy quy trình phát hiện được rò rỉ khi rò rỉ có thật.

### 2.3. Phân tích khám phá (EDA)

Toàn bộ EDA nằm trong `notebooks/01_eda.ipynb`, và hình được lưu tại `reports/figures/eda_*.png`.

**Phân phối** (`eda_distributions.png`, `eda_categorical_counts.png`): tuổi, nhịp tim và lượng nước có phân phối gần **đều** thay vì hình chuông. BMI có giá trị rất cực đoan (11,4 và 50,5), nhưng vẫn khớp đúng với cân nặng/chiều cao. Nhóm giữ nguyên các giá trị này, vì chúng không phải lỗi nhập liệu mà là đặc điểm của bộ sinh dữ liệu.

**Tương quan** (`eda_correlation_heatmap.png`). % mỡ có tương quan mạnh nhất với:

| Biến | r với % mỡ |
|---|---|
| Mức kinh nghiệm | −0,66 |
| Calo tiêu hao | −0,60 |
| Lượng nước | −0,60 |
| Thời lượng buổi tập | −0,58 |
| Tần suất | −0,54 |
| Cân nặng | −0,23 |

Điều đáng chú ý là % mỡ **giảm khi cân nặng tăng**, trái với trực giác sinh lý.

**So sánh nhóm** (`eda_fat_by_gender.png`, `eda_fat_by_experience.png`, `eda_fat_by_workout_type.png`):
- Nữ có % mỡ trung bình cao hơn nam khoảng 5 điểm %.
- Mức 3 có % mỡ 10–20 %, trong khi mức 1 và 2 nằm trong 20–35 %.
- Bốn loại hình tập có % mỡ trung bình gần như bằng nhau:

| Loại hình | % mỡ TB | Calo TB | Nhịp tim TB |
|---|---|---|---|
| Cardio | 25,39 | 889,1 | 143,7 |
| HIIT | 24,59 | 917,1 | 143,9 |
| Strength | 25,48 | 895,5 | 143,3 |
| Yoga | 24,35 | 924,3 | 143,5 |

(Số liệu trên tập train, `findings.json`.)

**Mức kinh nghiệm được sinh theo luật** (`eda_experience_vs_frequency.png`, `eda_pairplot_key.png`):

| Mức | Tần suất (buổi/tuần) | Thời lượng (giờ) | % mỡ |
|---|---|---|---|
| 1 | 2–3 | 0,50–1,50 | 20–35 |
| 2 | 3–4 | 1,00–1,50 | 20–34,9 |
| 3 | 4–5 | 1,51–2,00 | 10–20 |

Tần suất 2 → luôn là mức 1; tần suất 5 → luôn là mức 3. Ranh giới chỉ mơ hồ ở tần suất 3 (mức 1 hay 2) và tần suất 4 (mức 2 hay 3). Đây là phát hiện quan trọng nhất về độ trung thực của kết quả (xem 4.2).

**Calo gần như tất định** (`eda_calories_vs_duration_bpm.png`):
- Hồi quy tuyến tính calo theo một biến duy nhất là tích `thời lượng × nhịp tim TB` đạt R² (5-fold CV) = **0,939**.
- RandomForest với thời lượng, nhịp tim TB, tuổi và giới tính đạt R² = **0,987**.

Vì vậy calo gần như là biến suy diễn. Nhóm không chọn nó làm bài toán chính.

**Loại hình tập không có tín hiệu.**
- RandomForest dự đoán `Workout_Type` từ mọi cột còn lại chỉ đạt accuracy **0,268**, so với **0,260** của baseline "luôn đoán lớp đa số".
- Vì vậy nhóm **không** chọn dự đoán loại hình tập, và ghi nhận đây là một phát hiện.

---

## 3. Phương pháp

### 3.1. Quy trình tổng thể

```
CSV ──► DataLoader (kiểm tra lược đồ, đổi tên cột)
     ──► chia 80/20 phân tầng theo Experience_Level (seed 42)
     ──► với mỗi bài toán, mỗi mô hình:
            Pipeline = Preprocessor (BMI, StandardScaler, OneHotEncoder) + mô hình
            tinh chỉnh siêu tham số bằng 5-fold CV trên tập train (80 %)
     ──► chọn mô hình tốt nhất theo CV ──► đánh giá MỘT LẦN trên tập test (20 %)
     ──► permutation importance + SHAP ──► lưu models/*.joblib ──► app Streamlit
```

### 3.2. Lựa chọn đặc trưng

| Đặc trưng | % mỡ | Mức KN | Lý do |
|---|---|---|---|
| Tuổi, cân nặng, chiều cao, BMI, 3 chỉ số nhịp tim, thời lượng, lượng nước, tần suất | ✔ | ✔ | Hội viên khai được |
| Giới tính, loại hình tập (one-hot) | ✔ | ✔ | Hội viên khai được |
| `Calories_Burned` | ✘ | ✘ | Gần như tất định từ thời lượng × nhịp tim. Hội viên không biết trước |
| `Experience_Level` | ✘ | (mục tiêu) | Tránh vòng lặp trong app: không thể hỏi mức rồi lại đoán mức |
| `Fat_Percentage` | (mục tiêu) | ✘ | Như trên |

**BMI** do `Preprocessor` tự tính lại từ cân nặng/chiều cao, nên app không hỏi BMI và không thể nhận giá trị mâu thuẫn. Giá trị tính lại khớp với cột gốc trong sai số làm tròn.

**Kiểm chứng bằng ablation.** Nhóm chạy RandomForest cố định, 5-fold CV trên tập train (`findings.json` → `ablation_random_forest`):

| Bài toán | Tập đặc trưng | MAE / Accuracy | R² / Macro-F1 |
|---|---|---|---|
| % mỡ | Đặc trưng chính | 2,319 | 0,809 |
| % mỡ | + Calories | 2,321 | 0,808 |
| % mỡ | + Experience_Level | 2,314 | 0,809 |
| % mỡ | + Calories + Experience_Level | 2,316 | 0,809 |
| % mỡ | Chỉ đặc trưng cơ thể (tuổi, giới tính, cân nặng, chiều cao, BMI) | 3,554 | 0,486 |
| Mức KN | Đặc trưng chính | 0,912 | 0,925 |
| Mức KN | + Calories | 0,911 | 0,924 |
| Mức KN | + Fat_Percentage | 0,911 | 0,925 |

Loại bỏ calo và biến mục tiêu còn lại **không làm giảm** chất lượng của mô hình cây. Riêng mô hình tuyến tính thì hưởng lợi khi có `Experience_Level`: R² tăng từ 0,594 lên 0,635 (`ablation_linear_fat`). Điều này giải thích vì sao baseline R² 0,64 của hồi quy tuyến tính trong đề bài cao hơn kết quả của nhóm.

### 3.3. Tiền xử lý

- **Không cần điền khuyết**, vì dữ liệu không có giá trị thiếu.
- **Chuẩn hóa:** `StandardScaler` cho 10 cột số. Bước này cần cho KNN, MLP và các mô hình tuyến tính, và vô hại với mô hình cây.
- **Mã hóa:** `OneHotEncoder(handle_unknown="ignore")` cho giới tính và loại hình tập.
- Toàn bộ được đóng gói trong `sklearn.Pipeline`, nên bộ chuẩn hóa được **fit riêng trong từng fold CV**, không rò rỉ thông tin từ fold kiểm định. Pipeline đã lưu nhận trực tiếp input thô của hội viên.

### 3.4. Mô hình và không gian siêu tham số

| Bài toán | Mô hình | Siêu tham số tinh chỉnh | Cách tìm |
|---|---|---|---|
| Hồi quy | LinearRegression | — | — |
| Hồi quy | Ridge | alpha ∈ {0,01 … 1000} | Grid |
| Cả hai | KNN | n_neighbors ∈ {3,5,7,11,15,21,31}, weights | Grid |
| Phân loại | LogisticRegression (L2) | alpha = 1/C ∈ {0,01 … 100} | Grid |
| Cả hai | RandomForest | n_estimators, max_depth, min_samples_leaf, max_features | Random, 20 cấu hình |
| Cả hai | XGBoost | n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight | Random, 20 cấu hình |
| Cả hai | MLP | hidden_layer_sizes, alpha, learning_rate_init (early stopping) | Random, 20 cấu hình |

Vì đề bài liệt kê các mô hình hồi quy, nên với bài toán phân loại nhóm dùng các mô hình tương ứng. LogisticRegression với chuẩn hóa L2 thay cho LinearRegression/Ridge, và còn cho ra xác suất để hiển thị trong app. XGBoost yêu cầu nhãn 0..k−1, nên nhóm viết lớp bọc nhỏ `LabelEncodedClassifier` để mô hình nhận trực tiếp nhãn 1–3.

### 3.5. Giao thức đánh giá

- Chia **80/20 phân tầng theo `Experience_Level`** (seed 42). Hai bài toán dùng **chung** một phép chia, nên tập test là cùng một nhóm hội viên. Kích thước: train 7784 dòng, test 1946 dòng.
- **5-fold CV trên tập train** để tinh chỉnh: `KFold` cho hồi quy, `StratifiedKFold` cho phân loại. Báo cáo mean ± std của cấu hình tốt nhất.
- **Tiêu chí chọn mô hình:**
  - Hồi quy: **MAE CV nhỏ nhất**. Đơn vị là điểm %, dễ hiểu. Độ bất định của từng dự đoán được báo bằng khoảng dự đoán 90 % (mục 4.5).
  - Phân loại: **macro-F1 CV lớn nhất**, vì các lớp mất cân bằng.
- **Tập test chỉ dùng một lần**, sau khi đã chọn mô hình. Điểm test của các mô hình còn lại chỉ để tham khảo.
- **Chỉ số:**
  - Hồi quy: MAE, RMSE, R².
  - Phân loại: accuracy, macro-F1, ma trận nhầm lẫn.

### 3.6. Giải thích mô hình

- **Permutation importance** trên tập test cho mô hình tốt nhất. Phương pháp này độc lập với loại mô hình: hoán vị từng cột input thô và đo mức tăng MAE hoặc mức giảm macro-F1, lặp 10 lần.
- **SHAP TreeExplainer** cho mô hình cây tốt nhất, trên mẫu 500 dòng của tập test:
  - Hồi quy: biểu đồ beeswarm.
  - Phân loại: biểu đồ cột mean |SHAP| theo từng lớp.

---

## 4. Kết quả thí nghiệm

Toàn bộ lần chạy đầy đủ mất **≈ 103 giây** trên MacBook 10 nhân (`run_summary.json`).

### 4.1. Hồi quy % mỡ cơ thể

| Mô hình | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|
| **RandomForest** ✅ | **2,303 ± 0,028** | 2,711 ± 0,032 | 0,813 ± 0,012 | **2,314** | **2,711** | **0,816** |
| XGBoost | 2,309 ± 0,039 | 2,724 ± 0,046 | 0,811 ± 0,013 | 2,326 | 2,732 | 0,813 |
| MLP | 2,379 ± 0,045 | 2,830 ± 0,050 | 0,796 ± 0,015 | 2,352 | 2,798 | 0,804 |
| KNN | 2,492 ± 0,032 | 2,992 ± 0,052 | 0,773 ± 0,014 | 2,486 | 2,967 | 0,780 |
| LinearRegression | 3,317 ± 0,036 | 4,000 ± 0,033 | 0,594 ± 0,021 | 3,313 | 3,979 | 0,604 |
| Ridge | 3,317 ± 0,036 | 4,000 ± 0,033 | 0,594 ± 0,021 | 3,313 | 3,979 | 0,604 |

Siêu tham số tốt nhất của RandomForest: `n_estimators=100, max_depth=8, min_samples_leaf=4, max_features=1.0`.

**Nhận xét:**
- Các mô hình phi tuyến (RandomForest, XGBoost, MLP, KNN) vượt xa mô hình tuyến tính: R² 0,77–0,82 so với 0,59–0,60. Quan hệ giữa đặc trưng và % mỡ là phi tuyến. Ví dụ, mức 3 có "bước nhảy" xuống 10–20 % khi thời lượng buổi tập vượt 1,5 giờ.
- RandomForest và XGBoost gần như ngang nhau: chênh lệch MAE CV 0,006 nhỏ hơn độ lệch chuẩn giữa các fold.
- Ridge không cải thiện so với LinearRegression (alpha tối ưu = 0,01), vì số đặc trưng ít và không có đa cộng tuyến nghiêm trọng.
- Điểm CV và điểm test rất gần nhau, nên không có dấu hiệu quá khớp với tập train. Rủi ro rò rỉ do dữ liệu tăng cường (2.2) được kiểm toán riêng ở mục 4.4: MAE CV gần như không đổi khi chuyển sang GroupKFold.
- Biểu đồ dự đoán vs thực tế (`fat_pred_vs_actual.png`) và phần dư (`fat_residuals.png`) cho thấy phần dư gần đối xứng quanh 0, với MAE ≈ 2,3 điểm %. Mô hình cây không ngoại suy ra ngoài miền 10–35 %.

**Độ quan trọng đặc trưng** (`fat_permutation_importance.png`, `fat_shap_summary.png`):

| Đặc trưng | Permutation (mức tăng MAE) | mean \|SHAP\| (RandomForest) |
|---|---|---|
| Thời lượng buổi tập | 3,244 | 3,837 |
| Giới tính | 1,142 | 1,370 (Male) + 0,897 (Female) |
| Lượng nước | 0,071 | 0,149 |
| Cân nặng | 0,054 | 0,139 |
| Nhịp tim TB | 0,012 | — |

Thời lượng buổi tập và giới tính chiếm gần như toàn bộ khả năng dự đoán. Loại hình tập có độ quan trọng ≈ 0, khớp với phát hiện ở mục 2.3.

### 4.2. Phân loại mức kinh nghiệm

| Mô hình | CV Accuracy | CV Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---|---|---|---|
| **XGBoost** ✅ | 0,914 ± 0,007 | **0,928 ± 0,006** | **0,906** | **0,921** |
| RandomForest | 0,912 ± 0,008 | 0,926 ± 0,007 | 0,912 | 0,925 |
| MLP | 0,899 ± 0,015 | 0,914 ± 0,013 | 0,882 | 0,901 |
| LogisticRegression | 0,886 ± 0,013 | 0,904 ± 0,011 | 0,883 | 0,901 |
| KNN | 0,883 ± 0,008 | 0,899 ± 0,007 | 0,885 | 0,901 |

Siêu tham số tốt nhất của XGBoost: `n_estimators=600, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.7, min_child_weight=3`.

**Ma trận nhầm lẫn của XGBoost trên tập test** (`exp_confusion_matrix.png`):

| Thực tế \ Dự đoán | Mức 1 | Mức 2 | Mức 3 |
|---|---|---|---|
| Mức 1 | **601** | 133 | 0 |
| Mức 2 | 50 | **775** | 0 |
| Mức 3 | 0 | 0 | **387** |

**Nhận xét:**
- **Mức 3 được phân loại đúng 100 %**, vì mức 3 luôn có buổi tập > 1,5 giờ, trong khi mức 1 và 2 luôn ≤ 1,5 giờ.
- Mọi lỗi đều nằm giữa **mức 1 và mức 2**, hai mức trùng nhau ở tần suất 3 buổi/tuần và thời lượng 1,0–1,5 giờ. Không có lỗi nhảy cách (1 ↔ 3).
- Permutation importance và SHAP (`exp_permutation_importance.png`, `exp_shap_summary.png`) cho thấy hai đặc trưng **thời lượng buổi tập** (mức giảm macro-F1 0,391) và **tần suất** (0,212) gần như quyết định toàn bộ. Các đặc trưng khác < 0,004.
- **Diễn giải trung thực:** độ chính xác ~0,91 phản ánh **luật sinh dữ liệu**, không phản ánh khả năng đánh giá trình độ tập luyện ngoài thực tế. Một luật if-else đơn giản theo tần suất và thời lượng cũng sẽ đạt kết quả tương tự.
- XGBoost được chọn vì macro-F1 CV cao hơn RandomForest một chút (0,928 so với 0,926). Trên tập test, RandomForest lại nhỉnh hơn (0,925 so với 0,921). Hai mô hình ngang nhau trong phạm vi nhiễu, và nhóm giữ nguyên quy tắc chọn theo CV để tránh "chọn theo tập test".

### 4.3. So sánh với baseline đề bài

| Chỉ số | Baseline đề bài (5-fold CV toàn bộ dữ liệu) | Kết quả nhóm (test) |
|---|---|---|
| % mỡ, LinearRegression R² | 0,64 (có Experience_Level) | 0,604 (không có Experience_Level); 0,635 nếu thêm vào |
| % mỡ, RandomForest R² / MAE | 0,81 / 2,33 | **0,816 / 2,314** |
| Mức KN, RandomForest accuracy | 0,91 | 0,912 (RF); 0,906 (XGBoost được chọn) |

Kết quả của nhóm tái lập được các baseline, dù đã bỏ calo và biến mục tiêu chéo ra khỏi đầu vào.

### 4.4. Kiểm toán rò rỉ do dữ liệu tăng cường

**Câu hỏi.** Nếu 9730 dòng là 973 dòng gốc nhân ×10 kèm nhiễu, KFold ngẫu nhiên sẽ đặt các bản "anh em" của cùng một dòng gốc vào cả train lẫn validation. Mô hình khi đó chỉ cần "nhớ" anh em là đoán đúng, và điểm CV/test bị thổi phồng. Cách kiểm tra chuẩn là **GroupKFold** theo dòng gốc (Roberts et al., 2017). Lệnh: `python -m src.extend --only audit` (≈ 31 giây). Kết quả: `audit_summary.json`, `audit_group_cv.csv`.

**Dựng nhóm "anh em".**
- Khóa trùng khớp tuyệt đối gợi ý trong đề (Age, Gender, Workout_Type, Max_BPM, Resting_BPM) **không dùng được**: 9575 nhóm, trong đó 9424 nhóm chỉ có 1 dòng, nhóm lớn nhất có 3 dòng. Nếu có tăng cường thì các cột số nguyên cũng đã bị làm nhiễu.
- Đường cong khoảng cách tới láng giềng thứ k (10 input số đã chuẩn hóa) tăng đều, **không có bước nhảy sau k = 9**: d10/d9 = 1,015. Bản sao ×10 thật sẽ tạo bước nhảy rõ.
- Trung vị khoảng cách 1-NN là 1,044 trên toàn bộ dữ liệu so với 1,469 trên mẫu 973 dòng (tỉ lệ 1,41×). Đây vẫn là bằng chứng duy nhất cho giả thuyết tăng cường, và nó yếu vì các cột cân nặng/chiều cao/BMI tương quan làm giảm số chiều hiệu dụng. (Mục 2.2 dùng tập cột khác nên ra 1,35×.)
- Vì vậy nhóm được dựng bằng **KMeans trong từng ô Giới tính × Loại hình tập**, tổng số cụm ≈ n/10 = 973, chỉ trên 10 input số đã chuẩn hóa (không dùng biến mục tiêu, để không lẫn "rò rỉ" với "ngoại suy"). Để kiểm tra độ nhạy, lặp lại với 300, 100 và 30 nhóm (chia càng thô càng bi quan).

**Giao thức.** Dùng đúng mô hình đã chọn với siêu tham số đã tinh chỉnh (RandomForest cho % mỡ, XGBoost cho mức), chỉ trên **tập train 7784 dòng** (tập test không dùng). So sánh KFold(5) với GroupKFold(5) cho % mỡ; StratifiedKFold(5) với StratifiedGroupKFold(5) cho mức. **Quy tắc kết luận đặt trước khi chạy:** thay đổi là "không đáng kể" nếu |Δ| nhỏ hơn độ lệch chuẩn giữa các fold của CV ngẫu nhiên.

| Bài toán | Chỉ số | CV ngẫu nhiên | 972 nhóm | 300 nhóm | 100 nhóm | 30 nhóm | Kết luận |
|---|---|---|---|---|---|---|---|
| % mỡ (RandomForest) | MAE | 2,303 ± 0,028 | 2,308 ± 0,040 | 2,301 ± 0,050 | 2,306 ± 0,072 | 2,307 ± 0,133 | Δ = +0,005 < 0,028 → **không đáng kể** |
| Mức KN (XGBoost) | macro-F1 | 0,928 ± 0,006 | 0,927 ± 0,005 | 0,925 ± 0,008 | 0,925 ± 0,006 | 0,925 ± 0,006 | Δ = −0,001 < 0,006 → **không đáng kể** |

(KMeans cho 972 thay vì 973 cụm do làm tròn khi chia theo ô.)

**Quy trình có đủ "lực" để phát hiện rò rỉ không? — Đối chứng dương.** Lấy 973 dòng thật trong tập train, nhân ×10 và cộng nhiễu Gauss (σ = 0,05 hoặc 0,15 lần độ lệch chuẩn của từng cột, kể cả % mỡ), rồi chạy đúng quy trình trên:

| Dữ liệu | ARI (KMeans vs nhóm thật) | MAE KFold | MAE GroupKFold (nhóm thật) | MAE GroupKFold (nhóm KMeans) | Chênh lệch |
|---|---|---|---|---|---|
| Dữ liệu thật | — | 2,303 | — | 2,308 | +0,005 |
| Bản sao ×10, nhiễu 0,05σ | 0,999 | 1,842 | 2,441 | 2,458 | **+0,616** |
| Bản sao ×10, nhiễu 0,15σ | 0,972 | 2,187 | 2,494 | 2,521 | **+0,335** |

KMeans khôi phục gần đúng nhóm thật (ARI ≥ 0,97), và GroupKFold làm MAE tăng rõ khi rò rỉ có thật (`audit_positive_control.png`).

**Hai lăng kính phụ.**
- *"Chim hoàng yến" KNN k = 1* — mô hình học thuộc giỏi nhất: MAE 3,156 (ngẫu nhiên) → 3,276 (theo nhóm), tăng 3,8 %. Nếu có bản sao gần trùng, KNN-1 sẽ gần hoàn hảo trên KFold; ở đây nó kém xa RandomForest (2,30).
- *Tương quan phần dư anh em:* tương quan giữa phần dư out-of-fold của một dòng và của láng giềng gần nhất là r = −0,008 (cặp ngẫu nhiên: −0,013). Anh em không chia sẻ "nhiễu" của dòng gốc.

**Kết luận trung thực.** Nghi vấn ở mục 2.2 **không được xác nhận**: điểm của hai mô hình tốt nhất không giảm khi CV theo nhóm, trong khi cùng quy trình phát hiện rõ rò rỉ trên dữ liệu ×10 nhân tạo. Cách giải thích hợp lý là mô hình học **luật sinh dữ liệu** (thời lượng buổi tập, giới tính) chứ không học thuộc láng giềng. **Giới hạn:** không có file gốc 973 dòng nên ta chỉ nói được "không phát hiện", không chứng minh được "không có". Nếu bộ tăng cường dùng nhiễu lớn (cỡ khoảng cách giữa các hội viên thật), các bản anh em không còn khác gì hai hội viên khác nhau, và khi đó cũng không còn gì để rò rỉ.

### 4.5. Khoảng dự đoán cho % mỡ

**Vì sao cần.** Một MAE chung (≈ 2,3 điểm %) nói sai số *trung bình*, không nói "% mỡ thật của hội viên này có thể nằm trong khoảng nào". Phần dư lại **không đồng đều**: trên tập calibration, độ lệch chuẩn phần dư của RandomForest là 1,40 ở nhóm buổi tập > 1,5 giờ (mức 3, % mỡ 10–20 %) so với 2,93 ở phần còn lại. Lệnh: `python -m src.extend --only intervals` (≈ 6 giây). Kết quả: `fat_intervals.json`, `fat_intervals_by_group.csv`.

**Phương pháp** (α = 0,10, mục tiêu độ phủ 90 %):
- **(A) Split conformal** (Lei et al., 2018): fit RandomForest đã chọn (giữ siêu tham số) trên *train-proper*, điểm số = |y − ŷ| trên *calibration*, lượng tử hữu hạn mẫu q̂ = giá trị nhỏ thứ ⌈(n+1)(1−α)⌉. Khoảng = ŷ ± q̂, độ rộng cố định.
- **(B) CQR — conformalized quantile regression** (Romano et al., 2019): hai `GradientBoostingRegressor(loss="quantile")` ở mức 5 % và 95 % (300 cây, độ sâu 3, learning rate 0,05; **cố định, không tinh chỉnh**), điểm số = max(L − y, y − H). Khoảng = [L − q̂, H + q̂], độ rộng thay đổi theo hội viên.
- **Chia dữ liệu:** tập train 7784 dòng chia tiếp 75/25 (seed 42) thành train-proper 5838 dòng và calibration 1946 dòng. **Tập test 1946 dòng chỉ dùng để đánh giá**, đúng tinh thần "test dùng một lần".

**Chọn phương pháp cho app — không nhìn tập test.** Quy tắc đặt trước: dùng CQR nếu tỉ lệ độ lệch chuẩn phần dư (trên calibration) giữa nhóm thời lượng > 1,5 giờ và phần còn lại ≥ 1,25; ngược lại dùng split conformal. Tỉ lệ đo được là **2,10**, nên app dùng **CQR**.

**Kết quả trên tập test** (CI 95 % Wilson cho độ phủ):

| Phương pháp | Độ phủ | CI 95 % | Độ rộng TB | Độ rộng trung vị |
|---|---|---|---|---|
| Split conformal (quanh RF train-proper, có bảo đảm) | 0,901 | 0,887–0,914 | 8,70 | 8,70 |
| Split conformal (quanh RF chính, như app sẽ hiển thị) | 0,899 | 0,885–0,911 | 8,70 | 8,70 |
| **CQR** (app dùng) | **0,885** | 0,870–0,898 | **8,02** | 8,91 |

**Độ phủ có điều kiện** (`fat_intervals_coverage.png`):

| Nhóm | Split: độ phủ | Split: độ rộng | CQR: độ phủ | CQR: độ rộng |
|---|---|---|---|---|
| Mức 1 (n = 734) | 0,877 | 8,70 | 0,891 | 8,90 |
| Mức 2 (n = 825) | 0,870 | 8,70 | 0,898 | 8,98 |
| Mức 3 (n = 387) | 1,000 | 8,70 | 0,845 | 4,31 |
| Nữ (n = 924) | 0,903 | 8,70 | 0,898 | 8,20 |
| Nam (n = 1022) | 0,895 | 8,70 | 0,873 | 7,86 |

**Nhận xét:**
- Split conformal đạt đúng 90 % *tổng thể*, nhưng đó là trung bình của mức 1–2 bị phủ thiếu (0,87–0,88) và mức 3 bị phủ thừa (1,00): khoảng rộng 8,7 điểm là quá rộng cho mức 3 vốn chỉ nằm trong 10–20 %.
- CQR **thích nghi**: khoảng ở mức 3 hẹp còn 4,3 điểm (bằng một nửa), mức 1–2 gần đúng 90 %. Độ rộng trung bình giảm từ 8,70 xuống 8,02.
- Cái giá: độ phủ tổng thể của CQR là 0,885, CI 95 % (0,870–0,898) nằm ngay dưới 0,90. Bảo đảm conformal là bảo đảm *trung bình* theo các lần lấy tập calibration, nên một lần chia có thể lệch khoảng ±1 điểm; mức 3 bị phủ thiếu (0,845). Nhóm **không đổi phương pháp sau khi xem tập test**, vì làm vậy chính là dùng tập test để chọn mô hình. Hướng sửa có cơ sở là conformal theo nhóm (Mondrian conformal, hiệu chỉnh riêng cho từng nhóm thời lượng), để lại cho hướng phát triển.
- Hai lượng tử không bị cắt chéo trên tập test (0 dòng), và không dòng nào cần nới khoảng để chứa dự đoán điểm của RF chính (tỉ lệ nới = 0).
- Ví dụ (`fat_intervals_examples.png`): 60 hội viên tập test xếp theo dự đoán; khoảng thu hẹp rõ ở nhóm % mỡ thấp (mức 3).

**Thuật ngữ:** đây là **khoảng dự đoán** (prediction interval) cho giá trị của *một hội viên*, không phải khoảng tin cậy (confidence interval) cho giá trị trung bình.

### 4.6. Phân khúc hội viên

**Mục tiêu.** Ngoài hai bài toán có giám sát, phòng gym muốn chia hội viên thành vài nhóm dễ hiểu để chăm sóc khác nhau. Đây là bài toán **không giám sát**. Lệnh: `python -m src.extend --only segments` (≈ 4 giây). Kết quả: `segments_k_selection.csv`, `segments_profile.csv`, `segments_summary.json`.

**Đặc trưng.** KMeans trên **7 biến hành vi + cơ thể đã chuẩn hóa**: tuổi, BMI, tần suất, thời lượng buổi tập, nhịp tim TB, nhịp tim nghỉ, lượng nước. Không đưa vào:
- biến mục tiêu (% mỡ, mức kinh nghiệm), để chúng dùng được như cột *mô tả* phân khúc;
- calo (biến suy diễn, mục 2.3);
- giới tính và loại hình tập: one-hot trong KMeans chỉ tách theo giới tính một cách tầm thường. Tỉ lệ nữ và loại hình phổ biến được báo trong bảng hồ sơ.

Dùng toàn bộ 9730 dòng: phân cụm không dùng nhãn nên không có rò rỉ, và không ảnh hưởng tới đánh giá ở mục 4.1–4.5.

**Chọn k** (`segments_k_selection.png`). Quy tắc đặt trước: **k = argmax silhouette trong k ∈ {3, …, 6}** (Rousseeuw, 1987). Silhouette tính trên mẫu 4000 dòng (seed 42).

| k | 2 | **3** | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Silhouette (7 biến) | 0,181 | **0,164** | 0,156 | 0,148 | 0,147 | 0,135 | 0,131 |
| Silhouette (chỉ 3 biến hành vi) | 0,375 | 0,332 | 0,336 | 0,336 | 0,318 | 0,337 | 0,343 |

- k = 2 có silhouette cao nhất nhưng bị loại trước vì hai nhóm là quá thô để dùng trong phòng gym. Đường elbow không có khuỷu rõ.
- Tập "chỉ hành vi" có silhouette cao hơn chỉ vì tần suất chỉ nhận 4 giá trị rời rạc, nên cụm chỉ là các lát cắt theo tần suất; vì vậy không dùng.
- **Trung thực:** silhouette ≈ 0,16 nghĩa là **cấu trúc cụm tự nhiên yếu** (dữ liệu tổng hợp gần phân phối đều). Các phân khúc là một cách chia *hữu ích để mô tả*, không phải các "kiểu hội viên" tách biệt rõ.
- **Độ ổn định:** chạy lại KMeans với 5 seed khác nhau, ARI trung bình giữa các cặp là **0,994** (thấp nhất 0,989): lời giải với k = 3 gần như không phụ thuộc khởi tạo.

**Đặt tên tiếng Việt** — luật tất định trên z-score của tâm cụm (`segments_profile.png`):
- Mức hoạt động = TB(z tần suất, z thời lượng): ≤ −0,5 → "Người mới, ít tập"; ≥ 0,5 → "Tập chăm, buổi dài"; còn lại → "Tập đều, mức vừa".
- Thêm đặc điểm phụ có |z| lớn nhất (≥ 0,5) trong tuổi, BMI, nước, nhịp tim TB, nhịp tim nghỉ, ví dụ "BMI cao", "uống ít nước". Nếu trùng tên thì thêm đặc điểm tiếp theo, cuối cùng mới đánh số nhóm.
- Ngưỡng tuyệt đối (thay vì xếp hạng) để không gọi một cụm là "người mới" chỉ vì nó kém hoạt động hơn cụm khác một chút. Với k = 3, **không có cụm nào đủ ít hoạt động để gọi là "người mới"**: hai cụm còn lại có mức hoạt động gần như nhau (z ≈ −0,4) và khác nhau chủ yếu ở BMI và lượng nước.

**Bảng hồ sơ phân khúc** (`segments_profile.csv`, `segments_pca.png`; PCA 2D giải thích 26 % + 16 % phương sai):

| Phân khúc | Tỉ lệ | Buổi/tuần | Giờ/buổi | BMI | Nước (lít) | % mỡ TB | Mức 1 / 2 / 3 | % nữ |
|---|---|---|---|---|---|---|---|---|
| Tập chăm, buổi dài (uống nhiều nước) | 24,4 % | 4,41 | 1,69 | 24,5 | 3,13 | 16,8 | 1 % / 18 % / 81 % | 40 % |
| Tập đều, mức vừa (BMI cao) | 23,6 % | 2,92 | 1,10 | 33,0 | 2,94 | 25,6 | 52 % / 48 % / 0 % | 11 % |
| Tập đều, mức vừa (uống ít nước) | 52,0 % | 3,02 | 1,13 | 21,6 | 2,25 | 28,5 | 49 % / 51 % / 0 % | 68 % |

**Nhận xét:**
- Phân khúc "tập chăm" gần trùng với mức kinh nghiệm 3 (81 %) và có % mỡ thấp nhất (16,8 %), dù mức kinh nghiệm và % mỡ **không** được dùng để phân cụm. Đây là kiểm tra chéo tốt: cấu trúc hành vi khớp với luật sinh dữ liệu.
- Hai phân khúc "tập đều" khác nhau ở BMI và giới tính: nhóm BMI cao chủ yếu là nam (89 %) và lại có % mỡ *thấp hơn* nhóm BMI thấp (25,6 so với 28,5). Điều này phản ánh hiệu ứng giới tính trong dữ liệu tổng hợp (mục 2.3), không phải quan hệ sinh lý.
- Loại hình tập phổ biến nhất mỗi phân khúc (`top_workout_type`) không có ý nghĩa, vì loại hình tập không mang tín hiệu (mục 2.3).
- App gán hội viên mới vào phân khúc bằng cùng pipeline `StandardScaler + KMeans` (lưu ở `models/segments.joblib`). Ví dụ hội viên mặc định (mục 5.3) thuộc "Tập đều, mức vừa (uống ít nước)".

---

## 5. Chức năng hệ thống

### 5.1. Script huấn luyện — `python -m src.train`

| Tùy chọn | Ý nghĩa |
|---|---|
| (không có) | Chạy đầy đủ cả hai bài toán (~2 phút) |
| `--task fat\|exp\|all` | Chọn bài toán |
| `--fast` | Tìm kiếm nhỏ (3 cấu hình, ít cây), dùng để chạy thử (~25 giây) |
| `--sample N` | Chỉ dùng N dòng ngẫu nhiên |
| `--out-dir DIR` | Ghi mô hình/kết quả/hình vào thư mục khác |
| `--no-shap` | Bỏ qua SHAP |

Kết quả đầu ra:
- `models/fat_best.joblib`, `models/exp_best.joblib`: pipeline kèm tên mô hình, danh sách đặc trưng và chỉ số test.
- `reports/results/`:
  - `{task}_cv_results.csv`, `{task}_test_metrics.json`, `best_params.json`.
  - `{task}_permutation_importance.csv`, `{task}_shap_importance.csv`.
  - `findings.json`: calo, loại hình tập, ablation, luật mức kinh nghiệm.
  - `run_summary.json`.
- `reports/figures/`: 9 hình kết quả.

#### Script mở rộng — `python -m src.extend`

Chạy sau `python -m src.train` (cần `models/fat_best.joblib` và `models/exp_best.joblib`). Không huấn luyện lại hay thay đổi mô hình chính.

| Tùy chọn | Ý nghĩa |
|---|---|
| (không có) | Chạy mọi bước mở rộng |
| `--only audit intervals segments` | Chỉ chạy một hoặc vài bước |
| `--fast` | Ít độ mịn nhóm hơn (dùng trong kiểm thử) |
| `--sample N` | Dùng N dòng ngẫu nhiên (phải khớp với lần chạy `src.train`) |
| `--out-dir DIR` | Đọc mô hình và ghi kết quả dưới DIR |

Kết quả đầu ra:
- Mục 4.4 (kiểm toán rò rỉ): `audit_group_cv.csv`, `audit_summary.json`; hình `audit_group_cv.png`, `audit_positive_control.png`.
- Mục 4.5 (khoảng dự đoán): `fat_intervals.json`, `fat_intervals_by_group.csv`; hình `fat_intervals_coverage.png`, `fat_intervals_examples.png`; mô hình `models/fat_interval.joblib` cho app.
- Mục 4.6 (phân khúc): `segments_k_selection.csv`, `segments_profile.csv`, `segments_summary.json`; hình `segments_k_selection.png`, `segments_pca.png`, `segments_profile.png`; mô hình `models/segments.joblib` cho app.
- `extend_summary.json`: kết luận và thời gian chạy từng bước.

### 5.2. Notebook EDA — `notebooks/01_eda.ipynb`

Notebook trình bày 9 mục phân tích (mục 2.3) và lưu 9 hình `eda_*.png`. Nó dùng lại `DataLoader` và `Visualizer`, nên không sao chép logic.

### 5.3. Ứng dụng demo — `streamlit run app.py`

- **Nhập liệu:**
  - Gồm tuổi, giới tính, cân nặng, chiều cao, loại hình tập, lượng nước, tần suất, thời lượng, nhịp tim TB/tối đa/nghỉ.
  - Mỗi ô **bị giới hạn trong miền giá trị của dữ liệu huấn luyện**, để tránh mô hình phải ngoại suy.
  - App không hỏi BMI (tự tính) và không hỏi calo.
- **Kết quả:**
  - % mỡ dự đoán kèm **khoảng dự đoán 90 %** (CQR, mục 4.5). Nếu chưa chạy `python -m src.extend`, app quay về hiển thị "± MAE tập test" và nhắc chạy lệnh này bằng một thông báo `st.info` (không phải lỗi).
  - Mức kinh nghiệm 1–3 kèm mô tả ngắn và **biểu đồ xác suất từng mức**.
  - BMI tự tính.
  - Mục **"Phân khúc hội viên"**: tên phân khúc của hội viên kèm hồ sơ trung bình, và bảng hồ sơ mọi phân khúc trong một expander (mục 4.6).
- **An toàn:**
  - Luôn hiển thị cảnh báo rằng dữ liệu là tổng hợp và kết quả không phải tư vấn y tế.
  - Ghi chú nếu % mỡ dự đoán rơi ra ngoài 10–35 %.
  - Nếu chưa có mô hình, app hiện thông báo lỗi kèm lệnh `python -m src.train` thay vì bị crash.
  - Nếu chưa chạy `python -m src.extend`, các mục mở rộng được ẩn và app hiện một thông báo `st.info` nhắc lệnh này.
- **Ví dụ:** nam, 30 tuổi, 70 kg, 1,70 m, Cardio, 3 buổi/tuần × 1,25 giờ, nhịp tim TB 145 → **% mỡ ≈ 25,1 %, khoảng dự đoán 90 %: 20,6–29,6 %**, **mức 2** (xác suất 65 %), BMI 24,2, phân khúc "Tập đều, mức vừa (uống ít nước)".

### 5.4. Kiểm thử — `pytest -q`

Có 35 kiểm thử, tất cả đều đạt:
- Lược đồ và phép chia dữ liệu.
- Cách tính BMI.
- Bảo đảm biến mục tiêu và calo không lọt vào đặc trưng.
- Một lần huấn luyện nhanh đầu-cuối trên 1500 dòng: kiểm tra mọi file đầu ra và ngưỡng chất lượng.
- `MemberPredictor`: dự đoán, kẹp giá trị, báo lỗi khi thiếu input hoặc thiếu mô hình, và dự đoán đúng luật (5 buổi × 1,8 giờ → mức 3; 2 buổi × 0,6 giờ → mức 1).
- App Streamlit qua `AppTest`: hiển thị dự đoán, cập nhật khi đổi input, báo lỗi khi thiếu mô hình.
- Khoảng dự đoán (`test_intervals.py`): công thức lượng tử conformal, CI Wilson, độ phủ ≥ 0,80 trên lần chạy nhanh, dự đoán điểm nằm trong khoảng, predictor vẫn chạy khi thiếu mô hình khoảng; app hiển thị "Khoảng dự đoán 90 %".
- Phân khúc (`test_segmentation.py`): luật đặt tên (theo mức hoạt động, đặc điểm phụ, không trùng tên), k trong 3..6 và có silhouette lớn nhất trong miền, tỉ lệ các phân khúc cộng lại bằng 1, `predict_segment`; app hiển thị mục "Phân khúc hội viên".
- Kiểm toán rò rỉ (`test_audit.py`): nhóm nằm gọn trong một ô Giới tính × Loại hình, quy tắc kết luận, đối chứng dương phát hiện được rò rỉ, và đầu ra của `src.extend --fast`.

---

## 6. Cấu trúc mã nguồn và vai trò các lớp/phương thức

```
src/
├── config.py         hằng số: đường dẫn, seed, tên cột, tập đặc trưng, miền input, ánh xạ bài toán
├── data_loader.py    DataLoader
├── preprocessor.py   Preprocessor
├── model_trainer.py  ModelTrainer, LabelEncodedClassifier
├── evaluator.py      Evaluator
├── visualizer.py     Visualizer
├── predictor.py      MemberPredictor, Prediction
├── audit.py          LeakageAuditor (mục 4.4)
├── intervals.py      FatIntervalModel, conformal_quantile, wilson_ci (mục 4.5)
├── segmentation.py   MemberSegmenter (mục 4.6)
├── extend.py         python -m src.extend: các bước mở rộng
└── train.py          train_task(), compute_findings(), run(), main()
app.py                giao diện Streamlit (chỉ UI, logic nằm ở MemberPredictor)
```

| Lớp | Phương thức chính | Vai trò |
|---|---|---|
| **DataLoader** | `load(rename=True)` | Đọc CSV, gọi `validate`, đổi tên cột sang snake_case |
| | `validate(df)` | Kiểm tra đủ cột, không thiếu, giới tính / loại hình / mức hợp lệ |
| | `split(df)` | Chia 80/20 phân tầng theo mức kinh nghiệm |
| | `summary(df)` | Số dòng, cột, giá trị thiếu, dòng trùng |
| **Preprocessor** | `add_bmi(df)` | Tính BMI = cân nặng / chiều cao² |
| | `transform_inputs(df)` | Thêm BMI và chọn đúng các cột đặc trưng |
| | `get_xy(df, task)` | Trả về (X, y) cho `fat` hoặc `exp`, và bảo đảm biến mục tiêu không nằm trong X |
| | `build_transformer()` | `ColumnTransformer`: StandardScaler + OneHotEncoder |
| **ModelTrainer** | `model_zoo()` | Danh sách mô hình và không gian siêu tham số theo loại bài toán, theo chế độ đầy đủ hoặc `fast` |
| | `build_pipeline(est)` | Ghép tiền xử lý và mô hình thành `Pipeline` |
| | `tune(X, y)` | Grid/RandomizedSearchCV 5-fold cho từng mô hình. Trả về bảng CV đã xếp hạng và ghi nhận mô hình tốt nhất |
| | `best_pipeline(name)` | Pipeline đã refit trên toàn bộ tập train |
| | `best_tree_name()` | Mô hình cây tốt nhất, dùng cho SHAP |
| | `save(bundle, path)` / `load(path)` | Lưu/đọc bằng joblib |
| **LabelEncodedClassifier** | `fit` / `predict` / `predict_proba` | Bọc XGBClassifier để nhận nhãn 1–3 |
| **Evaluator** | `regression_metrics`, `classification_metrics` | MAE/RMSE/R²; accuracy/macro-F1/ma trận nhầm lẫn/classification report |
| | `evaluate(pipe, X, y, kind)` | Dự đoán rồi tính chỉ số phù hợp |
| | `permutation_importance(...)` | Độ quan trọng theo hoán vị trên input thô |
| | `shap_values(...)` | Giá trị SHAP (TreeExplainer) trên dữ liệu đã biến đổi |
| | `cv_table(results, kind)` | Bảng "mean ± std" |
| **Visualizer** | `distributions`, `categorical_counts`, `correlation_heatmap`, `box_by_group`, `crosstab_heatmap`, `calories_scatter`, `pairplot_key` | Hình EDA |
| | `model_comparison`, `pred_vs_actual`, `residuals`, `confusion_matrix`, `importance_bar`, `shap_summary` | Hình kết quả |
| | `audit_group_cv`, `audit_positive_control` | Hình kiểm toán rò rỉ (mục 4.4) |
| | `interval_coverage`, `interval_examples` | Hình khoảng dự đoán (mục 4.5) |
| | `segments_k_selection`, `segments_pca`, `segments_profile` | Hình phân khúc (mục 4.6) |
| | `save(fig, name)` | Lưu PNG vào `reports/figures/` |
| **LeakageAuditor** | `build_groups(df, n_groups)` | KMeans trong từng ô Giới tính × Loại hình tập; tổng ≈ `n_groups` nhóm "anh em" |
| | `key_group_stats(df)`, `nn_stats(df)` | Nhóm theo khóa trùng khớp; đường cong khoảng cách láng giềng thứ k |
| | `compare(pipe, X, y, kind, groupings)`, `verdict(table, metric)` | CV ngẫu nhiên vs CV theo nhóm; kết luận theo quy tắc đặt trước |
| | `knn_canary`, `sibling_residual_corr`, `positive_control` | Các lăng kính phụ và đối chứng dương ×10 |
| **FatIntervalModel** | `fit(X, y, point_pipeline)` | Fit RF (split) và hai GBR lượng tử (CQR) trên train-proper, tính q̂ trên calibration, chọn phương pháp cho app theo quy tắc chỉ dùng train |
| | `raw_interval(X, method)`, `predict_interval(X, point)` | Khoảng có bảo đảm; khoảng hiển thị quanh dự đoán điểm của mô hình chính |
| | `evaluate(X, y, point, groups)` | Độ phủ (CI Wilson), độ rộng, theo mức và giới tính |
| **MemberSegmenter** | `select_k(df)` | Silhouette + inertia cho k = 2..8; chọn k = argmax silhouette trong 3..6 |
| | `fit(df)`, `name_segments(centers_z)` | StandardScaler + KMeans; tên tiếng Việt tất định từ z-score tâm cụm |
| | `stability(df)`, `profile(df)`, `pca_2d(df)` | ARI giữa các seed; bảng hồ sơ; chiếu PCA 2D |
| **MemberPredictor** | `__init__(models_dir)` | Nạp hai pipeline. Báo `FileNotFoundError` rõ ràng nếu thiếu |
| | `clamp(member)` | Kẹp input vào miền dữ liệu huấn luyện |
| | `predict_segment(member)` | Phân khúc của hội viên và hồ sơ của phân khúc đó (`None` nếu chưa chạy `src.extend`) |
| | `predict(member)` | Trả về `Prediction`: % mỡ, MAE, cờ ngoài miền, mức, xác suất, BMI, khoảng dự đoán (`fat_lo`, `fat_hi`; `None` nếu chưa chạy `src.extend`) |

**Quy ước:**
- Tên lớp, hàm và biến viết bằng tiếng Anh.
- Docstring và chú thích viết bằng tiếng Việt.
- `random_state=42` được đặt ở mọi nơi cho phép.
- Các phiên bản thư viện được ghim trong `requirements.txt`.

---

## 7. Khó khăn và cách giải quyết

| # | Khó khăn | Cách giải quyết |
|---|---|---|
| 1 | **Vòng lặp đầu vào trong app.** `Experience_Level` là biến tương quan mạnh nhất với % mỡ (r = −0,66). Nếu dùng nó làm đặc trưng, app phải hỏi mức kinh nghiệm rồi lại dự đoán chính mức đó. | Chạy ablation: bỏ `Experience_Level` khỏi mô hình % mỡ (và bỏ `Fat_Percentage` khỏi mô hình mức) **không làm giảm** chất lượng mô hình cây. Từ đó, hai mô hình dùng chung một bộ input. |
| 2 | **Calo gần như là biến suy diễn**, và hội viên không biết trước giá trị này. | Loại khỏi đầu vào, chứng minh bằng ablation, và trình bày như một phát hiện. |
| 3 | **Mục tiêu phụ được sinh theo luật**, nên độ chính xác cao dễ gây hiểu lầm. | Phân tích bảng chéo mức × tần suất, chỉ ra luật, và diễn giải kết quả một cách trung thực trong báo cáo và app. |
| 4 | **Dữ liệu tăng cường ×10** có thể làm rò rỉ thông tin giữa train và test. | Không có file gốc và khóa trùng khớp không dùng được, nên nhóm dựng nhóm "anh em" bằng KMeans trong từng ô Giới tính × Loại hình, so sánh KFold với GroupKFold ở 4 độ mịn, và chứng minh quy trình có đủ lực bằng một đối chứng dương ×10 (mục 4.4). Ngoài ra, dùng tập test tách biệt, chỉ đánh giá một lần, để tránh thêm thiên lệch do tinh chỉnh. |
| 5 | **Tinh chỉnh và báo cáo trên cùng các fold** làm điểm số lạc quan. | Dùng giao thức 80/20: CV chỉ trên 80 % để tinh chỉnh và chọn mô hình; 20 % test chỉ dùng một lần. |
| 6 | **XGBoost không nhận nhãn 1–3** ("Invalid classes… expected [0 1 2]"). | Viết lớp bọc `LabelEncodedClassifier` tương thích sklearn (dùng được với `clone` và SearchCV). |
| 7 | **Không tương thích phiên bản.** scikit-learn 1.10 đổi tham số `C` của LogisticRegression thành `alpha`, và thêm thuộc tính `estimator_` cho RandomForest, khiến bước "bóc lớp bọc" trước SHAP lấy nhầm cây chưa huấn luyện. | Tinh chỉnh theo `alpha = 1/C`. Chỉ bóc lớp bọc khi mô hình đúng là `LabelEncodedClassifier`. |
| 8 | **Python hệ thống quá cũ** (3.9), không cài được pandas 3 / scikit-learn 1.10. | Dùng Python 3.12 trong môi trường ảo `.venv` và ghim phiên bản thư viện. |
| 9 | **Kiểm thử giao diện mà không cần mở trình duyệt.** | Dùng `streamlit.testing.v1.AppTest`, và cho phép đổi thư mục mô hình qua biến môi trường `GYM_MODELS_DIR` để kiểm thử với mô hình huấn luyện nhanh. |

---

## 8. Kết luận

### 8.1. Kết quả đạt được

- Xây dựng hoàn chỉnh quy trình khoa học dữ liệu, có thể tái lập bằng một lệnh, kèm 35 kiểm thử tự động.
- **% mỡ cơ thể:** RandomForest đạt **MAE 2,31 điểm %, R² 0,816** trên tập test. Mô hình vượt xa hồi quy tuyến tính (R² 0,60), và tái lập được baseline của đề bài mà không cần calo hay mức kinh nghiệm.
- **Mức kinh nghiệm:** XGBoost đạt **accuracy 0,906, macro-F1 0,921**. Mọi lỗi đều nằm giữa mức 1 và 2, và mức 3 được phân loại đúng hoàn toàn.
- Các phát hiện về dữ liệu:
  - Calo gần như tất định.
  - Loại hình tập không có tín hiệu.
  - Mức kinh nghiệm được sinh theo luật.
  - Có dấu hiệu dữ liệu tăng cường ×10.
- Ứng dụng Streamlit dễ dùng, có giới hạn input và cảnh báo phù hợp.
- **Kiểm toán rò rỉ (mục 4.4):** GroupKFold theo nhóm láng giềng không làm giảm điểm (MAE 2,303 → 2,308; macro-F1 0,928 → 0,927), trong khi đối chứng dương ×10 cho chênh lệch +0,62 MAE. Nghi vấn rò rỉ không được xác nhận.
- **Khoảng dự đoán 90 % (mục 4.5):** so sánh split conformal (độ phủ test 0,901, rộng 8,70) với CQR (0,885, rộng TB 8,02 và thích nghi: 4,3 điểm ở mức 3). App hiển thị khoảng CQR, chọn bằng quy tắc chỉ dùng dữ liệu train.
- **Phân khúc hội viên (mục 4.6):** KMeans k = 3 (chọn theo silhouette trong 3..6, ổn định ARI 0,994), tên tiếng Việt sinh tự động; phân khúc "tập chăm" trùng 81 % với mức 3 dù không dùng nhãn. Silhouette 0,164 cho thấy cấu trúc cụm yếu, và báo cáo nêu rõ điều này.

### 8.2. Hạn chế

- Dữ liệu tổng hợp, nên **mô hình không áp dụng được cho người thật**. Các quan hệ như "% mỡ giảm khi cân nặng tăng" trái với sinh lý học.
- Kiểm toán ở mục 4.4 không phát hiện điểm số bị thổi phồng do dữ liệu tăng cường, nhưng không có file gốc nên chỉ kết luận được "không phát hiện", chưa chứng minh được "không có".
- Bài toán phân loại phần lớn chỉ học lại luật sinh dữ liệu.
- Phân khúc hội viên có cấu trúc cụm yếu (silhouette ≈ 0,16) và chỉ thử KMeans.

### 8.3. Hướng phát triển

- Thu thập dữ liệu thật, có % mỡ đo bằng thiết bị chuẩn.
- Lấy bộ dữ liệu gốc 973 dòng để ghép mỗi dòng với dòng gốc của nó, rồi lặp lại kiểm toán ở mục 4.4 với nhóm thật.
- Phân khúc: thử GMM/DBSCAN hoặc phân cụm có cả biến phân loại (k-prototypes).
- Xem mức kinh nghiệm như bài toán **thứ bậc** (ordinal regression) thay vì đa lớp thông thường.
- Khoảng dự đoán: conformal theo nhóm (Mondrian) để sửa độ phủ thiếu của CQR ở mức 3; CV+/jackknife+ để không phải tách riêng tập calibration; tinh chỉnh mô hình lượng tử.

---

## Tài liệu tham khảo

1. valakhorasani. *Gym Members Exercise Dataset*. Kaggle. https://www.kaggle.com/datasets/valakhorasani/gym-members-exercise-dataset. Đây nhiều khả năng là nguồn gốc của bộ 9730 dòng (bản tăng cường ×10 của 973 dòng gốc).
2. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830. Phiên bản sử dụng: scikit-learn 1.10.0.
3. Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016. Phiên bản sử dụng: xgboost 3.5.0.
4. Lundberg, S. M., Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017. Phiên bản sử dụng: shap 0.54.1.
5. Breiman, L. (2001). *Random Forests*. Machine Learning 45, 5–32.
6. McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Phiên bản sử dụng: pandas 3.1.2.
7. Harris, C. R. et al. (2020). *Array programming with NumPy*. Nature 585. Phiên bản sử dụng: numpy 2.5.5.
8. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Phiên bản sử dụng: matplotlib 3.11.2. Waskom, M. (2021). *seaborn: statistical data visualization*. JOSS 6(60). Phiên bản sử dụng: seaborn 0.13.2.
9. Streamlit, https://streamlit.io. Phiên bản sử dụng: streamlit 1.68.0.
10. Project Jupyter (notebook 7.7.0, nbconvert 7.18.0); joblib 1.6.0; pytest 9.2.0.
11. Roberts, D. R. et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*. Ecography 40(8), 913–929.
12. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., Wasserman, L. (2018). *Distribution-Free Predictive Inference for Regression*. JASA 113(523), 1094–1111.
13. Romano, Y., Patterson, E., Candès, E. (2019). *Conformalized Quantile Regression*. NeurIPS 2019.
14. Rousseeuw, P. J. (1987). *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis*. Journal of Computational and Applied Mathematics 20, 53–65.
