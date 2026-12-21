HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY CHƯƠNG TRÌNH
Đề tài: Ước tính % mỡ cơ thể và xếp mức tập cho hội viên phòng gym
Môn học: Nhập môn Khoa học dữ liệu (IT4142)
======================================================================

Mọi lệnh dưới đây đều chạy tại THƯ MỤC GỐC của dự án (thư mục chứa file app.py).
Ví dụ lệnh viết cho macOS/Linux. Trên Windows, khác biệt được ghi chú [Windows].


BƯỚC 1. CHUẨN BỊ
----------------
- Cài Python 3.12 (https://www.python.org/downloads/).
  Kiểm tra bằng lệnh:
      python3.12 --version
  [Windows] dùng:  py -3.12 --version
- Cần khoảng 1,5 GB dung lượng trống cho môi trường ảo và kết nối Internet để cài thư viện.
- Không cần GPU.


BƯỚC 2. TẠO MÔI TRƯỜNG ẢO (venv)
-------------------------------
      python3.12 -m venv .venv
      source .venv/bin/activate
  [Windows] py -3.12 -m venv .venv
            .venv\Scripts\activate

Sau khi kích hoạt, đầu dòng lệnh sẽ có chữ (.venv).
Mỗi lần mở cửa sổ terminal mới, bạn phải chạy lại lệnh "activate".


BƯỚC 3. CÀI THƯ VIỆN
-------------------
      pip install --upgrade pip
      pip install -r requirements.txt

Các phiên bản đã được ghim cố định (==) để bảo đảm kết quả giống với báo cáo.


BƯỚC 4. HUẤN LUYỆN MÔ HÌNH
-------------------------
      python -m src.train

- Thời gian khoảng 2 phút trên laptop 10 nhân (Apple M-series).
- Script sẽ:
  + đọc và kiểm tra dữ liệu, rồi chia train/test theo tỉ lệ 80/20;
  + tinh chỉnh 6 mô hình hồi quy và 5 mô hình phân loại bằng 5-fold CV;
  + lưu mô hình tốt nhất vào models/fat_best.joblib và models/exp_best.joblib;
  + ghi bảng kết quả vào reports/results/ và hình vẽ vào reports/figures/.
- Các tùy chọn:
      python -m src.train --task fat        chỉ chạy bài toán % mỡ
      python -m src.train --task exp        chỉ chạy bài toán mức kinh nghiệm
      python -m src.train --fast            chạy nhanh (~25 giây, ít cấu hình hơn)
      python -m src.train --out-dir DIR     ghi kết quả vào DIR thay vì models/ và reports/
      python -m src.train --no-shap         bỏ qua bước SHAP
  Lưu ý: "--fast" không kèm "--out-dir" sẽ GHI ĐÈ kết quả chính bằng kết quả chạy nhanh.
  Muốn khôi phục thì chạy lại "python -m src.train".


BƯỚC 4b. CHẠY CÁC PHÂN TÍCH MỞ RỘNG
----------------------------------
      python -m src.extend

- Cần các mô hình của Bước 4. Lệnh này không huấn luyện lại mô hình chính.
- Các bước (chạy riêng bằng --only):
      python -m src.extend --only audit     kiểm toán rò rỉ do dữ liệu tăng cường (~30 giây)
      python -m src.extend --only intervals khoảng dự đoán 90 % cho % mỡ (~6 giây)
      python -m src.extend --only segments  phân khúc hội viên bằng KMeans (~4 giây)
- Kết quả ghi vào reports/results/ (audit_*, fat_intervals*, segments_*, extend_summary.json),
  reports/figures/ (audit_*.png, fat_intervals_*.png, segments_*.png)
  và models/ (fat_interval.joblib, segments.joblib — dùng trong app).
- Nếu đã chạy "src.train --sample N --out-dir DIR" thì dùng cùng "--sample N --out-dir DIR".


BƯỚC 5. CHẠY NOTEBOOK EDA
------------------------
Notebook notebooks/01_eda.ipynb đã được chạy sẵn và lưu output. Để xem hoặc chạy lại:
      jupyter notebook notebooks/01_eda.ipynb
Hoặc chạy toàn bộ notebook không cần giao diện:
      jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
Notebook lưu 9 hình eda_*.png vào reports/figures/.


BƯỚC 6. CHẠY ỨNG DỤNG DEMO (STREAMLIT)
-------------------------------------
Bạn phải huấn luyện ở Bước 4 trước, rồi chạy:
      streamlit run app.py
Trình duyệt sẽ mở http://localhost:8501. Nếu không tự mở, hãy dán địa chỉ này vào trình duyệt.
Cách dùng:
  1. Nhập thông tin hội viên: tuổi, giới tính, cân nặng, chiều cao, loại hình tập, lượng nước,
     tần suất tập, thời lượng buổi tập và nhịp tim.
  2. Bấm "Dự đoán".
  3. Xem kết quả: % mỡ cơ thể kèm khoảng dự đoán 90 % (nếu đã chạy Bước 4b; nếu chưa thì
     hiển thị ± sai số MAE), mức kinh nghiệm 1–3 kèm xác suất từng mức, BMI
     được tính tự động, và phân khúc hội viên (nếu đã chạy Bước 4b).
Muốn dừng ứng dụng thì nhấn Ctrl + C trong terminal.


BƯỚC 7. CHẠY KIỂM THỬ
--------------------
      pytest -q
Kết quả mong đợi: "35 passed" (mất khoảng 25 giây). Bộ kiểm thử gồm:
  - kiểm tra dữ liệu;
  - kiểm tra tiền xử lý;
  - một lần huấn luyện nhanh đầu-cuối trên 1500 dòng, ghi vào thư mục tạm;
  - kiểm tra MemberPredictor;
  - kiểm tra giao diện Streamlit bằng AppTest;
  - kiểm toán rò rỉ (nhóm "anh em", đối chứng dương, đầu ra của src.extend --fast);
  - khoảng dự đoán (lượng tử conformal, độ phủ, hiển thị trong app);
  - phân khúc hội viên (chọn k, đặt tên, hiển thị trong app).


BƯỚC 8. XỬ LÝ SỰ CỐ
------------------
- "python3.12: command not found":
  Bạn chưa cài Python 3.12, hoặc nó chưa có trong PATH. Trên macOS có thể dùng: brew install python@3.12
- Lỗi khi "pip install" (ví dụ không build được gói):
  Hãy chắc chắn venv đang dùng Python 3.12 (chạy "python --version"). Python 3.9 trở xuống quá cũ.
- App báo "Chưa có mô hình đã huấn luyện":
  Chạy "python -m src.train" (Bước 4) rồi tải lại trang.
- Cổng 8501 đã bị chiếm:
  Chạy trên cổng khác: streamlit run app.py --server.port 8502
- XGBoost báo lỗi thiếu libomp trên macOS:
  Chạy "brew install libomp". Lỗi này không xảy ra trên máy kiểm thử của nhóm.
- "ModuleNotFoundError: No module named 'src'":
  Hãy chạy lệnh từ thư mục gốc dự án, và dùng "python -m src.train" (không dùng "python src/train.py").


CẤU TRÚC THƯ MỤC (tóm tắt)
-------------------------
  app.py              ứng dụng Streamlit
  src/                mã nguồn: DataLoader, Preprocessor, ModelTrainer, Evaluator, Visualizer,
                      MemberPredictor, LeakageAuditor, FatIntervalModel, MemberSegmenter,
                      train.py, extend.py
  data/               bộ dữ liệu CSV
  notebooks/          notebook EDA
  reports/figures/    hình vẽ
  reports/results/    bảng kết quả (CSV/JSON)
  models/             mô hình đã huấn luyện (sinh ra ở Bước 4)
  tests/              kiểm thử pytest
  report.md           báo cáo
  README.md           giới thiệu dự án
